//! Lock-free, preemption-resilient persistent worker pool with OS thread affinity pinning.
//!
//! Designed for microsecond-scale recurrent Transformer layers on hybrid CPUs (e.g. AMD
//! Ryzen AI 9 365 Zen 5 + Zen 5c) under both idle and multi-tenant host conditions:
//! - Short lock-free spin window (~8 us) before yielding (`SwitchToThread` / `yield_now`),
//!   preventing barrier-preemption convoys when other workloads share the host.
//! - Lock-free atomic work stealing (`next_work`) so fast Zen 5 P-cores automatically
//!   consume proportionally more tiles than Zen 5c E-cores.
//! - Explicit affinity pinning on worker threads without leaking affinity onto the caller thread.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const AFFINITY_OS_DEFAULT: i32 = 0;
pub const AFFINITY_PHYSICAL_P_FIRST: i32 = 1;
pub const AFFINITY_P_CORES_ONLY: i32 = 2;
pub const AFFINITY_E_CORES_ONLY: i32 = 3;
pub const AFFINITY_COMPACT_SMT: i32 = 4;

const MAX_THREADS: usize = 64;

#[cfg(windows)]
mod os_affinity {
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadAffinityMask(thread: *mut std::ffi::c_void, mask: usize) -> usize;
    }

    pub fn pin_current_thread(cpu_id: usize) -> usize {
        if cpu_id >= (usize::BITS as usize) {
            return 0;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu_id) }
    }

    pub fn restore_current_thread(prev_mask: usize) {
        if prev_mask != 0 {
            unsafe {
                SetThreadAffinityMask(GetCurrentThread(), prev_mask);
            }
        }
    }
}

#[cfg(not(windows))]
mod os_affinity {
    pub fn pin_current_thread(_cpu_id: usize) -> usize {
        0
    }
    pub fn restore_current_thread(_prev_mask: usize) {}
}

pub fn resolve_cpu_list(n_threads: usize, policy: i32) -> Vec<Option<usize>> {
    let n_logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let n_phys = (n_logical / 2).max(1);

    if policy == AFFINITY_OS_DEFAULT || n_logical <= 1 {
        return vec![None; n_threads];
    }

    let mut order: Vec<usize> = Vec::with_capacity(n_logical);
    match policy {
        AFFINITY_PHYSICAL_P_FIRST => {
            for p in 0..n_phys {
                order.push(p * 2);
            }
            for p in 0..n_phys {
                if p * 2 + 1 < n_logical {
                    order.push(p * 2 + 1);
                }
            }
        }
        AFFINITY_P_CORES_ONLY => {
            let p_count = if n_logical == 20 { 4 } else { (n_phys / 2).max(1) };
            for p in 0..p_count {
                order.push(p * 2);
            }
            for p in 0..p_count {
                if p * 2 + 1 < n_logical {
                    order.push(p * 2 + 1);
                }
            }
        }
        AFFINITY_E_CORES_ONLY => {
            let p_count = if n_logical == 20 { 4 } else { n_phys / 2 };
            for p in p_count..n_phys {
                order.push(p * 2);
            }
            for p in p_count..n_phys {
                if p * 2 + 1 < n_logical {
                    order.push(p * 2 + 1);
                }
            }
            if order.is_empty() {
                for p in 0..n_phys {
                    order.push(p * 2);
                }
            }
        }
        AFFINITY_COMPACT_SMT => {
            for c in 0..n_logical {
                order.push(c);
            }
        }
        _ => {
            return vec![None; n_threads];
        }
    }

    (0..n_threads)
        .map(|i| Some(order[i % order.len()]))
        .collect()
}

#[repr(align(64))]
struct CachePaddedAtomic(AtomicUsize);

#[derive(Clone, Copy)]
struct Job {
    func: fn(*const (), usize, usize),
    ctx: *const (),
    total_work: usize,
    chunk_size: usize,
}

fn noop_job(_: *const (), _: usize, _: usize) {}

struct SharedState {
    generation: CachePaddedAtomic,
    parked_count: CachePaddedAtomic,
    next_work: CachePaddedAtomic,
    shutdown: AtomicBool,
    job: UnsafeCell<Job>,
    worker_done: [CachePaddedAtomic; MAX_THREADS],
    park_lock: Mutex<()>,
    park_cv: Condvar,
    spin_iters: usize,
}

unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

pub struct WorkerPool {
    state: Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    n_threads: usize,
    main_cpu: Option<usize>,
}

impl WorkerPool {
    pub fn new(n_threads: usize, policy: i32) -> Self {
        let n = n_threads.clamp(1, MAX_THREADS);
        let cpus = resolve_cpu_list(n, policy);
        Self::new_with_cpus(&cpus)
    }

    pub fn new_with_cpus(cpus: &[Option<usize>]) -> Self {
        let n = cpus.len().clamp(1, MAX_THREADS);
        let main_cpu = cpus[0];

        let worker_done = std::array::from_fn(|_| CachePaddedAtomic(AtomicUsize::new(0)));
        let state = Arc::new(SharedState {
            generation: CachePaddedAtomic(AtomicUsize::new(0)),
            parked_count: CachePaddedAtomic(AtomicUsize::new(0)),
            next_work: CachePaddedAtomic(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(Job {
                func: noop_job,
                ctx: std::ptr::null(),
                total_work: 0,
                chunk_size: 1,
            }),
            worker_done,
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            // Short ~10 us spin window between back-to-back recurrent layers before parking.
            spin_iters: 3_000,
        });

        let mut handles = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let st = Arc::clone(&state);
            let cpu = cpus[tid];
            handles.push(thread::spawn(move || {
                if let Some(c) = cpu {
                    os_affinity::pin_current_thread(c);
                }
                let mut seen_gen = 0usize;
                loop {
                    let mut cur_gen = st.generation.0.load(Ordering::Acquire);
                    if cur_gen == seen_gen {
                        let mut spins = 0usize;
                        while cur_gen == seen_gen && spins < st.spin_iters {
                            std::hint::spin_loop();
                            spins += 1;
                            cur_gen = st.generation.0.load(Ordering::Acquire);
                        }
                    }
                    if cur_gen == seen_gen {
                        let mut guard = st.park_lock.lock().unwrap();
                        st.parked_count.0.fetch_add(1, Ordering::SeqCst);
                        while st.generation.0.load(Ordering::SeqCst) == seen_gen
                            && !st.shutdown.load(Ordering::SeqCst)
                        {
                            let (g, _) = st
                                .park_cv
                                .wait_timeout(guard, std::time::Duration::from_millis(2))
                                .unwrap();
                            guard = g;
                        }
                        st.parked_count.0.fetch_sub(1, Ordering::SeqCst);
                        drop(guard);
                        cur_gen = st.generation.0.load(Ordering::SeqCst);
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen_gen = cur_gen;

                    let job = unsafe { *st.job.get() };
                    loop {
                        let start = st.next_work.0.fetch_add(job.chunk_size, Ordering::Relaxed);
                        if start >= job.total_work {
                            break;
                        }
                        let end = (start + job.chunk_size).min(job.total_work);
                        (job.func)(job.ctx, start, end);
                    }
                    st.worker_done[tid].0.store(seen_gen, Ordering::Release);
                }
            }));
        }

        Self {
            state,
            handles,
            n_threads: n,
            main_cpu,
        }
    }

    #[inline(always)]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Pin caller thread for the scope of an entire forward/decode call (not per-matmul!)
    /// and automatically restore the previous mask on exit so affinity never leaks.
    pub fn with_pinned_caller<R, F: FnOnce() -> R>(&self, f: F) -> R {
        let prev = if let Some(c) = self.main_cpu {
            os_affinity::pin_current_thread(c)
        } else {
            0
        };
        let res = f();
        if prev != 0 {
            os_affinity::restore_current_thread(prev);
        }
        res
    }

    #[inline]
    pub fn parallel_for<F>(&self, total_work: usize, min_grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_work == 0 {
            return;
        }
        if self.n_threads == 1 || total_work <= min_grain {
            f(0, total_work);
            return;
        }

        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let f_ref = unsafe { &*(ctx as *const F) };
            f_ref(start, end);
        }

        let chunk_size = (total_work / (self.n_threads * 4)).max(1);

        unsafe {
            *self.state.job.get() = Job {
                func: trampoline::<F>,
                ctx: (&f as *const F) as *const (),
                total_work,
                chunk_size,
            };
        }
        self.state.next_work.0.store(0, Ordering::Relaxed);

        let new_gen = self.state.generation.0.load(Ordering::Relaxed) + 1;
        self.state.generation.0.store(new_gen, Ordering::SeqCst);

        if self.state.parked_count.0.load(Ordering::SeqCst) > 0 {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }

        // Main thread participates in the same lock-free work-stealing loop.
        loop {
            let start = self.state.next_work.0.fetch_add(chunk_size, Ordering::Relaxed);
            if start >= total_work {
                break;
            }
            let end = (start + chunk_size).min(total_work);
            f(start, end);
        }

        // Yield-aware wait on per-worker cache-padded completion slots.
        // Spins briefly for uncontended microsecond layers, then yields to OS
        // to eliminate preemption convoys under multi-tenant CPU load!
        for tid in 1..self.n_threads {
            let mut spins = 0usize;
            while self.state.worker_done[tid].0.load(Ordering::Acquire) != new_gen {
                if spins < 1_024 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                    spins = 0;
                }
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.state.park_lock.lock().unwrap();
            self.state.generation.0.fetch_add(1, Ordering::Release);
            self.state.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
