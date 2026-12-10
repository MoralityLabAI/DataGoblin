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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub const AFFINITY_OS_DEFAULT: i32 = 0;
pub const AFFINITY_PHYSICAL_P_FIRST: i32 = 1;
pub const AFFINITY_P_CORES_ONLY: i32 = 2;
pub const AFFINITY_E_CORES_ONLY: i32 = 3;
pub const AFFINITY_COMPACT_SMT: i32 = 4;
pub const AFFINITY_CCX0_GROUP: i32 = 5;
pub const AFFINITY_PHYSICAL_GROUP: i32 = 6;

const MAX_THREADS: usize = 64;

#[cfg(windows)]
mod os_affinity {
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadAffinityMask(thread: *mut std::ffi::c_void, mask: usize) -> usize;
    }

    pub fn set_current_thread_mask(mask: usize) -> usize {
        if mask == 0 {
            return 0;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) }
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
    pub fn set_current_thread_mask(_mask: usize) -> usize {
        0
    }
    pub fn restore_current_thread(_prev_mask: usize) {}
}

/// Resolve per-thread OS affinity bitmasks (`None` = OS scheduler free to pick any core).
pub fn resolve_affinity_masks(n_threads: usize, policy: i32) -> Vec<Option<usize>> {
    let n_logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let n_phys = (n_logical / 2).max(1);

    if policy == AFFINITY_OS_DEFAULT || n_logical <= 1 {
        return vec![None; n_threads];
    }

    if policy == AFFINITY_CCX0_GROUP {
        let p_count = if n_logical == 20 { 4 } else { (n_phys / 2).max(1) };
        let mut mask = 0usize;
        for c in 0..(p_count * 2).min(usize::BITS as usize) {
            mask |= 1usize << c;
        }
        return vec![Some(mask); n_threads];
    }

    if policy == AFFINITY_PHYSICAL_GROUP {
        let mut mask = 0usize;
        for p in 0..n_phys {
            let c = p * 2;
            if c < (usize::BITS as usize) {
                mask |= 1usize << c;
            }
        }
        return vec![Some(mask); n_threads];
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
        .map(|i| {
            let c = order[i % order.len()];
            if c < (usize::BITS as usize) {
                Some(1usize << c)
            } else {
                None
            }
        })
        .collect()
}

#[repr(align(64))]
struct CachePaddedAtomic(AtomicUsize);

#[derive(Clone, Copy)]
struct Job {
    func: fn(*const (), usize, usize),
    ctx: *const (),
    total_work: usize,
    n_threads: usize,
    min_chunk: usize,
}

fn noop_job(_: *const (), _: usize, _: usize) {}

/// Guided self-scheduling claim: grabs larger chunks early (low atomic overhead) and
/// shrinks to `min_chunk` near the tail so slower Zen 5c E-cores or preempted threads
/// never stall the barrier by more than a single small tile!
#[inline(always)]
fn claim_guided(next_work: &AtomicUsize, total: usize, n_threads: usize, min_chunk: usize) -> Option<(usize, usize)> {
    let mut cur = next_work.load(Ordering::Relaxed);
    loop {
        if cur >= total {
            return None;
        }
        let rem = total - cur;
        #[cfg(feature = "rsi-r08-superdispatch")]
        let take = (rem / (n_threads * 6)).clamp(min_chunk, 4).min(rem);
        #[cfg(not(feature = "rsi-r08-superdispatch"))]
        let take = (rem / (n_threads * 4)).clamp(min_chunk, 16).min(rem);
        let end = cur + take;
        match next_work.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((cur, end)),
            Err(actual) => cur = actual,
        }
    }
}

struct SharedState {
    generation: CachePaddedAtomic,
    parked_count: CachePaddedAtomic,
    next_work: CachePaddedAtomic,
    shutdown: AtomicBool,
    job: UnsafeCell<Job>,
    worker_done: [CachePaddedAtomic; MAX_THREADS],
    park_lock: Mutex<()>,
    park_cv: Condvar,
    #[allow(dead_code)]
    spin_iters: usize,
    pub condvar_wakes: AtomicU64,
    pub dispatch_count: AtomicU64,
    pub barrier_wait_ns: AtomicU64,
    pub profile_sync: AtomicBool,
}

unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

pub struct WorkerPool {
    state: Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    n_threads: usize,
    main_mask: Option<usize>,
}

impl WorkerPool {
    pub fn new(n_threads: usize, policy: i32) -> Self {
        let n = n_threads.clamp(1, MAX_THREADS);
        let masks = resolve_affinity_masks(n, policy);
        Self::new_with_masks(&masks)
    }

    pub fn new_with_masks(masks: &[Option<usize>]) -> Self {
        let n = masks.len().clamp(1, MAX_THREADS);
        let main_mask = masks[0];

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
                n_threads: n,
                min_chunk: 1,
            }),
            worker_done,
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            // Active ~150 us pause-spin window between back-to-back recurrent layers (prevents
            // 100+ OS condvar wakeups/token while still parking cleanly when idle).
            spin_iters: 100_000,
            condvar_wakes: AtomicU64::new(0),
            dispatch_count: AtomicU64::new(0),
            barrier_wait_ns: AtomicU64::new(0),
            profile_sync: AtomicBool::new(false),
        });

        let mut handles = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let st = Arc::clone(&state);
            let mask = masks[tid];
            handles.push(thread::spawn(move || {
                if let Some(m) = mask {
                    os_affinity::set_current_thread_mask(m);
                }
                let mut seen_gen = 0usize;
                loop {
                    let mut cur_gen = st.generation.0.load(Ordering::Acquire);
                    if cur_gen == seen_gen {
                        #[cfg(feature = "rsi-r08-superdispatch")]
                        {
                            // Contention-resilient persistent worker team: short PAUSE burst + yield slots
                            // avoid burning OS quantum under below_normal scheduling while staying awake
                            // across consecutive projections without mutex/condvar park-wake storms.
                            let mut spins = 0usize;
                            while cur_gen == seen_gen && spins < 16_000 {
                                std::hint::spin_loop();
                                spins += 1;
                                cur_gen = st.generation.0.load(Ordering::Acquire);
                            }
                            let mut yields = 0usize;
                            while cur_gen == seen_gen && yields < 64 {
                                thread::yield_now();
                                yields += 1;
                                cur_gen = st.generation.0.load(Ordering::Acquire);
                            }
                        }
                        #[cfg(not(feature = "rsi-r08-superdispatch"))]
                        {
                            let mut spins = 0usize;
                            while cur_gen == seen_gen && spins < st.spin_iters {
                                std::hint::spin_loop();
                                spins += 1;
                                cur_gen = st.generation.0.load(Ordering::Acquire);
                            }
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
                    while let Some((start, end)) =
                        claim_guided(&st.next_work.0, job.total_work, job.n_threads, job.min_chunk)
                    {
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
            main_mask,
        }
    }

    #[inline(always)]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    pub fn reset_sync_stats(&self, enable_timing: bool) {
        self.state.condvar_wakes.store(0, Ordering::Relaxed);
        self.state.dispatch_count.store(0, Ordering::Relaxed);
        self.state.barrier_wait_ns.store(0, Ordering::Relaxed);
        self.state.profile_sync.store(enable_timing, Ordering::Release);
    }

    pub fn read_sync_stats(&self) -> (u64, u64, u64) {
        (
            self.state.dispatch_count.load(Ordering::Relaxed),
            self.state.condvar_wakes.load(Ordering::Relaxed),
            self.state.barrier_wait_ns.load(Ordering::Relaxed),
        )
    }

    /// Apply caller thread affinity mask for the scope of an entire forward/decode call
    /// and automatically restore the previous mask on exit so affinity never leaks.
    pub fn with_pinned_caller<R, F: FnOnce() -> R>(&self, f: F) -> R {
        let prev = if let Some(m) = self.main_mask {
            os_affinity::set_current_thread_mask(m)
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

        let min_chunk = 1usize;

        unsafe {
            *self.state.job.get() = Job {
                func: trampoline::<F>,
                ctx: (&f as *const F) as *const (),
                total_work,
                n_threads: self.n_threads,
                min_chunk,
            };
        }
        self.state.next_work.0.store(0, Ordering::Relaxed);

        let prof = self.state.profile_sync.load(Ordering::Relaxed);
        if prof {
            self.state.dispatch_count.fetch_add(1, Ordering::Relaxed);
        }

        let new_gen = self.state.generation.0.load(Ordering::Relaxed) + 1;
        self.state.generation.0.store(new_gen, Ordering::SeqCst);

        if self.state.parked_count.0.load(Ordering::SeqCst) > 0 {
            if prof {
                self.state.condvar_wakes.fetch_add(1, Ordering::Relaxed);
            }
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }

        // Main thread participates in the same lock-free guided work-stealing loop.
        while let Some((start, end)) =
            claim_guided(&self.state.next_work.0, total_work, self.n_threads, min_chunk)
        {
            f(start, end);
        }

        // Fast-path check + yield-aware wait on per-worker cache-padded completion slots.
        let t_wait = if prof { Some(Instant::now()) } else { None };
        #[cfg(feature = "rsi-r08-superdispatch")]
        let barrier_spin_cap: usize = 256;
        #[cfg(not(feature = "rsi-r08-superdispatch"))]
        let barrier_spin_cap: usize = 2_048;
        for tid in 1..self.n_threads {
            let mut spins = 0usize;
            while self.state.worker_done[tid].0.load(Ordering::Acquire) != new_gen {
                if spins < barrier_spin_cap {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                    spins = 0;
                }
            }
        }
        if let Some(tw) = t_wait {
            self.state
                .barrier_wait_ns
                .fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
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
