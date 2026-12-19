//! Exact depth-branch reuse for the full Aleph 14-block word.
//! Single owner, single batch row; all logical KV visits distinct.
//! The saved core frontier precedes the depth-dependent answer tail.
use std::ffi::c_void;
use crate::kernels::{matmul_linear, rmsnorm_batch, CpuCaps, IsaMode};
use crate::model::{run_block_with_cap, KvDType, KvStorage, LaneScratch, NativeModel};
use crate::pool::WorkerPool;

const CORE: usize = 10;
const TAIL: usize = 3;

struct SharedPrompt {
    model_id: usize,
    pool_id: usize,
    capacity: usize,
    prefix: usize,
    length: usize,
    depth: usize,
    max_depth: usize,
    opened: bool,
    kv_dtype: KvDType,
    isa: IsaMode,
    core: Vec<KvStorage>,
    tail: Vec<KvStorage>,
    frontier: Vec<f32>,
    scratch: LaneScratch,
    visits: u64,
    prefills: u64,
    decodes: u64,
}

impl SharedPrompt {
    fn slot(&self, m: &NativeModel) -> KvStorage {
        KvStorage::new(1, m.kv_heads, self.capacity, m.head_dim, self.kv_dtype)
    }

    fn charge(&mut self, n: usize, prefill: bool) {
        self.visits += n as u64;
        if prefill { self.prefills += n as u64; }
        else { self.decodes += n as u64; }
    }

    fn new(p: &WorkerPool, m: &NativeModel, ids: &[i64], capacity: usize,
           max_depth: usize, kv_dtype: KvDType, isa: IsaMode,
           persistent_cap: u64) -> Option<Self> {
        if m.blocks.len() != 14 || ids.is_empty() || ids.len() > capacity
            || capacity > m.context || !(1..=10).contains(&max_depth)
            || ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) {
            return None;
        }
        // Exact reservation for logical KV arrays and the FP32 history
        // frontier. Scratch and allocator overhead are NOT included.
        let vectors = m.kv_heads.checked_mul(capacity)?;
        let values = vectors.checked_mul(m.head_dim)?;
        let slot_bytes = match kv_dtype {
            KvDType::Fp32 => values.checked_mul(8)?,
            KvDType::Bf16 => values.checked_mul(4)?,
            KvDType::Q8 => values.checked_mul(2)?.checked_add(vectors.checked_mul(8)?)?,
        };
        let frontier_len = capacity.checked_mul(m.width)?;
        let bound = slot_bytes.checked_mul(1 + CORE * max_depth + TAIL)?
            .checked_add(frontier_len.checked_mul(4)?)?;
        if bound as u64 > persistent_cap { return None; }
        let ff = m.blocks.iter().map(|b| b.ff_dim).max()?;
        let n = ids.len();
        let d = m.width;
        let mut s = Self {
            model_id: m as *const NativeModel as usize,
            pool_id: p as *const WorkerPool as usize,
            capacity, prefix: n, length: n, depth: 0, max_depth,
            opened: false, kv_dtype, isa, core: Vec::new(), tail: Vec::new(),
            frontier: vec![0.0; frontier_len],
            scratch: LaneScratch::new(1, d, m.kv_heads * m.head_dim, ff, capacity, m.head_dim),
            visits: 0, prefills: 0, decodes: 0,
        };
        s.scratch.x.resize(n * d, 0.0);
        for (i, &token) in ids.iter().enumerate() {
            let t = token as usize;
            s.scratch.x[i*d..(i+1)*d].copy_from_slice(&m.embed_f32[t*d..(t+1)*d]);
        }
        let mut cache = s.slot(m);
        run_block_with_cap(p, m, 0, &mut cache, None, capacity, 0, 1, 0, n,
                           &mut s.scratch, isa, CpuCaps::detect());
        s.core.push(cache);
        s.frontier[..n*d].copy_from_slice(&s.scratch.x[..n*d]);
        s.charge(n, true);
        Some(s)
    }

    fn logits(&mut self, p: &WorkerPool, m: &NativeModel, n: usize, out: &mut [f32]) {
        let d = m.width;
        rmsnorm_batch(&self.scratch.x[(n-1)*d..n*d], &m.final_norm,
                      &mut self.scratch.norm[..d], 1, d, m.eps);
        matmul_linear(p, &m.lm_head, &self.scratch.norm[..d], 1, out,
                      &mut self.scratch.lin, self.isa, CpuCaps::detect());
    }

    fn open(&mut self, p: &WorkerPool, m: &NativeModel, depth: usize,
            promote: bool, out: &mut [f32]) -> bool {
        if depth == 0 || depth < self.depth || depth > self.max_depth
            || (promote && (!self.opened || depth <= self.depth)) {
            return false;
        }
        if promote { self.prefix = self.length; }
        self.length = self.prefix;
        let n = self.prefix;
        let d = m.width;
        let caps = CpuCaps::detect();
        self.scratch.x.resize(n*d, 0.0);
        self.scratch.x[..n*d].copy_from_slice(&self.frontier[..n*d]);
        for _ in self.depth..depth {
            for physical in 1..=CORE {
                let mut slot = self.slot(m);
                run_block_with_cap(p, m, physical, &mut slot, None, self.capacity,
                                   0, 1, 0, n, &mut self.scratch, self.isa, caps);
                self.core.push(slot);
                self.charge(n, true);
            }
        }
        self.depth = depth;
        self.frontier[..n*d].copy_from_slice(&self.scratch.x[..n*d]);
        // Only the visible prefix of each tail slot is valid after reopening.
        // Old suffix entries are overwritten before any causal read.
        if self.tail.is_empty() {
            for _ in 0..TAIL { let slot = self.slot(m); self.tail.push(slot); }
        }
        for i in 0..TAIL {
            run_block_with_cap(p, m, 11+i, &mut self.tail[i], None, self.capacity,
                               0, 1, 0, n, &mut self.scratch, self.isa, caps);
            self.charge(n, true);
        }
        self.logits(p, m, n, out);
        self.opened = true;
        true
    }

    fn advance(&mut self, p: &WorkerPool, m: &NativeModel, token: i64,
               out: &mut [f32]) -> bool {
        if !self.opened || self.length >= self.capacity || token < 0 || token as usize >= m.vocab {
            return false;
        }
        let pos = self.length;
        let d = m.width;
        let t = token as usize;
        let caps = CpuCaps::detect();
        self.scratch.x[..d].copy_from_slice(&m.embed_f32[t*d..(t+1)*d]);
        for v in 0..self.core.len() {
            let physical = if v == 0 { 0 } else { 1+(v-1)%CORE };
            run_block_with_cap(p, m, physical, &mut self.core[v], None, self.capacity,
                               0, 1, pos, 1, &mut self.scratch, self.isa, caps);
            self.charge(1, false);
        }
        // Save the pre-tail state so this history can later be committed.
        self.frontier[pos*d..(pos+1)*d].copy_from_slice(&self.scratch.x[..d]);
        for i in 0..TAIL {
            run_block_with_cap(p, m, 11+i, &mut self.tail[i], None, self.capacity,
                               0, 1, pos, 1, &mut self.scratch, self.isa, caps);
            self.charge(1, false);
        }
        self.logits(p, m, 1, out);
        self.length += 1;
        true
    }
}

fn isa_mode(v: i32) -> Option<IsaMode> {
    match v { 0 => Some(IsaMode::Auto), 1 => Some(IsaMode::Scalar),
        2 => Some(IsaMode::Avx2), 3 => Some(IsaMode::Avx512), _ => None }
}

#[no_mangle]
pub extern "C" fn aleph_shared_prompt_create(
    pool: *const c_void, model: *const c_void, ids: *const i64,
    n: i32, capacity: i32, max_depth: i32, kv: i32, isa: i32,
    persistent_cap: u64,
) -> *mut c_void {
    if pool.is_null() || model.is_null() || ids.is_null() || n <= 0
        || capacity < n || max_depth < 1 || max_depth > 10 || !(0..=2).contains(&kv) {
        return std::ptr::null_mut();
    }
    let isa = match isa_mode(isa) { Some(x) => x, None => return std::ptr::null_mut() };
    // C caller owns live model, pool, and valid input buffer for this call.
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    if capacity as usize > m.context { return std::ptr::null_mut(); }
    let ids = unsafe { std::slice::from_raw_parts(ids, n as usize) };
    let s = p.with_pinned_caller(|| SharedPrompt::new(
        p, m, ids, capacity as usize, max_depth as usize,
        KvDType::from_i32(kv), isa, persistent_cap));
    match s { Some(x) => Box::into_raw(Box::new(x)) as *mut c_void,
              None => std::ptr::null_mut() }
}

#[no_mangle]
pub extern "C" fn aleph_shared_prompt_open(
    pool: *const c_void, model: *const c_void, session: *mut c_void,
    depth: i32, promote: i32, logits: *mut f32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null() || logits.is_null()
        || depth < 1 || !(0..=1).contains(&promote) { return -1; }
    let s = unsafe { &mut *(session as *mut SharedPrompt) };
    if s.model_id != model as usize || s.pool_id != pool as usize { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let out = unsafe { std::slice::from_raw_parts_mut(logits, m.vocab) };
    if p.with_pinned_caller(|| s.open(p, m, depth as usize, promote != 0, out)) { 0 } else { -1 }
}

#[no_mangle]
pub extern "C" fn aleph_shared_prompt_advance(
    pool: *const c_void, model: *const c_void, session: *mut c_void,
    token: i64, logits: *mut f32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null() || logits.is_null() { return -1; }
    let s = unsafe { &mut *(session as *mut SharedPrompt) };
    if s.model_id != model as usize || s.pool_id != pool as usize { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let out = unsafe { std::slice::from_raw_parts_mut(logits, m.vocab) };
    if p.with_pinned_caller(|| s.advance(p, m, token, out)) { 0 } else { -1 }
}

#[no_mangle]
pub extern "C" fn aleph_shared_prompt_stats(session: *const c_void, out: *mut u64) -> i32 {
    if session.is_null() || out.is_null() { return -1; }
    let s = unsafe { &*(session as *const SharedPrompt) };
    let bytes: usize = s.core.iter().chain(&s.tail).map(|x| x.byte_size()).sum::<usize>()
        + s.frontier.len()*4;
    // Caller supplies seven u64 slots.
    unsafe { std::slice::from_raw_parts_mut(out, 7).copy_from_slice(&[
        s.visits, s.prefills, s.decodes, bytes as u64, s.prefix as u64,
        s.length as u64, s.depth as u64]); }
    0
}

#[no_mangle]
pub extern "C" fn aleph_shared_prompt_destroy(session: *mut c_void) {
    if !session.is_null() {
        unsafe { drop(Box::from_raw(session as *mut SharedPrompt)); }
    }
}
