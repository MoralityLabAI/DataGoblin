//! C-ABI entry points for the CPU-LOOP-01 native Rust SIMD inference library.

mod kernels;
mod kernels_p16;
mod model;
mod persist;
mod pool;
mod quant;
mod shared_prefill;
mod speculative;

use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::time::Instant;

use kernels::{matmul_linear, CpuCaps, IsaMode, LinearScratch};
use model::{
    run_block_with_cap, session_advance, session_advance_ccx_split, session_eval_all_logits,
    session_profile_decode, AdaptiveKvMode, DecodeProfileC, KvDType, NativeModel, NativeSession,
};
use pool::{WorkerPool, AFFINITY_E_CORES_ONLY, AFFINITY_P_CORES_ONLY};
use quant::{DType, PackMode, PackedMatrix};

#[repr(C)]
pub struct CpuCapsC {
    pub avx2: i32,
    pub fma: i32,
    pub avx512f: i32,
    pub avx512bw: i32,
    pub avx512dq: i32,
    pub avx512vl: i32,
    pub avx512vnni: i32,
    pub avx512bf16: i32,
    pub logical_cpus: i32,
}

#[no_mangle]
pub extern "C" fn aleph_cpu_caps(out: *mut CpuCapsC) {
    if out.is_null() {
        return;
    }
    let c = CpuCaps::detect();
    let n_log = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(1);
    unsafe {
        *out = CpuCapsC {
            avx2: c.avx2 as i32,
            fma: c.fma as i32,
            avx512f: c.avx512f as i32,
            avx512bw: c.avx512bw as i32,
            avx512dq: c.avx512dq as i32,
            avx512vl: c.avx512vl as i32,
            avx512vnni: c.avx512vnni as i32,
            avx512bf16: c.avx512bf16 as i32,
            logical_cpus: n_log,
        };
    }
}

#[no_mangle]
pub extern "C" fn aleph_pool_create(n_threads: i32, affinity_policy: i32) -> *mut c_void {
    let pool = Box::new(WorkerPool::new(n_threads.max(1) as usize, affinity_policy));
    Box::into_raw(pool) as *mut c_void
}

#[no_mangle]
pub extern "C" fn aleph_pool_destroy(pool: *mut c_void) {
    if !pool.is_null() {
        unsafe {
            let _ = Box::from_raw(pool as *mut WorkerPool);
        }
    }
}

#[no_mangle]
pub extern "C" fn aleph_model_create(
    width: i32,
    vocab: i32,
    heads: i32,
    kv_heads: i32,
    context: i32,
    dtype: i32,
    pack_mode: i32,
    embed_ptr: *const f32,
    final_norm_ptr: *const f32,
) -> *mut c_void {
    let dt = match DType::from_i32(dtype) {
        Some(v) => v,
        None => return std::ptr::null_mut(),
    };
    let pm = PackMode::from_i32(pack_mode);
    let w = width as usize;
    let v = vocab as usize;
    let embed = unsafe { std::slice::from_raw_parts(embed_ptr, v * w) };
    let fnorm = unsafe { std::slice::from_raw_parts(final_norm_ptr, w) };
    let m = Box::new(NativeModel::new(
        w,
        v,
        heads as usize,
        kv_heads as usize,
        context as usize,
        dt,
        pm,
        embed,
        fnorm,
    ));
    Box::into_raw(m) as *mut c_void
}

#[no_mangle]
pub extern "C" fn aleph_model_add_dense_block(
    model: *mut c_void,
    ff_dim: i32,
    n1: *const f32,
    n2: *const f32,
    wq: *const f32,
    wk: *const f32,
    wv: *const f32,
    wo: *const f32,
    wgate: *const f32,
    wup: *const f32,
    wdown: *const f32,
) {
    let m = unsafe { &mut *(model as *mut NativeModel) };
    let d = m.width;
    let ff = ff_dim as usize;
    let kv_dim = m.kv_heads * m.head_dim;
    unsafe {
        m.add_dense_block(
            ff,
            std::slice::from_raw_parts(n1, d),
            std::slice::from_raw_parts(n2, d),
            std::slice::from_raw_parts(wq, d * d),
            std::slice::from_raw_parts(wk, kv_dim * d),
            std::slice::from_raw_parts(wv, kv_dim * d),
            std::slice::from_raw_parts(wo, d * d),
            std::slice::from_raw_parts(wgate, ff * d),
            std::slice::from_raw_parts(wup, ff * d),
            std::slice::from_raw_parts(wdown, d * ff),
        );
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_model_add_factored_block(
    model: *mut c_void,
    ff_dim: i32,
    n1: *const f32,
    n2: *const f32,
    qkv_u: *const f32,
    qkv_v: *const f32,
    qkv_rank: i32,
    o_u: *const f32,
    o_v: *const f32,
    o_rank: i32,
    gu_u: *const f32,
    gu_v: *const f32,
    gu_rank: i32,
    down_u: *const f32,
    down_v: *const f32,
    down_rank: i32,
) {
    let m = unsafe { &mut *(model as *mut NativeModel) };
    let d = m.width;
    let ff = ff_dim as usize;
    let kv_dim = m.kv_heads * m.head_dim;
    let qr = qkv_rank as usize;
    let or = o_rank as usize;
    let gr = gu_rank as usize;
    let dr = down_rank as usize;
    unsafe {
        m.add_factored_block(
            ff,
            std::slice::from_raw_parts(n1, d),
            std::slice::from_raw_parts(n2, d),
            std::slice::from_raw_parts(qkv_u, (d + 2 * kv_dim) * qr),
            std::slice::from_raw_parts(qkv_v, qr * d),
            qr,
            std::slice::from_raw_parts(o_u, d * or),
            std::slice::from_raw_parts(o_v, or * d),
            or,
            std::slice::from_raw_parts(gu_u, 2 * ff * gr),
            std::slice::from_raw_parts(gu_v, gr * d),
            gr,
            std::slice::from_raw_parts(down_u, d * dr),
            std::slice::from_raw_parts(down_v, dr * ff),
            dr,
        );
    }
}

#[no_mangle]
pub extern "C" fn aleph_model_block_bytes(model: *const c_void) -> u64 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const NativeModel) };
    m.block_weight_bytes() as u64
}

#[no_mangle]
pub extern "C" fn aleph_model_total_bytes(model: *const c_void) -> u64 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const NativeModel) };
    m.total_weight_bytes() as u64
}

#[no_mangle]
pub extern "C" fn aleph_model_destroy(model: *mut c_void) {
    if !model.is_null() {
        unsafe {
            let _ = Box::from_raw(model as *mut NativeModel);
        }
    }
}

/// Save packed `NativeModel` to `.alephp` file bound to `source_sha256_hex` (64 hex chars).
/// Returns 0 on success, negative error code on failure.
#[no_mangle]
pub extern "C" fn aleph_model_save_packed(
    model: *const c_void,
    path_utf8: *const c_char,
    source_sha256_hex: *const c_char,
) -> i32 {
    if model.is_null() || path_utf8.is_null() || source_sha256_hex.is_null() {
        return -1;
    }
    let m = unsafe { &*(model as *const NativeModel) };
    let path_str = match unsafe { CStr::from_ptr(path_utf8) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let sha_str = match unsafe { CStr::from_ptr(source_sha256_hex) }.to_str() {
        Ok(s) => s,
        Err(_) => return -3,
    };
    let sha = match persist::parse_hex_sha256(sha_str) {
        Some(b) => b,
        None => return -4,
    };
    match persist::save_packed_model(m, Path::new(path_str), sha) {
        Ok(()) => 0,
        Err(_) => -5,
    }
}

/// Load and cryptographically verify a `.alephp` packed checkpoint.
/// If `expected_source_sha256_hex` is null/empty, skips source-hash comparison (payload SHA-256 is always verified).
#[no_mangle]
pub extern "C" fn aleph_model_load_packed(
    path_utf8: *const c_char,
    expected_source_sha256_hex: *const c_char,
    strict_isa: i32,
) -> *mut c_void {
    if path_utf8.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(path_utf8) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let expected_sha = if expected_source_sha256_hex.is_null() {
        None
    } else {
        match unsafe { CStr::from_ptr(expected_source_sha256_hex) }.to_str() {
            Ok(s) if !s.trim().is_empty() => match persist::parse_hex_sha256(s) {
                Some(b) => Some(b),
                None => return std::ptr::null_mut(),
            },
            _ => None,
        }
    };
    match persist::load_packed_model(Path::new(path_str), expected_sha, strict_isa != 0) {
        Ok(m) => Box::into_raw(Box::new(m)) as *mut c_void,
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn aleph_session_create(
    model: *const c_void,
    batch: i32,
    capacity: i32,
    schedule_ptr: *const i32,
    schedule_len: i32,
    kv_dtype: i32,
    shared_kv_by_block: i32,
    adaptive_kv_mode: i32,
) -> *mut c_void {
    let m = unsafe { &*(model as *const NativeModel) };
    let sched_raw = unsafe { std::slice::from_raw_parts(schedule_ptr, schedule_len as usize) };
    let sched: Vec<usize> = sched_raw.iter().map(|&v| v as usize).collect();
    let s = Box::new(NativeSession::new(
        m,
        batch as usize,
        capacity as usize,
        &sched,
        KvDType::from_i32(kv_dtype),
        shared_kv_by_block != 0,
        AdaptiveKvMode::from_i32(adaptive_kv_mode),
    ));
    Box::into_raw(s) as *mut c_void
}

/// FG-X6 experimental per-session opt-in; require a fresh fixed single-row session.
#[no_mangle]
pub extern "C" fn aleph_session_set_mlp_v2(session: *mut c_void, enabled: i32) -> i32 {
    if session.is_null() || !(0..=1).contains(&enabled) { return -1; }
    let s = unsafe { &mut *(session as *mut NativeSession) };
    if s.length != 0 || s.batch != 1 || s.shared_kv_by_block
        || s.adaptive_mode != AdaptiveKvMode::Fixed { return -2; }
    let caps = CpuCaps::detect();
    if enabled == 1 && !(caps.has_full_avx512() && caps.avx512vnni) { return -3; }
    s.scratch.lin.mlp_v2 = enabled == 1;
    0
}

#[no_mangle]
pub extern "C" fn aleph_session_replay_count(session: *const c_void) -> i32 {
    if session.is_null() {
        return 0;
    }
    let s = unsafe { &*(session as *const NativeSession) };
    s.replay_count as i32
}

#[no_mangle]
pub extern "C" fn aleph_session_cache_bytes(session: *const c_void) -> u64 {
    if session.is_null() {
        return 0;
    }
    let s = unsafe { &*(session as *const NativeSession) };
    s.cache_bytes() as u64
}

#[no_mangle]
pub extern "C" fn aleph_session_reset(session: *mut c_void) {
    if !session.is_null() {
        let s = unsafe { &mut *(session as *mut NativeSession) };
        s.reset();
    }
}

#[no_mangle]
pub extern "C" fn aleph_session_last_visits(session: *const c_void) -> i32 {
    if session.is_null() {
        return 0;
    }
    let s = unsafe { &*(session as *const NativeSession) };
    s.last_executed_visits as i32
}

#[no_mangle]
pub extern "C" fn aleph_session_destroy(session: *mut c_void) {
    if !session.is_null() {
        unsafe {
            let _ = Box::from_raw(session as *mut NativeSession);
        }
    }
}

fn parse_isa(v: i32) -> IsaMode {
    match v {
        1 => IsaMode::Scalar,
        2 => IsaMode::Avx2,
        3 => IsaMode::Avx512,
        _ => IsaMode::Auto,
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_session_advance(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    token_ids: *const i64,
    seq_t: i32,
    logits_out: *mut f32,
    isa: i32,
    adaptive_tau: f32,
    min_visits: i32,
    tail_visits: i32,
    forced_core_visits: i32,
) {
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let ids = unsafe { std::slice::from_raw_parts(token_ids, s.batch * (seq_t as usize)) };
    let out = unsafe { std::slice::from_raw_parts_mut(logits_out, s.batch * m.vocab) };
    let caps = CpuCaps::detect();
    p.with_pinned_caller(|| {
        session_advance(
            p,
            m,
            s,
            ids,
            seq_t as usize,
            out,
            parse_isa(isa),
            caps,
            adaptive_tau,
            min_visits.max(0) as usize,
            tail_visits.max(0) as usize,
            forced_core_visits,
        );
    });
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_eval_all_logits(
    pool: *const c_void,
    model: *const c_void,
    schedule_ptr: *const i32,
    schedule_len: i32,
    token_ids: *const i64,
    batch: i32,
    seq_t: i32,
    logits_all_out: *mut f32,
    isa: i32,
) {
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let sched_raw = unsafe { std::slice::from_raw_parts(schedule_ptr, schedule_len as usize) };
    let sched: Vec<usize> = sched_raw.iter().map(|&v| v as usize).collect();
    let b = batch as usize;
    let t = seq_t as usize;
    let ids = unsafe { std::slice::from_raw_parts(token_ids, b * t) };
    let out = unsafe { std::slice::from_raw_parts_mut(logits_all_out, b * t * m.vocab) };
    let caps = CpuCaps::detect();
    p.with_pinned_caller(|| {
        session_eval_all_logits(p, m, &sched, ids, b, t, out, parse_isa(isa), caps);
    });
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_session_advance_ccx_split(
    pool0: *const c_void,
    pool1: *const c_void,
    split_b0: i32,
    model: *const c_void,
    session: *mut c_void,
    token_ids: *const i64,
    seq_t: i32,
    logits_out: *mut f32,
    isa: i32,
) {
    let p0 = unsafe { &*(pool0 as *const WorkerPool) };
    let p1 = unsafe { &*(pool1 as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let ids = unsafe { std::slice::from_raw_parts(token_ids, s.batch * (seq_t as usize)) };
    let out = unsafe { std::slice::from_raw_parts_mut(logits_out, s.batch * m.vocab) };
    let caps = CpuCaps::detect();
    session_advance_ccx_split(
        p0,
        p1,
        split_b0 as usize,
        m,
        s,
        ids,
        seq_t as usize,
        out,
        parse_isa(isa),
        caps,
    );
}

/// Fused N-step greedy decode in ONE C-ABI call (zero Python per-token roundtrip overhead!).
/// Writes `[batch, steps]` generated token IDs into `out_tokens` and returns total executed visits.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_session_decode_loop(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    first_tokens: *const i64,
    steps: i32,
    out_tokens: *mut i64,
    isa: i32,
    adaptive_tau: f32,
    min_visits: i32,
    tail_visits: i32,
) -> i64 {
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let b = s.batch;
    let v = m.vocab;
    let n_steps = steps as usize;
    let caps = CpuCaps::detect();
    let isa_m = parse_isa(isa);

    let mut cur = unsafe { std::slice::from_raw_parts(first_tokens, b).to_vec() };
    let out = unsafe { std::slice::from_raw_parts_mut(out_tokens, b * n_steps) };
    let mut logits = vec![0.0f32; b * v];
    let mut total_visits = 0i64;

    p.with_pinned_caller(|| {
        for st in 0..n_steps {
            session_advance(
                p,
                m,
                s,
                &cur,
                1,
                &mut logits,
                isa_m,
                caps,
                adaptive_tau,
                min_visits.max(0) as usize,
                tail_visits.max(0) as usize,
                0,
            );
            total_visits += s.last_executed_visits as i64;
            for row in 0..b {
                let row_l = &logits[row * v..(row + 1) * v];
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &val) in row_l.iter().enumerate() {
                    if val > best_v {
                        best_v = val;
                        best_i = i;
                    }
                }
                cur[row] = best_i as i64;
                out[row * n_steps + st] = best_i as i64;
            }
        }
    });
    total_visits
}

/// CCX-split fused N-step greedy decode in ONE C-ABI call!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_session_decode_loop_ccx(
    pool0: *const c_void,
    pool1: *const c_void,
    split_b0: i32,
    model: *const c_void,
    session: *mut c_void,
    first_tokens: *const i64,
    steps: i32,
    out_tokens: *mut i64,
    isa: i32,
) -> i64 {
    let p0 = unsafe { &*(pool0 as *const WorkerPool) };
    let p1 = unsafe { &*(pool1 as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let b = s.batch;
    let v = m.vocab;
    let n_steps = steps as usize;
    let caps = CpuCaps::detect();
    let isa_m = parse_isa(isa);

    let mut cur = unsafe { std::slice::from_raw_parts(first_tokens, b).to_vec() };
    let out = unsafe { std::slice::from_raw_parts_mut(out_tokens, b * n_steps) };
    let mut logits = vec![0.0f32; b * v];

    for st in 0..n_steps {
        session_advance_ccx_split(p0, p1, split_b0 as usize, m, s, &cur, 1, &mut logits, isa_m, caps);
        for row in 0..b {
            let row_l = &logits[row * v..(row + 1) * v];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &val) in row_l.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_i = i;
                }
            }
            cur[row] = best_i as i64;
            out[row * n_steps + st] = best_i as i64;
        }
    }
    (n_steps * s.schedule.len()) as i64
}

#[no_mangle]
pub extern "C" fn aleph_session_profile_decode(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    first_tokens: *const i64,
    steps: i32,
    isa: i32,
    out_profile: *mut DecodeProfileC,
) {
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let first = unsafe { std::slice::from_raw_parts(first_tokens, s.batch) };
    let caps = CpuCaps::detect();
    let isa_m = parse_isa(isa);
    let prof = p.with_pinned_caller(|| session_profile_decode(p, m, s, first, steps as usize, isa_m, caps));
    if !out_profile.is_null() {
        unsafe {
            *out_profile = prof;
        }
    }
}

/// Parallel heterogeneous recurrent module execution benchmark:
/// Runs two distinct physical blocks (e.g., narrow fast module + wide core module)
/// either sequentially on a single unified pool OR concurrently on CCX0 (Zen 5) & CCX1 (Zen 5c)!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_bench_parallel_hetero(
    model_a: *const c_void,
    model_b: *const c_void,
    batch: i32,
    iters: i32,
    parallel_ccx: i32,
    isa: i32,
) -> f64 {
    let ma = unsafe { &*(model_a as *const NativeModel) };
    let mb = unsafe { &*(model_b as *const NativeModel) };
    let b = batch as usize;
    let it = iters as usize;
    let caps = CpuCaps::detect();
    let isa_m = parse_isa(isa);

    let mut sa = NativeSession::new(ma, b, 64, &[0], KvDType::Fp32, false, AdaptiveKvMode::Fixed);
    let mut sb = NativeSession::new(mb, b, 64, &[0], KvDType::Fp32, false, AdaptiveKvMode::Fixed);

    // Fill initial hidden states
    for v in &mut sa.scratch.x {
        *v = 0.05;
    }
    for v in &mut sb.scratch.x {
        *v = 0.05;
    }

    if parallel_ccx != 0 {
        let p0 = WorkerPool::new(4, AFFINITY_P_CORES_ONLY);
        let p1 = WorkerPool::new(6, AFFINITY_E_CORES_ONLY);
        // Warmup
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                run_block_with_cap(&p1, mb, 0, &mut sb.caches[0], None, 64, 0, b, 0, 1, &mut sb.scratch, isa_m, caps);
            });
            run_block_with_cap(&p0, ma, 0, &mut sa.caches[0], None, 64, 0, b, 0, 1, &mut sa.scratch, isa_m, caps);
            h.join().unwrap();
        });
        let t0 = Instant::now();
        for i in 0..it {
            let pos = i % 32;
            std::thread::scope(|sc| {
                let h = sc.spawn(|| {
                    run_block_with_cap(&p1, mb, 0, &mut sb.caches[0], None, 64, 0, b, pos, 1, &mut sb.scratch, isa_m, caps);
                });
                run_block_with_cap(&p0, ma, 0, &mut sa.caches[0], None, 64, 0, b, pos, 1, &mut sa.scratch, isa_m, caps);
                h.join().unwrap();
            });
        }
        t0.elapsed().as_secs_f64()
    } else {
        let pool = WorkerPool::new(10, 1); // all 10 physical cores sequentially
        run_block_with_cap(&pool, ma, 0, &mut sa.caches[0], None, 64, 0, b, 0, 1, &mut sa.scratch, isa_m, caps);
        run_block_with_cap(&pool, mb, 0, &mut sb.caches[0], None, 64, 0, b, 0, 1, &mut sb.scratch, isa_m, caps);
        let t0 = Instant::now();
        for i in 0..it {
            let pos = i % 32;
            run_block_with_cap(&pool, ma, 0, &mut sa.caches[0], None, 64, 0, b, pos, 1, &mut sa.scratch, isa_m, caps);
            run_block_with_cap(&pool, mb, 0, &mut sb.caches[0], None, 64, 0, b, pos, 1, &mut sb.scratch, isa_m, caps);
        }
        t0.elapsed().as_secs_f64()
    }
}

/// Standalone linear GEMM / GEMV microbenchmark returning elapsed seconds for `iters` calls.
/// Directly isolates ISA (AVX-512 vs AVX2 vs Scalar), dtype (FP32/BF16/Q8/Q4), packing
/// (RowMajor vs Prepacked4), thread count, and affinity!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aleph_bench_gemm(
    pool: *const c_void,
    m_batch: i32,
    n_out: i32,
    k_in: i32,
    dtype: i32,
    pack_mode: i32,
    isa: i32,
    iters: i32,
    out_weight_bytes: *mut u64,
) -> f64 {
    let p = unsafe { &*(pool as *const WorkerPool) };
    let b = m_batch as usize;
    let n = n_out as usize;
    let k = k_in as usize;
    let dt = DType::from_i32(dtype).unwrap_or(DType::Fp32);
    let pm = PackMode::from_i32(pack_mode);
    let isa_m = parse_isa(isa);
    let caps = CpuCaps::detect();

    // Deterministic synthetic weights & inputs
    let mut w = vec![0.0f32; n * k];
    for i in 0..w.len() {
        w[i] = (((i.wrapping_mul(2654435761) >> 16) & 0xFF) as f32 - 128.0) * 0.005;
    }
    let pm_w = PackedMatrix::from_f32(&w, n, k, dt, pm);
    if !out_weight_bytes.is_null() {
        unsafe {
            *out_weight_bytes = pm_w.byte_size() as u64;
        }
    }
    let mut x = vec![0.0f32; b * k];
    for i in 0..x.len() {
        x[i] = (((i.wrapping_mul(1103515245) >> 16) & 0xFF) as f32 - 128.0) * 0.01;
    }
    let mut out = vec![0.0f32; b * n];
    let mut sc = LinearScratch::new();

    // Warmup
    for _ in 0..3 {
        matmul_linear(p, &pm_w, &x, b, &mut out, &mut sc, isa_m, caps);
    }

    let t0 = Instant::now();
    for _ in 0..(iters as usize) {
        matmul_linear(p, &pm_w, &x, b, &mut out, &mut sc, isa_m, caps);
    }
    std::hint::black_box(&out);
    t0.elapsed().as_secs_f64()
}

/// Empirical L1 / L2 / L3 / DRAM read bandwidth probe in Rust with AVX-512 streaming loads.
/// Returns sustained read bandwidth in GB/s for a working set of `bytes` size.
#[no_mangle]
pub extern "C" fn aleph_bench_mem_bw(
    pool: *const c_void,
    bytes: u64,
    iters: i32,
) -> f64 {
    let p = unsafe { &*(pool as *const WorkerPool) };
    let n_f32 = ((bytes as usize) / 4).max(64);
    let n_f32 = (n_f32 / 64) * 64;
    let buf: Vec<f32> = (0..n_f32).map(|i| (i & 255) as f32 * 0.001).collect();
    let ptr = buf.as_ptr() as usize;
    let caps = CpuCaps::detect();

    let run_once = || {
        let chunks = n_f32 / 64;
        p.parallel_for(chunks, 4, |c0, c1| unsafe {
            let base = (ptr as *const f32).add(c0 * 64);
            let len = (c1 - c0) * 64;
            let s = if caps.avx512f {
                sum_f32_avx512(base, len)
            } else {
                let mut acc = 0.0f32;
                for i in 0..len {
                    acc += *base.add(i);
                }
                acc
            };
            std::hint::black_box(s);
        });
    };

    // Warmup into cache
    for _ in 0..3 {
        run_once();
    }
    let t0 = Instant::now();
    for _ in 0..(iters as usize) {
        run_once();
    }
    let dt = t0.elapsed().as_secs_f64();
    ((n_f32 * 4) as f64 * (iters as f64)) / dt / 1e9
}

#[target_feature(enable = "avx512f")]
unsafe fn sum_f32_avx512(p: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 64 <= n {
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(p.add(i)));
        a1 = _mm512_add_ps(a1, _mm512_loadu_ps(p.add(i + 16)));
        a2 = _mm512_add_ps(a2, _mm512_loadu_ps(p.add(i + 32)));
        a3 = _mm512_add_ps(a3, _mm512_loadu_ps(p.add(i + 48)));
        i += 64;
    }
    let s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    let lo = _mm512_castps512_ps256(s);
    let hi = _mm512_extractf32x8_ps(s, 1);
    let s2 = _mm256_add_ps(lo, hi);
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), s2);
    arr.iter().sum()
}
