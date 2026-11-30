//! CPU-LOOP-04: causal suffix verification with a live fixed-depth KV cache.
//! One sequence, no shared/adaptive KV, one target model, bounded suffix.
//! Rollback invalidates the rejected positions without copying old cache bytes.

use std::ffi::c_void;

use crate::kernels::{matmul_linear, matmul_q4_p16_argmax, rmsnorm_batch, CpuCaps, IsaMode};
use crate::quant::{DType, PackMode};
use crate::model::{run_block_with_cap, session_advance, AdaptiveKvMode, NativeModel, NativeSession};
use crate::pool::WorkerPool;

const MAX_SUFFIX: usize = 32;

fn fixed_session(s: &NativeSession) -> bool {
    s.batch == 1
        && !s.shared_kv_by_block
        && s.adaptive_mode == AdaptiveKvMode::Fixed
        && s.length <= s.capacity
        && !s.schedule.is_empty()
        && s.schedule.len() == s.caches.len()
        && s.schedule.len() == s.kv_valid.len()
        && s.token_history.len() == 1
        && s.token_history[0].len() == s.length
        && s.kv_valid.iter().all(|v| {
            v.len() == s.capacity && v[..s.length].iter().all(|&x| x == 1)
        })
}

// Feed several known token IDs in one causal block, returning a logit row
// after EACH position. The existing attention kernel only reads positions
// <= the query's absolute index, including when later KV rows are written
// before the attention pass. Every recurrent visit has a separate cache.
fn suffix_hidden(
    p: &WorkerPool,
    m: &NativeModel,
    s: &mut NativeSession,
    ids: &[i64],
    isa: IsaMode,
    caps: CpuCaps,
    mut frontier: Option<&mut [f32]>,
) {
    let start = s.length;
    let n = ids.len();
    let d = m.width;
    s.scratch.x.resize(n * d, 0.0);
    for (i, &token) in ids.iter().enumerate() {
        let t = token as usize;
        s.scratch.x[i * d..(i + 1) * d]
            .copy_from_slice(&m.embed_f32[t * d..(t + 1) * d]);
    }
    for (visit, &physical) in s.schedule.iter().enumerate() {
        run_block_with_cap(
            p, m, physical, &mut s.caches[visit], None, s.capacity,
            0, 1, start, n, &mut s.scratch, isa, caps,
        );
        s.kv_valid[visit][start..start + n].fill(1);
        if let Some(f) = frontier.as_deref_mut() {
            if visit == 10 || visit == 20 {
                for row in 0..n {
                    for j in 0..d {
                        let x = s.scratch.x[row*d+j];
                        let offset = row*2*d+j;
                        if visit == 10 { f[offset] = x; }
                        else { f[offset+d] = x - f[offset]; }
                    }
                }
            }
        }
    }
    s.scratch.norm.resize(n * d, 0.0);
    rmsnorm_batch(
        &s.scratch.x[..n * d], &m.final_norm, &mut s.scratch.norm[..n * d],
        n, d, m.eps,
    );
}

fn commit_suffix(s: &mut NativeSession, ids: &[i64]) {
    s.token_history[0].extend_from_slice(ids);
    s.length += ids.len();
    s.last_executed_visits = s.schedule.len();
}

fn suffix(
    p: &WorkerPool, m: &NativeModel, s: &mut NativeSession, ids: &[i64],
    out: &mut [f32], isa: IsaMode, frontier: Option<&mut [f32]>,
) {
    let caps = CpuCaps::detect();
    suffix_hidden(p, m, s, ids, isa, caps, frontier);
    let n = ids.len();
    matmul_linear(
        p, &m.lm_head, &s.scratch.norm[..n * m.width], n, out,
        &mut s.scratch.lin, isa, caps,
    );
    commit_suffix(s, ids);
}

#[no_mangle]
pub extern "C" fn aleph_session_suffix_logits(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    tokens: *const i64,
    n: i32,
    logits_out: *mut f32,
    isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || logits_out.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n) || !(0..=3).contains(&isa)
    {
        return -1;
    }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    if !fixed_session(s) || s.capacity > m.context || n > s.capacity - s.length
        || s.schedule.iter().any(|&i| i >= m.blocks.len())
    {
        return -2;
    }
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) {
        return -3;
    }
    let Some(size) = n.checked_mul(m.vocab) else { return -4; };
    let out = unsafe { std::slice::from_raw_parts_mut(logits_out, size) };
    let mode = match isa {
        1 => IsaMode::Scalar,
        2 => IsaMode::Avx2,
        3 => IsaMode::Avx512,
        _ => IsaMode::Auto,
    };
    p.with_pinned_caller(|| suffix(p, m, s, ids, out, mode, None));
    0
}

#[no_mangle]
pub extern "C" fn aleph_session_rewind(session: *mut c_void, length: i32) -> i32 {
    if session.is_null() || length < 0 {
        return -1;
    }
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let length = length as usize;
    if !fixed_session(s) || length > s.length {
        return -2;
    }
    // Old physical bytes need not be zeroed. Every future causal read is
    // bounded by its position; each reopened position is overwritten first.
    // The explicit validity flags and history must still be truncated.
    for mask in &mut s.kv_valid {
        mask[length..s.length].fill(0);
    }
    s.token_history[0].truncate(length);
    s.length = length;
    0
}

/* FG-X5: same fixed target, plus [shallow core, deep-shallow delta] per
 * verified row. The caller discards frontiers at rejected suffix positions.
 * Limited to the exact 24-visit Direct-A schedule; never changes target KV.
 */
#[no_mangle]
pub extern "C" fn aleph_session_suffix_frontier(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    tokens: *const i64,
    n: i32,
    logits_out: *mut f32,
    frontier_out: *mut f32,
    isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || logits_out.is_null() || frontier_out.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n) || !(0..=3).contains(&isa)
    { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    let expected: Vec<usize> = std::iter::once(0)
        .chain(1..11).chain(1..11).chain(11..14).collect();
    if !fixed_session(s) || s.schedule.as_slice() != expected.as_slice()
        || s.capacity > m.context || n > s.capacity - s.length
        || s.schedule.iter().any(|&i| i >= m.blocks.len())
    { return -2; }
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) { return -3; }
    let Some(logit_size) = n.checked_mul(m.vocab) else { return -4; };
    let Some(frontier_size) = n.checked_mul(m.width).and_then(|x| x.checked_mul(2))
        else { return -4; };
    let out = unsafe { std::slice::from_raw_parts_mut(logits_out, logit_size) };
    let frontier = unsafe { std::slice::from_raw_parts_mut(frontier_out, frontier_size) };
    let mode = match isa {
        1 => IsaMode::Scalar, 2 => IsaMode::Avx2, 3 => IsaMode::Avx512, _ => IsaMode::Auto,
    };
    p.with_pinned_caller(|| suffix(p, m, s, ids, out, mode, Some(frontier)));
    0
}


// FG-X5.7: compact greedy transaction. Reuse caller-owned logit workspace,
// scan finite logits with first-index tie breaking, commit only the verified
// prefix, and return two integers. No target cache is exposed to the drafter.
fn truncate_fixed(s: &mut NativeSession, length: usize) {
    for mask in &mut s.kv_valid {
        mask[length..s.length].fill(0);
    }
    s.token_history[0].truncate(length);
    s.length = length;
}

#[no_mangle]
pub extern "C" fn aleph_session_verify_greedy(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    tokens: *const i64,
    n: i32,
    workspace: *mut f32,
    workspace_len: usize,
    result: *mut i64,
    isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || workspace.is_null() || result.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n) || !(0..=3).contains(&isa)
    { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    if !fixed_session(s) || s.capacity > m.context || n > s.capacity - s.length
        || s.schedule.iter().any(|&i| i >= m.blocks.len()) || m.vocab == 0
    { return -2; }
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) { return -3; }
    let Some(size) = n.checked_mul(m.vocab) else { return -4; };
    if workspace_len < size { return -4; }
    let z = unsafe { std::slice::from_raw_parts_mut(workspace, size) };
    let mode = match isa {
        1 => IsaMode::Scalar,
        2 => IsaMode::Avx2,
        3 => IsaMode::Avx512,
        _ => IsaMode::Auto,
    };
    let start = s.length;
    p.with_pinned_caller(|| suffix(p, m, s, ids, z, mode, None));
    let mut winners = [0i64; MAX_SUFFIX];
    // Match torch.argmax's first maximal index and the original all-row
    // finite gate, including rejected rows. Roll back before reporting error.
    for (i, row) in z.chunks_exact(m.vocab).enumerate() {
        let mut best = f32::NEG_INFINITY;
        let mut idx = 0;
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                truncate_fixed(s, start);
                return -5;
            }
            if v > best {
                best = v;
                idx = j;
            }
        }
        winners[i] = idx as i64;
    }
    let mut committed = 1;
    while committed < n && winners[committed - 1] == ids[committed] {
        committed += 1;
    }
    let next = winners[committed - 1];
    if committed < n {
        truncate_fixed(s, start + committed);
    }
    let out = unsafe { std::slice::from_raw_parts_mut(result, 2) };
    out[0] = committed as i64;
    out[1] = next;
    0
}


/// Q4 P16-only experimental tile-reduced vocabulary transaction.
#[no_mangle]
pub extern "C" fn aleph_session_verify_greedy_fused(
    pool: *const c_void, model: *const c_void, session: *mut c_void,
    tokens: *const i64, n: i32, result: *mut i64, isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || result.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n) || !(0..=3).contains(&isa)
    { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    if !fixed_session(s) || s.capacity > m.context || n > s.capacity - s.length
        || s.schedule.iter().any(|&i| i >= m.blocks.len()) || m.vocab == 0
    { return -2; }
    if m.lm_head.dtype != DType::Q4 || m.lm_head.pack_mode != PackMode::Prepacked16 {
        return -6;
    }
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) { return -3; }
    let mode = match isa {
        1 => IsaMode::Scalar, 2 => IsaMode::Avx2, 3 => IsaMode::Avx512, _ => IsaMode::Auto,
    };
    let start = s.length;
    let mut winners = [0i64; MAX_SUFFIX];
    let caps = CpuCaps::detect();
    let finite = p.with_pinned_caller(|| {
        suffix_hidden(p, m, s, ids, mode, caps, None);
        matmul_q4_p16_argmax(p, &m.lm_head, &s.scratch.norm[..n*m.width],
                            n, &mut winners[..n], &mut s.scratch.lin, mode, caps)
    });
    commit_suffix(s, ids);
    if !finite {
        truncate_fixed(s, start);
        return -5;
    }
    let mut committed = 1;
    while committed < n && winners[committed-1] == ids[committed] {
        committed += 1;
    }
    if committed < n { truncate_fixed(s, start+committed); }
    let out = unsafe { std::slice::from_raw_parts_mut(result, 2) };
    out[0] = committed as i64;
    out[1] = winners[committed-1];
    0
}


/// Instrumented diagnostic transaction, not a production timing path.
/// Output nanoseconds: full invariant scan, recurrent blocks + normalization,
/// readout (including tile argmax for fused), separate argmax (zero for fused),
/// commit/rollback, total. All rows use the identical target arithmetic.
#[no_mangle]
pub extern "C" fn aleph_session_profile_verify_greedy(
    pool: *const c_void, model: *const c_void, session: *mut c_void,
    tokens: *const i64, n: i32, result: *mut i64, timings: *mut u64,
    isa: i32, fused: i32,
) -> i32 {
    use std::time::Instant;
    if pool.is_null() || model.is_null() || session.is_null() || tokens.is_null()
        || result.is_null() || timings.is_null() || !(1..=MAX_SUFFIX as i32).contains(&n)
        || !(0..=3).contains(&isa) || !(0..=1).contains(&fused)
    { return -1; }
    let total = Instant::now();
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    let t = Instant::now();
    if !fixed_session(s) || s.capacity > m.context || n > s.capacity - s.length
        || s.schedule.iter().any(|&i| i >= m.blocks.len()) || m.vocab == 0
    { return -2; }
    let validation_ns = t.elapsed().as_nanos() as u64;
    if fused == 1 && (m.lm_head.dtype != DType::Q4 || m.lm_head.pack_mode != PackMode::Prepacked16) {
        return -6;
    }
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) { return -3; }
    let mode = match isa {
        1 => IsaMode::Scalar, 2 => IsaMode::Avx2, 3 => IsaMode::Avx512, _ => IsaMode::Auto,
    };
    let start = s.length;
    let mut winners = [0i64; MAX_SUFFIX];
    let caps = CpuCaps::detect();
    let (finite, core_ns, readout_ns, scan_ns) = p.with_pinned_caller(|| {
        let t = Instant::now();
        suffix_hidden(p, m, s, ids, mode, caps, None);
        let core_ns = t.elapsed().as_nanos() as u64;
        let t = Instant::now();
        if fused == 1 {
            let ok = matmul_q4_p16_argmax(p, &m.lm_head, &s.scratch.norm[..n*m.width],
                                          n, &mut winners[..n], &mut s.scratch.lin, mode, caps);
            (ok, core_ns, t.elapsed().as_nanos() as u64, 0)
        } else {
            // Allocation is included in this instrumented control's readout.
            let mut z = vec![0.0f32; n*m.vocab];
            matmul_linear(p, &m.lm_head, &s.scratch.norm[..n*m.width], n,
                          &mut z, &mut s.scratch.lin, mode, caps);
            let head = t.elapsed().as_nanos() as u64;
            let t = Instant::now();
            let mut ok = true;
            for (i, row) in z.chunks_exact(m.vocab).enumerate() {
                let mut best = f32::NEG_INFINITY;
                let mut index = 0;
                for (j, &v) in row.iter().enumerate() {
                    if !v.is_finite() { ok = false; }
                    if v > best { best = v; index = j; }
                }
                winners[i] = index as i64;
            }
            (ok, core_ns, head, t.elapsed().as_nanos() as u64)
        }
    });
    let t = Instant::now();
    commit_suffix(s, ids);
    if !finite {
        truncate_fixed(s, start);
        return -5;
    }
    let mut committed = 1;
    while committed < n && winners[committed-1] == ids[committed] { committed += 1; }
    if committed < n { truncate_fixed(s, start+committed); }
    let commit_ns = t.elapsed().as_nanos() as u64;
    let receipt = unsafe { std::slice::from_raw_parts_mut(result, 2) };
    receipt[0] = committed as i64;
    receipt[1] = winners[committed-1];
    let times = unsafe { std::slice::from_raw_parts_mut(timings, 6) };
    times.copy_from_slice(&[validation_ns, core_ns, readout_ns, scan_ns,
                            commit_ns, total.elapsed().as_nanos() as u64]);
    0
}


/// FG-X6.4: strictly finite-checked ordinary greedy burst in one native
/// transaction. Feed the known token and then exactly the native target's
/// own argmax at every step. Result contains the n successive next IDs.
/// On nonfinite readout, invalidate the entire burst before returning error.
#[no_mangle]
pub extern "C" fn aleph_session_serial_burst(
    pool: *const c_void, model: *const c_void, session: *mut c_void,
    known: i64, n: i32, result: *mut i64, isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null() || result.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n) || !(0..=3).contains(&isa)
    { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    if !fixed_session(s) || s.length == 0 || s.capacity > m.context
        || n > s.capacity-s.length || s.schedule.iter().any(|&i| i >= m.blocks.len())
        || m.vocab == 0
    { return -2; }
    if known < 0 || known as usize >= m.vocab { return -3; }
    let mode = match isa {
        1 => IsaMode::Scalar, 2 => IsaMode::Avx2, 3 => IsaMode::Avx512, _ => IsaMode::Auto,
    };
    let caps = CpuCaps::detect();
    let start = s.length;
    let mut winners = [0i64; MAX_SUFFIX];
    let mut logits = vec![0.0f32; m.vocab];
    let finite = p.with_pinned_caller(|| {
        let mut cur = [known];
        for winner in &mut winners[..n] {
            session_advance(p, m, s, &cur, 1, &mut logits, mode, caps, 0., 0, 3, 0);
            let mut idx = 0usize;
            let mut best = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_finite() { return false; }
                if v > best { best = v; idx = i; }
            }
            cur[0] = idx as i64;
            *winner = cur[0];
        }
        true
    });
    if !finite {
        truncate_fixed(s, start);
        return -5;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(result, n) };
    out.copy_from_slice(&winners[..n]);
    0
}
