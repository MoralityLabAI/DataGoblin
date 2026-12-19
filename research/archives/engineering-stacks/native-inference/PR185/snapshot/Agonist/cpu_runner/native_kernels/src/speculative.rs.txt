//! CPU-LOOP-04: causal suffix verification with a live fixed-depth KV cache.
//! One sequence, no shared/adaptive KV, one target model, bounded suffix.
//! Rollback invalidates the rejected positions without copying old cache bytes.

use std::ffi::c_void;

use crate::kernels::{matmul_linear, matmul_q4_p16_argmax, rmsnorm_batch, CpuCaps, IsaMode};
use crate::quant::{DType, PackMode};
use crate::model::{run_block_with_cap, AdaptiveKvMode, NativeModel, NativeSession};
use crate::pool::WorkerPool;

const MAX_SUFFIX: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Readout { All, Last, Skip }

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
    readout: Readout,
) {
    let start = s.length;
    let n = ids.len();
    let d = m.width;
    let first_row = if readout == Readout::Last { n - 1 } else { 0 };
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
                for row in first_row..n {
                    for j in 0..d {
                        let x = s.scratch.x[row*d+j];
                        let offset = (row-first_row)*2*d+j;
                        if visit == 10 { f[offset] = x; }
                        else { f[offset+d] = x - f[offset]; }
                    }
                }
            }
        }
    }
}

fn suffix(
    p: &WorkerPool,
    m: &NativeModel,
    s: &mut NativeSession,
    ids: &[i64],
    out: &mut [f32],
    isa: IsaMode,
    frontier: Option<&mut [f32]>,
    readout: Readout,
) {
    let n = ids.len();
    let d = m.width;
    let caps = CpuCaps::detect();
    let first_row = if readout == Readout::Last { n - 1 } else { 0 };
    suffix_hidden(p, m, s, ids, isa, caps, frontier, readout);
    if readout != Readout::Skip {
        let rows = n - first_row;
        s.scratch.norm.resize(rows * d, 0.0);
        rmsnorm_batch(
            &s.scratch.x[first_row*d..n*d], &m.final_norm,
            &mut s.scratch.norm[..rows*d], rows, d, m.eps,
        );
        matmul_linear(
            p, &m.lm_head, &s.scratch.norm[..rows*d], rows, out,
            &mut s.scratch.lin, isa, caps,
        );
    }
    s.token_history[0].extend_from_slice(ids);
    s.length += n;
    s.last_executed_visits = s.schedule.len();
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
    p.with_pinned_caller(|| suffix(p, m, s, ids, out, mode, None, Readout::All));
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
    p.with_pinned_caller(|| suffix(p, m, s, ids, out, mode, Some(frontier), Readout::All));
    0
}


// Same logit rows and frontier arithmetic as the existing verifier. Only
// greedy IDs and the requested low-rank coordinates cross the controller API.
fn first_finite_argmax(row: &[f32]) -> Option<i64> {
    let first = *row.first()?;
    if !first.is_finite() { return None; }
    let mut best = first;
    let mut index = 0usize;
    for (i, &v) in row.iter().enumerate().skip(1) {
        if !v.is_finite() { return None; }
        if v > best {
            index = i;
            best = v;
        }
    }
    Some(index as i64)
}

/// Caller supplies nonoverlapping, valid buffers: logit_workspace n*vocab
/// f32, frontier_workspace n*2*width f32, greedy_out n i64,
/// basis rank*width f64 (row-major), projected_out n*rank f64.
/// Rank zero still uses the tapped target path, for a matched serial control.
/// On a nonfinite result after suffix execution, rewind to the initial length.
/// No change to target computation, LM head, or KV layout.
#[no_mangle]
pub extern "C" fn aleph_session_suffix_compact(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    tokens: *const i64,
    n: i32,
    logit_workspace: *mut f32,
    frontier_workspace: *mut f32,
    basis: *const f64,
    rank: i32,
    greedy_out: *mut i64,
    projected_out: *mut f64,
    isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || logit_workspace.is_null() || frontier_workspace.is_null()
        || greedy_out.is_null() || basis.is_null() || projected_out.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n) || !(0..=64).contains(&rank)
        || !(0..=3).contains(&isa)
    { return -1; }
    let m = unsafe { &*(model as *const NativeModel) };
    let start = unsafe { &*(session as *const NativeSession) }.length;
    let rows = n as usize;
    let r = rank as usize;
    let d = m.width;
    if d == 0 || m.vocab == 0 || r > d { return -4; }
    let Some(logit_size) = rows.checked_mul(m.vocab) else { return -4; };
    let Some(frontier_size) = rows.checked_mul(d).and_then(|v| v.checked_mul(2))
        else { return -4; };
    let Some(basis_size) = r.checked_mul(d) else { return -4; };
    let Some(projection_size) = rows.checked_mul(r) else { return -4; };
    let rc = aleph_session_suffix_frontier(
        pool, model, session, tokens, n, logit_workspace, frontier_workspace, isa,
    );
    if rc != 0 { return rc; }

    let logits = unsafe { std::slice::from_raw_parts(logit_workspace, logit_size) };
    let frontier = unsafe { std::slice::from_raw_parts(frontier_workspace, frontier_size) };
    let weights = unsafe { std::slice::from_raw_parts(basis, basis_size) };
    let greedy = unsafe { std::slice::from_raw_parts_mut(greedy_out, rows) };
    let projection = unsafe { std::slice::from_raw_parts_mut(projected_out, projection_size) };
    let reduce = || -> Option<()> {
        for i in 0..rows {
            greedy[i] = first_finite_argmax(&logits[i*m.vocab..(i+1)*m.vocab])?;
            let f = &frontier[i*2*d..(i+1)*2*d];
            if !f.iter().all(|v| v.is_finite()) { return None; }
            let delta = &f[d..];
            for k in 0..r {
                let b = &weights[k*d..(k+1)*d];
                let mut acc = 0.0f64;
                for j in 0..d {
                    acc += (delta[j] as f64) * b[j];
                }
                if !acc.is_finite() { return None; }
                projection[i*r+k] = acc;
            }
        }
        Some(())
    };
    // The workspace never aliases the actual native session or model.
    let mut reduce = reduce;
    if reduce().is_none() {
        if aleph_session_rewind(session, start as i32) != 0 { return -6; }
        return -5;
    }
    0
}

#[cfg(test)]
mod compact_tests {
    use super::first_finite_argmax;
    #[test]
    fn compact_argmax_ties_and_nonfinite() {
        assert_eq!(first_finite_argmax(&[-4.0, -2.0, -2.0, -5.0]), Some(1));
        assert_eq!(first_finite_argmax(&[0.0, -0.0]), Some(0));
        assert_eq!(first_finite_argmax(&[]), None);
        assert_eq!(first_finite_argmax(&[0.0, f32::NAN]), None);
        assert_eq!(first_finite_argmax(&[f32::INFINITY, 0.0]), None);
    }
}


/// Fresh-request prefill with the same <=32-row causal chunks as the old
/// compact prefill. Execute every recurrent block and KV write, omit unused
/// readouts, and materialize only the last prompt row's greedy ID and delta
/// projection. Intermediate discarded logits are not computed or inspected.
/// Workspaces: vocab f32, 2*width f32, rank*width f64 basis, rank f64 output.
/// On a detected nonfinite residual/readout, rewind the whole fresh request.
#[no_mangle]
pub extern "C" fn aleph_session_prefill_last_compact(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    tokens: *const i64,
    n: i32,
    logit_workspace: *mut f32,
    frontier_workspace: *mut f32,
    basis: *const f64,
    rank: i32,
    greedy_out: *mut i64,
    projected_out: *mut f64,
    isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || logit_workspace.is_null() || frontier_workspace.is_null()
        || basis.is_null() || greedy_out.is_null() || projected_out.is_null()
        || n < 1 || !(0..=64).contains(&rank) || !(0..=3).contains(&isa)
    { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    let r = rank as usize;
    let d = m.width;
    let expected: Vec<usize> = std::iter::once(0)
        .chain(1..11).chain(1..11).chain(11..14).collect();
    if !fixed_session(s) || s.length != 0 || s.capacity > m.context || n > s.capacity
        || s.schedule.as_slice() != expected.as_slice()
        || s.schedule.iter().any(|&i| i >= m.blocks.len())
    { return -2; }
    if d == 0 || m.vocab == 0 || r > d { return -4; }
    let Some(frontier_size) = d.checked_mul(2) else { return -4; };
    let Some(basis_size) = r.checked_mul(d) else { return -4; };
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) { return -3; }
    let weights = unsafe { std::slice::from_raw_parts(basis, basis_size) };
    if !weights.iter().all(|v| v.is_finite()) { return -4; }
    let out = unsafe { std::slice::from_raw_parts_mut(logit_workspace, m.vocab) };
    let frontier = unsafe { std::slice::from_raw_parts_mut(frontier_workspace, frontier_size) };
    let proj = unsafe { std::slice::from_raw_parts_mut(projected_out, r) };
    let mode = match isa {
        1 => IsaMode::Scalar, 2 => IsaMode::Avx2, 3 => IsaMode::Avx512, _ => IsaMode::Auto,
    };
    let result = p.with_pinned_caller(|| -> Option<i64> {
        let mut consumed = 0;
        for chunk in ids.chunks(MAX_SUFFIX) {
            consumed += chunk.len();
            if consumed == n {
                suffix(p, m, s, chunk, out, mode, Some(frontier), Readout::Last);
            } else {
                suffix(p, m, s, chunk, &mut [], mode, None, Readout::Skip);
            }
            // Every chunk's final hidden rows must remain finite, even
            // when its LM head is intentionally skipped.
            if !s.scratch.x[..chunk.len()*d].iter().all(|v| v.is_finite()) {
                return None;
            }
        }
        let greedy = first_finite_argmax(out)?;
        if !frontier.iter().all(|v| v.is_finite()) { return None; }
        for k in 0..r {
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += (frontier[d+j] as f64) * weights[k*d+j];
            }
            if !acc.is_finite() { return None; }
            proj[k] = acc;
        }
        Some(greedy)
    });
    match result {
        Some(token) => {
            unsafe { *greedy_out = token; }
            0
        }
        None => {
            if aleph_session_rewind(session, 0) != 0 { return -6; }
            -5
        }
    }
}


/// First token is already known from the committed target readout.
/// Execute the entire causal backbone once, then verify head rows in groups.
/// Stop at the first rejected guess and retain only its predecessor frontier.
/// All KV slots at rejected positions are invalidated before success.
/// Workspace: min(group,n)*vocab f32, n*2*width f32, rank*width f64
/// basis, rank f64 output. The first-argmax and finite checks match the
/// compact ABI on inspected rows. Omitted logits are deliberately uncomputed.
#[no_mangle]
pub extern "C" fn aleph_session_verify_grouped(
    pool: *const c_void,
    model: *const c_void,
    session: *mut c_void,
    tokens: *const i64,
    n: i32,
    group: i32,
    logit_workspace: *mut f32,
    frontier_workspace: *mut f32,
    basis: *const f64,
    rank: i32,
    accepted_out: *mut i32,
    head_rows_out: *mut i32,
    next_out: *mut i64,
    projected_out: *mut f64,
    isa: i32,
) -> i32 {
    if pool.is_null() || model.is_null() || session.is_null()
        || tokens.is_null() || logit_workspace.is_null() || frontier_workspace.is_null()
        || basis.is_null() || accepted_out.is_null() || head_rows_out.is_null()
        || next_out.is_null() || projected_out.is_null()
        || !(1..=MAX_SUFFIX as i32).contains(&n)
        || !(1..=MAX_SUFFIX as i32).contains(&group)
        || !(0..=64).contains(&rank) || !(0..=3).contains(&isa)
    { return -1; }
    let p = unsafe { &*(pool as *const WorkerPool) };
    let m = unsafe { &*(model as *const NativeModel) };
    let s = unsafe { &mut *(session as *mut NativeSession) };
    let n = n as usize;
    let g = (group as usize).min(n);
    let r = rank as usize;
    let d = m.width;
    let start = s.length;
    let expected: Vec<usize> = std::iter::once(0)
        .chain(1..11).chain(1..11).chain(11..14).collect();
    if !fixed_session(s) || start == 0 || s.capacity > m.context || n > s.capacity-start
        || s.schedule.as_slice() != expected.as_slice()
        || s.schedule.iter().any(|&i| i >= m.blocks.len())
    { return -2; }
    if d == 0 || m.vocab == 0 || r > d { return -4; }
    let Some(logit_size) = g.checked_mul(m.vocab) else { return -4; };
    let Some(frontier_size) = n.checked_mul(d).and_then(|v| v.checked_mul(2))
        else { return -4; };
    let Some(basis_size) = r.checked_mul(d) else { return -4; };
    let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
    if ids.iter().any(|&i| i < 0 || i as usize >= m.vocab) { return -3; }
    let weights = unsafe { std::slice::from_raw_parts(basis, basis_size) };
    if !weights.iter().all(|v| v.is_finite()) { return -4; }
    let out = unsafe { std::slice::from_raw_parts_mut(logit_workspace, logit_size) };
    let frontier = unsafe { std::slice::from_raw_parts_mut(frontier_workspace, frontier_size) };
    let proj = unsafe { std::slice::from_raw_parts_mut(projected_out, r) };
    let mode = match isa {
        1 => IsaMode::Scalar, 2 => IsaMode::Avx2, 3 => IsaMode::Avx512, _ => IsaMode::Auto,
    };
    let result = p.with_pinned_caller(|| -> Option<(usize, usize, i64)> {
        suffix(p, m, s, ids, &mut [], mode, Some(frontier), Readout::Skip);
        // Keep finite residual/frontier checks even on rejected backbone rows.
        if !s.scratch.x[..n*d].iter().all(|v| v.is_finite())
            || !frontier.iter().all(|v| v.is_finite())
        { return None; }
        let caps = CpuCaps::detect();
        let mut head_rows = 0usize;
        let mut verified = None;
        'verify: for begin in (0..n).step_by(g) {
            let end = (begin+g).min(n);
            let rows = end-begin;
            s.scratch.norm.resize(rows*d, 0.0);
            rmsnorm_batch(
                &s.scratch.x[begin*d..end*d], &m.final_norm,
                &mut s.scratch.norm[..rows*d], rows, d, m.eps,
            );
            let logits = &mut out[..rows*m.vocab];
            matmul_linear(
                p, &m.lm_head, &s.scratch.norm[..rows*d], rows, logits,
                &mut s.scratch.lin, mode, caps,
            );
            head_rows += rows;
            // Inspect the entire computed group for nonfinite values.
            if !logits.iter().all(|v| v.is_finite()) { return None; }
            for j in 0..rows {
                let i = begin+j;
                let greedy = first_finite_argmax(&logits[j*m.vocab..(j+1)*m.vocab])?;
                if i+1 == n || greedy != ids[i+1] {
                    verified = Some((i+1, greedy));
                    break 'verify;
                }
            }
        }
        let (accepted, next) = verified?;
        let delta = &frontier[(accepted-1)*2*d+d..accepted*2*d];
        for k in 0..r {
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += delta[j] as f64 * weights[k*d+j];
            }
            if !acc.is_finite() { return None; }
            proj[k] = acc;
        }
        Some((accepted, head_rows, next))
    });
    // The mutable Rust session borrow is no longer used after the closure.
    match result {
        Some((accepted, head_rows, next)) => {
            if accepted < n && aleph_session_rewind(session, (start+accepted) as i32) != 0 {
                return -6;
            }
            unsafe {
                *accepted_out = accepted as i32;
                *head_rows_out = head_rows as i32;
                *next_out = next;
            }
            0
        }
        None => {
            if aleph_session_rewind(session, start as i32) != 0 { return -6; }
            -5
        }
    }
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
    p.with_pinned_caller(|| suffix(p, m, s, ids, z, mode, None, Readout::All));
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
        suffix_hidden(p, m, s, ids, mode, caps, None, Readout::All);
        s.scratch.norm.resize(n*m.width, 0.0);
        rmsnorm_batch(&s.scratch.x[..n*m.width], &m.final_norm,
                      &mut s.scratch.norm[..n*m.width], n, m.width, m.eps);
        matmul_q4_p16_argmax(p, &m.lm_head, &s.scratch.norm[..n*m.width],
                            n, &mut winners[..n], &mut s.scratch.lin, mode, caps)
    });
    s.token_history[0].extend_from_slice(ids);
    s.length += n;
    s.last_executed_visits = s.schedule.len();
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
        suffix_hidden(p, m, s, ids, mode, caps, None, Readout::All);
        s.scratch.norm.resize(n*m.width, 0.0);
        rmsnorm_batch(&s.scratch.x[..n*m.width], &m.final_norm,
                      &mut s.scratch.norm[..n*m.width], n, m.width, m.eps);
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
    s.token_history[0].extend_from_slice(ids);
    s.length += n;
    s.last_executed_visits = s.schedule.len();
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
