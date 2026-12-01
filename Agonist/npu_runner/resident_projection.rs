//! Persistent multi-op NPU resident projection hook (NPU-RESIDENT-02..10 & NH-03).
//! Supports:
//! - mode 0: Qualification (bitwise verify every eligible op vs CPU reference)
//! - mode 1: Production (bypass CPU GEMV with transactional exact CPU fallback)
//! - mode 2: Deterministic sampled verification (verify every sample_stride-th op bitwise)
//! - mode 3: Matched CPU-only profiling (pure CPU timing with identical hook instrumentation)
//! Supports all 4 dense ops (1=gate_up, 2=down, 3=qkv, 4=o), per-layer offload bitmask
//! (1, 2, 4, 8, or all layers), multi-layer visits, and arbitrary recurrent loop depths.
use std::cell::Cell;
use std::ffi::c_void;
use std::time::Instant;

use crate::kernels::{prepare_activations, CpuCaps, IsaMode, LinearScratch};
use crate::model::LinearOp;
use crate::pool::WorkerPool;
use crate::quant::{DType, PackedData};

const MAX_FULL_ROWS: usize = 32768;
const MAX_PACKED_BYTES: usize = 32 * 1024 * 1024;
const POLICY_SKIP_TO_CPU: i32 = 10;

#[repr(C)]
pub struct Request {
    pub abi_version: u32,
    pub struct_bytes: u32,
    pub physical: u32,
    pub visit: u32,
    pub position: u32,
    pub op: u32,
    pub first_row: u32,
    pub rows: u32,
    pub cols: u32,
    pub k_pad: u32,
    pub full_rows: u32,
    pub fused: u32,
    pub split_active: u32,
    pub weights: *const u8,
    pub scales: *const u16,
    pub qx: *const i8,
    pub sx: *const f32,
    pub bx: *const f32,
}

// ABI v1 stats (96 bytes, preserved for backward compatibility).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ResidentRustStats {
    pub status: i32,
    pub mode: u32,
    pub ops_mask: u32,
    pub reserved: u32,
    pub exact_commits: u64,
    pub prod_commits: u64,
    pub policy_skips: u64,
    pub fallbacks: u64,
    pub mismatches: u64,
    pub errors: u64,
    pub quant_ns: u64,
    pub silu_ns: u64,
    pub callback_ns: u64,
    pub cpu_ref_ns: u64,
}

// NH-03 extended Rust-side instrumentation (Stage A/C/D/E timers & coverage).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ResidentRustExtStats {
    pub abi_version: u32,
    pub struct_bytes: u32,
    pub sample_stride: u32,
    pub reserved: u32,
    pub layer_mask: u64,
    pub total_dense_ops: u64,
    pub total_ffn_ops: u64,
    pub npu_offloaded_ops: u64,
    pub sampled_checks: u64,
    pub sampled_mismatches: u64,
    pub oracle_verify_ns: u64,
    pub fallback_ns: u64,
    pub ffn_residual_ns: u64,
    pub ffn_total_ns: u64,
    pub op_total_ns: [u64; 5],
    pub op_cpu_ns: [u64; 5],
    pub op_calls: [u64; 5],
    pub op_npu_calls: [u64; 5],
}

type ResidentCallback = unsafe extern "C" fn(*mut c_void, *const Request, *mut f32, usize) -> i32;

#[derive(Clone, Copy)]
struct Arm {
    session: usize,
    mode: u32, // 0=qual, 1=prod, 2=sampled, 3=cpu_profile
    ops_mask: u32,
    layer_mask: u64,
    sample_stride: u32,
    eligible_seq: u64,
    cb: Option<ResidentCallback>,
    ctx: usize,
    stats: ResidentRustStats,
    ext: ResidentRustExtStats,
}

#[derive(Clone, Copy)]
struct Visit {
    session: usize,
    physical: usize,
    visit: usize,
    pos: usize,
}

thread_local! {
    static ARMED: Cell<Option<Arm>> = const { Cell::new(None) };
    static VISIT: Cell<Option<Visit>> = const { Cell::new(None) };
}

pub struct Guard(Option<Visit>);
impl Drop for Guard {
    fn drop(&mut self) {
        VISIT.with(|v| v.set(self.0));
    }
}

pub fn enter(session: usize, physical: usize, visit: usize, pos: usize, eligible: bool) -> Guard {
    let selected = eligible
        && ARMED.with(|a| {
            a.get()
                .is_some_and(|x| x.session == session && x.stats.status >= 0)
        });
    Guard(VISIT.with(|v| {
        v.replace(if selected {
            Some(Visit {
                session,
                physical,
                visit,
                pos,
            })
        } else {
            None
        })
    }))
}

#[no_mangle]
pub extern "C" fn dg_npu_resident_arm_ex(
    session: *const c_void,
    mode: u32,
    ops_mask: u32,
    layer_mask: u64,
    sample_stride: u32,
    cb: Option<ResidentCallback>,
    ctx: *mut c_void,
) -> i32 {
    if session.is_null() || mode > 3 {
        return -2;
    }
    if mode != 3 {
        if cb.is_none() || (ops_mask & 0x1e) == 0 {
            return -2;
        }
        if mode == 2 && sample_stride == 0 {
            return -2;
        }
    }
    ARMED.with(|a| {
        if a.get().is_some() {
            return -1;
        }
        let mut ext = ResidentRustExtStats {
            abi_version: 1,
            struct_bytes: std::mem::size_of::<ResidentRustExtStats>() as u32,
            sample_stride,
            layer_mask,
            ..Default::default()
        };
        if mode == 3 {
            ext.layer_mask = 0;
        }
        a.set(Some(Arm {
            session: session as usize,
            mode,
            ops_mask,
            layer_mask: ext.layer_mask,
            sample_stride,
            eligible_seq: 0,
            cb,
            ctx: ctx as usize,
            stats: ResidentRustStats {
                status: if mode == 3 { 2 } else { 1 },
                mode,
                ops_mask,
                ..Default::default()
            },
            ext,
        }));
        0
    })
}

#[no_mangle]
pub extern "C" fn dg_npu_resident_arm(
    session: *const c_void,
    mode: u32,
    ops_mask: u32,
    cb: Option<ResidentCallback>,
    ctx: *mut c_void,
) -> i32 {
    if mode > 1 {
        return -2;
    }
    dg_npu_resident_arm_ex(session, mode, ops_mask, u64::MAX, 0, cb, ctx)
}

#[no_mangle]
pub extern "C" fn dg_npu_resident_finish_ex(
    session: *const c_void,
    out_stats: *mut ResidentRustStats,
    out_ext: *mut ResidentRustExtStats,
) -> i32 {
    ARMED.with(|a| {
        let Some(mut x) = a.get() else { return -1; };
        if x.session != session as usize {
            return -1;
        }
        x.ext.ffn_total_ns = x.ext.op_total_ns[1]
            + x.stats.silu_ns
            + x.ext.op_total_ns[2]
            + x.ext.ffn_residual_ns;
        if !out_stats.is_null() {
            unsafe {
                *out_stats = x.stats;
            }
        }
        if !out_ext.is_null() {
            unsafe {
                *out_ext = x.ext;
            }
        }
        a.set(None);
        x.stats.status
    })
}

#[no_mangle]
pub extern "C" fn dg_npu_resident_finish(
    session: *const c_void,
    out_stats: *mut ResidentRustStats,
) -> i32 {
    dg_npu_resident_finish_ex(session, out_stats, std::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn dg_npu_resident_get_stats(
    session: *const c_void,
    out_stats: *mut ResidentRustStats,
) -> i32 {
    ARMED.with(|a| {
        let Some(x) = a.get() else { return -1; };
        if x.session != session as usize || out_stats.is_null() {
            return -1;
        }
        unsafe {
            *out_stats = x.stats;
        }
        0
    })
}

pub fn record_silu_ns(ns: u64) {
    ARMED.with(|a| {
        if let Some(mut x) = a.get() {
            x.stats.silu_ns += ns;
            a.set(Some(x));
        }
    });
}

pub fn record_ffn_residual_ns(ns: u64) {
    ARMED.with(|a| {
        if let Some(mut x) = a.get() {
            x.ext.ffn_residual_ns += ns;
            a.set(Some(x));
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn forward_or_verify(
    op: u32,
    linear: &LinearOp,
    pool: &WorkerPool,
    x: &[f32],
    rows: usize,
    output: &mut [f32],
    mid: &mut Vec<f32>,
    scratch: &mut LinearScratch,
    isa: IsaMode,
    caps: CpuCaps,
) {
    let v_opt = VISIT.with(Cell::get);
    let a_opt = ARMED.with(Cell::get);
    let (Some(v), Some(a)) = (v_opt, a_opt) else {
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        return;
    };

    let op_idx = if (op as usize) < 5 { op as usize } else { 0 };
    let layer_enabled = v.physical < 64 && ((a.layer_mask >> v.physical) & 1) != 0;
    let run_cpu_only = a.mode == 3
        || a.stats.status < 0
        || a.session != v.session
        || !layer_enabled
        || (a.ops_mask & (1 << op)) == 0
        || rows != 1;

    if run_cpu_only {
        let t_cpu = Instant::now();
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        let cpu_ns = t_cpu.elapsed().as_nanos() as u64;
        ARMED.with(|cell| {
            if let Some(mut arm) = cell.get() {
                arm.ext.total_dense_ops += 1;
                if op == 1 || op == 2 {
                    arm.ext.total_ffn_ops += 1;
                }
                arm.ext.op_calls[op_idx] += 1;
                arm.ext.op_cpu_ns[op_idx] += cpu_ns;
                arm.ext.op_total_ns[op_idx] += cpu_ns;
                cell.set(Some(arm));
            }
        });
        return;
    }

    let LinearOp::Dense(w) = linear else {
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        return;
    };
    let PackedData::Q4P16 { qs, d_f16 } = &w.data else {
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        return;
    };

    let (n, k, kp) = (w.out_features, w.in_features, w.k_pad);
    let eff = caps.resolve(isa);
    let fused = eff == IsaMode::Avx512 && caps.avx512vnni;
    let padded = (n + 15) / 16 * 16;
    if n == 0
        || n > MAX_FULL_ROWS
        || k == 0
        || k > 16384
        || kp != (k + 63) / 64 * 64
        || output.len() != n
        || (!fused && isa == IsaMode::Avx2 && eff == IsaMode::Avx2)
        || padded * kp / 2 + padded * (kp / 64) * 2 > MAX_PACKED_BYTES
    {
        let t_cpu = Instant::now();
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        let cpu_ns = t_cpu.elapsed().as_nanos() as u64;
        ARMED.with(|cell| {
            if let Some(mut arm) = cell.get() {
                arm.ext.total_dense_ops += 1;
                if op == 1 || op == 2 {
                    arm.ext.total_ffn_ops += 1;
                }
                arm.ext.op_calls[op_idx] += 1;
                arm.ext.op_cpu_ns[op_idx] += cpu_ns;
                arm.ext.op_total_ns[op_idx] += cpu_ns;
                cell.set(Some(arm));
            }
        });
        return;
    }

    let groups = kp / 64;
    let end = (n + 15) / 16;
    let (Some(weights), Some(scales)) = (qs.get(..end * groups * 8), d_f16.get(..end * groups * 16))
    else {
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        return;
    };
    let Some(cb) = a.cb else {
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        return;
    };

    // Determine whether this call runs full oracle verification (mode 0, or sampled hit in mode 2).
    let seq = a.eligible_seq;
    let is_sampled_check = a.mode == 2 && a.sample_stride > 0 && (seq % u64::from(a.sample_stride)) == 0;
    let verify_now = a.mode == 0 || is_sampled_check;

    if verify_now {
        let t_op = Instant::now();
        let t_cpu = Instant::now();
        linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
        let cpu_ns = t_cpu.elapsed().as_nanos() as u64;

        if scratch.act_q4.qx.len() < kp
            || scratch.act_q4.sx.len() < groups
            || scratch.act_q4.bias_x.len() < groups
            || output.iter().any(|val| !val.is_finite())
        {
            ARMED.with(|cell| {
                if let Some(mut arm) = cell.get() {
                    arm.eligible_seq += 1;
                    arm.stats.errors += 1;
                    arm.stats.status = -2;
                    arm.stats.cpu_ref_ns += cpu_ns;
                    arm.ext.total_dense_ops += 1;
                    if op == 1 || op == 2 {
                        arm.ext.total_ffn_ops += 1;
                    }
                    arm.ext.op_calls[op_idx] += 1;
                    arm.ext.op_cpu_ns[op_idx] += cpu_ns;
                    arm.ext.op_total_ns[op_idx] += t_op.elapsed().as_nanos() as u64;
                    cell.set(Some(arm));
                }
            });
            return;
        }

        let req = Request {
            abi_version: 1,
            struct_bytes: std::mem::size_of::<Request>() as u32,
            physical: v.physical as u32,
            visit: v.visit as u32,
            position: v.pos as u32,
            op,
            first_row: 0,
            rows: n as u32,
            cols: k as u32,
            k_pad: kp as u32,
            full_rows: n as u32,
            fused: fused as u32,
            split_active: (fused && scratch.q4_split_active) as u32,
            weights: weights.as_ptr().cast(),
            scales: scales.as_ptr(),
            qx: scratch.act_q4.qx.as_ptr(),
            sx: scratch.act_q4.sx.as_ptr(),
            bx: scratch.act_q4.bias_x.as_ptr(),
        };

        let mut candidate = vec![f32::NAN; n];
        let t_cb = Instant::now();
        let rc = unsafe { cb(a.ctx as *mut c_void, &req, candidate.as_mut_ptr(), n) };
        let cb_ns = t_cb.elapsed().as_nanos() as u64;

        let t_cmp = Instant::now();
        let mismatch = rc == 0
            && candidate
                .iter()
                .zip(output.iter())
                .any(|(c, e)| !c.is_finite() || c.to_bits() != e.to_bits());
        let cmp_ns = t_cmp.elapsed().as_nanos() as u64;
        let op_ns = t_op.elapsed().as_nanos() as u64;

        ARMED.with(|cell| {
            if let Some(mut arm) = cell.get() {
                arm.eligible_seq += 1;
                arm.ext.total_dense_ops += 1;
                if op == 1 || op == 2 {
                    arm.ext.total_ffn_ops += 1;
                }
                arm.ext.op_calls[op_idx] += 1;
                arm.ext.op_cpu_ns[op_idx] += cpu_ns;
                arm.ext.op_total_ns[op_idx] += op_ns;
                arm.stats.cpu_ref_ns += cpu_ns;
                arm.stats.callback_ns += cb_ns;
                arm.ext.oracle_verify_ns += cpu_ns + cmp_ns;
                if is_sampled_check {
                    arm.ext.sampled_checks += 1;
                }
                if rc == POLICY_SKIP_TO_CPU {
                    arm.stats.policy_skips += 1;
                    if arm.stats.status == 1 {
                        arm.stats.status = 2;
                    }
                } else if rc != 0 {
                    if is_sampled_check {
                        // In sampled verification mode, output already holds exact CPU reference -> fallback cleanly!
                        arm.stats.fallbacks += 1;
                        if arm.stats.status == 1 {
                            arm.stats.status = 2;
                        }
                    } else {
                        arm.stats.errors += 1;
                        arm.stats.status = -3;
                    }
                } else if mismatch {
                    arm.stats.mismatches += 1;
                    if is_sampled_check {
                        arm.ext.sampled_mismatches += 1;
                    }
                    arm.stats.status = -4;
                } else {
                    output.copy_from_slice(&candidate);
                    arm.stats.exact_commits += 1;
                    arm.ext.npu_offloaded_ops += 1;
                    arm.ext.op_npu_calls[op_idx] += 1;
                    arm.stats.status = 2;
                }
                cell.set(Some(arm));
            }
        });
    } else {
        // Production path (mode 1, or non-sampled call in mode 2): bypass CPU GEMV, exact CPU fallback on error.
        let t_op = Instant::now();
        let t_q = Instant::now();
        prepare_activations(pool, x, rows, k, DType::Q4, scratch, eff, caps);
        let q_ns = t_q.elapsed().as_nanos() as u64;

        let req = Request {
            abi_version: 1,
            struct_bytes: std::mem::size_of::<Request>() as u32,
            physical: v.physical as u32,
            visit: v.visit as u32,
            position: v.pos as u32,
            op,
            first_row: 0,
            rows: n as u32,
            cols: k as u32,
            k_pad: kp as u32,
            full_rows: n as u32,
            fused: fused as u32,
            split_active: (fused && scratch.q4_split_active) as u32,
            weights: weights.as_ptr().cast(),
            scales: scales.as_ptr(),
            qx: scratch.act_q4.qx.as_ptr(),
            sx: scratch.act_q4.sx.as_ptr(),
            bx: scratch.act_q4.bias_x.as_ptr(),
        };

        let mut candidate = vec![f32::NAN; n];
        let t_cb = Instant::now();
        let rc = unsafe { cb(a.ctx as *mut c_void, &req, candidate.as_mut_ptr(), n) };
        let cb_ns = t_cb.elapsed().as_nanos() as u64;

        if rc == 0 && candidate.iter().all(|v| v.is_finite()) {
            output.copy_from_slice(&candidate);
            let op_ns = t_op.elapsed().as_nanos() as u64;
            ARMED.with(|cell| {
                if let Some(mut arm) = cell.get() {
                    arm.eligible_seq += 1;
                    arm.ext.total_dense_ops += 1;
                    if op == 1 || op == 2 {
                        arm.ext.total_ffn_ops += 1;
                    }
                    arm.ext.op_calls[op_idx] += 1;
                    arm.ext.op_npu_calls[op_idx] += 1;
                    arm.ext.npu_offloaded_ops += 1;
                    arm.ext.op_total_ns[op_idx] += op_ns;
                    arm.stats.quant_ns += q_ns;
                    arm.stats.callback_ns += cb_ns;
                    arm.stats.prod_commits += 1;
                    arm.stats.status = 2;
                    cell.set(Some(arm));
                }
            });
        } else {
            let t_fb = Instant::now();
            linear.forward(pool, x, rows, output, mid, scratch, isa, caps);
            let fb_ns = t_fb.elapsed().as_nanos() as u64;
            let op_ns = t_op.elapsed().as_nanos() as u64;
            ARMED.with(|cell| {
                if let Some(mut arm) = cell.get() {
                    arm.eligible_seq += 1;
                    arm.ext.total_dense_ops += 1;
                    if op == 1 || op == 2 {
                        arm.ext.total_ffn_ops += 1;
                    }
                    arm.ext.op_calls[op_idx] += 1;
                    arm.ext.op_cpu_ns[op_idx] += fb_ns;
                    arm.ext.op_total_ns[op_idx] += op_ns;
                    arm.stats.quant_ns += q_ns;
                    arm.stats.callback_ns += cb_ns;
                    arm.stats.cpu_ref_ns += fb_ns;
                    if rc == POLICY_SKIP_TO_CPU {
                        arm.stats.policy_skips += 1;
                    } else {
                        arm.stats.fallbacks += 1;
                        arm.ext.fallback_ns += fb_ns;
                    }
                    if arm.stats.status == 1 {
                        arm.stats.status = 2;
                    }
                    cell.set(Some(arm));
                }
            });
        }
    }
}
