//! High-performance CPU SIMD kernels: AVX-512 (F + VNNI + BF16), AVX2 + FMA, and Scalar.
//!
//! All linear matmul kernels support:
//! - FP32, BF16, Q8_0 (group-32), Q4_0 (group-32)
//! - RowMajor and Prepacked4 (4-row K-interleaved) memory layouts
//! - 4-row unrolled GEMV (batch=1) and 4x4 register-tiled GEMM (batch>=2)
//! - Runtime ISA dispatch for direct head-to-head ISA benchmarking.

use std::arch::x86_64::*;

use crate::kernels_p16::{
    f32_to_bf16_row_avx512, gemm_bf16_p16_avx512, gemm_bf16_p16_scalar, gemm_fp32_p16_avx512,
    gemm_fp32_p16_scalar, gemm_q4_p16_avx2, gemm_q4_p16_avx512_vnni, gemm_q4_p16_avx512_split, gemm_q4_p16_scalar, gemm_q8_p16_avx512_vnni,
    gemm_q8_p16_scalar, residual_add_avx512, rmsnorm_row_avx512, silu_mul_row_avx512,
};
use crate::pool::WorkerPool;
use crate::quant::{
    bf16_to_f32, f32_to_bf16, pad_up, quantize_q4_row_raw, quantize_q8_row_raw, ActQ4, ActQ8,
    BlockQ4x64, BlockQ8x64, DType, PackMode, PackedData, PackedMatrix,
};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsaMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct CpuCaps {
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
    pub avx512vl: bool,
    pub avx512vnni: bool,
    pub avx512bf16: bool,
}

impl CpuCaps {
    pub fn detect() -> Self {
        Self {
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
            avx512dq: std::arch::is_x86_feature_detected!("avx512dq"),
            avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
            avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            avx512bf16: std::arch::is_x86_feature_detected!("avx512bf16"),
        }
    }

    pub fn has_full_avx512(&self) -> bool {
        self.avx512f && self.avx512bw && self.avx512dq && self.avx512vl
    }

    pub fn resolve(&self, requested: IsaMode) -> IsaMode {
        match requested {
            IsaMode::Auto => {
                if self.has_full_avx512() {
                    IsaMode::Avx512
                } else if self.avx2 && self.fma {
                    IsaMode::Avx2
                } else {
                    IsaMode::Scalar
                }
            }
            IsaMode::Avx512 => {
                if self.has_full_avx512() {
                    IsaMode::Avx512
                } else if self.avx2 && self.fma {
                    IsaMode::Avx2
                } else {
                    IsaMode::Scalar
                }
            }
            IsaMode::Avx2 => {
                if self.avx2 && self.fma {
                    IsaMode::Avx2
                } else {
                    IsaMode::Scalar
                }
            }
            IsaMode::Scalar => IsaMode::Scalar,
        }
    }
}

#[derive(Clone, Copy)]
struct GreedyPartial {
    value: f32,
    index: usize,
    finite: bool,
}

const EMPTY_GREEDY: GreedyPartial = GreedyPartial {
    value: f32::NEG_INFINITY, index: usize::MAX, finite: true,
};

thread_local! {
    // Each worker owns its short output strip, reused across calls.
    static GREEDY_TILE_LOGITS: std::cell::RefCell<Vec<f32>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

/// Reusable scratch buffers for activation quantization / padding to avoid per-op heap mallocs.
pub struct LinearScratch {
    pub x_pad_f32: Vec<f32>,
    pub x_pad_bf16: Vec<u16>,
    pub act_q8: ActQ8,
    pub act_q4: ActQ4,
    pub profile_quant: bool,
    pub quant_ns: u64,
    pub mlp_v2: bool,
    pub q4_split_active: bool,
    greedy_partials: Vec<GreedyPartial>,
}

impl LinearScratch {
    pub fn new() -> Self {
        Self {
            x_pad_f32: Vec::new(),
            x_pad_bf16: Vec::new(),
            act_q8: ActQ8::new(),
            act_q4: ActQ4::new(),
            profile_quant: false,
            quant_ns: 0,
            mlp_v2: false,
            q4_split_active: false,
            greedy_partials: Vec::new(),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_m256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s1 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s1);
    let s2 = _mm_add_ps(s1, shuf);
    let shuf2 = _mm_movehl_ps(s2, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hsum_m512(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps(v, 1);
    let s256 = _mm256_add_ps(lo, hi);
    let s128_hi = _mm256_extractf128_ps(s256, 1);
    let s128_lo = _mm256_castps256_ps128(s256);
    let s1 = _mm_add_ps(s128_lo, s128_hi);
    let shuf = _mm_movehdup_ps(s1);
    let s2 = _mm_add_ps(s1, shuf);
    let shuf2 = _mm_movehl_ps(s2, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

/// Prepare padded/quantized activations once before parallelizing across output rows.
/// Uses AVX-512 SIMD quantization and parallelizes across batch rows when `batch >= 2`!
pub fn prepare_activations(
    pool: &WorkerPool,
    x: &[f32],
    batch: usize,
    k: usize,
    dtype: DType,
    scratch: &mut LinearScratch,
    eff_isa: IsaMode,
    caps: CpuCaps,
) {
    let k_pad = pad_up(k, 64);
    let k_blocks = k_pad / 64;
    let use_avx512 = eff_isa == IsaMode::Avx512 && caps.has_full_avx512();
    match dtype {
        DType::Fp32 => {
            if k == k_pad {
                return;
            }
            scratch.x_pad_f32.resize(batch * k_pad, 0.0);
            for b in 0..batch {
                let dst = &mut scratch.x_pad_f32[b * k_pad..(b + 1) * k_pad];
                dst[..k].copy_from_slice(&x[b * k..(b + 1) * k]);
                for j in k..k_pad {
                    dst[j] = 0.0;
                }
            }
        }
        DType::Bf16 => {
            scratch.x_pad_bf16.resize(batch * k_pad, 0);
            let x_ptr = x.as_ptr() as usize;
            let dst_ptr = scratch.x_pad_bf16.as_mut_ptr() as usize;
            let use_bf16 = use_avx512 && caps.avx512bf16;
            let do_rows = |b0: usize, b1: usize| unsafe {
                let xp = x_ptr as *const f32;
                let dp = dst_ptr as *mut u16;
                for b in b0..b1 {
                    let src = xp.add(b * k);
                    let dst = dp.add(b * k_pad);
                    if use_bf16 {
                        f32_to_bf16_row_avx512(src, dst, k);
                    } else {
                        for j in 0..k {
                            *dst.add(j) = f32_to_bf16(*src.add(j));
                        }
                    }
                    for j in k..k_pad {
                        *dst.add(j) = 0;
                    }
                }
            };
            if batch * k >= 262_144 && batch >= 4 && pool.num_threads() > 1 {
                pool.parallel_for(batch, 1, do_rows);
            } else {
                do_rows(0, batch);
            }
        }
        DType::Q8 => {
            scratch.act_q8.k_pad = k_pad;
            scratch.act_q8.ux.resize(batch * k_pad, 128);
            scratch.act_q8.sx.resize(batch * k_blocks, 0.0);
            let x_ptr = x.as_ptr() as usize;
            let ux_ptr = scratch.act_q8.ux.as_mut_ptr() as usize;
            let sx_ptr = scratch.act_q8.sx.as_mut_ptr() as usize;
            let do_rows = |b0: usize, b1: usize| unsafe {
                let xp = x_ptr as *const f32;
                let up = ux_ptr as *mut u8;
                let sp = sx_ptr as *mut f32;
                for b in b0..b1 {
                    quantize_q8_row_raw(
                        xp.add(b * k),
                        k,
                        k_pad,
                        up.add(b * k_pad),
                        sp.add(b * k_blocks),
                        use_avx512,
                    );
                }
            };
            if batch * k >= 262_144 && batch >= 4 && pool.num_threads() > 1 {
                pool.parallel_for(batch, 1, do_rows);
            } else {
                do_rows(0, batch);
            }
        }
        DType::Q4 => {
            scratch.act_q4.k_pad = k_pad;
            scratch.act_q4.qx.resize(batch * k_pad, 0);
            scratch.act_q4.sx.resize(batch * k_blocks, 0.0);
            scratch.act_q4.bias_x.resize(batch * k_blocks, 0.0);
            let x_ptr = x.as_ptr() as usize;
            let qx_ptr = scratch.act_q4.qx.as_mut_ptr() as usize;
            let sx_ptr = scratch.act_q4.sx.as_mut_ptr() as usize;
            let bx_ptr = scratch.act_q4.bias_x.as_mut_ptr() as usize;
            let do_rows = |b0: usize, b1: usize| unsafe {
                let xp = x_ptr as *const f32;
                let qp = qx_ptr as *mut i8;
                let sp = sx_ptr as *mut f32;
                let bp = bx_ptr as *mut f32;
                for b in b0..b1 {
                    quantize_q4_row_raw(
                        xp.add(b * k),
                        k,
                        k_pad,
                        qp.add(b * k_pad),
                        sp.add(b * k_blocks),
                        bp.add(b * k_blocks),
                        use_avx512,
                    );
                }
            };
            if batch * k >= 262_144 && batch >= 4 && pool.num_threads() > 1 {
                pool.parallel_for(batch, 1, do_rows);
            } else {
                do_rows(0, batch);
            }
        }
    }
}

/// Parallel linear projection: `out[b, r] = sum_k x[b, k] * w[r, k]`.
/// `out` has shape `[batch, w.out_features]`.
pub fn matmul_linear(
    pool: &WorkerPool,
    w: &PackedMatrix,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
    scratch: &mut LinearScratch,
    isa: IsaMode,
    caps: CpuCaps,
) {
    let n = w.out_features;
    let k = w.in_features;
    let k_pad = w.k_pad;
    let eff_isa = caps.resolve(isa);

    let t_q = if scratch.profile_quant {
        Some(std::time::Instant::now())
    } else {
        None
    };
    prepare_activations(pool, x, batch, k, w.dtype, scratch, eff_isa, caps);
    if let Some(tq) = t_q {
        scratch.quant_ns += tq.elapsed().as_nanos() as u64;
    }

    let out_ptr = out.as_mut_ptr() as usize;
    let x_f32_slice: &[f32] = if w.dtype == DType::Fp32 && k == k_pad {
        x
    } else {
        &scratch.x_pad_f32
    };
    let x_f32_ptr = x_f32_slice.as_ptr() as usize;
    let x_bf16_ptr = scratch.x_pad_bf16.as_ptr() as usize;
    let q8_ux_ptr = scratch.act_q8.ux.as_ptr() as usize;
    let q8_sx_ptr = scratch.act_q8.sx.as_ptr() as usize;
    let q4_qx_ptr = scratch.act_q4.qx.as_ptr() as usize;
    let q4_sx_ptr = scratch.act_q4.sx.as_ptr() as usize;
    let q4_bx_ptr = scratch.act_q4.bias_x.as_ptr() as usize;

    let split_active = scratch.q4_split_active;
    // Prepacked16 fast path: work units are 16-row tiles!
    if w.pack_mode == PackMode::Prepacked16 {
        let n_tiles = w.n_pad / 16;
        let min_grain = 2usize;
        pool.parallel_for(n_tiles, min_grain, |rt_start, rt_end| unsafe {
            let out_p = out_ptr as *mut f32;
            match &w.data {
                PackedData::Q4P16 { qs, d_f16 } => {
                    let qx_p = q4_qx_ptr as *const i8;
                    let sx_p = q4_sx_ptr as *const f32;
                    let bx_p = q4_bx_ptr as *const f32;
                    if eff_isa == IsaMode::Avx512 && caps.avx512vnni {
                        if split_active {
                            gemm_q4_p16_avx512_split(qs, d_f16, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rt_start, rt_end);
                        } else {
                            gemm_q4_p16_avx512_vnni(qs, d_f16, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rt_start, rt_end);
                        }
                    } else if isa == IsaMode::Avx2 && eff_isa == IsaMode::Avx2 {
                        gemm_q4_p16_avx2(qs, d_f16, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    } else {
                        gemm_q4_p16_scalar(qs, d_f16, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    }
                }
                PackedData::Q8P16 { qs, d, bias_w } => {
                    let ux_p = q8_ux_ptr as *const u8;
                    let sx_p = q8_sx_ptr as *const f32;
                    if eff_isa == IsaMode::Avx512 && caps.avx512vnni {
                        gemm_q8_p16_avx512_vnni(qs, d, bias_w, ux_p, sx_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    } else {
                        gemm_q8_p16_scalar(qs, d, bias_w, ux_p, sx_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    }
                }
                PackedData::Bf16P16(w_buf) => {
                    let x_p = x_bf16_ptr as *const u16;
                    if eff_isa == IsaMode::Avx512 && caps.avx512bf16 {
                        gemm_bf16_p16_avx512(w_buf, x_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    } else {
                        gemm_bf16_p16_scalar(w_buf, x_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    }
                }
                PackedData::Fp32P16(w_buf) => {
                    let x_p = x_f32_ptr as *const f32;
                    if eff_isa == IsaMode::Avx512 {
                        gemm_fp32_p16_avx512(w_buf, x_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    } else {
                        gemm_fp32_p16_scalar(w_buf, x_p, out_p, batch, n, k_pad, rt_start, rt_end);
                    }
                }
                _ => unreachable!(),
            }
        });
        return;
    }

    let n_blocks = w.n_pad / 4;
    let min_grain = 4usize;

    pool.parallel_for(n_blocks, min_grain, |rb_start, rb_end| unsafe {
        let out_p = out_ptr as *mut f32;
        match &w.data {
            PackedData::Fp32(w_buf) => {
                let x_p = x_f32_ptr as *const f32;
                match (eff_isa, w.pack_mode) {
                    (IsaMode::Avx512, PackMode::Prepacked4) => {
                        gemm_fp32_pre4_avx512(w_buf, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, PackMode::RowMajor) => {
                        gemm_fp32_rm_avx512(w_buf, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx2, PackMode::Prepacked4) => {
                        gemm_fp32_pre4_avx2(w_buf, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx2, PackMode::RowMajor) => {
                        gemm_fp32_rm_avx2(w_buf, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Scalar, _) => {
                        gemm_fp32_scalar(w_buf, w.pack_mode, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    _ => unreachable!(),
                }
            }
            PackedData::Bf16(w_buf) => {
                let x_p = x_bf16_ptr as *const u16;
                match (eff_isa, caps.avx512bf16, w.pack_mode) {
                    (IsaMode::Avx512, true, PackMode::Prepacked4) => {
                        gemm_bf16_pre4_avx512(w_buf, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, true, PackMode::RowMajor) => {
                        gemm_bf16_rm_avx512(w_buf, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, false, _) | (IsaMode::Avx2, _, _) => {
                        gemm_bf16_avx2(w_buf, w.pack_mode, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Scalar, _, _) => {
                        gemm_bf16_scalar(w_buf, w.pack_mode, x_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    _ => unreachable!(),
                }
            }
            PackedData::Q8(w_buf) => {
                let ux_p = q8_ux_ptr as *const u8;
                let sx_p = q8_sx_ptr as *const f32;
                match (eff_isa, caps.avx512vnni, w.pack_mode) {
                    (IsaMode::Avx512, true, PackMode::Prepacked4) => {
                        gemm_q8_pre4_avx512_vnni(w_buf, ux_p, sx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, true, PackMode::RowMajor) => {
                        gemm_q8_rm_avx512_vnni(w_buf, ux_p, sx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, false, _) | (IsaMode::Avx2, _, _) => {
                        gemm_q8_avx2(w_buf, w.pack_mode, ux_p, sx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Scalar, _, _) => {
                        gemm_q8_scalar(w_buf, w.pack_mode, ux_p, sx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    _ => unreachable!(),
                }
            }
            PackedData::Q4(w_buf) => {
                let qx_p = q4_qx_ptr as *const i8;
                let sx_p = q4_sx_ptr as *const f32;
                let bx_p = q4_bx_ptr as *const f32;
                match (eff_isa, caps.avx512vnni, w.pack_mode) {
                    (IsaMode::Avx512, true, PackMode::Prepacked4) => {
                        gemm_q4_pre4_avx512_vnni(w_buf, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, true, PackMode::RowMajor) => {
                        gemm_q4_rm_avx512_vnni(w_buf, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Avx512, false, _) | (IsaMode::Avx2, _, _) => {
                        gemm_q4_avx2(w_buf, w.pack_mode, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    (IsaMode::Scalar, _, _) => {
                        gemm_q4_scalar(w_buf, w.pack_mode, qx_p, sx_p, bx_p, out_p, batch, n, k_pad, rb_start, rb_end)
                    }
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        }
    });
}

// ============================================================================
// FP32 KERNELS (AVX-512F, AVX2+FMA, Scalar)
// ============================================================================

#[target_feature(enable = "avx512f")]
unsafe fn gemm_fp32_pre4_avx512(
    w: &[f32],
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();

    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let tile_base = wp.add(rb * k_blocks * 256);

        let mut b = 0usize;
        while b + 4 <= batch {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4]; // [b_off][r_off]
            let xb0 = x.add(b * k_pad);
            let xb1 = x.add((b + 1) * k_pad);
            let xb2 = x.add((b + 2) * k_pad);
            let xb3 = x.add((b + 3) * k_pad);

            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 256);
                for sub in 0..4 {
                    let s = sub * 16;
                    let xv0 = _mm512_loadu_ps(xb0.add(k0 + s));
                    let xv1 = _mm512_loadu_ps(xb1.add(k0 + s));
                    let xv2 = _mm512_loadu_ps(xb2.add(k0 + s));
                    let xv3 = _mm512_loadu_ps(xb3.add(k0 + s));
                    for rr in 0..4 {
                        let wv = _mm512_loadu_ps(tp.add(rr * 64 + s));
                        acc[0][rr] = _mm512_fmadd_ps(wv, xv0, acc[0][rr]);
                        acc[1][rr] = _mm512_fmadd_ps(wv, xv1, acc[1][rr]);
                        acc[2][rr] = _mm512_fmadd_ps(wv, xv2, acc[2][rr]);
                        acc[3][rr] = _mm512_fmadd_ps(wv, xv3, acc[3][rr]);
                    }
                }
            }
            for bb in 0..4 {
                for rr in 0..4 {
                    if r0 + rr < n {
                        *out.add((b + bb) * n + r0 + rr) = hsum_m512(acc[bb][rr]);
                    }
                }
            }
            b += 4;
        }
        while b < batch {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let xb = x.add(b * k_pad);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 256);
                for sub in 0..4 {
                    let s = sub * 16;
                    let xv = _mm512_loadu_ps(xb.add(k0 + s));
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(tp.add(s)), xv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(tp.add(64 + s)), xv, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(tp.add(128 + s)), xv, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(tp.add(192 + s)), xv, a3);
                }
            }
            let sums = [hsum_m512(a0), hsum_m512(a1), hsum_m512(a2), hsum_m512(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
            b += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn gemm_fp32_rm_avx512(
    w: &[f32],
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let wr0 = wp.add(r0 * k_pad);
        let wr1 = wp.add((r0 + 1) * k_pad);
        let wr2 = wp.add((r0 + 2) * k_pad);
        let wr3 = wp.add((r0 + 3) * k_pad);

        let mut b = 0usize;
        while b + 4 <= batch {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            let xb0 = x.add(b * k_pad);
            let xb1 = x.add((b + 1) * k_pad);
            let xb2 = x.add((b + 2) * k_pad);
            let xb3 = x.add((b + 3) * k_pad);
            let mut k = 0usize;
            while k < k_pad {
                let xv0 = _mm512_loadu_ps(xb0.add(k));
                let xv1 = _mm512_loadu_ps(xb1.add(k));
                let xv2 = _mm512_loadu_ps(xb2.add(k));
                let xv3 = _mm512_loadu_ps(xb3.add(k));
                let wvs = [
                    _mm512_loadu_ps(wr0.add(k)),
                    _mm512_loadu_ps(wr1.add(k)),
                    _mm512_loadu_ps(wr2.add(k)),
                    _mm512_loadu_ps(wr3.add(k)),
                ];
                for rr in 0..4 {
                    acc[0][rr] = _mm512_fmadd_ps(wvs[rr], xv0, acc[0][rr]);
                    acc[1][rr] = _mm512_fmadd_ps(wvs[rr], xv1, acc[1][rr]);
                    acc[2][rr] = _mm512_fmadd_ps(wvs[rr], xv2, acc[2][rr]);
                    acc[3][rr] = _mm512_fmadd_ps(wvs[rr], xv3, acc[3][rr]);
                }
                k += 16;
            }
            for bb in 0..4 {
                for rr in 0..4 {
                    if r0 + rr < n {
                        *out.add((b + bb) * n + r0 + rr) = hsum_m512(acc[bb][rr]);
                    }
                }
            }
            b += 4;
        }
        while b < batch {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let xb = x.add(b * k_pad);
            let mut k = 0usize;
            while k < k_pad {
                let xv = _mm512_loadu_ps(xb.add(k));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr0.add(k)), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr1.add(k)), xv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr2.add(k)), xv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr3.add(k)), xv, a3);
                k += 16;
            }
            let sums = [hsum_m512(a0), hsum_m512(a1), hsum_m512(a2), hsum_m512(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
            b += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_fp32_pre4_avx2(
    w: &[f32],
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let tile_base = wp.add(rb * k_blocks * 256);
        for b in 0..batch {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let xb = x.add(b * k_pad);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 256);
                for sub in 0..8 {
                    let s = sub * 8;
                    let xv = _mm256_loadu_ps(xb.add(k0 + s));
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(s)), xv, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(64 + s)), xv, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(128 + s)), xv, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(192 + s)), xv, a3);
                }
            }
            let sums = [hsum_m256(a0), hsum_m256(a1), hsum_m256(a2), hsum_m256(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_fp32_rm_avx2(
    w: &[f32],
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let wr0 = wp.add(r0 * k_pad);
        let wr1 = wp.add((r0 + 1) * k_pad);
        let wr2 = wp.add((r0 + 2) * k_pad);
        let wr3 = wp.add((r0 + 3) * k_pad);
        for b in 0..batch {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let xb = x.add(b * k_pad);
            let mut k = 0usize;
            while k < k_pad {
                let xv = _mm256_loadu_ps(xb.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0.add(k)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1.add(k)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2.add(k)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3.add(k)), xv, a3);
                k += 8;
            }
            let sums = [hsum_m256(a0), hsum_m256(a1), hsum_m256(a2), hsum_m256(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
        }
    }
}

unsafe fn gemm_fp32_scalar(
    w: &[f32],
    pack_mode: PackMode,
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let xb = x.add(b * k_pad);
            for rr in 0..4 {
                let r = r0 + rr;
                if r >= n {
                    continue;
                }
                let mut sum = 0.0f32;
                match pack_mode {
                    PackMode::RowMajor => {
                        let wr = w.as_ptr().add(r * k_pad);
                        for k in 0..k_pad {
                            sum += *wr.add(k) * *xb.add(k);
                        }
                    }
                    PackMode::Prepacked4 | PackMode::Prepacked16 => {
                        for kb in 0..k_blocks {
                            let tp = w.as_ptr().add((rb * k_blocks + kb) * 256 + rr * 64);
                            let k0 = kb * 64;
                            for j in 0..64 {
                                sum += *tp.add(j) * *xb.add(k0 + j);
                            }
                        }
                    }
                }
                *out.add(b * n + r) = sum;
            }
        }
    }
}

// ============================================================================
// BF16 KERNELS (AVX-512 BF16 `vdpbf16ps`, AVX2+FMA, Scalar)
// ============================================================================

#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn gemm_bf16_pre4_avx512(
    w: &[u16],
    x: *const u16,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let tile_base = wp.add(rb * k_blocks * 256);

        let mut b = 0usize;
        while b + 4 <= batch {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            let xb0 = x.add(b * k_pad);
            let xb1 = x.add((b + 1) * k_pad);
            let xb2 = x.add((b + 2) * k_pad);
            let xb3 = x.add((b + 3) * k_pad);

            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 256);
                for sub in 0..2 {
                    let s = sub * 32;
                    let xv0: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(xb0.add(k0 + s) as *const __m512i));
                    let xv1: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(xb1.add(k0 + s) as *const __m512i));
                    let xv2: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(xb2.add(k0 + s) as *const __m512i));
                    let xv3: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(xb3.add(k0 + s) as *const __m512i));
                    for rr in 0..4 {
                        let wv: __m512bh = std::mem::transmute(_mm512_loadu_si512(
                            tp.add(rr * 64 + s) as *const __m512i,
                        ));
                        acc[0][rr] = _mm512_dpbf16_ps(acc[0][rr], wv, xv0);
                        acc[1][rr] = _mm512_dpbf16_ps(acc[1][rr], wv, xv1);
                        acc[2][rr] = _mm512_dpbf16_ps(acc[2][rr], wv, xv2);
                        acc[3][rr] = _mm512_dpbf16_ps(acc[3][rr], wv, xv3);
                    }
                }
            }
            for bb in 0..4 {
                for rr in 0..4 {
                    if r0 + rr < n {
                        *out.add((b + bb) * n + r0 + rr) = hsum_m512(acc[bb][rr]);
                    }
                }
            }
            b += 4;
        }
        while b < batch {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let xb = x.add(b * k_pad);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 256);
                for sub in 0..2 {
                    let s = sub * 32;
                    let xv: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(xb.add(k0 + s) as *const __m512i));
                    let w0: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(tp.add(s) as *const __m512i));
                    let w1: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(tp.add(64 + s) as *const __m512i));
                    let w2: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(tp.add(128 + s) as *const __m512i));
                    let w3: __m512bh =
                        std::mem::transmute(_mm512_loadu_si512(tp.add(192 + s) as *const __m512i));
                    a0 = _mm512_dpbf16_ps(a0, w0, xv);
                    a1 = _mm512_dpbf16_ps(a1, w1, xv);
                    a2 = _mm512_dpbf16_ps(a2, w2, xv);
                    a3 = _mm512_dpbf16_ps(a3, w3, xv);
                }
            }
            let sums = [hsum_m512(a0), hsum_m512(a1), hsum_m512(a2), hsum_m512(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
            b += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn gemm_bf16_rm_avx512(
    w: &[u16],
    x: *const u16,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let wr0 = wp.add(r0 * k_pad);
        let wr1 = wp.add((r0 + 1) * k_pad);
        let wr2 = wp.add((r0 + 2) * k_pad);
        let wr3 = wp.add((r0 + 3) * k_pad);
        let mut b = 0usize;
        while b + 4 <= batch {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            let xb0 = x.add(b * k_pad);
            let xb1 = x.add((b + 1) * k_pad);
            let xb2 = x.add((b + 2) * k_pad);
            let xb3 = x.add((b + 3) * k_pad);
            let mut k = 0usize;
            while k < k_pad {
                let xv0: __m512bh =
                    std::mem::transmute(_mm512_loadu_si512(xb0.add(k) as *const __m512i));
                let xv1: __m512bh =
                    std::mem::transmute(_mm512_loadu_si512(xb1.add(k) as *const __m512i));
                let xv2: __m512bh =
                    std::mem::transmute(_mm512_loadu_si512(xb2.add(k) as *const __m512i));
                let xv3: __m512bh =
                    std::mem::transmute(_mm512_loadu_si512(xb3.add(k) as *const __m512i));
                let wvs: [__m512bh; 4] = [
                    std::mem::transmute(_mm512_loadu_si512(wr0.add(k) as *const __m512i)),
                    std::mem::transmute(_mm512_loadu_si512(wr1.add(k) as *const __m512i)),
                    std::mem::transmute(_mm512_loadu_si512(wr2.add(k) as *const __m512i)),
                    std::mem::transmute(_mm512_loadu_si512(wr3.add(k) as *const __m512i)),
                ];
                for rr in 0..4 {
                    acc[0][rr] = _mm512_dpbf16_ps(acc[0][rr], wvs[rr], xv0);
                    acc[1][rr] = _mm512_dpbf16_ps(acc[1][rr], wvs[rr], xv1);
                    acc[2][rr] = _mm512_dpbf16_ps(acc[2][rr], wvs[rr], xv2);
                    acc[3][rr] = _mm512_dpbf16_ps(acc[3][rr], wvs[rr], xv3);
                }
                k += 32;
            }
            for bb in 0..4 {
                for rr in 0..4 {
                    if r0 + rr < n {
                        *out.add((b + bb) * n + r0 + rr) = hsum_m512(acc[bb][rr]);
                    }
                }
            }
            b += 4;
        }
        while b < batch {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let xb = x.add(b * k_pad);
            let mut k = 0usize;
            while k < k_pad {
                let xv: __m512bh =
                    std::mem::transmute(_mm512_loadu_si512(xb.add(k) as *const __m512i));
                a0 = _mm512_dpbf16_ps(
                    a0,
                    std::mem::transmute(_mm512_loadu_si512(wr0.add(k) as *const __m512i)),
                    xv,
                );
                a1 = _mm512_dpbf16_ps(
                    a1,
                    std::mem::transmute(_mm512_loadu_si512(wr1.add(k) as *const __m512i)),
                    xv,
                );
                a2 = _mm512_dpbf16_ps(
                    a2,
                    std::mem::transmute(_mm512_loadu_si512(wr2.add(k) as *const __m512i)),
                    xv,
                );
                a3 = _mm512_dpbf16_ps(
                    a3,
                    std::mem::transmute(_mm512_loadu_si512(wr3.add(k) as *const __m512i)),
                    xv,
                );
                k += 32;
            }
            let sums = [hsum_m512(a0), hsum_m512(a1), hsum_m512(a2), hsum_m512(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
            b += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn bf16x8_to_f32x8(p: *const u16) -> __m256 {
    let v16 = _mm_loadu_si128(p as *const __m128i);
    let v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    _mm256_castsi256_ps(v32)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_bf16_avx2(
    w: &[u16],
    pack_mode: PackMode,
    x: *const u16,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let xb = x.add(b * k_pad);
            match pack_mode {
                PackMode::Prepacked4 | PackMode::Prepacked16 => {
                    let tile_base = wp.add(rb * k_blocks * 256);
                    for kb in 0..k_blocks {
                        let k0 = kb * 64;
                        let tp = tile_base.add(kb * 256);
                        for sub in 0..8 {
                            let s = sub * 8;
                            let xv = bf16x8_to_f32x8(xb.add(k0 + s));
                            a0 = _mm256_fmadd_ps(bf16x8_to_f32x8(tp.add(s)), xv, a0);
                            a1 = _mm256_fmadd_ps(bf16x8_to_f32x8(tp.add(64 + s)), xv, a1);
                            a2 = _mm256_fmadd_ps(bf16x8_to_f32x8(tp.add(128 + s)), xv, a2);
                            a3 = _mm256_fmadd_ps(bf16x8_to_f32x8(tp.add(192 + s)), xv, a3);
                        }
                    }
                }
                PackMode::RowMajor => {
                    let wr0 = wp.add(r0 * k_pad);
                    let wr1 = wp.add((r0 + 1) * k_pad);
                    let wr2 = wp.add((r0 + 2) * k_pad);
                    let wr3 = wp.add((r0 + 3) * k_pad);
                    let mut k = 0usize;
                    while k < k_pad {
                        let xv = bf16x8_to_f32x8(xb.add(k));
                        a0 = _mm256_fmadd_ps(bf16x8_to_f32x8(wr0.add(k)), xv, a0);
                        a1 = _mm256_fmadd_ps(bf16x8_to_f32x8(wr1.add(k)), xv, a1);
                        a2 = _mm256_fmadd_ps(bf16x8_to_f32x8(wr2.add(k)), xv, a2);
                        a3 = _mm256_fmadd_ps(bf16x8_to_f32x8(wr3.add(k)), xv, a3);
                        k += 8;
                    }
                }
            }
            let sums = [hsum_m256(a0), hsum_m256(a1), hsum_m256(a2), hsum_m256(a3)];
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = sums[rr];
                }
            }
        }
    }
}

unsafe fn gemm_bf16_scalar(
    w: &[u16],
    pack_mode: PackMode,
    x: *const u16,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let xb = x.add(b * k_pad);
            for rr in 0..4 {
                let r = r0 + rr;
                if r >= n {
                    continue;
                }
                let mut sum = 0.0f32;
                match pack_mode {
                    PackMode::RowMajor => {
                        let wr = w.as_ptr().add(r * k_pad);
                        for k in 0..k_pad {
                            sum += bf16_to_f32(*wr.add(k)) * bf16_to_f32(*xb.add(k));
                        }
                    }
                    PackMode::Prepacked4 | PackMode::Prepacked16 => {
                        for kb in 0..k_blocks {
                            let tp = w.as_ptr().add((rb * k_blocks + kb) * 256 + rr * 64);
                            let k0 = kb * 64;
                            for j in 0..64 {
                                sum += bf16_to_f32(*tp.add(j)) * bf16_to_f32(*xb.add(k0 + j));
                            }
                        }
                    }
                }
                *out.add(b * n + r) = sum;
            }
        }
    }
}

// ============================================================================
// Q8_0 KERNELS (Group-64: AVX-512 VNNI `vpdpbusd`, AVX2 sign-exact, Scalar)
// ============================================================================

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn gemm_q8_pre4_avx512_vnni(
    w: &[BlockQ8x64],
    ux: *const u8,
    sx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    let zero = _mm512_setzero_si512();

    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let tile_base = wp.add(rb * k_blocks * 4);

        let mut b = 0usize;
        while b + 2 <= batch {
            // 2 batch rows x 4 output rows = 8 ZMM accumulators (zero register spilling!)
            let mut acc0 = [_mm512_setzero_ps(); 4];
            let mut acc1 = [_mm512_setzero_ps(); 4];
            let mut bias0 = [0.0f32; 4];
            let mut bias1 = [0.0f32; 4];
            let uxb0 = ux.add(b * k_pad);
            let uxb1 = ux.add((b + 1) * k_pad);
            let sxb0 = sx.add(b * k_blocks);
            let sxb1 = sx.add((b + 1) * k_blocks);

            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 4);
                let xv0 = _mm512_loadu_si512(uxb0.add(k0) as *const __m512i);
                let xv1 = _mm512_loadu_si512(uxb1.add(k0) as *const __m512i);
                let sx0 = *sxb0.add(kb);
                let sx1 = *sxb1.add(kb);

                for rr in 0..4 {
                    let blk = &*tp.add(rr);
                    let wv = _mm512_loadu_si512(blk.qs.as_ptr() as *const __m512i);
                    let d = blk.d;
                    let bw = blk.bias_w;
                    let dp0 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv0, wv));
                    let dp1 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv1, wv));
                    acc0[rr] = _mm512_fmadd_ps(dp0, _mm512_set1_ps(d * sx0), acc0[rr]);
                    acc1[rr] = _mm512_fmadd_ps(dp1, _mm512_set1_ps(d * sx1), acc1[rr]);
                    bias0[rr] += bw * sx0;
                    bias1[rr] += bw * sx1;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m512(acc0[rr]) + bias0[rr];
                    *out.add((b + 1) * n + r0 + rr) = hsum_m512(acc1[rr]) + bias1[rr];
                }
            }
            b += 2;
        }
        while b < batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut bias = [0.0f32; 4];
            let uxb = ux.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 4);
                let xv = _mm512_loadu_si512(uxb.add(k0) as *const __m512i);
                let sxv = *sxb.add(kb);
                for rr in 0..4 {
                    let blk = &*tp.add(rr);
                    let wv = _mm512_loadu_si512(blk.qs.as_ptr() as *const __m512i);
                    let dp = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wv));
                    acc[rr] = _mm512_fmadd_ps(dp, _mm512_set1_ps(blk.d * sxv), acc[rr]);
                    bias[rr] += blk.bias_w * sxv;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m512(acc[rr]) + bias[rr];
                }
            }
            b += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn gemm_q8_rm_avx512_vnni(
    w: &[BlockQ8x64],
    ux: *const u8,
    sx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    let zero = _mm512_setzero_si512();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let wr = [
            wp.add(r0 * k_blocks),
            wp.add((r0 + 1) * k_blocks),
            wp.add((r0 + 2) * k_blocks),
            wp.add((r0 + 3) * k_blocks),
        ];
        for b in 0..batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut bias = [0.0f32; 4];
            let uxb = ux.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let xv = _mm512_loadu_si512(uxb.add(k0) as *const __m512i);
                let sxv = *sxb.add(kb);
                for rr in 0..4 {
                    let blk = &*wr[rr].add(kb);
                    let wv = _mm512_loadu_si512(blk.qs.as_ptr() as *const __m512i);
                    let dp = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wv));
                    acc[rr] = _mm512_fmadd_ps(dp, _mm512_set1_ps(blk.d * sxv), acc[rr]);
                    bias[rr] += blk.bias_w * sxv;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m512(acc[rr]) + bias[rr];
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_avx2(
    w: &[BlockQ8x64],
    pack_mode: PackMode,
    ux: *const u8,
    sx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    let sign_flip = _mm256_set1_epi8(-128i8);
    let ones16 = _mm256_set1_epi16(1);

    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let mut acc = [_mm256_setzero_ps(); 4];
            let uxb = ux.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let qx0 = _mm256_xor_si256(_mm256_loadu_si256(uxb.add(k0) as *const __m256i), sign_flip);
                let qx1 = _mm256_xor_si256(_mm256_loadu_si256(uxb.add(k0 + 32) as *const __m256i), sign_flip);
                let ax0 = _mm256_abs_epi8(qx0);
                let ax1 = _mm256_abs_epi8(qx1);
                let sxv = *sxb.add(kb);
                for rr in 0..4 {
                    let blk = match pack_mode {
                        PackMode::Prepacked4 | PackMode::Prepacked16 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
                        PackMode::RowMajor => &*wp.add((r0 + rr) * k_blocks + kb),
                    };
                    let qw0 = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
                    let qw1 = _mm256_loadu_si256(blk.qs.as_ptr().add(32) as *const __m256i);
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(qw0, qx0)), ones16);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(qw1, qx1)), ones16);
                    let sum_p = _mm256_add_epi32(p0, p1);
                    acc[rr] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_p), _mm256_set1_ps(blk.d * sxv), acc[rr]);
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m256(acc[rr]);
                }
            }
        }
    }
}

unsafe fn gemm_q8_scalar(
    w: &[BlockQ8x64],
    pack_mode: PackMode,
    ux: *const u8,
    sx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let uxb = ux.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            for rr in 0..4 {
                let r = r0 + rr;
                if r >= n {
                    continue;
                }
                let mut sum = 0.0f32;
                for kb in 0..k_blocks {
                    let blk = match pack_mode {
                        PackMode::Prepacked4 | PackMode::Prepacked16 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
                        PackMode::RowMajor => &*wp.add(r * k_blocks + kb),
                    };
                    let k0 = kb * 64;
                    let mut idot = 0i32;
                    for j in 0..64 {
                        let qx = (*uxb.add(k0 + j) as i32) - 128;
                        idot += qx * (blk.qs[j] as i32);
                    }
                    sum += (idot as f32) * blk.d * *sxb.add(kb);
                }
                *out.add(b * n + r) = sum;
            }
        }
    }
}

// ============================================================================
// Q4_0 KERNELS (Group-64: AVX-512 VNNI `vpdpbusd`, AVX2 `pmaddubsw`, Scalar)
// ============================================================================

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn gemm_q4_pre4_avx512_vnni(
    w: &[BlockQ4x64],
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm256_set1_epi8(0x0F);

    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let tile_base = wp.add(rb * k_blocks * 4);

        let mut b = 0usize;
        while b + 2 <= batch {
            // 2 batch rows x 4 output rows = 8 ZMM accumulators (zero register spilling!)
            let mut acc0 = [_mm512_setzero_ps(); 4];
            let mut acc1 = [_mm512_setzero_ps(); 4];
            let mut bias0 = [0.0f32; 4];
            let mut bias1 = [0.0f32; 4];
            let qxb0 = qx.add(b * k_pad);
            let qxb1 = qx.add((b + 1) * k_pad);
            let sxb0 = sx.add(b * k_blocks);
            let sxb1 = sx.add((b + 1) * k_blocks);
            let bxb0 = bx.add(b * k_blocks);
            let bxb1 = bx.add((b + 1) * k_blocks);

            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 4);
                let xv0 = _mm512_loadu_si512(qxb0.add(k0) as *const __m512i);
                let xv1 = _mm512_loadu_si512(qxb1.add(k0) as *const __m512i);
                let sx0 = *sxb0.add(kb);
                let sx1 = *sxb1.add(kb);
                let bx0 = *bxb0.add(kb);
                let bx1 = *bxb1.add(kb);

                for rr in 0..4 {
                    let blk = &*tp.add(rr);
                    let packed = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(packed, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                    let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let d = blk.d;
                    let dp0 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xv0));
                    let dp1 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xv1));
                    acc0[rr] = _mm512_fmadd_ps(dp0, _mm512_set1_ps(d * sx0), acc0[rr]);
                    acc1[rr] = _mm512_fmadd_ps(dp1, _mm512_set1_ps(d * sx1), acc1[rr]);
                    bias0[rr] += d * bx0;
                    bias1[rr] += d * bx1;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m512(acc0[rr]) + bias0[rr];
                    *out.add((b + 1) * n + r0 + rr) = hsum_m512(acc1[rr]) + bias1[rr];
                }
            }
            b += 2;
        }
        while b < batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut bias = [0.0f32; 4];
            let qxb = qx.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            let bxb = bx.add(b * k_blocks);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let tp = tile_base.add(kb * 4);
                let xv = _mm512_loadu_si512(qxb.add(k0) as *const __m512i);
                let sxv = *sxb.add(kb);
                let bxv = *bxb.add(kb);
                for rr in 0..4 {
                    let blk = &*tp.add(rr);
                    let packed = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(packed, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                    let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let dp = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xv));
                    acc[rr] = _mm512_fmadd_ps(dp, _mm512_set1_ps(blk.d * sxv), acc[rr]);
                    bias[rr] += blk.d * bxv;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m512(acc[rr]) + bias[rr];
                }
            }
            b += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn gemm_q4_rm_avx512_vnni(
    w: &[BlockQ4x64],
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm256_set1_epi8(0x0F);

    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        let wr = [
            wp.add(r0 * k_blocks),
            wp.add((r0 + 1) * k_blocks),
            wp.add((r0 + 2) * k_blocks),
            wp.add((r0 + 3) * k_blocks),
        ];
        for b in 0..batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut bias = [0.0f32; 4];
            let qxb = qx.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            let bxb = bx.add(b * k_blocks);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let xv = _mm512_loadu_si512(qxb.add(k0) as *const __m512i);
                let sxv = *sxb.add(kb);
                let bxv = *bxb.add(kb);
                for rr in 0..4 {
                    let blk = &*wr[rr].add(kb);
                    let packed = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(packed, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                    let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let dp = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xv));
                    acc[rr] = _mm512_fmadd_ps(dp, _mm512_set1_ps(blk.d * sxv), acc[rr]);
                    bias[rr] += blk.d * bxv;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m512(acc[rr]) + bias[rr];
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q4_avx2(
    w: &[BlockQ4x64],
    pack_mode: PackMode,
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut bias = [0.0f32; 4];
            let qxb = qx.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            let bxb = bx.add(b * k_blocks);
            for kb in 0..k_blocks {
                let k0 = kb * 64;
                let xv0 = _mm256_loadu_si256(qxb.add(k0) as *const __m256i);
                let xv1 = _mm256_loadu_si256(qxb.add(k0 + 32) as *const __m256i);
                let sxv = *sxb.add(kb);
                let bxv = *bxb.add(kb);
                for rr in 0..4 {
                    let blk = match pack_mode {
                        PackMode::Prepacked4 | PackMode::Prepacked16 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
                        PackMode::RowMajor => &*wp.add((r0 + rr) * k_blocks + kb),
                    };
                    let packed = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(packed, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xv0), ones16);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xv1), ones16);
                    let sum_p = _mm256_add_epi32(p0, p1);
                    acc[rr] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_p), _mm256_set1_ps(blk.d * sxv), acc[rr]);
                    bias[rr] += blk.d * bxv;
                }
            }
            for rr in 0..4 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = hsum_m256(acc[rr]) + bias[rr];
                }
            }
        }
    }
}

unsafe fn gemm_q4_scalar(
    w: &[BlockQ4x64],
    pack_mode: PackMode,
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rb_start: usize,
    rb_end: usize,
) {
    let k_blocks = k_pad / 64;
    let wp = w.as_ptr();
    for rb in rb_start..rb_end {
        let r0 = rb * 4;
        for b in 0..batch {
            let qxb = qx.add(b * k_pad);
            let sxb = sx.add(b * k_blocks);
            let bxb = bx.add(b * k_blocks);
            for rr in 0..4 {
                let r = r0 + rr;
                if r >= n {
                    continue;
                }
                let mut sum = 0.0f32;
                for kb in 0..k_blocks {
                    let blk = match pack_mode {
                        PackMode::Prepacked4 | PackMode::Prepacked16 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
                        PackMode::RowMajor => &*wp.add(r * k_blocks + kb),
                    };
                    let k0 = kb * 64;
                    let mut idot = 0i32;
                    for j in 0..32 {
                        let byte = blk.qs[j];
                        let lo = (byte & 0x0F) as i32;
                        let hi = ((byte >> 4) & 0x0F) as i32;
                        idot += lo * (*qxb.add(k0 + j) as i32) + hi * (*qxb.add(k0 + 32 + j) as i32);
                    }
                    sum += (idot as f32) * blk.d * *sxb.add(kb) + blk.d * *bxb.add(kb);
                }
                *out.add(b * n + r) = sum;
            }
        }
    }
}

// ============================================================================
// ELEMENTWISE & ATTENTION KERNELS (RMSNorm, RoPE, SiLU*Up, SIMD GQA)
// ============================================================================

#[inline]
pub fn rmsnorm_batch(x: &[f32], weight: &[f32], out: &mut [f32], rows: usize, dim: usize, eps: f32) {
    let use_avx512 = std::arch::is_x86_feature_detected!("avx512f") && dim >= 32;
    if use_avx512 {
        unsafe {
            for r in 0..rows {
                rmsnorm_row_avx512(
                    x.as_ptr().add(r * dim),
                    weight.as_ptr(),
                    out.as_mut_ptr().add(r * dim),
                    dim,
                    eps,
                );
            }
        }
        return;
    }
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for j in 0..dim {
            ss += xr[j] * xr[j];
        }
        let inv = 1.0f32 / (ss / (dim as f32) + eps).sqrt();
        for j in 0..dim {
            or[j] = xr[j] * inv * weight[j];
        }
    }
}

#[inline]
pub fn residual_add_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    if std::arch::is_x86_feature_detected!("avx512f") && n >= 16 {
        unsafe {
            residual_add_avx512(dst.as_mut_ptr(), src.as_ptr(), n);
        }
    } else {
        for i in 0..n {
            dst[i] += src[i];
        }
    }
}

/// Apply interleaved-pair RoPE in-place to `[n_heads, head_dim]` at position `pos`.
#[inline]
pub fn rope_apply_interleaved(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos_row: &[f32],
    sin_row: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let hv = &mut vec[h * head_dim..(h + 1) * head_dim];
        for p in 0..half {
            let a = hv[2 * p];
            let b = hv[2 * p + 1];
            let c = cos_row[p];
            let s = sin_row[p];
            hv[2 * p] = a * c - b * s;
            hv[2 * p + 1] = a * s + b * c;
        }
    }
}

/// Fused AVX-512 (and multi-threaded when batched) SiLU(gate) * up.
#[inline]
pub fn silu_mul_fused(pool: &WorkerPool, gu: &[f32], out: &mut [f32], rows: usize, ff: usize) {
    let stride = 2 * ff;
    let use_avx512 = std::arch::is_x86_feature_detected!("avx512f") && ff >= 16;
    let gu_ptr = gu.as_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;

    let do_rows = |r0: usize, r1: usize| unsafe {
        let gp = gu_ptr as *const f32;
        let op = out_ptr as *mut f32;
        for r in r0..r1 {
            let g = gp.add(r * stride);
            let u = gp.add(r * stride + ff);
            let dst = op.add(r * ff);
            if use_avx512 {
                silu_mul_row_avx512(g, u, dst, ff);
            } else {
                for j in 0..ff {
                    let v = *g.add(j);
                    let sig = 1.0f32 / (1.0f32 + (-v).exp());
                    *dst.add(j) = (v * sig) * *u.add(j);
                }
            }
        }
    };

    if rows * ff >= 262_144 && rows >= 4 && pool.num_threads() > 1 {
        pool.parallel_for(rows, 1, do_rows);
    } else {
        do_rows(0, rows);
    }
}

/// Vector dot product with AVX-512F / AVX2 / Scalar fast paths for GQA attention.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32], caps: CpuCaps, isa: IsaMode) -> f32 {
    let n = a.len();
    let eff = caps.resolve(isa);
    unsafe {
        if eff == IsaMode::Avx512 && n >= 16 {
            dot_f32_avx512(a.as_ptr(), b.as_ptr(), n)
        } else if (eff == IsaMode::Avx2 || eff == IsaMode::Avx512) && n >= 8 {
            dot_f32_avx2(a.as_ptr(), b.as_ptr(), n)
        } else {
            let mut s = 0.0f32;
            for i in 0..n {
                s += a[i] * b[i];
            }
            s
        }
    }
}

#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32, caps: CpuCaps, isa: IsaMode) {
    let n = dst.len();
    let eff = caps.resolve(isa);
    unsafe {
        if eff == IsaMode::Avx512 && n >= 16 {
            axpy_f32_avx512(dst.as_mut_ptr(), src.as_ptr(), alpha, n);
        } else if (eff == IsaMode::Avx2 || eff == IsaMode::Avx512) && n >= 8 {
            axpy_f32_avx2(dst.as_mut_ptr(), src.as_ptr(), alpha, n);
        } else {
            for i in 0..n {
                dst[i] += alpha * src[i];
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc);
        i += 16;
    }
    let mut s = hsum_m512(acc);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc);
        i += 8;
    }
    let mut s = hsum_m256(acc);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx512f")]
unsafe fn axpy_f32_avx512(dst: *mut f32, src: *const f32, alpha: f32, n: usize) {
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        let d = _mm512_loadu_ps(dst.add(i));
        let s = _mm512_loadu_ps(src.add(i));
        _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(va, s, d));
        i += 16;
    }
    while i < n {
        *dst.add(i) += alpha * *src.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: *mut f32, src: *const f32, alpha: f32, n: usize) {
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dst.add(i));
        let s = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(va, s, d));
        i += 8;
    }
    while i < n {
        *dst.add(i) += alpha * *src.add(i);
        i += 1;
    }
}


/// Experimental Q4 P16 vocabulary projection + tile-local finite argmax.
/// Uses the same projection microkernels and activation quantization as
/// matmul_linear. We slice complete packed tiles into local output strips,
/// reduce before they leave each worker, then combine partial maxima with
/// deterministic first-index tie breaking. No full batch*vocab output.
pub fn matmul_q4_p16_argmax(
    pool: &WorkerPool, w: &PackedMatrix, x: &[f32], batch: usize,
    winners: &mut [i64], scratch: &mut LinearScratch, isa: IsaMode, caps: CpuCaps,
) -> bool {
    let PackedData::Q4P16 { qs, d_f16 } = &w.data else { return false; };
    if w.dtype != DType::Q4 || w.pack_mode != PackMode::Prepacked16
        || batch == 0 || winners.len() != batch || w.out_features == 0
        || x.len() != batch * w.in_features
    { return false; }
    let n = w.out_features;
    let k = w.in_features;
    let kp = w.k_pad;
    let blocks = kp / 64;
    let tiles = w.n_pad / 16;
    let eff = caps.resolve(isa);
    prepare_activations(pool, x, batch, k, DType::Q4, scratch, eff, caps);
    let qx = scratch.act_q4.qx.as_ptr() as usize;
    let sx = scratch.act_q4.sx.as_ptr() as usize;
    let bx = scratch.act_q4.bias_x.as_ptr() as usize;
    scratch.greedy_partials.resize(tiles * batch, EMPTY_GREEDY);
    scratch.greedy_partials.fill(EMPTY_GREEDY);
    let partial = scratch.greedy_partials.as_mut_ptr() as usize;
    pool.parallel_for(tiles, 2, |start, end| {
        let first = start * 16;
        let local_n = (end * 16).min(n) - first;
        let local_tiles = end - start;
        let weights = &qs[start * blocks * 8..end * blocks * 8];
        let scales = &d_f16[start * blocks * 16..end * blocks * 16];
        GREEDY_TILE_LOGITS.with(|cell| {
            let mut z = cell.borrow_mut();
            z.resize(batch * local_n, 0.0);
            unsafe {
                let q = qx as *const i8;
                let a = sx as *const f32;
                let b = bx as *const f32;
                if eff == IsaMode::Avx512 && caps.avx512vnni {
                    gemm_q4_p16_avx512_vnni(weights, scales, q, a, b, z.as_mut_ptr(),
                                             batch, local_n, kp, 0, local_tiles);
                } else if isa == IsaMode::Avx2 && eff == IsaMode::Avx2 {
                    gemm_q4_p16_avx2(weights, scales, q, a, b, z.as_mut_ptr(),
                                      batch, local_n, kp, 0, local_tiles);
                } else {
                    gemm_q4_p16_scalar(weights, scales, q, a, b, z.as_mut_ptr(),
                                        batch, local_n, kp, 0, local_tiles);
                }
                for (row, values) in z.chunks_exact(local_n).enumerate() {
                    let mut best = EMPTY_GREEDY;
                    for (j, &v) in values.iter().enumerate() {
                        if !v.is_finite() {
                            best.finite = false;
                        } else if v > best.value {
                            best.value = v;
                            best.index = first + j;
                        }
                    }
                    // Each callback has a unique start tile. No other worker
                    // writes this slot, and the final reduction follows the barrier.
                    *((partial as *mut GreedyPartial).add(start * batch + row)) = best;
                }
            }
        });
    });
    for row in 0..batch {
        let mut best = EMPTY_GREEDY;
        for tile in 0..tiles {
            let v = scratch.greedy_partials[tile * batch + row];
            if !v.finite { return false; }
            if v.index != usize::MAX && (v.value > best.value
                || (v.value == best.value && v.index < best.index)) {
                best = v;
            }
        }
        if best.index == usize::MAX { return false; }
        winners[row] = best.index as i64;
    }
    true
}

#[cfg(test)]
mod fg_x5_fused_readout_tests {
    use super::*;
    use std::time::Instant;

    fn reference(z: &[f32], n: usize) -> Vec<i64> {
        z.chunks_exact(n).map(|row| {
            let mut idx = 0;
            let mut best = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                assert!(v.is_finite());
                if v > best { best = v; idx = i; }
            }
            idx as i64
        }).collect()
    }

    fn compare(pool: &WorkerPool, n: usize, k: usize, batches: &[usize],
               modes: &[IsaMode], zeros: bool) {
        let caps = CpuCaps::detect();
        let w: Vec<f32> = (0..n*k).map(|i| if zeros { 0. } else {
            (((i.wrapping_mul(2654435761) >> 16) & 255) as f32 - 128.0)*0.005
        }).collect();
        let w = PackedMatrix::from_f32(&w, n, k, DType::Q4, PackMode::Prepacked16);
        for &batch in batches {
            let x: Vec<f32> = (0..batch*k).map(|i| {
                (((i.wrapping_mul(1103515245) >> 16) & 255) as f32 - 128.0)*0.01
            }).collect();
            for &isa in modes {
                let mut z = vec![0.0; batch*n];
                let mut ids = vec![-1; batch];
                let mut a = LinearScratch::new();
                let mut b = LinearScratch::new();
                matmul_linear(pool, &w, &x, batch, &mut z, &mut a, isa, caps);
                assert!(matmul_q4_p16_argmax(pool, &w, &x, batch, &mut ids, &mut b, isa, caps));
                assert_eq!(ids, reference(&z, n));
                if zeros { assert!(ids.iter().all(|&id| id == 0)); }
                let mut elapsed = [0.0; 2];
                for i in 0..4 {
                    for arm in [i%2, (i+1)%2] {
                        let start = Instant::now();
                        if arm == 0 {
                            matmul_linear(pool, &w, &x, batch, &mut z, &mut a, isa, caps);
                            std::hint::black_box(reference(&z, n));
                        } else {
                            assert!(matmul_q4_p16_argmax(pool, &w, &x, batch, &mut ids, &mut b, isa, caps));
                            std::hint::black_box(&ids);
                        }
                        elapsed[arm] += start.elapsed().as_secs_f64();
                    }
                }
                assert_eq!(ids, reference(&z, n));
                println!("FGX510_FUSED n={n} k={k} batch={batch} isa={isa:?} full_ms={:.6} fused_ms={:.6} speedup={:.6} parity=true",
                         elapsed[0]*250., elapsed[1]*250., elapsed[0]/elapsed[1]);
            }
        }
    }

    #[test]
    fn fg_x5_fused_readout_parity_and_timing() {
        let caps = CpuCaps::detect();
        let pool = WorkerPool::new(2, 0);
        let mut modes = vec![IsaMode::Scalar, IsaMode::Auto];
        if caps.avx2 && caps.fma { modes.push(IsaMode::Avx2); }
        if caps.has_full_avx512() && caps.avx512vnni { modes.push(IsaMode::Avx512); }
        for (n,k) in [(17,65), (64,64), (257,193)] {
            compare(&pool, n, k, &[1,2,3,4,5,8,9,17,32], &modes, false);
        }
        compare(&pool, 257, 193, &[1,5,9], &modes, true);
        compare(&pool, 49152, 2048, &[1,4,8,17], &[IsaMode::Auto], false);
    }

    #[test]
    fn fg_x5_fused_readout_nonfinite() {
        let caps = CpuCaps::detect();
        let pool = WorkerPool::new(2, 0);
        let mut w = PackedMatrix::from_f32(&vec![1.; 17*64], 17, 64, DType::Q4, PackMode::Prepacked16);
        if let PackedData::Q4P16 { d_f16, .. } = &mut w.data { d_f16[0] = 0x7c00; }
        let mut sc = LinearScratch::new();
        let mut ids = [-1i64; 1];
        assert!(!matmul_q4_p16_argmax(&pool, &w, &[1.; 64], 1, &mut ids, &mut sc, IsaMode::Scalar, caps));
    }
}

#[cfg(test)]
mod fg_x6_mlp_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn fg_x6_mlp_split_bitwise_and_timing() {
        let caps = CpuCaps::detect();
        if !caps.has_full_avx512() || !caps.avx512vnni {
            println!("FGX6 MLP split blocked: VNNI unavailable");
            return;
        }
        let pool = WorkerPool::new(2, 0);
        for (n,k) in [(17usize,65usize),(257,193),(17920,2048),(2048,8960)] {
            let w: Vec<f32> = (0..n*k).map(|i| {
                (((i.wrapping_mul(2654435761) >> 16) & 255) as f32 - 128.0)*0.005
            }).collect();
            let w = PackedMatrix::from_f32(&w, n, k, DType::Q4, PackMode::Prepacked16);
            for batch in [1usize,2,3,4,5,8,9,17,32] {
                let x: Vec<f32> = (0..batch*k).map(|i| {
                    (((i.wrapping_mul(1103515245) >> 16) & 255) as f32 - 128.0)*0.01
                }).collect();
                let mut a = vec![0.0;batch*n];
                let mut b = vec![0.0;batch*n];
                let mut sa = LinearScratch::new();
                let mut sb = LinearScratch::new();
                sb.q4_split_active = true;
                matmul_linear(&pool,&w,&x,batch,&mut a,&mut sa,IsaMode::Avx512,caps);
                matmul_linear(&pool,&w,&x,batch,&mut b,&mut sb,IsaMode::Avx512,caps);
                for (i,(u,v)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(u.to_bits(),v.to_bits(),"n={n} k={k} batch={batch} at {i}");
                }
                let mut times = [0.0;2];
                for i in 0..4 {
                    for arm in [i%2,(i+1)%2] {
                        let t = Instant::now();
                        if arm == 0 {
                            matmul_linear(&pool,&w,&x,batch,&mut a,&mut sa,IsaMode::Avx512,caps);
                            std::hint::black_box(&a);
                        } else {
                            matmul_linear(&pool,&w,&x,batch,&mut b,&mut sb,IsaMode::Avx512,caps);
                            std::hint::black_box(&b);
                        }
                        times[arm] += t.elapsed().as_secs_f64();
                    }
                }
                println!("FGX6_MLP n={n} k={k} batch={batch} reference_ms={:.6} split_ms={:.6} speedup={:.6} bitwise=true",
                         times[0]*250.,times[1]*250.,times[0]/times[1]);
            }
        }
    }
}
