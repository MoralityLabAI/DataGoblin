//! High-performance CPU SIMD kernels: AVX-512 (F + VNNI + BF16), AVX2 + FMA, and Scalar.
//!
//! All linear matmul kernels support:
//! - FP32, BF16, Q8_0 (group-32), Q4_0 (group-32)
//! - RowMajor and Prepacked4 (4-row K-interleaved) memory layouts
//! - 4-row unrolled GEMV (batch=1) and 4x4 register-tiled GEMM (batch>=2)
//! - Runtime ISA dispatch for direct head-to-head ISA benchmarking.

use std::arch::x86_64::*;

use crate::pool::WorkerPool;
use crate::quant::{
    bf16_to_f32, f32_to_bf16, pad_up, ActQ4, ActQ8, BlockQ4x64, BlockQ8x64, DType, PackMode,
    PackedData, PackedMatrix,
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

/// Reusable scratch buffers for activation quantization / padding to avoid per-op heap mallocs.
pub struct LinearScratch {
    pub x_pad_f32: Vec<f32>,
    pub x_pad_bf16: Vec<u16>,
    pub act_q8: ActQ8,
    pub act_q4: ActQ4,
}

impl LinearScratch {
    pub fn new() -> Self {
        Self {
            x_pad_f32: Vec::new(),
            x_pad_bf16: Vec::new(),
            act_q8: ActQ8::new(),
            act_q4: ActQ4::new(),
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
pub fn prepare_activations(
    x: &[f32],
    batch: usize,
    k: usize,
    dtype: DType,
    scratch: &mut LinearScratch,
) {
    let k_pad = pad_up(k, 64);
    match dtype {
        DType::Fp32 => {
            if k == k_pad {
                // Zero-copy fast path handled by caller when k == k_pad.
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
            for b in 0..batch {
                let src = &x[b * k..(b + 1) * k];
                let dst = &mut scratch.x_pad_bf16[b * k_pad..(b + 1) * k_pad];
                for j in 0..k {
                    dst[j] = f32_to_bf16(src[j]);
                }
                for j in k..k_pad {
                    dst[j] = 0;
                }
            }
        }
        DType::Q8 => {
            scratch.act_q8.quantize(x, batch, k);
        }
        DType::Q4 => {
            scratch.act_q4.quantize(x, batch, k);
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
    let n_blocks = w.n_pad / 4;
    let eff_isa = caps.resolve(isa);

    prepare_activations(x, batch, k, w.dtype, scratch);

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

    // Minimum grain of 4 output-blocks (= 16 output rows) avoids thread-pool overhead on tiny matrices.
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
                    PackMode::Prepacked4 => {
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
                PackMode::Prepacked4 => {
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
                    PackMode::Prepacked4 => {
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
                        PackMode::Prepacked4 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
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
                        PackMode::Prepacked4 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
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
                        PackMode::Prepacked4 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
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
                        PackMode::Prepacked4 => &*wp.add((rb * k_blocks + kb) * 4 + rr),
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

/// Fused SiLU(gate) * up where `gu` stores `[gate (ff), up (ff)]` concatenated per row.
#[inline]
pub fn silu_mul_fused(gu: &[f32], out: &mut [f32], rows: usize, ff: usize) {
    let stride = 2 * ff;
    for r in 0..rows {
        let g = &gu[r * stride..r * stride + ff];
        let u = &gu[r * stride + ff..r * stride + stride];
        let dst = &mut out[r * ff..(r + 1) * ff];
        for j in 0..ff {
            let v = g[j];
            let sig = 1.0f32 / (1.0f32 + (-v).exp());
            dst[j] = (v * sig) * u[j];
        }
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
