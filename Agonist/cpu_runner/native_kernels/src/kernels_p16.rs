//! CPU-LOOP-03 High-Throughput Prepacked16 Kernels & AVX-512 Elementwise / Attention Ops.
//!
//! Layout (`PackMode::Prepacked16`):
//! - 16 output rows packed per ZMM register (`1` output row per 32-bit lane)
//! - 100% 64-byte cache-line aligned loads (`Aligned64`)
//! - ZERO horizontal reductions (`hsum_m512`) and ZERO cross-lane shuffles
//! - `B=1` GEMV: `2x16 = 32` output rows simultaneously with software prefetching
//! - `B>=2` GEMM: L2-tiled `4`-tile (`64`-row) outer loop x `8x16` / `4x16` register blocking
//!   so weight matrices are read from DRAM ONCE even at `B=16`!

use std::arch::x86_64::*;

use crate::quant::{bf16_to_f32, f16_to_f32, Aligned64};

// ============================================================================
// AVX-512 FAST EXPF, SILU*UP, RMSNORM, RESIDUAL ADD, SOFTMAX & KV OPS
// ============================================================================

/// Fast AVX-512 `expf` (~5e-7 max relative error across [-87.3, 88.3], zero NaN/subnormal).
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn exp_f32_avx512(x: __m512) -> __m512 {
    let lo = _mm512_set1_ps(-87.336544f32);
    let hi = _mm512_set1_ps(88.3762626f32);
    let xc = _mm512_min_ps(_mm512_max_ps(x, lo), hi);

    let log2e = _mm512_set1_ps(1.4426950408889634f32);
    let fx = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(xc, log2e)); // nearest int

    let ln2_hi = _mm512_set1_ps(0.693145751953125f32);
    let ln2_lo = _mm512_set1_ps(1.428606765330187e-6f32);
    let r = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, xc));

    let c5 = _mm512_set1_ps(1.9875691500e-4f32);
    let c4 = _mm512_set1_ps(1.3981999507e-3f32);
    let c3 = _mm512_set1_ps(8.3334519073e-3f32);
    let c2 = _mm512_set1_ps(4.1665795894e-2f32);
    let c1 = _mm512_set1_ps(1.6666665459e-1f32);
    let c0 = _mm512_set1_ps(5.0000001201e-1f32);
    let one = _mm512_set1_ps(1.0f32);

    let mut p = _mm512_fmadd_ps(c5, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, c1);
    p = _mm512_fmadd_ps(p, r, c0);
    let r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, one));

    let n_i32 = _mm512_cvtps_epi32(fx);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n_i32, _mm512_set1_epi32(127)), 23));
    _mm512_mul_ps(p, pow2n)
}

#[target_feature(enable = "avx512f")]
pub unsafe fn silu_mul_row_avx512(g: *const f32, u: *const f32, dst: *mut f32, ff: usize) {
    let one = _mm512_set1_ps(1.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);
    let mut j = 0usize;
    while j + 16 <= ff {
        let gv = _mm512_loadu_ps(g.add(j));
        let uv = _mm512_loadu_ps(u.add(j));
        let ng = _mm512_xor_ps(gv, neg_zero);
        let e = exp_f32_avx512(ng);
        let sig = _mm512_div_ps(one, _mm512_add_ps(one, e));
        let out = _mm512_mul_ps(_mm512_mul_ps(gv, sig), uv);
        _mm512_storeu_ps(dst.add(j), out);
        j += 16;
    }
    while j < ff {
        let v = *g.add(j);
        *dst.add(j) = (v / (1.0f32 + (-v).exp())) * *u.add(j);
        j += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn rmsnorm_row_avx512(x: *const f32, w: *const f32, out: *mut f32, dim: usize, eps: f32) {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut j = 0usize;
    while j + 32 <= dim {
        let v0 = _mm512_loadu_ps(x.add(j));
        let v1 = _mm512_loadu_ps(x.add(j + 16));
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
        j += 32;
    }
    let mut ss = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    while j < dim {
        let v = *x.add(j);
        ss += v * v;
        j += 1;
    }
    let inv = 1.0f32 / (ss / (dim as f32) + eps).sqrt();
    let vinv = _mm512_set1_ps(inv);
    let mut j = 0usize;
    while j + 16 <= dim {
        let xv = _mm512_loadu_ps(x.add(j));
        let wv = _mm512_loadu_ps(w.add(j));
        _mm512_storeu_ps(out.add(j), _mm512_mul_ps(_mm512_mul_ps(xv, vinv), wv));
        j += 16;
    }
    while j < dim {
        *out.add(j) = *x.add(j) * inv * *w.add(j);
        j += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn residual_add_avx512(dst: *mut f32, src: *const f32, n: usize) {
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm512_loadu_ps(dst.add(i));
        let d1 = _mm512_loadu_ps(dst.add(i + 16));
        _mm512_storeu_ps(dst.add(i), _mm512_add_ps(d0, _mm512_loadu_ps(src.add(i))));
        _mm512_storeu_ps(dst.add(i + 16), _mm512_add_ps(d1, _mm512_loadu_ps(src.add(i + 16))));
        i += 32;
    }
    while i + 16 <= n {
        let d0 = _mm512_loadu_ps(dst.add(i));
        _mm512_storeu_ps(dst.add(i), _mm512_add_ps(d0, _mm512_loadu_ps(src.add(i))));
        i += 16;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
pub unsafe fn f32_to_bf16_row_avx512(src: *const f32, dst: *mut u16, k: usize) {
    let mut j = 0usize;
    while j + 32 <= k {
        let v0 = _mm512_loadu_ps(src.add(j));
        let v1 = _mm512_loadu_ps(src.add(j + 16));
        let bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512(dst.add(j) as *mut __m512i, std::mem::transmute(bh));
        j += 32;
    }
    while j < k {
        *dst.add(j) = crate::quant::f32_to_bf16(*src.add(j));
        j += 1;
    }
}

/// Fast AVX-512 softmax over `scores[0..len]` given `max_s`.
#[target_feature(enable = "avx512f")]
pub unsafe fn softmax_inplace_avx512(scores: *mut f32, len: usize, max_s: f32) {
    let vmax = _mm512_set1_ps(max_s);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let zero = _mm512_setzero_ps();
    let mut vsum = _mm512_setzero_ps();
    let mut t = 0usize;
    while t + 16 <= len {
        let s = _mm512_loadu_ps(scores.add(t));
        let valid_m = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(s, neg_inf);
        let e = _mm512_mask_blend_ps(valid_m, zero, exp_f32_avx512(_mm512_sub_ps(s, vmax)));
        _mm512_storeu_ps(scores.add(t), e);
        vsum = _mm512_add_ps(vsum, e);
        t += 16;
    }
    let mut sum_exp = _mm512_reduce_add_ps(vsum);
    while t < len {
        let sv = *scores.add(t);
        if sv == f32::NEG_INFINITY {
            *scores.add(t) = 0.0;
        } else {
            let e = (sv - max_s).exp();
            *scores.add(t) = e;
            sum_exp += e;
        }
        t += 1;
    }
    let inv = if sum_exp > 0.0 { 1.0f32 / sum_exp } else { 0.0 };
    let vinv = _mm512_set1_ps(inv);
    let mut t = 0usize;
    while t + 16 <= len {
        let e = _mm512_loadu_ps(scores.add(t));
        _mm512_storeu_ps(scores.add(t), _mm512_mul_ps(e, vinv));
        t += 16;
    }
    while t < len {
        *scores.add(t) *= inv;
        t += 1;
    }
}

/// 4-way GQA grouped dot product: computes `q0·k, q1·k, q2·k, q3·k` while reading `k` ONCE!
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot4_f32_avx512(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const f32,
    hd: usize,
) -> [f32; 4] {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= hd {
        let kv = _mm512_loadu_ps(k.add(i));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.add(i)), kv, a3);
        i += 16;
    }
    let mut out = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ];
    while i < hd {
        let kv = *k.add(i);
        out[0] += *q0.add(i) * kv;
        out[1] += *q1.add(i) * kv;
        out[2] += *q2.add(i) * kv;
        out[3] += *q3.add(i) * kv;
        i += 1;
    }
    out
}

/// 4-way GQA grouped AXPY: updates `out0..out3 += p0..p3 * v` while reading `v` ONCE!
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn axpy4_f32_avx512(
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    v: *const f32,
    p: [f32; 4],
    hd: usize,
) {
    let vp0 = _mm512_set1_ps(p[0]);
    let vp1 = _mm512_set1_ps(p[1]);
    let vp2 = _mm512_set1_ps(p[2]);
    let vp3 = _mm512_set1_ps(p[3]);
    let mut i = 0usize;
    while i + 16 <= hd {
        let vv = _mm512_loadu_ps(v.add(i));
        _mm512_storeu_ps(o0.add(i), _mm512_fmadd_ps(vp0, vv, _mm512_loadu_ps(o0.add(i))));
        _mm512_storeu_ps(o1.add(i), _mm512_fmadd_ps(vp1, vv, _mm512_loadu_ps(o1.add(i))));
        _mm512_storeu_ps(o2.add(i), _mm512_fmadd_ps(vp2, vv, _mm512_loadu_ps(o2.add(i))));
        _mm512_storeu_ps(o3.add(i), _mm512_fmadd_ps(vp3, vv, _mm512_loadu_ps(o3.add(i))));
        i += 16;
    }
    while i < hd {
        let vv = *v.add(i);
        *o0.add(i) += p[0] * vv;
        *o1.add(i) += p[1] * vv;
        *o2.add(i) += p[2] * vv;
        *o3.add(i) += p[3] * vv;
        i += 1;
    }
}

/// 4-way GQA grouped dot product for BF16 KV cache (converts `k` BF16->FP32 ONCE for all 4 Q heads!).
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot4_bf16_avx512(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const u16,
    hd: usize,
) -> [f32; 4] {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= hd {
        let k16 = _mm256_loadu_si256(k.add(i) as *const __m256i);
        let kv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(k16), 16));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.add(i)), kv, a3);
        i += 16;
    }
    let mut out = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ];
    while i < hd {
        let kv = bf16_to_f32(*k.add(i));
        out[0] += *q0.add(i) * kv;
        out[1] += *q1.add(i) * kv;
        out[2] += *q2.add(i) * kv;
        out[3] += *q3.add(i) * kv;
        i += 1;
    }
    out
}

/// 4-way GQA grouped AXPY for BF16 KV cache.
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn axpy4_bf16_avx512(
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    v: *const u16,
    p: [f32; 4],
    hd: usize,
) {
    let vp0 = _mm512_set1_ps(p[0]);
    let vp1 = _mm512_set1_ps(p[1]);
    let vp2 = _mm512_set1_ps(p[2]);
    let vp3 = _mm512_set1_ps(p[3]);
    let mut i = 0usize;
    while i + 16 <= hd {
        let v16 = _mm256_loadu_si256(v.add(i) as *const __m256i);
        let vv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
        _mm512_storeu_ps(o0.add(i), _mm512_fmadd_ps(vp0, vv, _mm512_loadu_ps(o0.add(i))));
        _mm512_storeu_ps(o1.add(i), _mm512_fmadd_ps(vp1, vv, _mm512_loadu_ps(o1.add(i))));
        _mm512_storeu_ps(o2.add(i), _mm512_fmadd_ps(vp2, vv, _mm512_loadu_ps(o2.add(i))));
        _mm512_storeu_ps(o3.add(i), _mm512_fmadd_ps(vp3, vv, _mm512_loadu_ps(o3.add(i))));
        i += 16;
    }
    while i < hd {
        let vv = bf16_to_f32(*v.add(i));
        *o0.add(i) += p[0] * vv;
        *o1.add(i) += p[1] * vv;
        *o2.add(i) += p[2] * vv;
        *o3.add(i) += p[3] * vv;
        i += 1;
    }
}

/// 4-way GQA grouped dot product for Q8 KV cache.
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot4_q8_avx512(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const i8,
    hd: usize,
) -> [f32; 4] {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= hd {
        let k8 = _mm_loadu_si128(k.add(i) as *const __m128i);
        let kv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(k8));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.add(i)), kv, a3);
        i += 16;
    }
    let mut out = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ];
    while i < hd {
        let kv = *k.add(i) as f32;
        out[0] += *q0.add(i) * kv;
        out[1] += *q1.add(i) * kv;
        out[2] += *q2.add(i) * kv;
        out[3] += *q3.add(i) * kv;
        i += 1;
    }
    out
}

/// 4-way GQA grouped AXPY for Q8 KV cache.
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn axpy4_q8_avx512(
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    v: *const i8,
    p: [f32; 4],
    hd: usize,
) {
    let vp0 = _mm512_set1_ps(p[0]);
    let vp1 = _mm512_set1_ps(p[1]);
    let vp2 = _mm512_set1_ps(p[2]);
    let vp3 = _mm512_set1_ps(p[3]);
    let mut i = 0usize;
    while i + 16 <= hd {
        let v8 = _mm_loadu_si128(v.add(i) as *const __m128i);
        let vv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8));
        _mm512_storeu_ps(o0.add(i), _mm512_fmadd_ps(vp0, vv, _mm512_loadu_ps(o0.add(i))));
        _mm512_storeu_ps(o1.add(i), _mm512_fmadd_ps(vp1, vv, _mm512_loadu_ps(o1.add(i))));
        _mm512_storeu_ps(o2.add(i), _mm512_fmadd_ps(vp2, vv, _mm512_loadu_ps(o2.add(i))));
        _mm512_storeu_ps(o3.add(i), _mm512_fmadd_ps(vp3, vv, _mm512_loadu_ps(o3.add(i))));
        i += 16;
    }
    while i < hd {
        let vv = *v.add(i) as f32;
        *o0.add(i) += p[0] * vv;
        *o1.add(i) += p[1] * vv;
        *o2.add(i) += p[2] * vv;
        *o3.add(i) += p[3] * vv;
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_row16(out: *mut f32, b: usize, n: usize, r0: usize, v: __m512) {
    if r0 + 16 <= n {
        _mm512_storeu_ps(out.add(b * n + r0), v);
    } else {
        let mut tmp = [0.0f32; 16];
        _mm512_storeu_ps(tmp.as_mut_ptr(), v);
        for rr in 0..(n - r0) {
            *out.add(b * n + r0 + rr) = tmp[rr];
        }
    }
}

// ============================================================================
// PREPACKED16 Q4_0 AVX-512 VNNI KERNEL (`0.53125 B/wt`, 64B aligned, 8x16 GEMM!)
// ============================================================================

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]
pub unsafe fn gemm_q4_p16_avx512_vnni(
    qs: &[Aligned64],
    d_f16: &[u16],
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    gemm_q4_p16_vnni_impl::<{ cfg!(feature = "rsi-q4-vnni-split-dot") }>(
        qs, d_f16, qx, sx, bx, out, batch, n, k_pad, rt_start, rt_end,
    );
}

/// K03 changes integer dependency chains only for the batch-one GEMV path.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]
unsafe fn gemm_q4_p16_vnni_impl<const SPLIT_DOT: bool>(
    qs: &[Aligned64],
    d_f16: &[u16],
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_blocks = k_pad / 64;
    let qsp = qs.as_ptr();
    let dp = d_f16.as_ptr();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm512_set1_epi8(0x0F);

    // Fast path for single-token decode (B=1): process 2x16 = 32 output rows simultaneously
    // to double ILP and overlap DRAM loads with VNNI pipelines!
    if batch == 1 {
        let qx_i32 = qx as *const i32;
        let mut rt = rt_start;
        while rt + 2 <= rt_end {
            let r0 = rt * 16;
            let r1 = (rt + 1) * 16;
            let qs_base0 = qsp.add(rt * k_blocks * 8);
            let qs_base1 = qsp.add((rt + 1) * k_blocks * 8);
            let d_base0 = dp.add(rt * k_blocks * 16);
            let d_base1 = dp.add((rt + 1) * k_blocks * 16);

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for kb in 0..k_blocks {
                let qp0 = qs_base0.add(kb * 8);
                let qp1 = qs_base1.add(kb * 8);
                if kb + 2 < k_blocks {
                    _mm_prefetch(qs_base0.add((kb + 2) * 8) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(qs_base0.add((kb + 2) * 8 + 4) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(qs_base1.add((kb + 2) * 8) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(qs_base1.add((kb + 2) * 8 + 4) as *const i8, _MM_HINT_T0);
                }
                let mut isum0 = zero;
                let mut isum1 = zero;
                let mut hi_sum0 = zero;
                let mut hi_sum1 = zero;
                let x_kb = qx_i32.add(kb * 16);

                for c in 0..8 {
                    let x_lo = _mm512_set1_epi32(*x_kb.add(c * 2));
                    let x_hi = _mm512_set1_epi32(*x_kb.add(c * 2 + 1));

                    let p0 = _mm512_load_si512(qp0.add(c) as *const __m512i);
                    let lo0 = _mm512_and_si512(p0, mask0f);
                    let hi0 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f);
                    isum0 = _mm512_dpbusd_epi32(isum0, lo0, x_lo);
                    if SPLIT_DOT {
                        hi_sum0 = _mm512_dpbusd_epi32(hi_sum0, hi0, x_hi);
                    } else {
                        isum0 = _mm512_dpbusd_epi32(isum0, hi0, x_hi);
                    }

                    let p1 = _mm512_load_si512(qp1.add(c) as *const __m512i);
                    let lo1 = _mm512_and_si512(p1, mask0f);
                    let hi1 = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f);
                    isum1 = _mm512_dpbusd_epi32(isum1, lo1, x_lo);
                    if SPLIT_DOT {
                        hi_sum1 = _mm512_dpbusd_epi32(hi_sum1, hi1, x_hi);
                    } else {
                        isum1 = _mm512_dpbusd_epi32(isum1, hi1, x_hi);
                    }
                }

                let sxv = _mm512_set1_ps(*sx.add(kb));
                let bxv = _mm512_set1_ps(*bx.add(kb));
                let d0 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base0.add(kb * 16) as *const __m256i));
                let d1 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base1.add(kb * 16) as *const __m256i));
                if SPLIT_DOT {
                    isum0 = _mm512_add_epi32(isum0, hi_sum0);
                    isum1 = _mm512_add_epi32(isum1, hi_sum1);
                }
                let t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum0), sxv, bxv);
                let t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum1), sxv, bxv);
                acc0 = _mm512_fmadd_ps(d0, t0, acc0);
                acc1 = _mm512_fmadd_ps(d1, t1, acc1);
            }

            store_row16(out, 0, n, r0, acc0);
            store_row16(out, 0, n, r1, acc1);
            rt += 2;
        }
        while rt < rt_end {
            let r0 = rt * 16;
            let qs_base = qsp.add(rt * k_blocks * 8);
            let d_base = dp.add(rt * k_blocks * 16);
            let mut acc = _mm512_setzero_ps();
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 8);
                let mut isum = zero;
                let mut hi_sum = zero;
                let x_kb = qx_i32.add(kb * 16);
                for c in 0..8 {
                    let x_lo = _mm512_set1_epi32(*x_kb.add(c * 2));
                    let x_hi = _mm512_set1_epi32(*x_kb.add(c * 2 + 1));
                    let p = _mm512_load_si512(qp.add(c) as *const __m512i);
                    let lo = _mm512_and_si512(p, mask0f);
                    let hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                    isum = _mm512_dpbusd_epi32(isum, lo, x_lo);
                    if SPLIT_DOT {
                        hi_sum = _mm512_dpbusd_epi32(hi_sum, hi, x_hi);
                    } else {
                        isum = _mm512_dpbusd_epi32(isum, hi, x_hi);
                    }
                }
                let sxv = _mm512_set1_ps(*sx.add(kb));
                let bxv = _mm512_set1_ps(*bx.add(kb));
                let d0 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base.add(kb * 16) as *const __m256i));
                if SPLIT_DOT {
                    isum = _mm512_add_epi32(isum, hi_sum);
                }
                acc = _mm512_fmadd_ps(d0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), sxv, bxv), acc);
            }
            store_row16(out, 0, n, r0, acc);
            rt += 1;
        }
        return;
    }

    // Batched GEMM (B >= 2): L2-resident output tile loop (`rt`) x `8x16` / `4x16` / `2x16`
    // register-blocked inner microkernels! Unpacks weight nibbles ONCE across up to 8 batch rows!
    // Each `rt` tile (16 rows x K=2048) is only 17.4 KB (100% L1D resident across batch strips!).
    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        let qs_base = qsp.add(rt * k_blocks * 8);
        let d_base = dp.add(rt * k_blocks * 16);

        let mut b = 0usize;
        while b + 8 <= batch {
            let mut acc = [_mm512_setzero_ps(); 8];
            let qx_p = [
                qx.add(b * k_pad) as *const i32,
                qx.add((b + 1) * k_pad) as *const i32,
                qx.add((b + 2) * k_pad) as *const i32,
                qx.add((b + 3) * k_pad) as *const i32,
                qx.add((b + 4) * k_pad) as *const i32,
                qx.add((b + 5) * k_pad) as *const i32,
                qx.add((b + 6) * k_pad) as *const i32,
                qx.add((b + 7) * k_pad) as *const i32,
            ];
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 8);
                if kb + 2 < k_blocks {
                    _mm_prefetch(qs_base.add((kb + 2) * 8) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(qs_base.add((kb + 2) * 8 + 4) as *const i8, _MM_HINT_T0);
                }
                let mut isum = [zero; 8];
                let off_i32 = kb * 16;
                for c in 0..8 {
                    let p = _mm512_load_si512(qp.add(c) as *const __m512i);
                    let w_lo = _mm512_and_si512(p, mask0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                    let co = off_i32 + c * 2;
                    for bb in 0..8 {
                        let x_lo = _mm512_set1_epi32(*qx_p[bb].add(co));
                        let x_hi = _mm512_set1_epi32(*qx_p[bb].add(co + 1));
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], w_lo, x_lo);
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], w_hi, x_hi);
                    }
                }
                let d0 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base.add(kb * 16) as *const __m256i));
                for bb in 0..8 {
                    let sxv = _mm512_set1_ps(*sx.add((b + bb) * k_blocks + kb));
                    let bxv = _mm512_set1_ps(*bx.add((b + bb) * k_blocks + kb));
                    let term = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[bb]), sxv, bxv);
                    acc[bb] = _mm512_fmadd_ps(d0, term, acc[bb]);
                }
            }
            for bb in 0..8 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 8;
        }
        while b + 4 <= batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let qx_p = [
                qx.add(b * k_pad) as *const i32,
                qx.add((b + 1) * k_pad) as *const i32,
                qx.add((b + 2) * k_pad) as *const i32,
                qx.add((b + 3) * k_pad) as *const i32,
            ];
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 8);
                if kb + 2 < k_blocks {
                    _mm_prefetch(qs_base.add((kb + 2) * 8) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(qs_base.add((kb + 2) * 8 + 4) as *const i8, _MM_HINT_T0);
                }
                let mut isum = [zero; 4];
                let off_i32 = kb * 16;
                for c in 0..8 {
                    let p = _mm512_load_si512(qp.add(c) as *const __m512i);
                    let w_lo = _mm512_and_si512(p, mask0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                    let co = off_i32 + c * 2;
                    for bb in 0..4 {
                        let x_lo = _mm512_set1_epi32(*qx_p[bb].add(co));
                        let x_hi = _mm512_set1_epi32(*qx_p[bb].add(co + 1));
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], w_lo, x_lo);
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], w_hi, x_hi);
                    }
                }
                let d0 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base.add(kb * 16) as *const __m256i));
                for bb in 0..4 {
                    let sxv = _mm512_set1_ps(*sx.add((b + bb) * k_blocks + kb));
                    let bxv = _mm512_set1_ps(*bx.add((b + bb) * k_blocks + kb));
                    let term = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[bb]), sxv, bxv);
                    acc[bb] = _mm512_fmadd_ps(d0, term, acc[bb]);
                }
            }
            for bb in 0..4 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 4;
        }
        while b + 2 <= batch {
            let mut acc = [_mm512_setzero_ps(); 2];
            let qx_p = [
                qx.add(b * k_pad) as *const i32,
                qx.add((b + 1) * k_pad) as *const i32,
            ];
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 8);
                let mut isum = [zero; 2];
                let off_i32 = kb * 16;
                for c in 0..8 {
                    let p = _mm512_load_si512(qp.add(c) as *const __m512i);
                    let w_lo = _mm512_and_si512(p, mask0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                    let co = off_i32 + c * 2;
                    for bb in 0..2 {
                        let x_lo = _mm512_set1_epi32(*qx_p[bb].add(co));
                        let x_hi = _mm512_set1_epi32(*qx_p[bb].add(co + 1));
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], w_lo, x_lo);
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], w_hi, x_hi);
                    }
                }
                let d0 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base.add(kb * 16) as *const __m256i));
                for bb in 0..2 {
                    let sxv = _mm512_set1_ps(*sx.add((b + bb) * k_blocks + kb));
                    let bxv = _mm512_set1_ps(*bx.add((b + bb) * k_blocks + kb));
                    acc[bb] = _mm512_fmadd_ps(d0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[bb]), sxv, bxv), acc[bb]);
                }
            }
            store_row16(out, b, n, r0, acc[0]);
            store_row16(out, b + 1, n, r0, acc[1]);
            b += 2;
        }
        while b < batch {
            let mut acc = _mm512_setzero_ps();
            let qx_p = qx.add(b * k_pad) as *const i32;
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 8);
                let mut isum = zero;
                let off_i32 = kb * 16;
                for c in 0..8 {
                    let p = _mm512_load_si512(qp.add(c) as *const __m512i);
                    let w_lo = _mm512_and_si512(p, mask0f);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                    let x_lo = _mm512_set1_epi32(*qx_p.add(off_i32 + c * 2));
                    let x_hi = _mm512_set1_epi32(*qx_p.add(off_i32 + c * 2 + 1));
                    isum = _mm512_dpbusd_epi32(isum, w_lo, x_lo);
                    isum = _mm512_dpbusd_epi32(isum, w_hi, x_hi);
                }
                let d0 = _mm512_cvtph_ps(_mm256_loadu_si256(d_base.add(kb * 16) as *const __m256i));
                let sxv = _mm512_set1_ps(*sx.add(b * k_blocks + kb));
                let bxv = _mm512_set1_ps(*bx.add(b * k_blocks + kb));
                acc = _mm512_fmadd_ps(d0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), sxv, bxv), acc);
            }
            store_row16(out, b, n, r0, acc);
            b += 1;
        }
    }
}

// ============================================================================
// PREPACKED16 Q8_0 AVX-512 VNNI KERNEL (64B aligned, 2x16 GEMV & 8x16 GEMM!)
// ============================================================================

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
pub unsafe fn gemm_q8_p16_avx512_vnni(
    qs: &[Aligned64],
    d: &[f32],
    bias_w: &[f32],
    ux: *const u8,
    sx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_blocks = k_pad / 64;
    let qsp = qs.as_ptr();
    let dp = d.as_ptr();
    let bwp = bias_w.as_ptr();
    let zero = _mm512_setzero_si512();

    if batch == 1 {
        let ux_i32 = ux as *const i32;
        let mut rt = rt_start;
        while rt + 2 <= rt_end {
            let r0 = rt * 16;
            let r1 = (rt + 1) * 16;
            let qs_base0 = qsp.add(rt * k_blocks * 16);
            let qs_base1 = qsp.add((rt + 1) * k_blocks * 16);
            let d_base0 = dp.add(rt * k_blocks * 16);
            let d_base1 = dp.add((rt + 1) * k_blocks * 16);
            let bw_base0 = bwp.add(rt * k_blocks * 16);
            let bw_base1 = bwp.add((rt + 1) * k_blocks * 16);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for kb in 0..k_blocks {
                let qp0 = qs_base0.add(kb * 16);
                let qp1 = qs_base1.add(kb * 16);
                if kb + 1 < k_blocks {
                    _mm_prefetch(qs_base0.add((kb + 1) * 16) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(qs_base1.add((kb + 1) * 16) as *const i8, _MM_HINT_T0);
                }
                let mut isum0 = zero;
                let mut isum1 = zero;
                let x_kb = ux_i32.add(kb * 16);
                for c in 0..16 {
                    let xv = _mm512_set1_epi32(*x_kb.add(c));
                    let w0 = _mm512_load_si512(qp0.add(c) as *const __m512i);
                    let w1 = _mm512_load_si512(qp1.add(c) as *const __m512i);
                    isum0 = _mm512_dpbusd_epi32(isum0, xv, w0);
                    isum1 = _mm512_dpbusd_epi32(isum1, xv, w1);
                }
                let sxv = _mm512_set1_ps(*sx.add(kb));
                let d0 = _mm512_mul_ps(_mm512_loadu_ps(d_base0.add(kb * 16)), sxv);
                let d1 = _mm512_mul_ps(_mm512_loadu_ps(d_base1.add(kb * 16)), sxv);
                let bw0 = _mm512_loadu_ps(bw_base0.add(kb * 16));
                let bw1 = _mm512_loadu_ps(bw_base1.add(kb * 16));
                acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum0), d0, _mm512_fmadd_ps(bw0, sxv, acc0));
                acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum1), d1, _mm512_fmadd_ps(bw1, sxv, acc1));
            }
            store_row16(out, 0, n, r0, acc0);
            store_row16(out, 0, n, r1, acc1);
            rt += 2;
        }
        while rt < rt_end {
            let r0 = rt * 16;
            let qs_base = qsp.add(rt * k_blocks * 16);
            let d_base = dp.add(rt * k_blocks * 16);
            let bw_base = bwp.add(rt * k_blocks * 16);
            let mut acc = _mm512_setzero_ps();
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 16);
                let mut isum = zero;
                let x_kb = ux_i32.add(kb * 16);
                for c in 0..16 {
                    let xv = _mm512_set1_epi32(*x_kb.add(c));
                    isum = _mm512_dpbusd_epi32(isum, xv, _mm512_load_si512(qp.add(c) as *const __m512i));
                }
                let sxv = _mm512_set1_ps(*sx.add(kb));
                let dv = _mm512_mul_ps(_mm512_loadu_ps(d_base.add(kb * 16)), sxv);
                let bwv = _mm512_loadu_ps(bw_base.add(kb * 16));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), dv, _mm512_fmadd_ps(bwv, sxv, acc));
            }
            store_row16(out, 0, n, r0, acc);
            rt += 1;
        }
        return;
    }

    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        let qs_base = qsp.add(rt * k_blocks * 16);
        let d_base = dp.add(rt * k_blocks * 16);
        let bw_base = bwp.add(rt * k_blocks * 16);

        let mut b = 0usize;
        while b + 8 <= batch {
            let mut acc = [_mm512_setzero_ps(); 8];
            let ux_p: [*const i32; 8] = std::array::from_fn(|bb| ux.add((b + bb) * k_pad) as *const i32);
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 16);
                let mut isum = [zero; 8];
                let off = kb * 16;
                for c in 0..16 {
                    let wv = _mm512_load_si512(qp.add(c) as *const __m512i);
                    for bb in 0..8 {
                        let xv = _mm512_set1_epi32(*ux_p[bb].add(off + c));
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], xv, wv);
                    }
                }
                let dv = _mm512_loadu_ps(d_base.add(kb * 16));
                let bwv = _mm512_loadu_ps(bw_base.add(kb * 16));
                for bb in 0..8 {
                    let sxv = _mm512_set1_ps(*sx.add((b + bb) * k_blocks + kb));
                    acc[bb] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[bb]), _mm512_mul_ps(dv, sxv), _mm512_fmadd_ps(bwv, sxv, acc[bb]));
                }
            }
            for bb in 0..8 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 8;
        }
        while b + 4 <= batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let ux_p: [*const i32; 4] = std::array::from_fn(|bb| ux.add((b + bb) * k_pad) as *const i32);
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 16);
                let mut isum = [zero; 4];
                let off = kb * 16;
                for c in 0..16 {
                    let wv = _mm512_load_si512(qp.add(c) as *const __m512i);
                    for bb in 0..4 {
                        let xv = _mm512_set1_epi32(*ux_p[bb].add(off + c));
                        isum[bb] = _mm512_dpbusd_epi32(isum[bb], xv, wv);
                    }
                }
                let dv = _mm512_loadu_ps(d_base.add(kb * 16));
                let bwv = _mm512_loadu_ps(bw_base.add(kb * 16));
                for bb in 0..4 {
                    let sxv = _mm512_set1_ps(*sx.add((b + bb) * k_blocks + kb));
                    acc[bb] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[bb]), _mm512_mul_ps(dv, sxv), _mm512_fmadd_ps(bwv, sxv, acc[bb]));
                }
            }
            for bb in 0..4 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 4;
        }
        while b < batch {
            let mut acc = _mm512_setzero_ps();
            let ux_p = ux.add(b * k_pad) as *const i32;
            for kb in 0..k_blocks {
                let qp = qs_base.add(kb * 16);
                let mut isum = zero;
                let off = kb * 16;
                for c in 0..16 {
                    let xv = _mm512_set1_epi32(*ux_p.add(off + c));
                    isum = _mm512_dpbusd_epi32(isum, xv, _mm512_load_si512(qp.add(c) as *const __m512i));
                }
                let sxv = _mm512_set1_ps(*sx.add(b * k_blocks + kb));
                let dv = _mm512_mul_ps(_mm512_loadu_ps(d_base.add(kb * 16)), sxv);
                let bwv = _mm512_loadu_ps(bw_base.add(kb * 16));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), dv, _mm512_fmadd_ps(bwv, sxv, acc));
            }
            store_row16(out, b, n, r0, acc);
            b += 1;
        }
    }
}

// ============================================================================
// PREPACKED16 BF16 AVX-512 BF16 (`vdpbf16ps`) KERNEL (2x16 GEMV & 8x16 GEMM!)
// ============================================================================

#[target_feature(enable = "avx512f,avx512bf16")]
pub unsafe fn gemm_bf16_p16_avx512(
    w: &[Aligned64],
    x: *const u16,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_pairs = k_pad / 2;
    let wp = w.as_ptr();

    if batch == 1 {
        let x_i32 = x as *const i32;
        let mut rt = rt_start;
        while rt + 2 <= rt_end {
            let w0 = wp.add(rt * k_pairs);
            let w1 = wp.add((rt + 1) * k_pairs);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            for c in 0..k_pairs {
                if (c & 7) == 0 && c + 16 < k_pairs {
                    _mm_prefetch(w0.add(c + 16) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w1.add(c + 16) as *const i8, _MM_HINT_T0);
                }
                let xv: __m512bh = std::mem::transmute(_mm512_set1_epi32(*x_i32.add(c)));
                let wv0: __m512bh = std::mem::transmute(_mm512_load_si512(w0.add(c) as *const __m512i));
                let wv1: __m512bh = std::mem::transmute(_mm512_load_si512(w1.add(c) as *const __m512i));
                acc0 = _mm512_dpbf16_ps(acc0, wv0, xv);
                acc1 = _mm512_dpbf16_ps(acc1, wv1, xv);
            }
            store_row16(out, 0, n, rt * 16, acc0);
            store_row16(out, 0, n, (rt + 1) * 16, acc1);
            rt += 2;
        }
        while rt < rt_end {
            let w0 = wp.add(rt * k_pairs);
            let mut acc = _mm512_setzero_ps();
            for c in 0..k_pairs {
                let xv: __m512bh = std::mem::transmute(_mm512_set1_epi32(*x_i32.add(c)));
                let wv: __m512bh = std::mem::transmute(_mm512_load_si512(w0.add(c) as *const __m512i));
                acc = _mm512_dpbf16_ps(acc, wv, xv);
            }
            store_row16(out, 0, n, rt * 16, acc);
            rt += 1;
        }
        return;
    }

    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        let w0 = wp.add(rt * k_pairs);
        let mut b = 0usize;
        while b + 8 <= batch {
            let mut acc = [_mm512_setzero_ps(); 8];
            let xp: [*const i32; 8] = std::array::from_fn(|bb| x.add((b + bb) * k_pad) as *const i32);
            for c in 0..k_pairs {
                let wv: __m512bh = std::mem::transmute(_mm512_load_si512(w0.add(c) as *const __m512i));
                for bb in 0..8 {
                    let xv: __m512bh = std::mem::transmute(_mm512_set1_epi32(*xp[bb].add(c)));
                    acc[bb] = _mm512_dpbf16_ps(acc[bb], wv, xv);
                }
            }
            for bb in 0..8 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 8;
        }
        while b + 4 <= batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let xp: [*const i32; 4] = std::array::from_fn(|bb| x.add((b + bb) * k_pad) as *const i32);
            for c in 0..k_pairs {
                let wv: __m512bh = std::mem::transmute(_mm512_load_si512(w0.add(c) as *const __m512i));
                for bb in 0..4 {
                    let xv: __m512bh = std::mem::transmute(_mm512_set1_epi32(*xp[bb].add(c)));
                    acc[bb] = _mm512_dpbf16_ps(acc[bb], wv, xv);
                }
            }
            for bb in 0..4 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 4;
        }
        while b < batch {
            let mut acc = _mm512_setzero_ps();
            let xp = x.add(b * k_pad) as *const i32;
            for c in 0..k_pairs {
                let wv: __m512bh = std::mem::transmute(_mm512_load_si512(w0.add(c) as *const __m512i));
                let xv: __m512bh = std::mem::transmute(_mm512_set1_epi32(*xp.add(c)));
                acc = _mm512_dpbf16_ps(acc, wv, xv);
            }
            store_row16(out, b, n, r0, acc);
            b += 1;
        }
    }
}

// ============================================================================
// PREPACKED16 FP32 AVX-512 KERNEL (2x16 GEMV & 8x16 GEMM)
// ============================================================================

#[target_feature(enable = "avx512f")]
pub unsafe fn gemm_fp32_p16_avx512(
    w: &[Aligned64],
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let wp = w.as_ptr();
    if batch == 1 {
        let mut rt = rt_start;
        while rt + 2 <= rt_end {
            let w0 = wp.add(rt * k_pad);
            let w1 = wp.add((rt + 1) * k_pad);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            for k in 0..k_pad {
                let xv = _mm512_set1_ps(*x.add(k));
                acc0 = _mm512_fmadd_ps(_mm512_load_ps(w0.add(k) as *const f32), xv, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_load_ps(w1.add(k) as *const f32), xv, acc1);
            }
            store_row16(out, 0, n, rt * 16, acc0);
            store_row16(out, 0, n, (rt + 1) * 16, acc1);
            rt += 2;
        }
        while rt < rt_end {
            let w0 = wp.add(rt * k_pad);
            let mut acc = _mm512_setzero_ps();
            for k in 0..k_pad {
                acc = _mm512_fmadd_ps(_mm512_load_ps(w0.add(k) as *const f32), _mm512_set1_ps(*x.add(k)), acc);
            }
            store_row16(out, 0, n, rt * 16, acc);
            rt += 1;
        }
        return;
    }

    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        let w0 = wp.add(rt * k_pad);
        let mut b = 0usize;
        while b + 8 <= batch {
            let mut acc = [_mm512_setzero_ps(); 8];
            let xp: [*const f32; 8] = std::array::from_fn(|bb| x.add((b + bb) * k_pad));
            for k in 0..k_pad {
                let wv = _mm512_load_ps(w0.add(k) as *const f32);
                for bb in 0..8 {
                    acc[bb] = _mm512_fmadd_ps(wv, _mm512_set1_ps(*xp[bb].add(k)), acc[bb]);
                }
            }
            for bb in 0..8 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 8;
        }
        while b + 4 <= batch {
            let mut acc = [_mm512_setzero_ps(); 4];
            let xp: [*const f32; 4] = std::array::from_fn(|bb| x.add((b + bb) * k_pad));
            for k in 0..k_pad {
                let wv = _mm512_load_ps(w0.add(k) as *const f32);
                for bb in 0..4 {
                    acc[bb] = _mm512_fmadd_ps(wv, _mm512_set1_ps(*xp[bb].add(k)), acc[bb]);
                }
            }
            for bb in 0..4 {
                store_row16(out, b + bb, n, r0, acc[bb]);
            }
            b += 4;
        }
        while b < batch {
            let mut acc = _mm512_setzero_ps();
            let xp = x.add(b * k_pad);
            for k in 0..k_pad {
                acc = _mm512_fmadd_ps(_mm512_load_ps(w0.add(k) as *const f32), _mm512_set1_ps(*xp.add(k)), acc);
            }
            store_row16(out, b, n, r0, acc);
            b += 1;
        }
    }
}

// ============================================================================
// PORTABLE / AVX2 FALLBACKS FOR PREPACKED16 (ensures Scalar & AVX2 parity!)
// ============================================================================

/// RSI-K02: AVX2 fallback for P16 Q4. Each dword lane represents one
/// output row. Pairwise u4 * i8 products fit i16 (absolute bound 3840),
/// so maddubs saturation is unreachable. Integer accumulation and the
/// scalar per-block floating-point scaling match the original fallback.
#[cfg(feature = "rsi-q4-p16-avx2")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q4_p16_avx2(
    qs: &[Aligned64],
    d_f16: &[u16],
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_blocks = k_pad / 64;
    let nibble_mask = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        for b in 0..batch {
            let mut acc = [0.0f32; 16];
            let qxb = qx.add(b * k_pad);
            for kb in 0..k_blocks {
                let tile_idx = rt * k_blocks + kb;
                let base_line = tile_idx * 8;
                let base_s = tile_idx * 16;
                let mut sums = [_mm256_setzero_si256(); 2];
                for c in 0..8 {
                    let line = qs[base_line + c].0.as_ptr();
                    let x = qxb.add(kb * 64 + c * 8);
                    let x_lo = _mm256_set1_epi32(std::ptr::read_unaligned(x as *const i32));
                    let x_hi = _mm256_set1_epi32(std::ptr::read_unaligned(x.add(4) as *const i32));
                    for lane in 0..2 {
                        let p = _mm256_load_si256(line.add(lane * 32) as *const __m256i);
                        let lo = _mm256_and_si256(p, nibble_mask);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), nibble_mask);
                        let low_pairs = _mm256_maddubs_epi16(lo, x_lo);
                        let high_pairs = _mm256_maddubs_epi16(hi, x_hi);
                        sums[lane] = _mm256_add_epi32(
                            sums[lane],
                            _mm256_add_epi32(
                                _mm256_madd_epi16(low_pairs, ones),
                                _mm256_madd_epi16(high_pairs, ones),
                            ),
                        );
                    }
                }
                let mut isum = [0i32; 16];
                _mm256_storeu_si256(isum.as_mut_ptr() as *mut __m256i, sums[0]);
                _mm256_storeu_si256(isum.as_mut_ptr().add(8) as *mut __m256i, sums[1]);
                let sxv = *sx.add(b * k_blocks + kb);
                let bxv = *bx.add(b * k_blocks + kb);
                for rr in 0..16 {
                    let d = f16_to_f32(d_f16[base_s + rr]);
                    acc[rr] += d * ((isum[rr] as f32) * sxv + bxv);
                }
            }
            for rr in 0..16 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = acc[rr];
                }
            }
        }
    }
}

pub unsafe fn gemm_q4_p16_scalar(
    qs: &[Aligned64],
    d_f16: &[u16],
    qx: *const i8,
    sx: *const f32,
    bx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_blocks = k_pad / 64;
    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        for b in 0..batch {
            let mut acc = [0.0f32; 16];
            let qxb = qx.add(b * k_pad);
            for kb in 0..k_blocks {
                let tile_idx = rt * k_blocks + kb;
                let base_line = tile_idx * 8;
                let base_s = tile_idx * 16;
                let sxv = *sx.add(b * k_blocks + kb);
                let bxv = *bx.add(b * k_blocks + kb);
                let mut isum = [0i32; 16];
                for c in 0..8 {
                    let line = &qs[base_line + c].0;
                    let k_lo = kb * 64 + c * 8;
                    let k_hi = k_lo + 4;
                    for rr in 0..16 {
                        let mut s = 0i32;
                        for j in 0..4 {
                            let byte = line[rr * 4 + j];
                            let lo = (byte & 0x0F) as i32;
                            let hi = ((byte >> 4) & 0x0F) as i32;
                            s += lo * (*qxb.add(k_lo + j) as i32) + hi * (*qxb.add(k_hi + j) as i32);
                        }
                        isum[rr] += s;
                    }
                }
                for rr in 0..16 {
                    let d = f16_to_f32(d_f16[base_s + rr]);
                    acc[rr] += d * ((isum[rr] as f32) * sxv + bxv);
                }
            }
            for rr in 0..16 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = acc[rr];
                }
            }
        }
    }
}

pub unsafe fn gemm_q8_p16_scalar(
    qs: &[Aligned64],
    d: &[f32],
    bias_w: &[f32],
    ux: *const u8,
    sx: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_blocks = k_pad / 64;
    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        for b in 0..batch {
            let mut acc = [0.0f32; 16];
            let uxb = ux.add(b * k_pad);
            for kb in 0..k_blocks {
                let tile_idx = rt * k_blocks + kb;
                let base_line = tile_idx * 16;
                let base_s = tile_idx * 16;
                let sxv = *sx.add(b * k_blocks + kb);
                let mut isum = [0i32; 16];
                for c in 0..16 {
                    let line = &qs[base_line + c].0;
                    let k0 = kb * 64 + c * 4;
                    for rr in 0..16 {
                        let mut s = 0i32;
                        for j in 0..4 {
                            s += (*uxb.add(k0 + j) as i32) * (line[rr * 4 + j] as i8 as i32);
                        }
                        isum[rr] += s;
                    }
                }
                for rr in 0..16 {
                    acc[rr] += (isum[rr] as f32) * d[base_s + rr] * sxv + bias_w[base_s + rr] * sxv;
                }
            }
            for rr in 0..16 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = acc[rr];
                }
            }
        }
    }
}

pub unsafe fn gemm_bf16_p16_scalar(
    w: &[Aligned64],
    x: *const u16,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    let k_pairs = k_pad / 2;
    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        for b in 0..batch {
            let mut acc = [0.0f32; 16];
            let xb = x.add(b * k_pad);
            for c in 0..k_pairs {
                let xa = bf16_to_f32(*xb.add(c * 2));
                let xb2 = bf16_to_f32(*xb.add(c * 2 + 1));
                let line = w[rt * k_pairs + c].0.as_ptr() as *const u16;
                for rr in 0..16 {
                    acc[rr] += bf16_to_f32(*line.add(rr * 2)) * xa
                        + bf16_to_f32(*line.add(rr * 2 + 1)) * xb2;
                }
            }
            for rr in 0..16 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = acc[rr];
                }
            }
        }
    }
}

pub unsafe fn gemm_fp32_p16_scalar(
    w: &[Aligned64],
    x: *const f32,
    out: *mut f32,
    batch: usize,
    n: usize,
    k_pad: usize,
    rt_start: usize,
    rt_end: usize,
) {
    for rt in rt_start..rt_end {
        let r0 = rt * 16;
        for b in 0..batch {
            let mut acc = [0.0f32; 16];
            let xb = x.add(b * k_pad);
            for k in 0..k_pad {
                let xv = *xb.add(k);
                let line = w[rt * k_pad + k].0.as_ptr() as *const f32;
                for rr in 0..16 {
                    acc[rr] += *line.add(rr) * xv;
                }
            }
            for rr in 0..16 {
                if r0 + rr < n {
                    *out.add(b * n + r0 + rr) = acc[rr];
                }
            }
        }
    }
}


#[cfg(all(test, feature = "rsi-q4-p16-avx2"))]
mod rsi_k02_tests {
    use super::{gemm_q4_p16_avx2, gemm_q4_p16_scalar, Aligned64};

    #[test]
    fn rsi_k02_matches_scalar_p16() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [1usize, 16, 29, 32, 47] {
            let tiles = (n + 15) / 16;
            for k_pad in [64usize, 128, 256] {
                let blocks = k_pad / 64;
                let mut qs = vec![Aligned64::zeroed(); tiles * blocks * 8];
                for (i, line) in qs.iter_mut().enumerate() {
                    for (j, byte) in line.0.iter_mut().enumerate() {
                        *byte = ((i * 47 + j * 29 + 255) % 256) as u8;
                    }
                }
                let d: Vec<u16> = (0..tiles * blocks * 16)
                    .map(|i| [0x3c00, 0x3800, 0x3555, 0x0000, 0xbc00][i % 5])
                    .collect();
                for batch in [1usize, 2, 3, 9] {
                    let qx: Vec<i8> = (0..batch * k_pad)
                        .map(|i| ((i * 73 + 128) % 256) as u8 as i8)
                        .collect();
                    let sx: Vec<f32> = (0..batch * blocks).map(|i| (i + 1) as f32 * 0.003).collect();
                    let bx: Vec<f32> = (0..batch * blocks).map(|i| (i as f32 - 3.0) * 0.23).collect();
                    for start in [0, tiles - 1] {
                        let mut expected = vec![12345.0f32; batch * n + 5];
                        let mut actual = expected.clone();
                        unsafe {
                            gemm_q4_p16_scalar(
                                &qs, &d, qx.as_ptr(), sx.as_ptr(), bx.as_ptr(),
                                expected.as_mut_ptr(), batch, n, k_pad, start, tiles,
                            );
                            gemm_q4_p16_avx2(
                                &qs, &d, qx.as_ptr(), sx.as_ptr(), bx.as_ptr(),
                                actual.as_mut_ptr(), batch, n, k_pad, start, tiles,
                            );
                        }
                        assert_eq!(
                            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "n={n}, k={k_pad}, batch={batch}, start={start}",
                        );
                    }
                }
            }
        }
    }
}


#[cfg(test)]
mod rsi_k03_tests {
    use super::{gemm_q4_p16_vnni_impl, Aligned64};

    #[test]
    fn rsi_k03_split_dot_matches_original() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c"))
        {
            eprintln!("K03 VNNI execution unavailable on this host");
            return;
        }
        // Tile pair, tail tile, partial output row and nonzero tile start.
        for n in [1usize, 16, 29, 32, 47, 64, 79] {
            let tiles = (n + 15) / 16;
            for k in [64usize, 128, 256, 2048] {
                let blocks = k / 64;
                let mut qs = vec![Aligned64::zeroed(); tiles * blocks * 8];
                for (i, line) in qs.iter_mut().enumerate() {
                    for (j, byte) in line.0.iter_mut().enumerate() {
                        *byte = ((i * 47 + j * 29 + 255) % 256) as u8;
                    }
                }
                let d: Vec<u16> = (0..tiles * blocks * 16)
                    .map(|i| [0x3c00, 0x3800, 0x3555, 0x0000, 0xbc00][i % 5])
                    .collect();
                for batch in [1usize, 3, 8] {
                    // i32 backing storage meets the original kernel's alignment requirement.
                    let qx: Vec<i32> = (0..batch * k / 4)
                        .map(|i| i32::from_le_bytes(std::array::from_fn(|j| ((i * 4 + j) * 73 + 128) as u8)))
                        .collect();
                    let sx: Vec<f32> = (0..batch * blocks).map(|i| (i + 1) as f32 * 0.003).collect();
                    let bx: Vec<f32> = (0..batch * blocks).map(|i| (i as f32 - 3.0) * 0.23).collect();
                    for start in [0, tiles - 1] {
                        let mut expected = vec![12345.0f32; batch * n + 5];
                        let mut actual = expected.clone();
                        unsafe {
                            gemm_q4_p16_vnni_impl::<false>(
                                &qs, &d, qx.as_ptr().cast(), sx.as_ptr(), bx.as_ptr(),
                                expected.as_mut_ptr(), batch, n, k, start, tiles,
                            );
                            gemm_q4_p16_vnni_impl::<true>(
                                &qs, &d, qx.as_ptr().cast(), sx.as_ptr(), bx.as_ptr(),
                                actual.as_mut_ptr(), batch, n, k, start, tiles,
                            );
                        }
                        assert_eq!(
                            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "n={n}, k={k}, batch={batch}, start={start}",
                        );
                    }
                }
            }
        }
        eprintln!("K03 VNNI split-dot execution checked");
    }
}
