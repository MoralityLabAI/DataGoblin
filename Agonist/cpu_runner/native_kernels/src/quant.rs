//! Quantized & prepacked matrix storage formats for CPU inference (CPU-LOOP-03).
//!
//! Supported weight dtypes:
//! - FP32: 4.0000 B/weight
//! - BF16: 2.0000 B/weight (native AVX-512 `vdpbf16ps` ready)
//! - Q8_0: 1.1250 B/weight (group-64 symmetric i8 + precomputed -128*sum_qw*d bias)
//! - Q4_0: 0.53125 B/weight in Prepacked16 (`f16` scales, 7.53x smaller than FP32!) or
//!         0.5625 B/weight in RowMajor/Prepacked4 (`f32` scales)
//!
//! Supported layouts (`PackMode`):
//! - RowMajor (0): standard row-major
//! - Prepacked4 (1): 4-row K-interleaved tiles (CPU-LOOP-01/02 reference layout)
//! - Prepacked16 (2): 16-row K4-interleaved 64-byte-aligned SOA tiles (CPU-LOOP-03 fast path)
//!   Each ZMM lane holds one distinct output row (`16` rows per ZMM), eliminating horizontal
//!   reductions (`hsum_m512`), cross-lane shuffles, and cache-line splits, and enabling
//!   `8x16` register-blocked batched GEMM with single-pass DRAM weight reads!

use std::arch::x86_64::*;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Fp32 = 0,
    Bf16 = 1,
    Q8 = 2,
    Q4 = 3,
}

impl DType {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Fp32),
            1 => Some(Self::Bf16),
            2 => Some(Self::Q8),
            3 => Some(Self::Q4),
            _ => None,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackMode {
    RowMajor = 0,
    Prepacked4 = 1,
    Prepacked16 = 2,
}

impl PackMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::RowMajor,
            1 => Self::Prepacked4,
            _ => Self::Prepacked16,
        }
    }
}

/// 64-byte cache-line aligned storage unit guaranteeing 100% aligned 512-bit SIMD loads.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Aligned64(pub [u8; 64]);

impl Aligned64 {
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self([0u8; 64])
    }
}

#[inline(always)]
pub fn pad_up(x: usize, align: usize) -> usize {
    (x + align - 1) / align * align
}

#[inline(always)]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Exact portable IEEE-754 f32 -> f16 (round-to-nearest-even) for weight scales.
#[inline(always)]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow -> Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // underflow -> 0
        }
        let m = (mant | 0x80_0000) >> (14 - new_exp);
        return sign | ((m + 1) >> 1) as u16;
    }
    let round_bit = 0x1000u32;
    let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
    if rounded >= 0x80_0000 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// Exact portable IEEE-754 f16 -> f32.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Group-64 symmetric Q8_0 block (72 bytes = 1.125 B/weight, RowMajor/Prepacked4).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct BlockQ8x64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub bias_w: f32, // = -128.0 * sum(qs) * d
}

/// Group-64 symmetric Q4_0 block (36 bytes = 0.5625 B/weight, RowMajor/Prepacked4).
/// Byte `i` in `0..32` holds low nibble `q_w[i] + 8` and high nibble `q_w[i+32] + 8`.
#[repr(C, align(4))]
#[derive(Clone, Copy)]
pub struct BlockQ4x64 {
    pub qs: [u8; 32],
    pub d: f32,
}

// ============================================================================
// FAST AVX-512 / SCALAR ACTIVATION QUANTIZATION
// ============================================================================

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn quantize_row_q4_avx512(
    x_row: *const f32,
    k: usize,
    k_blocks: usize,
    qx_row: *mut i8,
    sx_row: *mut f32,
    bx_row: *mut f32,
) {
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let full_blocks = k / 64;

    for kb in 0..full_blocks {
        let base = kb * 64;
        let xp = x_row.add(base);
        let v0 = _mm512_loadu_ps(xp);
        let v1 = _mm512_loadu_ps(xp.add(16));
        let v2 = _mm512_loadu_ps(xp.add(32));
        let v3 = _mm512_loadu_ps(xp.add(48));

        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(a0, a1), _mm512_max_ps(a2, a3)));

        let scale = amax * (1.0f32 / 127.0);
        *sx_row.add(kb) = scale;
        let qp = qx_row.add(base);
        if scale > 0.0 {
            let inv = _mm512_set1_ps(127.0f32 / amax);
            let i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv), vmin), vmax));
            let i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv), vmin), vmax));
            let i2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v2, inv), vmin), vmax));
            let i3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v3, inv), vmin), vmax));

            _mm_storeu_si128(qp as *mut __m128i, _mm512_cvtepi32_epi8(i0));
            _mm_storeu_si128(qp.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(i1));
            _mm_storeu_si128(qp.add(32) as *mut __m128i, _mm512_cvtepi32_epi8(i2));
            _mm_storeu_si128(qp.add(48) as *mut __m128i, _mm512_cvtepi32_epi8(i3));

            let sum_v = _mm512_add_epi32(_mm512_add_epi32(i0, i1), _mm512_add_epi32(i2, i3));
            let sum_q = _mm512_reduce_add_epi32(sum_v);
            *bx_row.add(kb) = -8.0 * scale * (sum_q as f32);
        } else {
            _mm512_storeu_si512(qp as *mut __m512i, _mm512_setzero_si512());
            *bx_row.add(kb) = 0.0;
        }
    }

    // Tail block if k is not a multiple of 64
    for kb in full_blocks..k_blocks {
        let base = kb * 64;
        let end = (base + 64).min(k);
        let mut amax = 0.0f32;
        for idx in base..end {
            let a = (*x_row.add(idx)).abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        *sx_row.add(kb) = scale;
        if scale > 0.0 {
            let inv = 1.0 / scale;
            let mut sum_q = 0i32;
            for j in 0..(end - base) {
                let q = (*x_row.add(base + j) * inv).round().clamp(-127.0, 127.0) as i32;
                *qx_row.add(base + j) = q as i8;
                sum_q += q;
            }
            for j in (end - base)..64 {
                *qx_row.add(base + j) = 0;
            }
            *bx_row.add(kb) = -8.0 * scale * (sum_q as f32);
        } else {
            for j in 0..64 {
                *qx_row.add(base + j) = 0;
            }
            *bx_row.add(kb) = 0.0;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn quantize_row_q8_avx512(
    x_row: *const f32,
    k: usize,
    k_blocks: usize,
    ux_row: *mut u8,
    sx_row: *mut f32,
) {
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let add128 = _mm512_set1_epi32(128);
    let fill128 = _mm512_set1_epi8(128u8 as i8);
    let full_blocks = k / 64;

    for kb in 0..full_blocks {
        let base = kb * 64;
        let xp = x_row.add(base);
        let v0 = _mm512_loadu_ps(xp);
        let v1 = _mm512_loadu_ps(xp.add(16));
        let v2 = _mm512_loadu_ps(xp.add(32));
        let v3 = _mm512_loadu_ps(xp.add(48));

        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(a0, a1), _mm512_max_ps(a2, a3)));

        let scale = amax * (1.0f32 / 127.0);
        *sx_row.add(kb) = scale;
        let up = ux_row.add(base);
        if scale > 0.0 {
            let inv = _mm512_set1_ps(127.0f32 / amax);
            let i0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv), vmin), vmax)), add128);
            let i1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv), vmin), vmax)), add128);
            let i2 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v2, inv), vmin), vmax)), add128);
            let i3 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v3, inv), vmin), vmax)), add128);

            _mm_storeu_si128(up as *mut __m128i, _mm512_cvtepi32_epi8(i0));
            _mm_storeu_si128(up.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(i1));
            _mm_storeu_si128(up.add(32) as *mut __m128i, _mm512_cvtepi32_epi8(i2));
            _mm_storeu_si128(up.add(48) as *mut __m128i, _mm512_cvtepi32_epi8(i3));
        } else {
            _mm512_storeu_si512(up as *mut __m512i, fill128);
        }
    }

    for kb in full_blocks..k_blocks {
        let base = kb * 64;
        let end = (base + 64).min(k);
        let mut amax = 0.0f32;
        for idx in base..end {
            let a = (*x_row.add(idx)).abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        *sx_row.add(kb) = scale;
        if scale > 0.0 {
            let inv = 1.0 / scale;
            for j in 0..(end - base) {
                let q = (*x_row.add(base + j) * inv).round().clamp(-127.0, 127.0) as i32;
                *ux_row.add(base + j) = (q + 128) as u8;
            }
            for j in (end - base)..64 {
                *ux_row.add(base + j) = 128;
            }
        } else {
            for j in 0..64 {
                *ux_row.add(base + j) = 128;
            }
        }
    }
}

/// Quantized activations for Q8_0 matmul (u8 shifted by +128, group-64).
pub struct ActQ8 {
    pub ux: Vec<u8>,  // [batch, k_pad]
    pub sx: Vec<f32>, // [batch, k_pad / 64]
    pub k_pad: usize,
}

impl ActQ8 {
    pub fn new() -> Self {
        Self {
            ux: Vec::new(),
            sx: Vec::new(),
            k_pad: 0,
        }
    }
}

/// Quantized activations for Q4_0 matmul (signed i8 + precomputed -8*sx*sum(qx), group-64).
pub struct ActQ4 {
    pub qx: Vec<i8>,      // [batch, k_pad]
    pub sx: Vec<f32>,     // [batch, k_pad / 64]
    pub bias_x: Vec<f32>, // [batch, k_pad / 64] = -8.0 * sx * sum(qx)
    pub k_pad: usize,
}

impl ActQ4 {
    pub fn new() -> Self {
        Self {
            qx: Vec::new(),
            sx: Vec::new(),
            bias_x: Vec::new(),
            k_pad: 0,
        }
    }
}

/// Fast row-level activation quantizers usable from parallel_for workers without aliasing `&mut`.
pub unsafe fn quantize_q4_row_raw(
    x_row: *const f32,
    k: usize,
    k_pad: usize,
    qx_row: *mut i8,
    sx_row: *mut f32,
    bx_row: *mut f32,
    use_avx512: bool,
) {
    let k_blocks = k_pad / 64;
    if use_avx512 {
        quantize_row_q4_avx512(x_row, k, k_blocks, qx_row, sx_row, bx_row);
    } else {
        for kb in 0..k_blocks {
            let base = kb * 64;
            let end = (base + 64).min(k);
            let mut amax = 0.0f32;
            for idx in base..end {
                let a = (*x_row.add(idx)).abs();
                if a > amax {
                    amax = a;
                }
            }
            let scale = amax / 127.0;
            *sx_row.add(kb) = scale;
            if scale > 0.0 {
                let inv = 1.0 / scale;
                let mut sum_q = 0i32;
                for j in 0..(end - base) {
                    let q = (*x_row.add(base + j) * inv).round().clamp(-127.0, 127.0) as i32;
                    *qx_row.add(base + j) = q as i8;
                    sum_q += q;
                }
                for j in (end - base)..64 {
                    *qx_row.add(base + j) = 0;
                }
                *bx_row.add(kb) = -8.0 * scale * (sum_q as f32);
            } else {
                for j in 0..64 {
                    *qx_row.add(base + j) = 0;
                }
                *bx_row.add(kb) = 0.0;
            }
        }
    }
}

pub unsafe fn quantize_q8_row_raw(
    x_row: *const f32,
    k: usize,
    k_pad: usize,
    ux_row: *mut u8,
    sx_row: *mut f32,
    use_avx512: bool,
) {
    let k_blocks = k_pad / 64;
    if use_avx512 {
        quantize_row_q8_avx512(x_row, k, k_blocks, ux_row, sx_row);
    } else {
        for kb in 0..k_blocks {
            let base = kb * 64;
            let end = (base + 64).min(k);
            let mut amax = 0.0f32;
            for idx in base..end {
                let a = (*x_row.add(idx)).abs();
                if a > amax {
                    amax = a;
                }
            }
            let scale = amax / 127.0;
            *sx_row.add(kb) = scale;
            if scale > 0.0 {
                let inv = 1.0 / scale;
                for j in 0..(end - base) {
                    let q = (*x_row.add(base + j) * inv).round().clamp(-127.0, 127.0) as i32;
                    *ux_row.add(base + j) = (q + 128) as u8;
                }
                for j in (end - base)..64 {
                    *ux_row.add(base + j) = 128;
                }
            } else {
                for j in 0..64 {
                    *ux_row.add(base + j) = 128;
                }
            }
        }
    }
}

// ============================================================================
// PACKED MATRIX STORAGE (RowMajor, Prepacked4, and 64B-aligned SOA Prepacked16)
// ============================================================================

pub enum PackedData {
    Fp32(Vec<f32>),
    Bf16(Vec<u16>),
    Q8(Vec<BlockQ8x64>),
    Q4(Vec<BlockQ4x64>),
    /// Prepacked16 FP32: `n_tiles * k_blocks * 64` cache lines (16 f32 rows per line).
    Fp32P16(Vec<Aligned64>),
    /// Prepacked16 BF16: `n_tiles * k_blocks * 32` cache lines (16 lanes x 2 bf16 weights/lane).
    Bf16P16(Vec<Aligned64>),
    /// Prepacked16 Q8_0: `qs` (`n_tiles * k_blocks * 16` lines, 16 lanes x 4 i8/lane),
    /// `d` (`n_tiles * k_blocks * 16` f32), `bias_w` (`n_tiles * k_blocks * 16` f32).
    Q8P16 {
        qs: Vec<Aligned64>,
        d: Vec<f32>,
        bias_w: Vec<f32>,
    },
    /// Prepacked16 Q4_0: `qs` (`n_tiles * k_blocks * 8` lines, 16 lanes x 4 lo/hi nibbles/lane),
    /// `d_f16` (`n_tiles * k_blocks * 16` IEEE-754 f16 scales -> 0.53125 B/weight!).
    Q4P16 {
        qs: Vec<Aligned64>,
        d_f16: Vec<u16>,
    },
}

pub struct PackedMatrix {
    pub out_features: usize,
    pub in_features: usize,
    pub n_pad: usize,
    pub k_pad: usize,
    pub dtype: DType,
    pub pack_mode: PackMode,
    pub data: PackedData,
}

impl PackedMatrix {
    pub fn byte_size(&self) -> usize {
        match &self.data {
            PackedData::Fp32(v) => v.len() * std::mem::size_of::<f32>(),
            PackedData::Bf16(v) => v.len() * std::mem::size_of::<u16>(),
            PackedData::Q8(v) => v.len() * std::mem::size_of::<BlockQ8x64>(),
            PackedData::Q4(v) => v.len() * std::mem::size_of::<BlockQ4x64>(),
            PackedData::Fp32P16(v) => v.len() * 64,
            PackedData::Bf16P16(v) => v.len() * 64,
            PackedData::Q8P16 { qs, d, bias_w } => qs.len() * 64 + (d.len() + bias_w.len()) * 4,
            PackedData::Q4P16 { qs, d_f16 } => qs.len() * 64 + d_f16.len() * 2,
        }
    }

    pub fn from_f32(
        w: &[f32],
        out_features: usize,
        in_features: usize,
        dtype: DType,
        pack_mode: PackMode,
    ) -> Self {
        assert_eq!(w.len(), out_features * in_features);
        let n_align = if pack_mode == PackMode::Prepacked16 { 16 } else { 4 };
        let n_pad = pad_up(out_features, n_align);
        let k_pad = pad_up(in_features, 64);
        let k_blocks = k_pad / 64;

        if pack_mode == PackMode::Prepacked16 {
            let n_tiles = n_pad / 16;
            let n_threads = if out_features * in_features >= 262_144 {
                std::thread::available_parallelism()
                    .map(|n| (n.get() / 2).clamp(1, 8))
                    .unwrap_or(1)
            } else {
                1
            };
            let data = match dtype {
                DType::Fp32 => {
                    let mut buf = vec![Aligned64::zeroed(); n_tiles * k_blocks * 64];
                    let buf_ptr = buf.as_mut_ptr() as usize;
                    let w_ptr = w.as_ptr() as usize;
                    let pack_range = |t0: usize, t1: usize| unsafe {
                        let bp = buf_ptr as *mut Aligned64;
                        let wp = w_ptr as *const f32;
                        for rt in t0..t1 {
                            for kb in 0..k_blocks {
                                let base_line = (rt * k_blocks + kb) * 64;
                                let k0 = kb * 64;
                                for rr in 0..16 {
                                    let r = rt * 16 + rr;
                                    if r >= out_features {
                                        continue;
                                    }
                                    let row = wp.add(r * in_features);
                                    let len = in_features.saturating_sub(k0).min(64);
                                    for j in 0..len {
                                        let line_f32 = (*bp.add(base_line + j)).0.as_mut_ptr() as *mut f32;
                                        *line_f32.add(rr) = *row.add(k0 + j);
                                    }
                                }
                            }
                        }
                    };
                    if n_threads <= 1 {
                        pack_range(0, n_tiles);
                    } else {
                        let chunk = (n_tiles + n_threads - 1) / n_threads;
                        std::thread::scope(|s| {
                            for tid in 0..n_threads {
                                let t0 = tid * chunk;
                                let t1 = (t0 + chunk).min(n_tiles);
                                if t0 < t1 {
                                    s.spawn(move || pack_range(t0, t1));
                                }
                            }
                        });
                    }
                    PackedData::Fp32P16(buf)
                }
                DType::Bf16 => {
                    let mut buf = vec![Aligned64::zeroed(); n_tiles * k_blocks * 32];
                    let buf_ptr = buf.as_mut_ptr() as usize;
                    let w_ptr = w.as_ptr() as usize;
                    let pack_range = |t0: usize, t1: usize| unsafe {
                        let bp = buf_ptr as *mut Aligned64;
                        let wp = w_ptr as *const f32;
                        for rt in t0..t1 {
                            for kb in 0..k_blocks {
                                let base_line = (rt * k_blocks + kb) * 32;
                                let k0 = kb * 64;
                                for rr in 0..16 {
                                    let r = rt * 16 + rr;
                                    if r >= out_features {
                                        continue;
                                    }
                                    let row = wp.add(r * in_features);
                                    for c in 0..32 {
                                        let k_a = k0 + c * 2;
                                        let k_b = k_a + 1;
                                        let a = if k_a < in_features { f32_to_bf16(*row.add(k_a)) } else { 0 };
                                        let b = if k_b < in_features { f32_to_bf16(*row.add(k_b)) } else { 0 };
                                        let line_u16 = (*bp.add(base_line + c)).0.as_mut_ptr() as *mut u16;
                                        *line_u16.add(rr * 2) = a;
                                        *line_u16.add(rr * 2 + 1) = b;
                                    }
                                }
                            }
                        }
                    };
                    if n_threads <= 1 {
                        pack_range(0, n_tiles);
                    } else {
                        let chunk = (n_tiles + n_threads - 1) / n_threads;
                        std::thread::scope(|s| {
                            for tid in 0..n_threads {
                                let t0 = tid * chunk;
                                let t1 = (t0 + chunk).min(n_tiles);
                                if t0 < t1 {
                                    s.spawn(move || pack_range(t0, t1));
                                }
                            }
                        });
                    }
                    PackedData::Bf16P16(buf)
                }
                DType::Q8 => {
                    let mut qs = vec![Aligned64::zeroed(); n_tiles * k_blocks * 16];
                    let mut d_vec = vec![0.0f32; n_tiles * k_blocks * 16];
                    let mut bw_vec = vec![0.0f32; n_tiles * k_blocks * 16];
                    let qs_ptr = qs.as_mut_ptr() as usize;
                    let d_ptr = d_vec.as_mut_ptr() as usize;
                    let bw_ptr = bw_vec.as_mut_ptr() as usize;
                    let w_ptr = w.as_ptr() as usize;
                    let pack_range = |t0: usize, t1: usize| unsafe {
                        let qp = qs_ptr as *mut Aligned64;
                        let dp = d_ptr as *mut f32;
                        let bwp = bw_ptr as *mut f32;
                        let wp = w_ptr as *const f32;
                        for rt in t0..t1 {
                            for kb in 0..k_blocks {
                                let tile_idx = rt * k_blocks + kb;
                                let base_line = tile_idx * 16;
                                let base_s = tile_idx * 16;
                                let k0 = kb * 64;
                                for rr in 0..16 {
                                    let r = rt * 16 + rr;
                                    if r >= out_features {
                                        continue;
                                    }
                                    let row = wp.add(r * in_features);
                                    let end = (k0 + 64).min(in_features);
                                    let mut amax = 0.0f32;
                                    for idx in k0..end {
                                        let a = (*row.add(idx)).abs();
                                        if a > amax {
                                            amax = a;
                                        }
                                    }
                                    let d = amax / 127.0;
                                    *dp.add(base_s + rr) = d;
                                    if d > 0.0 {
                                        let inv = 1.0 / d;
                                        let mut sum_q = 0i32;
                                        let mut qbuf = [0i8; 64];
                                        for j in 0..(end - k0) {
                                            let q = (*row.add(k0 + j) * inv).round().clamp(-127.0, 127.0) as i32;
                                            qbuf[j] = q as i8;
                                            sum_q += q;
                                        }
                                        *bwp.add(base_s + rr) = -128.0 * (sum_q as f32) * d;
                                        for c in 0..16 {
                                            let dst = (*qp.add(base_line + c)).0.as_mut_ptr().add(rr * 4);
                                            for j in 0..4 {
                                                *dst.add(j) = qbuf[c * 4 + j] as u8;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    };
                    if n_threads <= 1 {
                        pack_range(0, n_tiles);
                    } else {
                        let chunk = (n_tiles + n_threads - 1) / n_threads;
                        std::thread::scope(|s| {
                            for tid in 0..n_threads {
                                let t0 = tid * chunk;
                                let t1 = (t0 + chunk).min(n_tiles);
                                if t0 < t1 {
                                    s.spawn(move || pack_range(t0, t1));
                                }
                            }
                        });
                    }
                    PackedData::Q8P16 { qs, d: d_vec, bias_w: bw_vec }
                }
                DType::Q4 => {
                    let mut qs = vec![Aligned64([0x88u8; 64]); n_tiles * k_blocks * 8];
                    let mut d_f16 = vec![0u16; n_tiles * k_blocks * 16];
                    let qs_ptr = qs.as_mut_ptr() as usize;
                    let d_ptr = d_f16.as_mut_ptr() as usize;
                    let w_ptr = w.as_ptr() as usize;
                    let pack_range = |t0: usize, t1: usize| unsafe {
                        let qp = qs_ptr as *mut Aligned64;
                        let dp = d_ptr as *mut u16;
                        let wp = w_ptr as *const f32;
                        for rt in t0..t1 {
                            for kb in 0..k_blocks {
                                let tile_idx = rt * k_blocks + kb;
                                let base_line = tile_idx * 8;
                                let base_s = tile_idx * 16;
                                let k0 = kb * 64;
                                for rr in 0..16 {
                                    let r = rt * 16 + rr;
                                    if r >= out_features {
                                        continue;
                                    }
                                    let row = wp.add(r * in_features);
                                    let end = (k0 + 64).min(in_features);
                                    let mut amax = 0.0f32;
                                    for idx in k0..end {
                                        let a = (*row.add(idx)).abs();
                                        if a > amax {
                                            amax = a;
                                        }
                                    }
                                    let d = amax / 7.0;
                                    *dp.add(base_s + rr) = f32_to_f16(d);
                                    if d > 0.0 {
                                        let inv = 1.0 / d;
                                        let mut nibs = [8u8; 64];
                                        for j in 0..(end - k0) {
                                            let q = (*row.add(k0 + j) * inv).round().clamp(-8.0, 7.0) as i32;
                                            nibs[j] = (q + 8) as u8;
                                        }
                                        // 8 chunks of 8 K-elements: lo = c*8..c*8+4, hi = c*8+4..c*8+8
                                        for c in 0..8 {
                                            let dst = (*qp.add(base_line + c)).0.as_mut_ptr().add(rr * 4);
                                            for j in 0..4 {
                                                let lo = nibs[c * 8 + j] & 0x0F;
                                                let hi = nibs[c * 8 + 4 + j] & 0x0F;
                                                *dst.add(j) = lo | (hi << 4);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    };
                    if n_threads <= 1 {
                        pack_range(0, n_tiles);
                    } else {
                        let chunk = (n_tiles + n_threads - 1) / n_threads;
                        std::thread::scope(|s| {
                            for tid in 0..n_threads {
                                let t0 = tid * chunk;
                                let t1 = (t0 + chunk).min(n_tiles);
                                if t0 < t1 {
                                    s.spawn(move || pack_range(t0, t1));
                                }
                            }
                        });
                    }
                    PackedData::Q4P16 { qs, d_f16 }
                }
            };
            return Self {
                out_features,
                in_features,
                n_pad,
                k_pad,
                dtype,
                pack_mode,
                data,
            };
        }

        // Legacy RowMajor & Prepacked4 paths (100% preserved for regression & A/B benchmarking)
        let data = match dtype {
            DType::Fp32 => {
                let mut buf = vec![0.0f32; n_pad * k_pad];
                match pack_mode {
                    PackMode::RowMajor => {
                        for r in 0..out_features {
                            buf[r * k_pad..r * k_pad + in_features]
                                .copy_from_slice(&w[r * in_features..(r + 1) * in_features]);
                        }
                    }
                    PackMode::Prepacked4 | PackMode::Prepacked16 => {
                        for rb in 0..(n_pad / 4) {
                            for kb in 0..k_blocks {
                                let dst_tile = (rb * k_blocks + kb) * 256;
                                for rr in 0..4 {
                                    let r = rb * 4 + rr;
                                    if r < out_features {
                                        let k0 = kb * 64;
                                        let len = in_features.saturating_sub(k0).min(64);
                                        if len > 0 {
                                            buf[dst_tile + rr * 64..dst_tile + rr * 64 + len]
                                                .copy_from_slice(
                                                    &w[r * in_features + k0
                                                        ..r * in_features + k0 + len],
                                                );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                PackedData::Fp32(buf)
            }
            DType::Bf16 => {
                let mut buf = vec![0u16; n_pad * k_pad];
                match pack_mode {
                    PackMode::RowMajor => {
                        for r in 0..out_features {
                            let src = &w[r * in_features..(r + 1) * in_features];
                            let dst = &mut buf[r * k_pad..r * k_pad + in_features];
                            for j in 0..in_features {
                                dst[j] = f32_to_bf16(src[j]);
                            }
                        }
                    }
                    PackMode::Prepacked4 | PackMode::Prepacked16 => {
                        for rb in 0..(n_pad / 4) {
                            for kb in 0..k_blocks {
                                let dst_tile = (rb * k_blocks + kb) * 256;
                                for rr in 0..4 {
                                    let r = rb * 4 + rr;
                                    if r < out_features {
                                        let k0 = kb * 64;
                                        let len = in_features.saturating_sub(k0).min(64);
                                        for j in 0..len {
                                            buf[dst_tile + rr * 64 + j] =
                                                f32_to_bf16(w[r * in_features + k0 + j]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                PackedData::Bf16(buf)
            }
            DType::Q8 => {
                let zero_blk = BlockQ8x64 {
                    qs: [0i8; 64],
                    d: 0.0,
                    bias_w: 0.0,
                };
                let mut buf = vec![zero_blk; n_pad * k_blocks];
                let pack_blk = |r: usize, kb: usize| -> BlockQ8x64 {
                    if r >= out_features {
                        return zero_blk;
                    }
                    let mut blk = zero_blk;
                    let row = &w[r * in_features..(r + 1) * in_features];
                    let k0 = kb * 64;
                    let end = (k0 + 64).min(in_features);
                    let mut amax = 0.0f32;
                    for idx in k0..end {
                        let a = row[idx].abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let d = amax / 127.0;
                    blk.d = d;
                    if d > 0.0 {
                        let inv = 1.0 / d;
                        let mut sum_q = 0i32;
                        for j in 0..(end - k0) {
                            let q = (row[k0 + j] * inv).round().clamp(-127.0, 127.0) as i32;
                            blk.qs[j] = q as i8;
                            sum_q += q;
                        }
                        blk.bias_w = -128.0 * (sum_q as f32) * d;
                    }
                    blk
                };
                match pack_mode {
                    PackMode::RowMajor => {
                        for r in 0..n_pad {
                            for kb in 0..k_blocks {
                                buf[r * k_blocks + kb] = pack_blk(r, kb);
                            }
                        }
                    }
                    PackMode::Prepacked4 | PackMode::Prepacked16 => {
                        for rb in 0..(n_pad / 4) {
                            for kb in 0..k_blocks {
                                let dst = (rb * k_blocks + kb) * 4;
                                for rr in 0..4 {
                                    buf[dst + rr] = pack_blk(rb * 4 + rr, kb);
                                }
                            }
                        }
                    }
                }
                PackedData::Q8(buf)
            }
            DType::Q4 => {
                let zero_blk = BlockQ4x64 {
                    qs: [0x88u8; 32],
                    d: 0.0,
                };
                let mut buf = vec![zero_blk; n_pad * k_blocks];
                let pack_blk = |r: usize, kb: usize| -> BlockQ4x64 {
                    if r >= out_features {
                        return zero_blk;
                    }
                    let mut blk = zero_blk;
                    let row = &w[r * in_features..(r + 1) * in_features];
                    let k0 = kb * 64;
                    let end = (k0 + 64).min(in_features);
                    let mut amax = 0.0f32;
                    for idx in k0..end {
                        let a = row[idx].abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let d = amax / 7.0;
                    blk.d = d;
                    if d > 0.0 {
                        let inv = 1.0 / d;
                        let mut nibs = [8u8; 64];
                        for j in 0..(end - k0) {
                            let q = (row[k0 + j] * inv).round().clamp(-8.0, 7.0) as i32;
                            nibs[j] = (q + 8) as u8;
                        }
                        for j in 0..32 {
                            blk.qs[j] = (nibs[j] & 0x0F) | ((nibs[j + 32] & 0x0F) << 4);
                        }
                    }
                    blk
                };
                match pack_mode {
                    PackMode::RowMajor => {
                        for r in 0..n_pad {
                            for kb in 0..k_blocks {
                                buf[r * k_blocks + kb] = pack_blk(r, kb);
                            }
                        }
                    }
                    PackMode::Prepacked4 | PackMode::Prepacked16 => {
                        for rb in 0..(n_pad / 4) {
                            for kb in 0..k_blocks {
                                let dst = (rb * k_blocks + kb) * 4;
                                for rr in 0..4 {
                                    buf[dst + rr] = pack_blk(rb * 4 + rr, kb);
                                }
                            }
                        }
                    }
                }
                PackedData::Q4(buf)
            }
        };

        Self {
            out_features,
            in_features,
            n_pad,
            k_pad,
            dtype,
            pack_mode,
            data,
        }
    }
}
