//! Quantized & prepacked matrix storage formats for CPU inference.
//!
//! Supported weight dtypes:
//! - FP32: 4.0000 B/weight (row-major or NR=4 prepacked cache-line tiles)
//! - BF16: 2.0000 B/weight (native AVX-512 `vdpbf16ps` ready)
//! - Q8_0: 1.1250 B/weight (group-64 symmetric i8 + precomputed -128*sum_qw*d bias)
//! - Q4_0: 0.5625 B/weight (group-64 symmetric 4-bit nibbles, 7.11x smaller than FP32)
//!
//! Group-64 aligns 1:1 with a single 512-bit AVX-512 VNNI ZMM register (`64` bytes),
//! enabling a single broadcast scale multiply per 64 MACs with zero register spilling!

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
}

impl PackMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::RowMajor,
            _ => Self::Prepacked4,
        }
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

/// Group-64 symmetric Q8_0 block (72 bytes = 1.125 B/weight, 3.56x smaller than FP32).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct BlockQ8x64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub bias_w: f32, // = -128.0 * sum(qs) * d
}

/// Group-64 symmetric Q4_0 block (36 bytes = 0.5625 B/weight, 7.11x smaller than FP32).
/// Byte `i` in `0..32` holds low nibble `q_w[i] + 8` and high nibble `q_w[i+32] + 8`.
#[repr(C, align(4))]
#[derive(Clone, Copy)]
pub struct BlockQ4x64 {
    pub qs: [u8; 32],
    pub d: f32,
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

    pub fn quantize(&mut self, x: &[f32], batch: usize, k: usize) {
        let k_pad = pad_up(k, 64);
        let k_blocks = k_pad / 64;
        self.k_pad = k_pad;
        self.ux.resize(batch * k_pad, 128);
        self.sx.resize(batch * k_blocks, 0.0);

        for b in 0..batch {
            let x_row = &x[b * k..(b + 1) * k];
            let ux_row = &mut self.ux[b * k_pad..(b + 1) * k_pad];
            let sx_row = &mut self.sx[b * k_blocks..(b + 1) * k_blocks];
            for kb in 0..k_blocks {
                let base = kb * 64;
                let end = (base + 64).min(k);
                let mut amax = 0.0f32;
                for idx in base..end {
                    let a = x_row[idx].abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let scale = amax / 127.0;
                sx_row[kb] = scale;
                if scale > 0.0 {
                    let inv = 1.0 / scale;
                    for j in 0..(end - base) {
                        let q = (x_row[base + j] * inv).round().clamp(-127.0, 127.0) as i32;
                        ux_row[base + j] = (q + 128) as u8;
                    }
                    for j in (end - base)..64 {
                        ux_row[base + j] = 128;
                    }
                } else {
                    ux_row[base..base + 64].fill(128);
                }
            }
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

    pub fn quantize(&mut self, x: &[f32], batch: usize, k: usize) {
        let k_pad = pad_up(k, 64);
        let k_blocks = k_pad / 64;
        self.k_pad = k_pad;
        self.qx.resize(batch * k_pad, 0);
        self.sx.resize(batch * k_blocks, 0.0);
        self.bias_x.resize(batch * k_blocks, 0.0);

        for b in 0..batch {
            let x_row = &x[b * k..(b + 1) * k];
            let qx_row = &mut self.qx[b * k_pad..(b + 1) * k_pad];
            let sx_row = &mut self.sx[b * k_blocks..(b + 1) * k_blocks];
            let bx_row = &mut self.bias_x[b * k_blocks..(b + 1) * k_blocks];
            for kb in 0..k_blocks {
                let base = kb * 64;
                let end = (base + 64).min(k);
                let mut amax = 0.0f32;
                for idx in base..end {
                    let a = x_row[idx].abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let scale = amax / 127.0;
                sx_row[kb] = scale;
                if scale > 0.0 {
                    let inv = 1.0 / scale;
                    let mut sum_q = 0i32;
                    for j in 0..(end - base) {
                        let q = (x_row[base + j] * inv).round().clamp(-127.0, 127.0) as i32;
                        qx_row[base + j] = q as i8;
                        sum_q += q;
                    }
                    for j in (end - base)..64 {
                        qx_row[base + j] = 0;
                    }
                    bx_row[kb] = -8.0 * scale * (sum_q as f32);
                } else {
                    qx_row[base..base + 64].fill(0);
                    bx_row[kb] = 0.0;
                }
            }
        }
    }
}

pub enum PackedData {
    Fp32(Vec<f32>),
    Bf16(Vec<u16>),
    Q8(Vec<BlockQ8x64>),
    Q4(Vec<BlockQ4x64>),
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
        let n_pad = pad_up(out_features, 4);
        let k_pad = pad_up(in_features, 64);
        let k_blocks = k_pad / 64;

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
                    PackMode::Prepacked4 => {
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
                    PackMode::Prepacked4 => {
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
                    PackMode::Prepacked4 => {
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
                    PackMode::Prepacked4 => {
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
