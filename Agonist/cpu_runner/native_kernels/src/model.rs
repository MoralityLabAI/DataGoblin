//! Native CPU Looped Transformer Model & Session Runtime (CPU-LOOP-02).
//!
//! Features:
//! - Shared physical weight arena across arbitrary logical recurrence schedules
//! - Fused QKV and fused Gate+Up prepacked matrices (cuts barriers per block 7 -> 4)
//! - Dense OR BPD/SVD low-rank factored linear layers (`W ≈ U @ V^T`)
//! - FP32, BF16, and Q8 KV-cache storage with explicit per-visit validity masks
//! - Sound adaptive recurrence KV semantics:
//!     0 = Fixed (exact fixed depth per sequence)
//!     1 = Monotonic (exact monotonically nonincreasing per-token depth; zero stale KV)
//!     2 = Masked (explicit validity mask excludes skipped historical KV positions)
//!     3 = Replay (exact backfill of missing historical KV states when depth increases)
//! - CCX-partitioned execution (independent CCX0 Zen 5 + CCX1 Zen 5c pools)
//! - Explicit per-step forced-visit override for adversarial shallow/deep tests.

#![allow(dead_code)]

use crate::kernels::{
    axpy_f32, dot_f32, matmul_linear, residual_add_inplace, rmsnorm_batch,
    rope_apply_interleaved, silu_mul_fused, CpuCaps, IsaMode, LinearScratch,
};
use crate::kernels_p16::{
    axpy4_bf16_avx512, axpy4_f32_avx512, axpy4_q8_avx512, dot4_bf16_avx512, dot4_f32_avx512,
    dot4_q8_avx512, softmax_inplace_avx512,
};
use crate::pool::WorkerPool;
use crate::quant::{bf16_to_f32, f32_to_bf16, DType, PackMode, PackedMatrix};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDType {
    Fp32 = 0,
    Bf16 = 1,
    Q8 = 2,
}

impl KvDType {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Bf16,
            2 => Self::Q8,
            _ => Self::Fp32,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveKvMode {
    Fixed = 0,
    Monotonic = 1,
    Masked = 2,
    Replay = 3,
}

impl AdaptiveKvMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Monotonic,
            2 => Self::Masked,
            3 => Self::Replay,
            _ => Self::Fixed,
        }
    }
}

pub enum LinearOp {
    Dense(PackedMatrix),
    Factored {
        v: PackedMatrix,
        u: PackedMatrix,
        rank: usize,
    },
}

impl LinearOp {
    pub fn byte_size(&self) -> usize {
        match self {
            LinearOp::Dense(m) => m.byte_size(),
            LinearOp::Factored { v, u, .. } => v.byte_size() + u.byte_size(),
        }
    }

    pub fn forward(
        &self,
        pool: &WorkerPool,
        x: &[f32],
        batch: usize,
        out: &mut [f32],
        mid_buf: &mut Vec<f32>,
        scratch: &mut LinearScratch,
        isa: IsaMode,
        caps: CpuCaps,
    ) {
        match self {
            LinearOp::Dense(m) => matmul_linear(pool, m, x, batch, out, scratch, isa, caps),
            LinearOp::Factored { v, u, rank } => {
                mid_buf.resize(batch * *rank, 0.0);
                matmul_linear(pool, v, x, batch, mid_buf, scratch, isa, caps);
                matmul_linear(pool, u, mid_buf, batch, out, scratch, isa, caps);
            }
        }
    }
}

pub struct NativeBlock {
    pub ff_dim: usize,
    pub n1: Vec<f32>,
    pub n2: Vec<f32>,
    pub qkv: LinearOp,
    pub o: LinearOp,
    pub gate_up: LinearOp,
    pub down: LinearOp,
}

impl NativeBlock {
    pub fn weight_bytes(&self) -> usize {
        (self.n1.len() + self.n2.len()) * 4
            + self.qkv.byte_size()
            + self.o.byte_size()
            + self.gate_up.byte_size()
            + self.down.byte_size()
    }
}

pub struct NativeModel {
    pub width: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub eps: f32,
    pub dtype: DType,
    pub pack_mode: PackMode,
    pub embed_f32: Vec<f32>,
    pub lm_head: PackedMatrix,
    pub final_norm: Vec<f32>,
    pub blocks: Vec<NativeBlock>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

impl NativeModel {
    pub fn new(
        width: usize,
        vocab: usize,
        heads: usize,
        kv_heads: usize,
        context: usize,
        dtype: DType,
        pack_mode: PackMode,
        embed: &[f32],
        final_norm: &[f32],
    ) -> Self {
        let head_dim = width / heads;
        let half = head_dim / 2;
        let mut rope_cos = vec![0.0f32; context * half];
        let mut rope_sin = vec![0.0f32; context * half];
        for pos in 0..context {
            for p in 0..half {
                let freq = 10000.0f64.powf(-(2.0 * (p as f64)) / (head_dim as f64));
                let phase = (pos as f64) * freq;
                rope_cos[pos * half + p] = phase.cos() as f32;
                rope_sin[pos * half + p] = phase.sin() as f32;
            }
        }
        let lm_head = PackedMatrix::from_f32(embed, vocab, width, dtype, pack_mode);
        Self {
            width,
            vocab,
            heads,
            kv_heads,
            head_dim,
            context,
            eps: f32::EPSILON,
            dtype,
            pack_mode,
            embed_f32: embed.to_vec(),
            lm_head,
            final_norm: final_norm.to_vec(),
            blocks: Vec::new(),
            rope_cos,
            rope_sin,
        }
    }

    pub fn add_dense_block(
        &mut self,
        ff_dim: usize,
        n1: &[f32],
        n2: &[f32],
        wq: &[f32],
        wk: &[f32],
        wv: &[f32],
        wo: &[f32],
        wgate: &[f32],
        wup: &[f32],
        wdown: &[f32],
    ) {
        let d = self.width;
        let kv_dim = self.kv_heads * self.head_dim;
        let mut wqkv = Vec::with_capacity((d + 2 * kv_dim) * d);
        wqkv.extend_from_slice(wq);
        wqkv.extend_from_slice(wk);
        wqkv.extend_from_slice(wv);

        let mut wgu = Vec::with_capacity(2 * ff_dim * d);
        wgu.extend_from_slice(wgate);
        wgu.extend_from_slice(wup);

        let dt = self.dtype;
        let pm = self.pack_mode;
        self.blocks.push(NativeBlock {
            ff_dim,
            n1: n1.to_vec(),
            n2: n2.to_vec(),
            qkv: LinearOp::Dense(PackedMatrix::from_f32(&wqkv, d + 2 * kv_dim, d, dt, pm)),
            o: LinearOp::Dense(PackedMatrix::from_f32(wo, d, d, dt, pm)),
            gate_up: LinearOp::Dense(PackedMatrix::from_f32(&wgu, 2 * ff_dim, d, dt, pm)),
            down: LinearOp::Dense(PackedMatrix::from_f32(wdown, d, ff_dim, dt, pm)),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_factored_block(
        &mut self,
        ff_dim: usize,
        n1: &[f32],
        n2: &[f32],
        qkv_u: &[f32],
        qkv_v: &[f32],
        qkv_rank: usize,
        o_u: &[f32],
        o_v: &[f32],
        o_rank: usize,
        gu_u: &[f32],
        gu_v: &[f32],
        gu_rank: usize,
        down_u: &[f32],
        down_v: &[f32],
        down_rank: usize,
    ) {
        let d = self.width;
        let kv_dim = self.kv_heads * self.head_dim;
        let dt = self.dtype;
        let pm = self.pack_mode;
        self.blocks.push(NativeBlock {
            ff_dim,
            n1: n1.to_vec(),
            n2: n2.to_vec(),
            qkv: LinearOp::Factored {
                v: PackedMatrix::from_f32(qkv_v, qkv_rank, d, dt, pm),
                u: PackedMatrix::from_f32(qkv_u, d + 2 * kv_dim, qkv_rank, dt, pm),
                rank: qkv_rank,
            },
            o: LinearOp::Factored {
                v: PackedMatrix::from_f32(o_v, o_rank, d, dt, pm),
                u: PackedMatrix::from_f32(o_u, d, o_rank, dt, pm),
                rank: o_rank,
            },
            gate_up: LinearOp::Factored {
                v: PackedMatrix::from_f32(gu_v, gu_rank, d, dt, pm),
                u: PackedMatrix::from_f32(gu_u, 2 * ff_dim, gu_rank, dt, pm),
                rank: gu_rank,
            },
            down: LinearOp::Factored {
                v: PackedMatrix::from_f32(down_v, down_rank, ff_dim, dt, pm),
                u: PackedMatrix::from_f32(down_u, d, down_rank, dt, pm),
                rank: down_rank,
            },
        });
    }

    pub fn block_weight_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.weight_bytes()).sum()
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.block_weight_bytes()
            + self.lm_head.byte_size()
            + self.embed_f32.len() * 4
            + self.final_norm.len() * 4
    }
}

pub enum KvStorage {
    Fp32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    Bf16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Q8 {
        k_q: Vec<i8>,
        k_s: Vec<f32>,
        v_q: Vec<i8>,
        v_s: Vec<f32>,
    },
}

impl KvStorage {
    pub fn new(batch: usize, kv_heads: usize, capacity: usize, head_dim: usize, dtype: KvDType) -> Self {
        let total = batch * kv_heads * capacity * head_dim;
        let n_vecs = batch * kv_heads * capacity;
        match dtype {
            KvDType::Fp32 => Self::Fp32 {
                k: vec![0.0f32; total],
                v: vec![0.0f32; total],
            },
            KvDType::Bf16 => Self::Bf16 {
                k: vec![0u16; total],
                v: vec![0u16; total],
            },
            KvDType::Q8 => Self::Q8 {
                k_q: vec![0i8; total],
                k_s: vec![0.0f32; n_vecs],
                v_q: vec![0i8; total],
                v_s: vec![0.0f32; n_vecs],
            },
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Fp32 { k, v } => (k.len() + v.len()) * 4,
            Self::Bf16 { k, v } => (k.len() + v.len()) * 2,
            Self::Q8 { k_q, k_s, v_q, v_s } => k_q.len() + v_q.len() + (k_s.len() + v_s.len()) * 4,
        }
    }

    #[inline]
    pub fn store_token(
        &mut self,
        b: usize,
        kv_h: usize,
        pos: usize,
        kv_heads: usize,
        capacity: usize,
        head_dim: usize,
        k_src: &[f32],
        v_src: &[f32],
    ) {
        let vec_idx = (b * kv_heads + kv_h) * capacity + pos;
        let off = vec_idx * head_dim;
        match self {
            Self::Fp32 { k, v } => {
                k[off..off + head_dim].copy_from_slice(k_src);
                v[off..off + head_dim].copy_from_slice(v_src);
            }
            Self::Bf16 { k, v } => {
                for j in 0..head_dim {
                    k[off + j] = f32_to_bf16(k_src[j]);
                    v[off + j] = f32_to_bf16(v_src[j]);
                }
            }
            Self::Q8 { k_q, k_s, v_q, v_s } => {
                let mut ak = 0.0f32;
                let mut av = 0.0f32;
                for j in 0..head_dim {
                    ak = ak.max(k_src[j].abs());
                    av = av.max(v_src[j].abs());
                }
                let sk = ak / 127.0;
                let sv = av / 127.0;
                k_s[vec_idx] = sk;
                v_s[vec_idx] = sv;
                let ik = if sk > 0.0 { 1.0 / sk } else { 0.0 };
                let iv = if sv > 0.0 { 1.0 / sv } else { 0.0 };
                for j in 0..head_dim {
                    k_q[off + j] = (k_src[j] * ik).round().clamp(-127.0, 127.0) as i8;
                    v_q[off + j] = (v_src[j] * iv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }

    /// Compute GQA attention for one query head over `0..seq_len`, skipping any position `t`
    /// where `valid_mask` (if `Some`) has `valid_mask[t] == 0`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_head(
        &self,
        b: usize,
        kv_h: usize,
        seq_len: usize,
        kv_heads: usize,
        capacity: usize,
        head_dim: usize,
        q_vec: &[f32],
        inv_sqrt_d: f32,
        valid_mask: Option<&[u8]>,
        scores: &mut [f32],
        out: &mut [f32],
        tmp_f32: &mut [f32],
        caps: CpuCaps,
        isa: IsaMode,
    ) {
        let base_vec = (b * kv_heads + kv_h) * capacity;
        let mut max_s = f32::NEG_INFINITY;
        match self {
            Self::Fp32 { k, v } => {
                for t in 0..seq_len {
                    if let Some(m) = valid_mask {
                        if m[t] == 0 {
                            scores[t] = f32::NEG_INFINITY;
                            continue;
                        }
                    }
                    let off = (base_vec + t) * head_dim;
                    let s = dot_f32(q_vec, &k[off..off + head_dim], caps, isa) * inv_sqrt_d;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    if scores[t] == f32::NEG_INFINITY {
                        scores[t] = 0.0;
                    } else {
                        let e = (scores[t] - max_s).exp();
                        scores[t] = e;
                        sum_exp += e;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0f32 / sum_exp } else { 0.0 };
                for j in 0..head_dim {
                    out[j] = 0.0;
                }
                for t in 0..seq_len {
                    let p = scores[t] * inv_sum;
                    if p == 0.0 {
                        continue;
                    }
                    let off = (base_vec + t) * head_dim;
                    axpy_f32(out, &v[off..off + head_dim], p, caps, isa);
                }
            }
            Self::Bf16 { k, v } => {
                for t in 0..seq_len {
                    if let Some(m) = valid_mask {
                        if m[t] == 0 {
                            scores[t] = f32::NEG_INFINITY;
                            continue;
                        }
                    }
                    let off = (base_vec + t) * head_dim;
                    for j in 0..head_dim {
                        tmp_f32[j] = bf16_to_f32(k[off + j]);
                    }
                    let s = dot_f32(q_vec, &tmp_f32[..head_dim], caps, isa) * inv_sqrt_d;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    if scores[t] == f32::NEG_INFINITY {
                        scores[t] = 0.0;
                    } else {
                        let e = (scores[t] - max_s).exp();
                        scores[t] = e;
                        sum_exp += e;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0f32 / sum_exp } else { 0.0 };
                for j in 0..head_dim {
                    out[j] = 0.0;
                }
                for t in 0..seq_len {
                    let p = scores[t] * inv_sum;
                    if p == 0.0 {
                        continue;
                    }
                    let off = (base_vec + t) * head_dim;
                    for j in 0..head_dim {
                        tmp_f32[j] = bf16_to_f32(v[off + j]);
                    }
                    axpy_f32(out, &tmp_f32[..head_dim], p, caps, isa);
                }
            }
            Self::Q8 { k_q, k_s, v_q, v_s } => {
                for t in 0..seq_len {
                    if let Some(m) = valid_mask {
                        if m[t] == 0 {
                            scores[t] = f32::NEG_INFINITY;
                            continue;
                        }
                    }
                    let vidx = base_vec + t;
                    let off = vidx * head_dim;
                    let sk = k_s[vidx];
                    let mut s = 0.0f32;
                    for j in 0..head_dim {
                        s += q_vec[j] * (k_q[off + j] as f32);
                    }
                    s *= sk * inv_sqrt_d;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    if scores[t] == f32::NEG_INFINITY {
                        scores[t] = 0.0;
                    } else {
                        let e = (scores[t] - max_s).exp();
                        scores[t] = e;
                        sum_exp += e;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0f32 / sum_exp } else { 0.0 };
                for j in 0..head_dim {
                    out[j] = 0.0;
                }
                for t in 0..seq_len {
                    let w = scores[t] * inv_sum;
                    if w == 0.0 {
                        continue;
                    }
                    let vidx = base_vec + t;
                    let off = vidx * head_dim;
                    let p = w * v_s[vidx];
                    for j in 0..head_dim {
                        out[j] += p * (v_q[off + j] as f32);
                    }
                }
            }
        }
    }

    /// Zero-allocation 4-way GQA grouped AVX-512 attention: reads K[t] and V[t] ONCE for all
    /// 4 query heads sharing `kv_h` (4x lower KV-cache DRAM traffic + vectorized softmax!).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attend_group4_avx512(
        &self,
        b: usize,
        kv_h: usize,
        seq_len: usize,
        kv_heads: usize,
        capacity: usize,
        head_dim: usize,
        q_base: *const f32, // points to head0 = kv_h * 4; heads 0..3 are contiguous (4 * head_dim)
        inv_sqrt_d: f32,
        valid_mask: Option<&[u8]>,
        scores_base: *mut f32, // 4 * capacity contiguous scratch
        out_base: *mut f32,    // 4 * head_dim contiguous output
    ) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let base_vec = (b * kv_heads + kv_h) * capacity;
        let q0 = q_base;
        let q1 = q_base.add(head_dim);
        let q2 = q_base.add(2 * head_dim);
        let q3 = q_base.add(3 * head_dim);
        let s0 = scores_base;
        let s1 = scores_base.add(capacity);
        let s2 = scores_base.add(2 * capacity);
        let s3 = scores_base.add(3 * capacity);
        let o0 = out_base;
        let o1 = out_base.add(head_dim);
        let o2 = out_base.add(2 * head_dim);
        let o3 = out_base.add(3 * head_dim);
        std::ptr::write_bytes(out_base, 0, 4 * head_dim);

        let mut max_s = [f32::NEG_INFINITY; 4];
        match self {
            Self::Fp32 { k, v } => {
                let kp = k.as_ptr().add(base_vec * head_dim);
                let vp = v.as_ptr().add(base_vec * head_dim);
                for t in 0..seq_len {
                    if let Some(m) = valid_mask {
                        if *m.get_unchecked(t) == 0 {
                            *s0.add(t) = f32::NEG_INFINITY;
                            *s1.add(t) = f32::NEG_INFINITY;
                            *s2.add(t) = f32::NEG_INFINITY;
                            *s3.add(t) = f32::NEG_INFINITY;
                            continue;
                        }
                    }
                    if t + 4 < seq_len {
                        _mm_prefetch(kp.add((t + 4) * head_dim) as *const i8, _MM_HINT_T0);
                    }
                    let d4 = dot4_f32_avx512(q0, q1, q2, q3, kp.add(t * head_dim), head_dim);
                    let v0 = d4[0] * inv_sqrt_d;
                    let v1 = d4[1] * inv_sqrt_d;
                    let v2 = d4[2] * inv_sqrt_d;
                    let v3 = d4[3] * inv_sqrt_d;
                    *s0.add(t) = v0;
                    *s1.add(t) = v1;
                    *s2.add(t) = v2;
                    *s3.add(t) = v3;
                    if v0 > max_s[0] { max_s[0] = v0; }
                    if v1 > max_s[1] { max_s[1] = v1; }
                    if v2 > max_s[2] { max_s[2] = v2; }
                    if v3 > max_s[3] { max_s[3] = v3; }
                }
                softmax_inplace_avx512(s0, seq_len, max_s[0]);
                softmax_inplace_avx512(s1, seq_len, max_s[1]);
                softmax_inplace_avx512(s2, seq_len, max_s[2]);
                softmax_inplace_avx512(s3, seq_len, max_s[3]);
                for t in 0..seq_len {
                    let p = [*s0.add(t), *s1.add(t), *s2.add(t), *s3.add(t)];
                    if p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0 && p[3] == 0.0 {
                        continue;
                    }
                    if t + 4 < seq_len {
                        _mm_prefetch(vp.add((t + 4) * head_dim) as *const i8, _MM_HINT_T0);
                    }
                    axpy4_f32_avx512(o0, o1, o2, o3, vp.add(t * head_dim), p, head_dim);
                }
            }
            Self::Bf16 { k, v } => {
                let kp = k.as_ptr().add(base_vec * head_dim);
                let vp = v.as_ptr().add(base_vec * head_dim);
                for t in 0..seq_len {
                    if let Some(m) = valid_mask {
                        if *m.get_unchecked(t) == 0 {
                            *s0.add(t) = f32::NEG_INFINITY;
                            *s1.add(t) = f32::NEG_INFINITY;
                            *s2.add(t) = f32::NEG_INFINITY;
                            *s3.add(t) = f32::NEG_INFINITY;
                            continue;
                        }
                    }
                    let d4 = dot4_bf16_avx512(q0, q1, q2, q3, kp.add(t * head_dim), head_dim);
                    let v0 = d4[0] * inv_sqrt_d;
                    let v1 = d4[1] * inv_sqrt_d;
                    let v2 = d4[2] * inv_sqrt_d;
                    let v3 = d4[3] * inv_sqrt_d;
                    *s0.add(t) = v0;
                    *s1.add(t) = v1;
                    *s2.add(t) = v2;
                    *s3.add(t) = v3;
                    if v0 > max_s[0] { max_s[0] = v0; }
                    if v1 > max_s[1] { max_s[1] = v1; }
                    if v2 > max_s[2] { max_s[2] = v2; }
                    if v3 > max_s[3] { max_s[3] = v3; }
                }
                softmax_inplace_avx512(s0, seq_len, max_s[0]);
                softmax_inplace_avx512(s1, seq_len, max_s[1]);
                softmax_inplace_avx512(s2, seq_len, max_s[2]);
                softmax_inplace_avx512(s3, seq_len, max_s[3]);
                for t in 0..seq_len {
                    let p = [*s0.add(t), *s1.add(t), *s2.add(t), *s3.add(t)];
                    if p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0 && p[3] == 0.0 {
                        continue;
                    }
                    axpy4_bf16_avx512(o0, o1, o2, o3, vp.add(t * head_dim), p, head_dim);
                }
            }
            Self::Q8 { k_q, k_s, v_q, v_s } => {
                let kp = k_q.as_ptr().add(base_vec * head_dim);
                let vp = v_q.as_ptr().add(base_vec * head_dim);
                let ksp = k_s.as_ptr().add(base_vec);
                let vsp = v_s.as_ptr().add(base_vec);
                for t in 0..seq_len {
                    if let Some(m) = valid_mask {
                        if *m.get_unchecked(t) == 0 {
                            *s0.add(t) = f32::NEG_INFINITY;
                            *s1.add(t) = f32::NEG_INFINITY;
                            *s2.add(t) = f32::NEG_INFINITY;
                            *s3.add(t) = f32::NEG_INFINITY;
                            continue;
                        }
                    }
                    let sc = *ksp.add(t) * inv_sqrt_d;
                    let d4 = dot4_q8_avx512(q0, q1, q2, q3, kp.add(t * head_dim), head_dim);
                    let v0 = d4[0] * sc;
                    let v1 = d4[1] * sc;
                    let v2 = d4[2] * sc;
                    let v3 = d4[3] * sc;
                    *s0.add(t) = v0;
                    *s1.add(t) = v1;
                    *s2.add(t) = v2;
                    *s3.add(t) = v3;
                    if v0 > max_s[0] { max_s[0] = v0; }
                    if v1 > max_s[1] { max_s[1] = v1; }
                    if v2 > max_s[2] { max_s[2] = v2; }
                    if v3 > max_s[3] { max_s[3] = v3; }
                }
                softmax_inplace_avx512(s0, seq_len, max_s[0]);
                softmax_inplace_avx512(s1, seq_len, max_s[1]);
                softmax_inplace_avx512(s2, seq_len, max_s[2]);
                softmax_inplace_avx512(s3, seq_len, max_s[3]);
                for t in 0..seq_len {
                    let vs = *vsp.add(t);
                    let p = [*s0.add(t) * vs, *s1.add(t) * vs, *s2.add(t) * vs, *s3.add(t) * vs];
                    if p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0 && p[3] == 0.0 {
                        continue;
                    }
                    axpy4_q8_avx512(o0, o1, o2, o3, vp.add(t * head_dim), p, head_dim);
                }
            }
        }
    }
}

pub struct LaneScratch {
    pub x: Vec<f32>,
    pub prev_x: Vec<f32>,
    pub norm: Vec<f32>,
    pub qkv: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj: Vec<f32>,
    pub gu: Vec<f32>,
    pub silu: Vec<f32>,
    pub mid: Vec<f32>,
    pub scores: Vec<f32>,
    pub tmp_hd: Vec<f32>,
    pub lin: LinearScratch,
}

impl LaneScratch {
    pub fn new(
        max_rows: usize,
        width: usize,
        kv_dim: usize,
        max_ff: usize,
        capacity: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            x: vec![0.0; max_rows * width],
            prev_x: vec![0.0; max_rows * width],
            norm: vec![0.0; max_rows * width],
            qkv: vec![0.0; max_rows * (width + 2 * kv_dim)],
            attn_out: vec![0.0; max_rows * width],
            proj: vec![0.0; max_rows * width],
            gu: vec![0.0; max_rows * 2 * max_ff],
            silu: vec![0.0; max_rows * max_ff],
            mid: Vec::new(),
            scores: vec![0.0; capacity],
            tmp_hd: vec![0.0; head_dim],
            lin: LinearScratch::new(),
        }
    }
}

pub struct NativeSession {
    pub batch: usize,
    pub capacity: usize,
    pub length: usize,
    pub schedule: Vec<usize>,
    pub kv_dtype: KvDType,
    pub shared_kv_by_block: bool,
    pub adaptive_mode: AdaptiveKvMode,
    pub active_core_limit: usize,
    pub caches: Vec<KvStorage>,
    /// Explicit per-cache, per-position validity flags (`[n_caches][capacity]`).
    pub kv_valid: Vec<Vec<u8>>,
    /// Token history (`[batch][length]`) retained for exact Replay backfill when depth increases.
    pub token_history: Vec<Vec<i64>>,
    pub replay_count: usize,
    pub scratch: LaneScratch,
    pub scratch_ccx1: Option<LaneScratch>,
    pub last_executed_visits: usize,
}

impl NativeSession {
    pub fn new(
        model: &NativeModel,
        batch: usize,
        capacity: usize,
        schedule: &[usize],
        kv_dtype: KvDType,
        shared_kv_by_block: bool,
        adaptive_mode: AdaptiveKvMode,
    ) -> Self {
        let n_caches = if shared_kv_by_block {
            model.blocks.len()
        } else {
            schedule.len()
        };
        let caches = (0..n_caches)
            .map(|_| KvStorage::new(batch, model.kv_heads, capacity, model.head_dim, kv_dtype))
            .collect();
        let kv_valid = (0..n_caches).map(|_| vec![0u8; capacity]).collect();
        let token_history = (0..batch).map(|_| Vec::with_capacity(capacity)).collect();
        let max_ff = model.blocks.iter().map(|b| b.ff_dim).max().unwrap_or(model.width * 4);
        let kv_dim = model.kv_heads * model.head_dim;
        let scratch = LaneScratch::new(batch, model.width, kv_dim, max_ff, capacity, model.head_dim);
        Self {
            batch,
            capacity,
            length: 0,
            schedule: schedule.to_vec(),
            kv_dtype,
            shared_kv_by_block,
            adaptive_mode,
            active_core_limit: schedule.len(),
            caches,
            kv_valid,
            token_history,
            replay_count: 0,
            scratch,
            scratch_ccx1: None,
            last_executed_visits: schedule.len(),
        }
    }

    pub fn cache_bytes(&self) -> usize {
        self.caches.iter().map(|c| c.byte_size()).sum()
    }

    pub fn reset(&mut self) {
        self.length = 0;
        self.active_core_limit = self.schedule.len();
        self.last_executed_visits = self.schedule.len();
        self.replay_count = 0;
        for m in &mut self.kv_valid {
            m.fill(0);
        }
        for h in &mut self.token_history {
            h.clear();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_block_with_cap(
    pool: &WorkerPool,
    model: &NativeModel,
    block_idx: usize,
    cache: &mut KvStorage,
    valid_mask: Option<&[u8]>,
    session_cap: usize,
    batch_offset: usize,
    sub_batch: usize,
    start_pos: usize,
    seq_t: usize,
    sc: &mut LaneScratch,
    isa: IsaMode,
    caps: CpuCaps,
) {
    let blk = &model.blocks[block_idx];
    let d = model.width;
    let h = model.heads;
    let kvh = model.kv_heads;
    let hd = model.head_dim;
    let kv_dim = kvh * hd;
    let qkv_stride = d + 2 * kv_dim;
    let rows = sub_batch * seq_t;
    let half = hd / 2;
    let group_size = h / kvh;
    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

    if sc.norm.len() < rows * d {
        sc.norm.resize(rows * d, 0.0);
        sc.qkv.resize(rows * qkv_stride, 0.0);
        sc.attn_out.resize(rows * d, 0.0);
        sc.proj.resize(rows * d, 0.0);
    }
    if sc.gu.len() < rows * 2 * blk.ff_dim {
        sc.gu.resize(rows * 2 * blk.ff_dim, 0.0);
        sc.silu.resize(rows * blk.ff_dim, 0.0);
    }

    rmsnorm_batch(&sc.x[..rows * d], &blk.n1, &mut sc.norm[..rows * d], rows, d, model.eps);
    blk.qkv.forward(
        pool,
        &sc.norm[..rows * d],
        rows,
        &mut sc.qkv[..rows * qkv_stride],
        &mut sc.mid,
        &mut sc.lin,
        isa,
        caps,
    );

    for b in 0..sub_batch {
        let global_b = batch_offset + b;
        for t in 0..seq_t {
            let pos = start_pos + t;
            let row_idx = b * seq_t + t;
            let qkv_row = &mut sc.qkv[row_idx * qkv_stride..(row_idx + 1) * qkv_stride];
            let cos_row = &model.rope_cos[pos * half..(pos + 1) * half];
            let sin_row = &model.rope_sin[pos * half..(pos + 1) * half];
            rope_apply_interleaved(&mut qkv_row[0..d], h, hd, cos_row, sin_row);
            rope_apply_interleaved(&mut qkv_row[d..d + kv_dim], kvh, hd, cos_row, sin_row);

            for kh in 0..kvh {
                let k_slice = &qkv_row[d + kh * hd..d + (kh + 1) * hd];
                let v_slice = &qkv_row[d + kv_dim + kh * hd..d + kv_dim + (kh + 1) * hd];
                cache.store_token(global_b, kh, pos, kvh, session_cap, hd, k_slice, v_slice);
            }
        }
    }

    let eff_isa = caps.resolve(isa);
    let use_gqa4 = group_size == 4 && eff_isa == IsaMode::Avx512 && caps.has_full_avx512();
    let needed_scores = sub_batch * h * session_cap;
    if sc.scores.len() < needed_scores {
        sc.scores.resize(needed_scores, 0.0);
    }

    if use_gqa4 {
        let total_kv = sub_batch * kvh;
        let qkv_ptr = sc.qkv.as_ptr() as usize;
        let attn_ptr = sc.attn_out.as_mut_ptr() as usize;
        let scores_ptr = sc.scores.as_mut_ptr() as usize;
        let cache_ptr = (cache as *const KvStorage) as usize;
        let vm_ptr = valid_mask.map(|m| m.as_ptr() as usize).unwrap_or(0);
        let vm_len = valid_mask.map(|m| m.len()).unwrap_or(0);
        let run_kv = |g_start: usize, g_end: usize| unsafe {
            let qkv_p = qkv_ptr as *const f32;
            let attn_p = attn_ptr as *mut f32;
            let sc_p = scores_ptr as *mut f32;
            let cache_r = &*(cache_ptr as *const KvStorage);
            let vm_opt = if vm_ptr != 0 {
                Some(std::slice::from_raw_parts(vm_ptr as *const u8, vm_len))
            } else {
                None
            };
            for g in g_start..g_end {
                let b = g / kvh;
                let kh = g % kvh;
                let global_b = batch_offset + b;
                let head0 = kh * 4;
                let scores_b = sc_p.add((b * h + head0) * session_cap);
                for t in 0..seq_t {
                    let row_idx = b * seq_t + t;
                    let q_p = qkv_p.add(row_idx * qkv_stride + head0 * hd);
                    let o_p = attn_p.add(row_idx * d + head0 * hd);
                    cache_r.attend_group4_avx512(
                        global_b,
                        kh,
                        start_pos + t + 1,
                        kvh,
                        session_cap,
                        hd,
                        q_p,
                        inv_sqrt_d,
                        vm_opt,
                        scores_b,
                        o_p,
                    );
                }
            }
        };
        #[cfg(feature = "rsi-r08-superdispatch")]
        let dispatch_gqa = pool.num_threads() > 1
            && total_kv >= 4
            && (total_kv * (start_pos + seq_t) >= 2048 || seq_t >= 16);
        #[cfg(not(feature = "rsi-r08-superdispatch"))]
        let dispatch_gqa =
            pool.num_threads() > 1 && total_kv >= 4 && ((start_pos + seq_t) >= 32 || seq_t >= 4);
        if dispatch_gqa {
            pool.parallel_for(total_kv, 1, run_kv);
        } else {
            run_kv(0, total_kv);
        }
    } else {
        let total_heads = sub_batch * h;
        let qkv_ptr = sc.qkv.as_ptr() as usize;
        let attn_ptr = sc.attn_out.as_mut_ptr() as usize;
        let scores_ptr = sc.scores.as_mut_ptr() as usize;
        let cache_ptr = (cache as *const KvStorage) as usize;
        let vm_ptr = valid_mask.map(|m| m.as_ptr() as usize).unwrap_or(0);
        let vm_len = valid_mask.map(|m| m.len()).unwrap_or(0);
        let run_h = |bh_start: usize, bh_end: usize| unsafe {
            let qkv_p = qkv_ptr as *const f32;
            let attn_p = attn_ptr as *mut f32;
            let sc_p = scores_ptr as *mut f32;
            let cache_r = &*(cache_ptr as *const KvStorage);
            let vm_opt = if vm_ptr != 0 {
                Some(std::slice::from_raw_parts(vm_ptr as *const u8, vm_len))
            } else {
                None
            };
            let mut local_tmp = [0.0f32; 256];
            let tmp_slice = if hd <= 256 {
                &mut local_tmp[..hd]
            } else {
                // Only reached if head_dim > 256
                &mut local_tmp[..]
            };
            for bh in bh_start..bh_end {
                let b = bh / h;
                let head = bh % h;
                let kh = head / group_size;
                let global_b = batch_offset + b;
                let scores_slice = std::slice::from_raw_parts_mut(sc_p.add(bh * session_cap), session_cap);
                for t in 0..seq_t {
                    let row_idx = b * seq_t + t;
                    let q_slice = std::slice::from_raw_parts(qkv_p.add(row_idx * qkv_stride + head * hd), hd);
                    let out_slice = std::slice::from_raw_parts_mut(attn_p.add(row_idx * d + head * hd), hd);
                    cache_r.attend_head(
                        global_b,
                        kh,
                        start_pos + t + 1,
                        kvh,
                        session_cap,
                        hd,
                        q_slice,
                        inv_sqrt_d,
                        vm_opt,
                        scores_slice,
                        out_slice,
                        tmp_slice,
                        caps,
                        isa,
                    );
                }
            }
        };
        if total_heads >= 8 && pool.num_threads() > 1 && (start_pos + seq_t) >= 32 {
            pool.parallel_for(total_heads, 2, run_h);
        } else {
            run_h(0, total_heads);
        }
    }

    blk.o.forward(
        pool,
        &sc.attn_out[..rows * d],
        rows,
        &mut sc.proj[..rows * d],
        &mut sc.mid,
        &mut sc.lin,
        isa,
        caps,
    );
    residual_add_inplace(&mut sc.x[..rows * d], &sc.proj[..rows * d]);

    rmsnorm_batch(&sc.x[..rows * d], &blk.n2, &mut sc.norm[..rows * d], rows, d, model.eps);
    blk.gate_up.forward(
        pool,
        &sc.norm[..rows * d],
        rows,
        &mut sc.gu[..rows * 2 * blk.ff_dim],
        &mut sc.mid,
        &mut sc.lin,
        isa,
        caps,
    );
    silu_mul_fused(pool, &sc.gu[..rows * 2 * blk.ff_dim], &mut sc.silu[..rows * blk.ff_dim], rows, blk.ff_dim);
    blk.down.forward(
        pool,
        &sc.silu[..rows * blk.ff_dim],
        rows,
        &mut sc.proj[..rows * d],
        &mut sc.mid,
        &mut sc.lin,
        isa,
        caps,
    );
    residual_add_inplace(&mut sc.x[..rows * d], &sc.proj[..rows * d]);
}

/// Exact Replay backfill: recomputes all historical positions `[0..start_pos)` through visits
/// `0..=target_visit` so every KV slot up to `target_visit` is bit-identical to full fixed execution.
#[allow(clippy::too_many_arguments)]
fn replay_backfill_prefix(
    pool: &WorkerPool,
    model: &NativeModel,
    session: &mut NativeSession,
    up_to_visit: usize,
    isa: IsaMode,
    caps: CpuCaps,
) {
    let hist_len = session.length;
    if hist_len == 0 {
        return;
    }
    let b = session.batch;
    let d = model.width;
    let rows = b * hist_len;
    let mut replay_sc = LaneScratch::new(
        rows,
        d,
        model.kv_heads * model.head_dim,
        model.blocks.iter().map(|blk| blk.ff_dim).max().unwrap_or(d * 4),
        session.capacity,
        model.head_dim,
    );
    for row_b in 0..b {
        for t in 0..hist_len {
            let tid = session.token_history[row_b][t] as usize;
            let r = row_b * hist_len + t;
            replay_sc.x[r * d..(r + 1) * d]
                .copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
        }
    }
    for visit in 0..=up_to_visit {
        let phys = session.schedule[visit];
        let cache_idx = if session.shared_kv_by_block { phys } else { visit };
        // Mark all prefix positions valid for this visit BEFORE attention (causal over 0..hist_len).
        for t in 0..hist_len {
            session.kv_valid[cache_idx][t] = 1;
        }
        run_block_with_cap(
            pool,
            model,
            phys,
            &mut session.caches[cache_idx],
            None,
            session.capacity,
            0,
            b,
            0,
            hist_len,
            &mut replay_sc,
            isa,
            caps,
        );
    }
    session.replay_count += 1;
}

/// Advance session by `seq_t` tokens per batch row, returning `[batch, vocab]` final logits.
///
/// `forced_core_visits`:
///   - `<= 0`: use normal schedule (or adaptive `adaptive_tau` halting)
///   - `> 0`: explicitly cap executed core visits (before `tail_visits`) to `forced_core_visits`
///     for deterministic shallow/deep adversarial testing!
#[allow(clippy::too_many_arguments)]
pub fn session_advance(
    pool: &WorkerPool,
    model: &NativeModel,
    session: &mut NativeSession,
    token_ids: &[i64],
    seq_t: usize,
    logits_out: &mut [f32],
    isa: IsaMode,
    caps: CpuCaps,
    adaptive_tau: f32,
    min_visits: usize,
    tail_visits: usize,
    forced_core_visits: i32,
) {
    let b = session.batch;
    let d = model.width;
    let rows = b * seq_t;
    let start_pos = session.length;
    assert!(start_pos + seq_t <= session.capacity);

    // Record token history for Replay backfill support.
    for row_b in 0..b {
        for t in 0..seq_t {
            session.token_history[row_b].push(token_ids[row_b * seq_t + t]);
        }
    }

    let total_visits = session.schedule.len();
    let core_end = total_visits.saturating_sub(tail_visits);

    // Determine effective max core visit for this step based on AdaptiveKvMode + forced_core_visits.
    let mut step_core_limit = if forced_core_visits > 0 {
        (forced_core_visits as usize).min(core_end)
    } else {
        core_end
    };

    if session.adaptive_mode == AdaptiveKvMode::Fixed {
        step_core_limit = core_end;
    } else if session.adaptive_mode == AdaptiveKvMode::Monotonic {
        // Monotonically nonincreasing depth across tokens guarantees 100% contiguous valid KV.
        step_core_limit = step_core_limit.min(session.active_core_limit);
        session.active_core_limit = step_core_limit;
    }

    // In Replay mode, if any visit we are about to execute (up to step_core_limit) has missing
    // historical KV entries, backfill the prefix cleanly BEFORE executing this token!
    if session.adaptive_mode == AdaptiveKvMode::Replay && start_pos > 0 && !session.shared_kv_by_block {
        let mut need_replay_up_to: Option<usize> = None;
        for visit in 0..total_visits {
            if visit >= step_core_limit && visit < core_end {
                continue;
            }
            let missing = session.kv_valid[visit][..start_pos].iter().any(|&v| v == 0);
            if missing {
                need_replay_up_to = Some(visit);
            }
        }
        if let Some(target_v) = need_replay_up_to {
            // Backfill prefix through the deepest missing visit (clamped to core_end - 1 if core, or total_visits - 1).
            replay_backfill_prefix(pool, model, session, target_v, isa, caps);
        }
    }

    if session.scratch.x.len() < rows * d {
        session.scratch.x.resize(rows * d, 0.0);
        session.scratch.prev_x.resize(rows * d, 0.0);
    }
    for r in 0..rows {
        let tid = token_ids[r] as usize;
        session.scratch.x[r * d..(r + 1) * d]
            .copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
    }

    let mut executed = 0usize;
    let mut halted_early = false;
    let use_mask = session.adaptive_mode == AdaptiveKvMode::Masked && !session.shared_kv_by_block;

    for visit in 0..total_visits {
        if visit < core_end && (halted_early || visit >= step_core_limit) {
            continue;
        }
        let phys = session.schedule[visit];
        let cache_idx = if session.shared_kv_by_block { phys } else { visit };

        // In Replay mode, dynamic non-halting might still cross a previously skipped visit
        // (only possible if adaptive_tau was used without forced_core_visits). Guard cleanly!
        if session.adaptive_mode == AdaptiveKvMode::Replay && start_pos > 0 && !session.shared_kv_by_block {
            if session.kv_valid[cache_idx][..start_pos].iter().any(|&v| v == 0) {
                replay_backfill_prefix(pool, model, session, visit, isa, caps);
            }
        }

        // Mark current positions valid for this cache BEFORE attending (current token attends to itself).
        for t in 0..seq_t {
            session.kv_valid[cache_idx][start_pos + t] = 1;
        }

        let check_halt = session.adaptive_mode != AdaptiveKvMode::Fixed
            && forced_core_visits <= 0
            && adaptive_tau > 0.0
            && seq_t == 1
            && visit >= min_visits
            && visit < step_core_limit;
        if check_halt {
            session.scratch.prev_x[..rows * d].copy_from_slice(&session.scratch.x[..rows * d]);
        }

        let vmask = if use_mask {
            Some(session.kv_valid[cache_idx].as_slice())
        } else {
            None
        };

        run_block_with_cap(
            pool,
            model,
            phys,
            &mut session.caches[cache_idx],
            vmask,
            session.capacity,
            0,
            b,
            start_pos,
            seq_t,
            &mut session.scratch,
            isa,
            caps,
        );
        executed += 1;

        if check_halt {
            let mut max_rel_delta = 0.0f32;
            for r in 0..rows {
                let mut diff_sq = 0.0f32;
                let mut norm_sq = 0.0f32;
                for j in 0..d {
                    let cur = session.scratch.x[r * d + j];
                    let prev = session.scratch.prev_x[r * d + j];
                    let diff = cur - prev;
                    diff_sq += diff * diff;
                    norm_sq += prev * prev;
                }
                let rel = diff_sq.sqrt() / (norm_sq.sqrt() + 1e-8);
                if rel > max_rel_delta {
                    max_rel_delta = rel;
                }
            }
            if max_rel_delta < adaptive_tau {
                halted_early = true;
                if session.adaptive_mode == AdaptiveKvMode::Monotonic {
                    session.active_core_limit = (visit + 1).min(session.active_core_limit);
                }
            }
        }
    }

    session.last_executed_visits = executed;

    if session.scratch.norm.len() < b * d {
        session.scratch.norm.resize(b * d, 0.0);
    }
    for row_b in 0..b {
        let src_row = row_b * seq_t + (seq_t - 1);
        rmsnorm_batch(
            &session.scratch.x[src_row * d..(src_row + 1) * d],
            &model.final_norm,
            &mut session.scratch.norm[row_b * d..(row_b + 1) * d],
            1,
            d,
            model.eps,
        );
    }

    matmul_linear(
        pool,
        &model.lm_head,
        &session.scratch.norm[..b * d],
        b,
        logits_out,
        &mut session.scratch.lin,
        isa,
        caps,
    );

    session.length += seq_t;
}

/// Evaluate exact teacher-forced full-sequence logits `[batch, seq_t, vocab]` in one call
/// (used for held-out language modeling NLL / perplexity evaluation on 10M vs 100M checkpoints!).
#[allow(clippy::too_many_arguments)]
pub fn session_eval_all_logits(
    pool: &WorkerPool,
    model: &NativeModel,
    schedule: &[usize],
    token_ids: &[i64],
    batch: usize,
    seq_t: usize,
    logits_all_out: &mut [f32],
    isa: IsaMode,
    caps: CpuCaps,
) {
    let d = model.width;
    let rows = batch * seq_t;
    let mut sess = NativeSession::new(
        model,
        batch,
        seq_t,
        schedule,
        KvDType::Fp32,
        false,
        AdaptiveKvMode::Fixed,
    );
    sess.scratch.x.resize(rows * d, 0.0);
    for r in 0..rows {
        let tid = token_ids[r] as usize;
        sess.scratch.x[r * d..(r + 1) * d]
            .copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
    }
    for (visit, &phys) in schedule.iter().enumerate() {
        run_block_with_cap(
            pool,
            model,
            phys,
            &mut sess.caches[visit],
            None,
            seq_t,
            0,
            batch,
            0,
            seq_t,
            &mut sess.scratch,
            isa,
            caps,
        );
    }
    sess.scratch.norm.resize(rows * d, 0.0);
    rmsnorm_batch(
        &sess.scratch.x[..rows * d],
        &model.final_norm,
        &mut sess.scratch.norm[..rows * d],
        rows,
        d,
        model.eps,
    );
    matmul_linear(
        pool,
        &model.lm_head,
        &sess.scratch.norm[..rows * d],
        rows,
        logits_all_out,
        &mut sess.scratch.lin,
        isa,
        caps,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn session_advance_ccx_split(
    pool0: &WorkerPool,
    pool1: &WorkerPool,
    split_b0: usize,
    model: &NativeModel,
    session: &mut NativeSession,
    token_ids: &[i64],
    seq_t: usize,
    logits_out: &mut [f32],
    isa: IsaMode,
    caps: CpuCaps,
) {
    let b = session.batch;
    let b0 = split_b0.clamp(1, b.saturating_sub(1).max(1));
    if b <= 1 || b0 >= b {
        session_advance(pool0, model, session, token_ids, seq_t, logits_out, isa, caps, 0.0, 0, 0, 0);
        return;
    }
    let b1 = b - b0;
    let d = model.width;
    let max_ff = model.blocks.iter().map(|blk| blk.ff_dim).max().unwrap_or(d * 4);
    let kv_dim = model.kv_heads * model.head_dim;

    if session.scratch_ccx1.is_none() {
        session.scratch_ccx1 = Some(LaneScratch::new(
            b1 * seq_t,
            d,
            kv_dim,
            max_ff,
            session.capacity,
            model.head_dim,
        ));
    }

    let start_pos = session.length;
    let cap = session.capacity;
    let shared_kv = session.shared_kv_by_block;
    let schedule = session.schedule.clone();
    let vocab = model.vocab;

    let sc0 = &mut session.scratch;
    let sc1 = session.scratch_ccx1.as_mut().unwrap();
    if sc0.x.len() < b0 * seq_t * d {
        sc0.x.resize(b0 * seq_t * d, 0.0);
    }
    if sc1.x.len() < b1 * seq_t * d {
        sc1.x.resize(b1 * seq_t * d, 0.0);
    }

    let (logits0, logits1) = logits_out.split_at_mut(b0 * vocab);
    let (ids0, ids1) = token_ids.split_at(b0 * seq_t);

    let caches_ptr = session.caches.as_mut_ptr() as usize;
    let caches_len = session.caches.len();

    std::thread::scope(|scope| {
        let h1 = scope.spawn(|| unsafe {
            let caches_slice = std::slice::from_raw_parts_mut(caches_ptr as *mut KvStorage, caches_len);
            let rows1 = b1 * seq_t;
            for r in 0..rows1 {
                let tid = ids1[r] as usize;
                sc1.x[r * d..(r + 1) * d].copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
            }
            for (visit, &phys) in schedule.iter().enumerate() {
                let cidx = if shared_kv { phys } else { visit };
                run_block_with_cap(
                    pool1, model, phys, &mut caches_slice[cidx], None, cap, b0, b1, start_pos, seq_t, sc1, isa, caps,
                );
            }
            if sc1.norm.len() < b1 * d {
                sc1.norm.resize(b1 * d, 0.0);
            }
            for row_b in 0..b1 {
                let src_row = row_b * seq_t + (seq_t - 1);
                rmsnorm_batch(
                    &sc1.x[src_row * d..(src_row + 1) * d],
                    &model.final_norm,
                    &mut sc1.norm[row_b * d..(row_b + 1) * d],
                    1,
                    d,
                    model.eps,
                );
            }
            matmul_linear(pool1, &model.lm_head, &sc1.norm[..b1 * d], b1, logits1, &mut sc1.lin, isa, caps);
        });

        unsafe {
            let caches_slice = std::slice::from_raw_parts_mut(caches_ptr as *mut KvStorage, caches_len);
            let rows0 = b0 * seq_t;
            for r in 0..rows0 {
                let tid = ids0[r] as usize;
                sc0.x[r * d..(r + 1) * d].copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
            }
            for (visit, &phys) in schedule.iter().enumerate() {
                let cidx = if shared_kv { phys } else { visit };
                run_block_with_cap(
                    pool0, model, phys, &mut caches_slice[cidx], None, cap, 0, b0, start_pos, seq_t, sc0, isa, caps,
                );
            }
            if sc0.norm.len() < b0 * d {
                sc0.norm.resize(b0 * d, 0.0);
            }
            for row_b in 0..b0 {
                let src_row = row_b * seq_t + (seq_t - 1);
                rmsnorm_batch(
                    &sc0.x[src_row * d..(src_row + 1) * d],
                    &model.final_norm,
                    &mut sc0.norm[row_b * d..(row_b + 1) * d],
                    1,
                    d,
                    model.eps,
                );
            }
            matmul_linear(pool0, &model.lm_head, &sc0.norm[..b0 * d], b0, logits0, &mut sc0.lin, isa, caps);
        }

        h1.join().unwrap();
    });

    session.last_executed_visits = schedule.len();
    session.length += seq_t;
}

/// Fine-grained phase breakdown of decode execution (in nanoseconds + sync counts).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeProfileC {
    pub total_ns: u64,
    pub embed_ns: u64,
    pub rmsnorm_ns: u64,
    pub qkv_ns: u64,
    pub rope_kv_ns: u64,
    pub attn_ns: u64,
    pub o_proj_ns: u64,
    pub residual_ns: u64,
    pub gate_up_ns: u64,
    pub silu_mul_ns: u64,
    pub down_proj_ns: u64,
    pub lm_head_ns: u64,
    pub act_quant_ns: u64,
    pub barrier_wait_ns: u64,
    pub dispatch_count: u64,
    pub condvar_wakes: u64,
    pub steps: u64,
    pub batch: u64,
}

/// Run `steps` profiled greedy decode steps and accumulate exact per-phase nanosecond breakdown.
#[allow(clippy::too_many_arguments)]
pub fn session_profile_decode(
    pool: &WorkerPool,
    model: &NativeModel,
    session: &mut NativeSession,
    first_tokens: &[i64],
    steps: usize,
    isa: IsaMode,
    caps: CpuCaps,
) -> DecodeProfileC {
    use std::time::Instant;
    let mut p = DecodeProfileC {
        steps: steps as u64,
        batch: session.batch as u64,
        ..Default::default()
    };
    let b = session.batch;
    let d = model.width;
    let h = model.heads;
    let kvh = model.kv_heads;
    let hd = model.head_dim;
    let kv_dim = kvh * hd;
    let qkv_stride = d + 2 * kv_dim;
    let half = hd / 2;
    let group_size = h / kvh;
    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
    let v = model.vocab;

    let mut cur = first_tokens.to_vec();
    let mut logits = vec![0.0f32; b * v];

    pool.reset_sync_stats(true);
    session.scratch.lin.profile_quant = true;
    session.scratch.lin.quant_ns = 0;

    let t_total = Instant::now();
    for _st in 0..steps {
        let start_pos = session.length;
        assert!(start_pos + 1 <= session.capacity);
        let t0 = Instant::now();
        if session.scratch.x.len() < b * d {
            session.scratch.x.resize(b * d, 0.0);
        }
        for r in 0..b {
            let tid = cur[r] as usize;
            session.scratch.x[r * d..(r + 1) * d]
                .copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
        }
        p.embed_ns += t0.elapsed().as_nanos() as u64;

        let total_visits = session.schedule.len();
        for visit in 0..total_visits {
            let phys = session.schedule[visit];
            let cidx = if session.shared_kv_by_block { phys } else { visit };
            let blk = &model.blocks[phys];
            let sc = &mut session.scratch;
            if sc.norm.len() < b * d {
                sc.norm.resize(b * d, 0.0);
                sc.qkv.resize(b * qkv_stride, 0.0);
                sc.attn_out.resize(b * d, 0.0);
                sc.proj.resize(b * d, 0.0);
            }
            if sc.gu.len() < b * 2 * blk.ff_dim {
                sc.gu.resize(b * 2 * blk.ff_dim, 0.0);
                sc.silu.resize(b * blk.ff_dim, 0.0);
            }

            let t = Instant::now();
            rmsnorm_batch(&sc.x[..b * d], &blk.n1, &mut sc.norm[..b * d], b, d, model.eps);
            p.rmsnorm_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            blk.qkv.forward(pool, &sc.norm[..b * d], b, &mut sc.qkv[..b * qkv_stride], &mut sc.mid, &mut sc.lin, isa, caps);
            p.qkv_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            let cache = &mut session.caches[cidx];
            let cos_row = &model.rope_cos[start_pos * half..(start_pos + 1) * half];
            let sin_row = &model.rope_sin[start_pos * half..(start_pos + 1) * half];
            for row_b in 0..b {
                let qkv_row = &mut sc.qkv[row_b * qkv_stride..(row_b + 1) * qkv_stride];
                rope_apply_interleaved(&mut qkv_row[0..d], h, hd, cos_row, sin_row);
                rope_apply_interleaved(&mut qkv_row[d..d + kv_dim], kvh, hd, cos_row, sin_row);
                for kh in 0..kvh {
                    let ks = &qkv_row[d + kh * hd..d + (kh + 1) * hd];
                    let vs = &qkv_row[d + kv_dim + kh * hd..d + kv_dim + (kh + 1) * hd];
                    cache.store_token(row_b, kh, start_pos, kvh, session.capacity, hd, ks, vs);
                }
            }
            p.rope_kv_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            let eff_isa = caps.resolve(isa);
            let use_gqa4 = group_size == 4 && eff_isa == IsaMode::Avx512 && caps.has_full_avx512();
            if sc.scores.len() < b * h * session.capacity {
                sc.scores.resize(b * h * session.capacity, 0.0);
            }
            if use_gqa4 {
                let total_kv = b * kvh;
                let qkv_ptr = sc.qkv.as_ptr() as usize;
                let attn_ptr = sc.attn_out.as_mut_ptr() as usize;
                let scores_ptr = sc.scores.as_mut_ptr() as usize;
                let cache_ptr = (cache as *const KvStorage) as usize;
                let run_kv = |g_start: usize, g_end: usize| unsafe {
                    let qkv_p = qkv_ptr as *const f32;
                    let attn_p = attn_ptr as *mut f32;
                    let sc_p = scores_ptr as *mut f32;
                    let cache_r = &*(cache_ptr as *const KvStorage);
                    for g in g_start..g_end {
                        let rb = g / kvh;
                        let kh = g % kvh;
                        let head0 = kh * 4;
                        cache_r.attend_group4_avx512(
                            rb,
                            kh,
                            start_pos + 1,
                            kvh,
                            session.capacity,
                            hd,
                            qkv_p.add(rb * qkv_stride + head0 * hd),
                            inv_sqrt_d,
                            None,
                            sc_p.add((rb * h + head0) * session.capacity),
                            attn_p.add(rb * d + head0 * hd),
                        );
                    }
                };
                #[cfg(feature = "rsi-r08-superdispatch")]
                let dispatch_gqa =
                    pool.num_threads() > 1 && total_kv >= 4 && total_kv * (start_pos + 1) >= 2048;
                #[cfg(not(feature = "rsi-r08-superdispatch"))]
                let dispatch_gqa = pool.num_threads() > 1 && total_kv >= 4 && (start_pos + 1) >= 32;
                if dispatch_gqa {
                    pool.parallel_for(total_kv, 1, run_kv);
                } else {
                    run_kv(0, total_kv);
                }
            } else {
                for row_b in 0..b {
                    let q_row = &sc.qkv[row_b * qkv_stride..row_b * qkv_stride + d];
                    let out_row = &mut sc.attn_out[row_b * d..(row_b + 1) * d];
                    for head in 0..h {
                        let kh = head / group_size;
                        cache.attend_head(row_b, kh, start_pos + 1, kvh, session.capacity, hd, &q_row[head * hd..(head + 1) * hd], inv_sqrt_d, None, &mut sc.scores[..start_pos + 1], &mut out_row[head * hd..(head + 1) * hd], &mut sc.tmp_hd, caps, isa);
                    }
                }
            }
            p.attn_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            blk.o.forward(pool, &sc.attn_out[..b * d], b, &mut sc.proj[..b * d], &mut sc.mid, &mut sc.lin, isa, caps);
            p.o_proj_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            residual_add_inplace(&mut sc.x[..b * d], &sc.proj[..b * d]);
            p.residual_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            rmsnorm_batch(&sc.x[..b * d], &blk.n2, &mut sc.norm[..b * d], b, d, model.eps);
            p.rmsnorm_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            blk.gate_up.forward(pool, &sc.norm[..b * d], b, &mut sc.gu[..b * 2 * blk.ff_dim], &mut sc.mid, &mut sc.lin, isa, caps);
            p.gate_up_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            silu_mul_fused(pool, &sc.gu[..b * 2 * blk.ff_dim], &mut sc.silu[..b * blk.ff_dim], b, blk.ff_dim);
            p.silu_mul_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            blk.down.forward(pool, &sc.silu[..b * blk.ff_dim], b, &mut sc.proj[..b * d], &mut sc.mid, &mut sc.lin, isa, caps);
            p.down_proj_ns += t.elapsed().as_nanos() as u64;

            let t = Instant::now();
            residual_add_inplace(&mut sc.x[..b * d], &sc.proj[..b * d]);
            p.residual_ns += t.elapsed().as_nanos() as u64;
        }

        let t = Instant::now();
        rmsnorm_batch(&session.scratch.x[..b * d], &model.final_norm, &mut session.scratch.norm[..b * d], b, d, model.eps);
        p.rmsnorm_ns += t.elapsed().as_nanos() as u64;

        let t = Instant::now();
        matmul_linear(pool, &model.lm_head, &session.scratch.norm[..b * d], b, &mut logits, &mut session.scratch.lin, isa, caps);
        p.lm_head_ns += t.elapsed().as_nanos() as u64;

        session.length += 1;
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
        }
    }
    p.total_ns = t_total.elapsed().as_nanos() as u64;
    p.act_quant_ns = session.scratch.lin.quant_ns;
    session.scratch.lin.profile_quant = false;
    let (dispatches, wakes, bwait) = pool.read_sync_stats();
    pool.reset_sync_stats(false);
    p.dispatch_count = dispatches;
    p.condvar_wakes = wakes;
    p.barrier_wait_ns = bwait;
    p
}

#[cfg(test)]
mod rsi_r08_superdispatch_tests {
    use super::*;

    #[test]
    fn superdispatch_block_and_profile_parity() {
        let width = 64;
        let vocab = 128;
        let heads = 4;
        let kv_heads = 2;
        let ff_dim = 128;
        let context = 128;
        let embed: Vec<f32> = (0..vocab * width)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let norm = vec![1.0f32; width];
        let mut model = NativeModel::new(
            width,
            vocab,
            heads,
            kv_heads,
            context,
            DType::Fp32,
            PackMode::RowMajor,
            &embed,
            &norm,
        );
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + seed) % 97) as f32 - 48.0) * 0.01)
                .collect()
        };
        let kv_dim = kv_heads * (width / heads);
        model.add_dense_block(
            ff_dim,
            &norm,
            &norm,
            &mk(width * width, 1),
            &mk(kv_dim * width, 2),
            &mk(kv_dim * width, 3),
            &mk(width * width, 4),
            &mk(ff_dim * width, 5),
            &mk(ff_dim * width, 6),
            &mk(width * ff_dim, 7),
        );
        let sched = vec![0usize, 0usize];
        let caps = CpuCaps::detect();
        let pool1 = WorkerPool::new(1, 0);
        let pool2 = WorkerPool::new(2, 0);
        let mut s1 = NativeSession::new(&model, 1, 128, &sched, KvDType::Fp32, false, AdaptiveKvMode::Fixed);
        let mut s2 = NativeSession::new(&model, 1, 128, &sched, KvDType::Fp32, false, AdaptiveKvMode::Fixed);
        let prompt: Vec<i64> = (1..=40).collect();
        let mut l1 = vec![0.0f32; vocab];
        let mut l2 = vec![0.0f32; vocab];
        session_advance(&pool1, &model, &mut s1, &prompt, prompt.len(), &mut l1, IsaMode::Auto, caps, 0.0, 0, 0, 0);
        session_advance(&pool2, &model, &mut s2, &prompt, prompt.len(), &mut l2, IsaMode::Auto, caps, 0.0, 0, 0, 0);
        let max_diff = l1
            .iter()
            .zip(l2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max_diff={max_diff}");
        let prof = session_profile_decode(&pool2, &model, &mut s2, &[5], 4, IsaMode::Auto, caps);
        assert_eq!(prof.steps, 4);
        assert!(prof.total_ns > 0);
    }
}
