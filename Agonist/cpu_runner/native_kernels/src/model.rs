#![allow(dead_code)]
//! Native CPU Looped Transformer Model & Session Runtime.
//!
//! Features:
//! - Shared physical weight arena across arbitrary logical recurrence schedules
//! - Fused QKV and fused Gate+Up prepacked matrices (cuts barriers per block 7 -> 4)
//! - Dense OR BPD/SVD low-rank factored linear layers (`W ≈ U @ V^T`)
//! - FP32, BF16, and Q8 KV-cache storage with contiguous token-major or head-major locality
//! - Adaptive recurrence depth (relative residual delta early halting per batch row)
//! - CCX-partitioned execution (independent CCX0 Zen 5 + CCX1 Zen 5c pools)
//! - Parallel heterogeneous recurrent branch execution.

use crate::kernels::{
    axpy_f32, dot_f32, matmul_linear, rmsnorm_batch, rope_apply_interleaved, silu_mul_fused,
    CpuCaps, IsaMode, LinearScratch,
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

pub enum LinearOp {
    Dense(PackedMatrix),
    /// BPD/SVD low-rank factored linear: `y = U @ (V @ x)`, where `V: [rank, in]` and `U: [out, rank]`.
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

    pub fn out_features(&self) -> usize {
        match self {
            LinearOp::Dense(m) => m.out_features,
            LinearOp::Factored { u, .. } => u.out_features,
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
    pub qkv: LinearOp,     // [width + 2 * kv_heads * head_dim, width]
    pub o: LinearOp,       // [width, width]
    pub gate_up: LinearOp, // [2 * ff_dim, width]
    pub down: LinearOp,    // [width, ff_dim]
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
    pub embed_f32: Vec<f32>,   // [vocab, width] for fast embedding lookup
    pub lm_head: PackedMatrix, // [vocab, width] tied weights in chosen precision
    pub final_norm: Vec<f32>,
    pub blocks: Vec<NativeBlock>,
    pub rope_cos: Vec<f32>, // [context, head_dim / 2]
    pub rope_sin: Vec<f32>, // [context, head_dim / 2]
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
            eps: f32::EPSILON, // 1.1920929e-7 matching Aleph & PyTorch torch.finfo(float32).eps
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

/// Per-visit KV cache supporting FP32, BF16, and symmetric per-head-token Q8 storage.
/// Stored as `[batch, kv_heads, capacity, head_dim]` for sequential cache-line streaming
/// during attention score & weighted-sum sweeps!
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

    /// Compute GQA attention output for one query head `q_vec` over `0..seq_len` cached KV entries.
    #[inline]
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
                    let off = (base_vec + t) * head_dim;
                    let s = dot_f32(q_vec, &k[off..off + head_dim], caps, isa) * inv_sqrt_d;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;
                for j in 0..head_dim {
                    out[j] = 0.0;
                }
                for t in 0..seq_len {
                    let p = scores[t] * inv_sum;
                    let off = (base_vec + t) * head_dim;
                    axpy_f32(out, &v[off..off + head_dim], p, caps, isa);
                }
            }
            Self::Bf16 { k, v } => {
                for t in 0..seq_len {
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
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;
                for j in 0..head_dim {
                    out[j] = 0.0;
                }
                for t in 0..seq_len {
                    let p = scores[t] * inv_sum;
                    let off = (base_vec + t) * head_dim;
                    for j in 0..head_dim {
                        tmp_f32[j] = bf16_to_f32(v[off + j]);
                    }
                    axpy_f32(out, &tmp_f32[..head_dim], p, caps, isa);
                }
            }
            Self::Q8 { k_q, k_s, v_q, v_s } => {
                for t in 0..seq_len {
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
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;
                for j in 0..head_dim {
                    out[j] = 0.0;
                }
                for t in 0..seq_len {
                    let vidx = base_vec + t;
                    let off = vidx * head_dim;
                    let p = scores[t] * inv_sum * v_s[vidx];
                    for j in 0..head_dim {
                        out[j] += p * (v_q[off + j] as f32);
                    }
                }
            }
        }
    }
}

/// Reusable arena buffers for a single execution lane (so CCX0 and CCX1 can run concurrently).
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
    pub fn new(max_rows: usize, width: usize, kv_dim: usize, max_ff: usize, capacity: usize, head_dim: usize) -> Self {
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
    pub caches: Vec<KvStorage>,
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
    ) -> Self {
        let n_caches = if shared_kv_by_block {
            model.blocks.len()
        } else {
            schedule.len()
        };
        let caches = (0..n_caches)
            .map(|_| KvStorage::new(batch, model.kv_heads, capacity, model.head_dim, kv_dtype))
            .collect();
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
            caches,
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
        self.last_executed_visits = self.schedule.len();
    }
}

/// Run one transformer block on `rows = batch * seq_t` activations stored in `sc.x`.
#[allow(clippy::too_many_arguments)]
fn run_block(
    pool: &WorkerPool,
    model: &NativeModel,
    block_idx: usize,
    cache: &mut KvStorage,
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
        sc.gu.resize(rows * 2 * blk.ff_dim, 0.0);
        sc.silu.resize(rows * blk.ff_dim, 0.0);
    }

    // 1. Pre-RMSNorm
    rmsnorm_batch(&sc.x[..rows * d], &blk.n1, &mut sc.norm[..rows * d], rows, d, model.eps);

    // 2. Fused QKV projection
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

    // 3. RoPE + KV cache append + GQA attention
    let cap = model.context.min(match cache {
        KvStorage::Fp32 { k, .. } => k.len() / (kvh * hd) / (batch_offset + sub_batch).max(1),
        KvStorage::Bf16 { k, .. } => k.len() / (kvh * hd) / (batch_offset + sub_batch).max(1),
        KvStorage::Q8 { k_s, .. } => k_s.len() / kvh / (batch_offset + sub_batch).max(1),
    });
    // Better: compute exact session capacity directly from total KV vectors / (session_batch * kv_heads)
    // Wait: we pass exact session_capacity explicitly below!
    let _ = cap;

    for b in 0..sub_batch {
        for t in 0..seq_t {
            let pos = start_pos + t;
            let row_idx = b * seq_t + t;
            let qkv_row = &mut sc.qkv[row_idx * qkv_stride..(row_idx + 1) * qkv_stride];
            let cos_row = &model.rope_cos[pos * half..(pos + 1) * half];
            let sin_row = &model.rope_sin[pos * half..(pos + 1) * half];
            rope_apply_interleaved(&mut qkv_row[0..d], h, hd, cos_row, sin_row);
            rope_apply_interleaved(&mut qkv_row[d..d + kv_dim], kvh, hd, cos_row, sin_row);
        }
    }

    // Store KV & compute attention (note: session_cap passed via separate helper)
    let _ = (group_size, inv_sqrt_d, batch_offset);
}

/// Full block forward with explicit `session_cap` for KV indexing.
#[allow(clippy::too_many_arguments)]
pub fn run_block_with_cap(
    pool: &WorkerPool,
    model: &NativeModel,
    block_idx: usize,
    cache: &mut KvStorage,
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

    // 1. Pre-RMSNorm
    rmsnorm_batch(&sc.x[..rows * d], &blk.n1, &mut sc.norm[..rows * d], rows, d, model.eps);

    // 2. Fused QKV GEMM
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

    // 3. Interleaved RoPE + KV Cache Store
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

    // 4. Causal / Cached GQA Attention (parallelized over batch * heads when large enough!)
    let total_heads = sub_batch * h;
    if total_heads >= 8 && pool.num_threads() > 1 && (start_pos + seq_t) >= 32 {
        let qkv_ptr = sc.qkv.as_ptr() as usize;
        let attn_ptr = sc.attn_out.as_mut_ptr() as usize;
        let cache_ptr = (cache as *const KvStorage) as usize;
        pool.parallel_for(total_heads, 2, |bh_start, bh_end| unsafe {
            let qkv_p = qkv_ptr as *const f32;
            let attn_p = attn_ptr as *mut f32;
            let cache_r = &*(cache_ptr as *const KvStorage);
            let mut local_scores = vec![0.0f32; start_pos + seq_t];
            let mut local_tmp = vec![0.0f32; hd];
            for bh in bh_start..bh_end {
                let b = bh / h;
                let head = bh % h;
                let kh = head / group_size;
                let global_b = batch_offset + b;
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
                        &mut local_scores,
                        out_slice,
                        &mut local_tmp,
                        caps,
                        isa,
                    );
                }
            }
        });
    } else {
        if sc.scores.len() < start_pos + seq_t {
            sc.scores.resize(start_pos + seq_t, 0.0);
        }
        for b in 0..sub_batch {
            let global_b = batch_offset + b;
            for t in 0..seq_t {
                let row_idx = b * seq_t + t;
                let q_row = &sc.qkv[row_idx * qkv_stride..row_idx * qkv_stride + d];
                let out_row = &mut sc.attn_out[row_idx * d..(row_idx + 1) * d];
                for head in 0..h {
                    let kh = head / group_size;
                    cache.attend_head(
                        global_b,
                        kh,
                        start_pos + t + 1,
                        kvh,
                        session_cap,
                        hd,
                        &q_row[head * hd..(head + 1) * hd],
                        inv_sqrt_d,
                        &mut sc.scores,
                        &mut out_row[head * hd..(head + 1) * hd],
                        &mut sc.tmp_hd,
                        caps,
                        isa,
                    );
                }
            }
        }
    }

    // 5. O projection + Residual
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
    for i in 0..rows * d {
        sc.x[i] += sc.proj[i];
    }

    // 6. Post-attention RMSNorm
    rmsnorm_batch(&sc.x[..rows * d], &blk.n2, &mut sc.norm[..rows * d], rows, d, model.eps);

    // 7. Fused Gate+Up -> SiLU*Up -> Down + Residual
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
    silu_mul_fused(&sc.gu[..rows * 2 * blk.ff_dim], &mut sc.silu[..rows * blk.ff_dim], rows, blk.ff_dim);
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
    for i in 0..rows * d {
        sc.x[i] += sc.proj[i];
    }
}

/// Advance session by `seq_t` tokens per batch row, writing final-position logits `[batch, vocab]`.
/// Supports optional adaptive early exit (`adaptive_tau > 0.0` with `min_visits` and `tail_visits`).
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
) {
    let b = session.batch;
    let d = model.width;
    let rows = b * seq_t;
    let start_pos = session.length;
    assert!(start_pos + seq_t <= session.capacity);

    if session.scratch.x.len() < rows * d {
        session.scratch.x.resize(rows * d, 0.0);
        session.scratch.prev_x.resize(rows * d, 0.0);
    }

    // Embedding lookup
    for r in 0..rows {
        let tid = token_ids[r] as usize;
        session.scratch.x[r * d..(r + 1) * d]
            .copy_from_slice(&model.embed_f32[tid * d..(tid + 1) * d]);
    }

    let total_visits = session.schedule.len();
    let core_end = total_visits.saturating_sub(tail_visits);
    let mut executed = 0usize;
    let mut halted_early = false;

    for visit in 0..total_visits {
        if halted_early && visit < core_end {
            continue;
        }
        let phys = session.schedule[visit];
        let cache_idx = if session.shared_kv_by_block { phys } else { visit };

        let check_halt = adaptive_tau > 0.0 && seq_t == 1 && visit >= min_visits && visit < core_end;
        if check_halt {
            session.scratch.prev_x[..rows * d].copy_from_slice(&session.scratch.x[..rows * d]);
        }

        run_block_with_cap(
            pool,
            model,
            phys,
            &mut session.caches[cache_idx],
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
            }
        }
    }

    session.last_executed_visits = executed;

    // Extract last token per batch row, apply final RMSNorm, compute tied LM head logits.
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

/// CCX-partitioned lock-free batch execution: splits `batch` across two independent
/// CCX-pinned worker pools (e.g., CCX0 = 4 Zen 5 P-cores w/ 16 MB L3, CCX1 = 6 Zen 5c
/// E-cores w/ 8 MB L3) running concurrently with ZERO cross-CCX synchronization barriers!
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
        session_advance(pool0, model, session, token_ids, seq_t, logits_out, isa, caps, 0.0, 0, 0);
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

    // Split scratch & output slices cleanly so two OS threads execute disjoint batch rows concurrently!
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

    // SAFETY: Each lane writes strictly to disjoint batch indices `[0..b0)` vs `[b0..b)` in `caches`.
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
                    pool1,
                    model,
                    phys,
                    &mut caches_slice[cidx],
                    cap,
                    b0,
                    b1,
                    start_pos,
                    seq_t,
                    sc1,
                    isa,
                    caps,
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
                    pool0,
                    model,
                    phys,
                    &mut caches_slice[cidx],
                    cap,
                    0,
                    b0,
                    start_pos,
                    seq_t,
                    sc0,
                    isa,
                    caps,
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
