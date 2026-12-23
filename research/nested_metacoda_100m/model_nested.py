"""Exact 14-physical-block shared-core Transformer with explicitly observable M1 meta-coda.

All 7 arms in the Nested Meta-Coda 100M Tournament instantiate this EXACT same
14-block architecture (`SharedCoreNestedLM`) with IDENTICAL parameter count and
IDENTICAL per-seed initialization (`init_shared_backbone_state(preset, seed)`).

Explicitly observable M1 meta-coda design (zero extra backbone parameters, fixed outer loop):
  - At every outer-loop boundary M1 visit (physical block 6; visits 8 and 16 in nominal
    P1((A2)^2 B3 M1)^2 C7, or generalized visits c=1..k_outer under depth shift), the
    normalized residual state z_M = RMSNorm(h_{M_c}) exposes its first K=6 dedicated
    coordinates as an explicitly observable summary vector `m_c = z_M[..., :6]`:
      0: progress_nll         -- predicted cycle NLL progress (ce_entry - ce_exit) / 4
      1: remaining_gap        -- predicted remaining NLL gap to final C7 output / 4
      2: uncertainty_entropy  -- predicted normalized predictive entropy H(p_final) / log(V)
      3: error_prob_logit     -- calibrated logit for final-layer top-1 error (ECE/Brier/AUROC)
      4: inner_convergence    -- predicted inner A2 convergence (1 - cos(h_{A_last}, h_{A_prev}))
      5: bpd_credit_alignment -- predicted fast-to-slow BPD alignment cos(delta_A, delta_B)
  - Because `m_c` lives directly in the residual stream inside block 6's output, there is:
      * ZERO parameter-count difference across all 7 arms (exact parameter ownership parity),
      * ZERO adaptive routing (fixed outer-loop update for the first controlled comparison),
      * ZERO hidden auxiliary head needed at inference time (directly readable at every M1 visit!),
      * BITWISE-IDENTICAL step-0 forward logits across all 4 nested arms given a shared seed!
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lsa_schedules import (
    NOMINAL_K_INNER,
    NOMINAL_K_OUTER,
    NUM_PHYSICAL_BLOCKS,
    get_arm_order,
    get_arm_spec,
)

METACODA_CHANNELS: tuple[str, ...] = (
    "progress_nll",
    "remaining_gap",
    "uncertainty_entropy",
    "error_prob_logit",
    "inner_convergence",
    "bpd_credit_alignment",
)
METACODA_DIM = len(METACODA_CHANNELS)


@dataclass(frozen=True)
class ModelPreset:
    name: str
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0


MODEL_PRESETS: dict[str, ModelPreset] = {
    # ~100.8M unique params with exact SmolLM2 49,152 tied vocab and 14 physical blocks
    "100m_param": ModelPreset(
        name="100m_param",
        hidden_size=640,
        intermediate_size=2048,
        num_attention_heads=10,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=49152,
        max_position_embeddings=2048,
    ),
    # Uniform 14-block Aleph/BabyGoblin 1B scale (1,018,226,688 unique params, exact uniform geometry across all 14 blocks)
    "1b_aleph": ModelPreset(
        name="1b_aleph",
        hidden_size=2048,
        intermediate_size=8960,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=49152,
        max_position_embeddings=2048,
    ),
    # Bet 10M proxy scale (~57M params, width 448, SmolLM2 vocab)
    "57m_bet": ModelPreset(
        name="57m_bet",
        hidden_size=448,
        intermediate_size=1152,
        num_attention_heads=7,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=49152,
        max_position_embeddings=2048,
    ),
    # Fast calibration / GPU debug preset (~14.8M params, SmolLM2 vocab)
    "micro_cal": ModelPreset(
        name="micro_cal",
        hidden_size=192,
        intermediate_size=512,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=49152,
        max_position_embeddings=1024,
    ),
    # Fast CPU unit-test & smoke preset (~0.62M params, byte vocab 256)
    "tiny_smoke": ModelPreset(
        name="tiny_smoke",
        hidden_size=64,
        intermediate_size=160,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        max_position_embeddings=512,
    ),
}


def get_preset(name: str) -> ModelPreset:
    if name not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(MODEL_PRESETS)}")
    return MODEL_PRESETS[name]


def rms_norm(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r) * gain.float()


def apply_half_split_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


class SharedTransformerBlock(nn.Module):
    """Single physical Transformer block (RoPE, GQA, SwiGLU, pre-RMSNorm) with FP32 residuals."""

    def __init__(self, preset: ModelPreset) -> None:
        super().__init__()
        d = preset.hidden_size
        m = preset.intermediate_size
        self.hidden = d
        self.intermediate = m
        self.n_heads = preset.num_attention_heads
        self.n_kv = preset.num_key_value_heads
        self.head_dim = preset.head_dim
        self.eps = preset.rms_norm_eps

        self.input_layernorm = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = h.shape
        use_amp = torch.is_autocast_enabled()
        compute_dtype = torch.get_autocast_gpu_dtype() if (use_amp and h.is_cuda) else self.q_proj.weight.dtype
        z = rms_norm(h, self.input_layernorm, self.eps).to(compute_dtype)
        q = self.q_proj(z).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)

        q = apply_half_split_rope(q.float(), cos, sin).to(compute_dtype)
        k = apply_half_split_rope(k.float(), cos, sin).to(compute_dtype)
        v = v.to(compute_dtype)
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if attn_mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        h = h + self.o_proj(a.transpose(1, 2).reshape(b, t, d)).float()

        z2 = rms_norm(h, self.post_attention_layernorm, self.eps).to(compute_dtype)
        ff = F.silu(self.gate_proj(z2)) * self.up_proj(z2)
        h = h + self.down_proj(ff).float()
        return h


class SharedCoreNestedLM(nn.Module):
    """Exact 14-physical-block shared-core LM supporting all 7 tournament arms & depth shifts."""

    def __init__(self, preset: ModelPreset, arm: str) -> None:
        super().__init__()
        self.preset = preset
        self.arm = arm
        self.arm_spec = get_arm_spec(arm)
        self.nominal_order = get_arm_order(arm, k_outer=NOMINAL_K_OUTER, k_inner=NOMINAL_K_INNER)
        self.eps = preset.rms_norm_eps

        self.embed_tokens = nn.Embedding(preset.vocab_size, preset.hidden_size)
        self.blocks = nn.ModuleList([SharedTransformerBlock(preset) for _ in range(NUM_PHYSICAL_BLOCKS)])
        self.norm = nn.Parameter(torch.ones(preset.hidden_size, dtype=torch.float32))

        inv_freq = 1.0 / (
            preset.rope_theta
            ** (torch.arange(0, preset.head_dim, 2, dtype=torch.float32) / preset.head_dim)
        )
        t = torch.arange(preset.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)

    def unique_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Apply shared final RMSNorm + tied embedding LM head (FP32 logits)."""
        w_emb = self.embed_tokens.weight
        z = rms_norm(h, self.norm, self.eps).to(w_emb.dtype)
        return F.linear(z, w_emb).float()

    def extract_metacoda_summary(self, h_m: torch.Tensor) -> torch.Tensor:
        """Read the explicit K=6 observable progress/uncertainty summary directly from M1's output."""
        z_m = rms_norm(h_m, self.norm, self.eps)
        return z_m[..., :METACODA_DIM]

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
        k_outer: int = NOMINAL_K_OUTER,
        k_inner: int = NOMINAL_K_INNER,
        override_order: tuple[int, ...] | None = None,
        grad_ckpt: bool = False,
        collect_visits: set[int] | list[int] | tuple[int, ...] | None = None,
        trace_out: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        order = (
            override_order
            if override_order is not None
            else get_arm_order(self.arm, k_outer=k_outer, k_inner=k_inner)
        )
        b, t = input_ids.shape
        if pos_ids is None:
            cos = self.rope_cos[:, :, :t, :]
            sin = self.rope_sin[:, :, :t, :]
        else:
            cos = self.rope_cos[0, 0, pos_ids, :].unsqueeze(1)
            sin = self.rope_sin[0, 0, pos_ids, :].unsqueeze(1)

        h = self.embed_tokens(input_ids).float()
        wanted = set(collect_visits) if collect_visits is not None else set()
        captured: dict[int, torch.Tensor] = {}

        for vi, bid in enumerate(order):
            blk = self.blocks[bid]
            if trace_out is not None:
                trace_out.append({
                    "visit_idx": vi,
                    "block_id": bid,
                    "param_id_n1": id(blk.input_layernorm),
                    "param_id_down": id(blk.down_proj.weight),
                })
            if grad_ckpt and self.training:
                h = checkpoint(blk, h, cos, sin, attn_mask, use_reentrant=False, preserve_rng_state=False)
            else:
                h = blk(h, cos, sin, attn_mask)
            if vi in wanted:
                captured[vi] = h

        logits = self.project_logits(h)
        return logits, captured


def init_shared_backbone_state(preset: ModelPreset, seed: int) -> tuple[dict[str, torch.Tensor], str]:
    """Generate ONE deterministic initial FP32 state_dict shared across all 7 arms for a given seed.

    Uses standard depth-scaled residual output projection scaling (1 / sqrt(2 * 24)) so all 7 arms
    start with clean, stable activations at 24 logical visits and identical initial tensors.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ref = SharedCoreNestedLM(preset, arm="direct")
    std_base = 0.02
    std_resid = std_base / math.sqrt(2.0 * 24.0)
    with torch.no_grad():
        ref.embed_tokens.weight.normal_(mean=0.0, std=std_base, generator=gen)
        ref.norm.fill_(1.0)
        for blk in ref.blocks:
            blk.input_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                getattr(blk, name).weight.normal_(mean=0.0, std=std_base, generator=gen)
            for name in ("o_proj", "down_proj"):
                getattr(blk, name).weight.normal_(mean=0.0, std=std_resid, generator=gen)

    sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
    hasher = hashlib.sha256()
    for k in sorted(sd):
        hasher.update(k.encode("utf-8"))
        hasher.update(sd[k].numpy().tobytes())
    return sd, hasher.hexdigest()


def build_arm_model(
    preset: ModelPreset,
    arm: str,
    shared_init_state: dict[str, torch.Tensor],
    *,
    device: torch.device | str = "cpu",
    weight_dtype: torch.dtype = torch.float32,
) -> SharedCoreNestedLM:
    """Instantiate an arm model loaded with the exact paired seed initial state."""
    model = SharedCoreNestedLM(preset, arm=arm)
    model.load_state_dict(shared_init_state, strict=True)
    model.to(device=device)
    if weight_dtype != torch.float32:
        with torch.no_grad():
            model.embed_tokens.to(dtype=weight_dtype)
            for blk in model.blocks:
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                    getattr(blk, proj_name).to(dtype=weight_dtype)
            # Keep RMSNorm gains in FP32 for exact precision parity with Aleph/BabyGoblin trainer
            model.norm.data = model.norm.data.float()
            for blk in model.blocks:
                blk.input_layernorm.data = blk.input_layernorm.data.float()
                blk.post_attention_layernorm.data = blk.post_attention_layernorm.data.float()
    return model


def estimate_active_flops_per_token(preset: ModelPreset, *, total_visits: int = 24, seq_len: int = 2048) -> dict[str, Any]:
    """Analytic forward+backward active FLOPs/token (6 * active_params + causal attention term).

    Because all 7 arms execute 24 logical visits of identical block geometry, forward+backward
    backbone FLOPs/token are strictly matched across Direct, A2, flat_matched, and nested_*.
    Auxiliary readout FLOPs for aux arms are accounted separately in training telemetry.
    """
    d = preset.hidden_size
    m = preset.intermediate_size
    nh = preset.num_attention_heads
    nkv = preset.num_key_value_heads
    hd = preset.head_dim
    per_block_dense = (2 * d * nh * hd) + (2 * d * nkv * hd) + (3 * d * m)
    active_dense_params = total_visits * per_block_dense + preset.vocab_size * d
    matmul_flops_per_tok = 6 * active_dense_params
    # Attention QK^T + AV per visit: 4 * seq_len * d (fwd) * 3 (fwd+bwd) = 12 * seq_len * d (half for causal -> 6)
    attn_flops_per_tok = total_visits * 6 * seq_len * d
    return {
        "preset": preset.name,
        "unique_params": NUM_PHYSICAL_BLOCKS * (per_block_dense + 2 * d) + preset.vocab_size * d + d,
        "active_params_24_visits": active_dense_params,
        "matmul_flops_per_token_fwdbwd": matmul_flops_per_tok,
        "attn_flops_per_token_fwdbwd": attn_flops_per_tok,
        "total_flops_per_token_fwdbwd": matmul_flops_per_tok + attn_flops_per_tok,
        "preset_config": asdict(preset),
    }


def make_document_causal_mask(seg_ids: torch.Tensor) -> torch.Tensor:
    """Boolean SDPA mask [B, 1, T, T] isolating packed documents while enforcing causal attention."""
    b, t = seg_ids.shape
    device = seg_ids.device
    idx = torch.arange(t, device=device)
    causal = idx[:, None] >= idx[None, :]  # [T, T]
    same_seg = (seg_ids[:, :, None] == seg_ids[:, None, :]) & (seg_ids[:, :, None] >= 0)
    return (same_seg & causal[None, :, :]).unsqueeze(1)
