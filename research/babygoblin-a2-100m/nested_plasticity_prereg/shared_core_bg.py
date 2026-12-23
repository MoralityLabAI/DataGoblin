"""Exact 14-physical-block shared-core BabyGoblin model supporting Direct, A2, and A2-VSI.

Folds exported unrolled 24-layer llama24/ checkpoints (Direct or A2) back into the true
14-block shared-core parameterization (1 prelude + 10 shared core + 3 coda, tied embed),
asserting bitwise-exact identity across both visits of every shared core block.

A2-VSI (visit-specific interface variant) follows Aleph Loop Tournament §2:
  - Each core block (1..10) gets learnable RMSNorm delta vectors d_n1, d_n2 initialized to 0.
  - Visit 1 applies gain (g + d); Visit 2 applies gain (g - d).
  - Total extra params: 10 * 2 * 2048 = 40,960 (no-decay AdamW group).
  - With d=0, logits and shared-parameter gradients match A2 identically.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

DIRECT_ORDER: tuple[int, ...] = (0, *range(1, 11), *range(1, 11), 11, 12, 13)
A2_ORDER: tuple[int, ...] = (0, *range(1, 6), *range(1, 6), *range(6, 11), *range(6, 11), 11, 12, 13)

SCHEDULES: dict[str, tuple[int, ...]] = {
    "direct": DIRECT_ORDER,
    "a2": A2_ORDER,
    "a2_vsi": A2_ORDER,
}

# Precompute (visit_number_0_or_1) for each executed layer index 0..23
def visit_slots(arch: str) -> tuple[tuple[int, int], ...]:
    order = SCHEDULES[arch]
    seen: dict[int, int] = {}
    slots = []
    for bid in order:
        vn = seen.get(bid, 0)
        seen[bid] = vn + 1
        slots.append((bid, vn))
    return tuple(slots)


def rms_norm_with_gain(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * r) * gain.float()


def apply_half_split_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


class SharedCoreBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_heads: int, n_kv: int, head_dim: int, eps: float, is_core: bool, use_vsi: bool):
        super().__init__()
        self.hidden = hidden
        self.intermediate = intermediate
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.eps = eps
        self.is_core = is_core
        self.use_vsi = use_vsi and is_core

        self.input_layernorm = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        if self.use_vsi:
            self.d_n1 = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
            self.d_n2 = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        else:
            self.register_parameter("d_n1", None)
            self.register_parameter("d_n2", None)

        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False, dtype=torch.bfloat16)
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        visit_num: int,
        vsi_enabled: bool = True,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = h.shape
        g1 = self.input_layernorm
        g2 = self.post_attention_layernorm
        if self.use_vsi and vsi_enabled:
            sign = 1.0 if visit_num == 0 else -1.0
            g1 = g1.float() + sign * self.d_n1
            g2 = g2.float() + sign * self.d_n2

        z = rms_norm_with_gain(h, g1, self.eps).to(torch.bfloat16)
        q = self.q_proj(z).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)

        q = apply_half_split_rope(q.float(), cos, sin).to(torch.bfloat16)
        k = apply_half_split_rope(k.float(), cos, sin).to(torch.bfloat16)
        # Avoid PyTorch enable_gqa+mask MATH fallback
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        if attn_mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        h = h + self.o_proj(a.transpose(1, 2).reshape(b, t, d)).to(h.dtype)

        z2 = rms_norm_with_gain(h, g2, self.eps).to(torch.bfloat16)
        ff = F.silu(self.gate_proj(z2)) * self.up_proj(z2)
        h = h + self.down_proj(ff).to(h.dtype)
        return h


class LoRALinear(nn.Module):
    """Lightweight exact LoRA wrapper compatible with shared-core blocks."""
    def __init__(self, base: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


class SharedCoreBabyGoblin(nn.Module):
    def __init__(self, cfg: dict[str, Any], arch: str):
        super().__init__()
        self.cfg = cfg
        self.arch = arch
        self.order = SCHEDULES[arch]
        self.slots = visit_slots(arch)
        self.hidden = int(cfg["hidden_size"])
        self.intermediate = int(cfg["intermediate_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.vocab_size = int(cfg["vocab_size"])
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg["rope_theta"])
        self.max_pos = int(cfg["max_position_embeddings"])
        self.use_vsi = arch == "a2_vsi"

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList([
            SharedCoreBlock(
                hidden=self.hidden,
                intermediate=self.intermediate,
                n_heads=self.n_heads,
                n_kv=self.n_kv,
                head_dim=self.head_dim,
                eps=self.eps,
                is_core=(1 <= bid <= 10),
                use_vsi=self.use_vsi,
            )
            for bid in range(14)
        ])
        self.norm = nn.Parameter(torch.ones(self.hidden, dtype=torch.bfloat16))

        # Precompute half-split RoPE cos/sin
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(self.max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, D]
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        grad_ckpt: bool = False,
        vsi_enabled: bool = True,
        collect_visits: list[int] | None = None,
        attn_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        b, t = input_ids.shape
        if pos_ids is None:
            cos = self.rope_cos[:, :, :t, :]
            sin = self.rope_sin[:, :, :t, :]
        else:
            # pos_ids: [B, T]
            cos = self.rope_cos[0, 0, pos_ids, :].unsqueeze(1)
            sin = self.rope_sin[0, 0, pos_ids, :].unsqueeze(1)

        h = self.embed_tokens(input_ids).to(torch.bfloat16)
        wanted = set(collect_visits) if collect_visits is not None else set()
        captured: dict[int, torch.Tensor] = {}

        for vi, (bid, vn) in enumerate(self.slots):
            blk = self.blocks[bid]
            if grad_ckpt and self.training:
                h = checkpoint(blk, h, cos, sin, vn, vsi_enabled, attn_mask, use_reentrant=False)
            else:
                h = blk(h, cos, sin, vn, vsi_enabled=vsi_enabled, attn_mask=attn_mask)
            if vi in wanted:
                captured[vi] = h
        return h, captured

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        grad_ckpt: bool = False,
        vsi_enabled: bool = True,
        collect_visits: list[int] | None = None,
        attn_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        h, captured = self.forward_hidden(
            input_ids,
            grad_ckpt=grad_ckpt,
            vsi_enabled=vsi_enabled,
            collect_visits=collect_visits,
            attn_mask=attn_mask,
            pos_ids=pos_ids,
        )
        z = rms_norm_with_gain(h, self.norm, self.eps).to(torch.bfloat16)
        logits = F.linear(z, self.embed_tokens.weight)  # tied lm_head
        return logits, captured

    def apply_lora(self, r: int = 32, alpha: int = 64, seed: int = 20261222) -> tuple[list[nn.Parameter], int]:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for p in self.parameters():
            p.requires_grad_(False)
        lora_params: list[nn.Parameter] = []
        proj_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        for blk in self.blocks:
            for pn in proj_names:
                lin = getattr(blk, pn)
                wrapped = LoRALinear(lin, r=r, alpha=alpha)
                setattr(blk, pn, wrapped)
                lora_params.extend([wrapped.lora_A, wrapped.lora_B])
        return lora_params, sum(p.numel() for p in lora_params)

    def vsi_params(self) -> list[nn.Parameter]:
        out = []
        for blk in self.blocks:
            if blk.use_vsi:
                out.extend([blk.d_n1, blk.d_n2])
        return out

    def vsi_norm_ratios(self) -> dict[str, dict[str, float]]:
        out = {}
        for bid, blk in enumerate(self.blocks):
            if blk.use_vsi:
                r1 = float(blk.d_n1.detach().float().norm() / max(1e-8, float(blk.input_layernorm.detach().float().norm())))
                r2 = float(blk.d_n2.detach().float().norm() / max(1e-8, float(blk.post_attention_layernorm.detach().float().norm())))
                out[f"blk_{bid}"] = {"d_n1_over_g1": round(r1, 6), "d_n2_over_g2": round(r2, 6)}
        return out


def fold_llama24_into_shared_core(llama24_dir: Path, arch: str, device: torch.device | str = "cuda:0") -> tuple[SharedCoreBabyGoblin, dict[str, Any]]:
    cfg = json.loads((llama24_dir / "config.json").read_text(encoding="utf-8"))
    sd = load_file(str(llama24_dir / "model.safetensors"), device="cpu")
    model = SharedCoreBabyGoblin(cfg, arch=arch)

    order = SCHEDULES[arch]
    seen_first: dict[int, int] = {}
    max_pair_diff = 0.0
    proj_map = [
        ("input_layernorm.weight", "input_layernorm"),
        ("post_attention_layernorm.weight", "post_attention_layernorm"),
        ("self_attn.q_proj.weight", "q_proj.weight"),
        ("self_attn.k_proj.weight", "k_proj.weight"),
        ("self_attn.v_proj.weight", "v_proj.weight"),
        ("self_attn.o_proj.weight", "o_proj.weight"),
        ("mlp.gate_proj.weight", "gate_proj.weight"),
        ("mlp.up_proj.weight", "up_proj.weight"),
        ("mlp.down_proj.weight", "down_proj.weight"),
    ]

    with torch.no_grad():
        model.embed_tokens.weight.copy_(sd["model.embed_tokens.weight"].to(torch.bfloat16))
        model.norm.copy_(sd["model.norm.weight"].to(torch.bfloat16))
        for li, bid in enumerate(order):
            prefix = f"model.layers.{li}"
            if bid not in seen_first:
                seen_first[bid] = li
                blk = model.blocks[bid]
                for src_k, dst_k in proj_map:
                    t = sd[f"{prefix}.{src_k}"].to(torch.bfloat16)
                    if "." in dst_k:
                        sub, attr = dst_k.split(".")
                        getattr(getattr(blk, sub), attr).copy_(t)
                    else:
                        getattr(blk, dst_k).copy_(t)
            else:
                prev = f"model.layers.{seen_first[bid]}"
                for src_k, _ in proj_map:
                    d = float((sd[f"{prefix}.{src_k}"].float() - sd[f"{prev}.{src_k}"].float()).abs().max())
                    if d > max_pair_diff:
                        max_pair_diff = d

    assert max_pair_diff == 0.0, f"Shared-core folding mismatch for {arch}: max_pair_diff={max_pair_diff}"
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_vsi = sum(p.numel() for p in model.vsi_params())
    receipt = {
        "arch": arch,
        "order": list(order),
        "max_shared_pair_diff": max_pair_diff,
        "unique_params": n_params,
        "vsi_params": n_vsi,
        "llama24_dir": str(llama24_dir),
    }
    del sd
    return model, receipt
