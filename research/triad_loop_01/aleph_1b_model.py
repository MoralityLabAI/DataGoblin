"""Self-contained BF16 Aleph-A-1B (DataGoblin looped transformer, 14 physical -> 24 executed blocks).

Matches MoralityLabAI/DataGoblin RECIPE.json (SHA-256 58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87):
  - Unique parameters: 999,352,320 (14 blocks + tied 49,152x2048 SmolLM2 embed/lm_head + final RMSNorm)
  - Logical execution schedule (R=2, S=1): [0, 1..10, 1..10, 11, 12, 13] (24 executed blocks)
  - Width 2048, 16 query heads, 4 KV heads (GQA 4:1), head_dim=128, RoPE base 10,000, Pre-RMSNorm
  - Shell blocks {0, 11, 12, 13}: ff=8,192; Core blocks {1..10}: ff=8,960 (SwiGLU: silu(gate) * up -> down)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact interleaved RoPE matching DataGoblin colab10m.py::rotary."""
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class AlephA1B(nn.Module):
    """Exact BF16 Aleph-A-1B looped causal LM (14 physical blocks, 24 logical depth steps)."""

    SCHEDULE_R2: Tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)

    def __init__(self, safetensors_path: Path, device: torch.device, rope_base: float = 10000.0, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.device = device
        self.E = 2048
        self.H = 16
        self.KV_H = 4
        self.Dh = 128
        self.kv_groups = self.H // self.KV_H
        self.norm_eps = norm_eps
        self.rope_base = rope_base

        sd = load_file(str(safetensors_path), device="cpu")
        self.w: Dict[str, torch.Tensor] = {
            k: v.to(device=device, dtype=torch.bfloat16).detach() for k, v in sd.items()
        }
        del sd

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.Dh, 2, dtype=torch.float32, device=device) / self.Dh))
        pos = torch.arange(4096, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, inv_freq)
        self.cos = freqs.cos().to(torch.bfloat16)[None, None, :, :]  # [1, 1, S, Dh/2]
        self.sin = freqs.sin().to(torch.bfloat16)[None, None, :, :]

    def _run_block(
        self,
        x: torch.Tensor,
        blk_idx: int,
        step_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> torch.Tensor:
        B, S, E = x.shape
        p = f"blocks.{blk_idx}"
        h = _rms_norm(x, self.w[f"{p}.n1.weight"], self.norm_eps)
        q = F.linear(h, self.w[f"{p}.q.weight"]).view(B, S, self.H, self.Dh).transpose(1, 2)
        k = F.linear(h, self.w[f"{p}.kp.weight"]).view(B, S, self.KV_H, self.Dh).transpose(1, 2)
        v = F.linear(h, self.w[f"{p}.v.weight"]).view(B, S, self.KV_H, self.Dh).transpose(1, 2)

        q = _apply_rope_interleaved(q, cos, sin)
        k = _apply_rope_interleaved(k, cos, sin)

        if kv_cache is not None:
            prev = kv_cache[step_idx]
            if prev is not None:
                k = torch.cat([prev[0], k], dim=2)
                v = torch.cat([prev[1], v], dim=2)
            kv_cache[step_idx] = (k, v)

        k_att = k.repeat_interleave(self.kv_groups, dim=1)
        v_att = v.repeat_interleave(self.kv_groups, dim=1)

        Sq, Sk = q.shape[2], k_att.shape[2]
        if Sq == Sk:
            ay = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(Sq > 1))
        elif Sq == 1:
            ay = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            past = Sk - Sq
            mask = torch.ones((Sq, Sk), dtype=torch.bool, device=x.device)
            mask[:, past:] = torch.tril(torch.ones((Sq, Sq), dtype=torch.bool, device=x.device))
            ay = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)

        aout = F.linear(ay.transpose(1, 2).contiguous().view(B, S, E), self.w[f"{p}.o.weight"])
        x = x + aout

        h2 = _rms_norm(x, self.w[f"{p}.n2.weight"], self.norm_eps)
        gate = F.linear(h2, self.w[f"{p}.gate.weight"])
        up = F.linear(h2, self.w[f"{p}.up.weight"])
        mout = F.linear(F.silu(gate) * up, self.w[f"{p}.down.weight"])
        return x + mout

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        pos_offset: int = 0,
        n_core_passes: int = 2,
    ) -> torch.Tensor:
        sched = (0,) + tuple(range(1, 11)) * n_core_passes + (11, 12, 13)
        B, S = input_ids.shape
        cos = self.cos[:, :, pos_offset : pos_offset + S, :]
        sin = self.sin[:, :, pos_offset : pos_offset + S, :]
        x = F.embedding(input_ids, self.w["embed.weight"])
        for step_idx, blk_idx in enumerate(sched):
            x = self._run_block(x, blk_idx, step_idx, cos, sin, kv_cache=kv_cache)
        x = _rms_norm(x, self.w["norm.weight"], self.norm_eps)
        return F.linear(x, self.w["embed.weight"])

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        eos_token_ids: Optional[set[int]] = None,
        n_core_passes: int = 2,
    ) -> List[int]:
        eos = eos_token_ids if eos_token_ids is not None else {0, 2}
        n_steps = 4 + 10 * n_core_passes
        kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * n_steps
        logits = self.forward_logits(input_ids, kv_cache=kv, pos_offset=0, n_core_passes=n_core_passes)
        nxt = int(logits[0, -1].argmax().item())
        out: List[int] = []
        pos = int(input_ids.shape[1])
        for step in range(max_new_tokens):
            if nxt in eos:
                break
            out.append(nxt)
            if step + 1 >= max_new_tokens or pos >= 2046:
                break
            tok_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            logits = self.forward_logits(tok_t, kv_cache=kv, pos_offset=pos, n_core_passes=n_core_passes)
            nxt = int(logits[0, -1].argmax().item())
            pos += 1
        return out
