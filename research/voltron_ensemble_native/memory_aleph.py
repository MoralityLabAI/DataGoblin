"""Stage G: Opt-in MemoryAlephModel integrating CausalMemory, ThermoRouter, packed isolation, CPU/INT8 tables, and incremental decoding."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from goblin_adapter import ALEPH_RMS_EPS, AlephBlock, NativeAlephModel, rotary_interleaved

# Reuse committed CausalMemory and ThermoRouter from research/voltron_ensemble/memory.py
_ENS_DIR = str(Path(__file__).resolve().parent.parent / "voltron_ensemble")
if _ENS_DIR not in sys.path:
    sys.path.insert(0, _ENS_DIR)
from memory import CausalMemory, ThermoRouter  # noqa: E402


class Int8EmbeddingTable(nn.Module):
    """Per-row symmetric INT8 table drop-in for nn.Embedding inside CausalMemory.tables."""

    def __init__(self, emb: nn.Embedding):
        super().__init__()
        w = emb.weight.detach().float()
        amax = w.abs().amax(dim=-1).clamp_min(1e-8)
        scale = (amax / 127.0).to(torch.float16)
        q = torch.clamp((w / (amax / 127.0).unsqueeze(-1)).round(), -127, 127).to(torch.int8)
        self.register_buffer("q_weight", q)
        self.register_buffer("scale", scale)

    @property
    def weight(self) -> torch.Tensor:
        # Expose device/shape sentinel compatible with CausalMemory.read (`t.weight.device`)
        return self.q_weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        q = F.embedding(idx, self.q_weight)
        s = F.embedding(idx, self.scale.unsqueeze(-1))
        return q.to(torch.float32) * s.to(torch.float32)


def quantize_causal_memory_int8(mem: CausalMemory | Any, table_device: str = "cpu") -> None:
    """Convert CausalMemory.tables to INT8 in-place and place tables on table_device."""
    if hasattr(mem, "causal_memory"):
        mem = mem.causal_memory
    dev = torch.device(table_device)
    new_tables = nn.ModuleList()
    for t in mem.tables:
        qt = Int8EmbeddingTable(t).to(dev)
        new_tables.append(qt)
    mem.tables = new_tables


class MemoryAlephModel(NativeAlephModel):
    """DataGoblin Aleph backbone + opt-in CausalMemory, ThermoRouter, packed isolation, and incremental KV cache."""

    def __init__(
        self,
        width: int = 2048,
        vocab: int = 49152,
        heads: int = 16,
        kv: int = 4,
        shell_ff: int = 8192,
        core_ff: int = 8960,
        mem_rows: int = 4096,
        mem_dim: int = 64,
        mem_loops: int = 4,
        mem_orders: tuple[int, ...] = (2, 3, 4),
        beta_max: float = 4.0,
        shared_gate: bool = False,
    ):
        super().__init__(width=width, vocab=vocab, heads=heads, kv=kv, shell_ff=shell_ff, core_ff=core_ff)
        self.shared_gate = shared_gate
        self.mem_loops = mem_loops
        self.causal_memory = CausalMemory(width=width, rows=mem_rows, dim=mem_dim, loops=mem_loops, orders=mem_orders)
        self.thermo_router = ThermoRouter(width=width, loops=mem_loops, beta_max=beta_max)
        self.mem_gate_scale = 1.0

    def load_backbone_from_native(self, weights_path: str | Path, dtype: torch.dtype = torch.bfloat16) -> None:
        from safetensors.torch import load_file
        sd = {k: v.to(dtype) for k, v in load_file(str(weights_path)).items()}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys loading backbone: {unexpected}"
        assert all(k.startswith(("causal_memory.", "thermo_router.")) for k in missing), f"Missing backbone keys: {missing}"

    def _apply_loop_memory(self, x: torch.Tensor, mem_vec: torch.Tensor, loop_idx: int, enabled: bool) -> torch.Tensor:
        if not enabled:
            return x
        g_idx = 0 if self.shared_gate else min(loop_idx, len(self.causal_memory.gates) - 1)
        return self.causal_memory(x, mem_vec, g_idx, enabled=True)

    def _packed_sdpa_mask(self, segments: torch.Tensor | None, q_len: int, kv_len: int, offset: int = 0) -> torch.Tensor | None:
        if segments is None:
            return None
        # Causal + same-segment mask: [B, 1, q_len, kv_len]
        b = segments.shape[0]
        dev = segments.device
        q_pos = torch.arange(offset, offset + q_len, device=dev)[:, None]
        k_pos = torch.arange(0, kv_len, device=dev)[None, :]
        causal = k_pos <= q_pos
        q_seg = segments[:, offset : offset + q_len, None]
        k_seg = segments[:, :kv_len][:, None, :]
        seg_ok = (q_seg == k_seg)
        return causal.unsqueeze(0).unsqueeze(1) & seg_ok.unsqueeze(1)

    def _block_forward(
        self,
        block: AlephBlock,
        x: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, t, d = x.shape
        z = block.n1(x)
        q = rotary_interleaved(block.q(z).view(b, t, block.h, block.k).transpose(1, 2), positions)
        k = rotary_interleaved(block.kp(z).view(b, t, block.kv, block.k).transpose(1, 2), positions)
        v = block.v(z).view(b, t, block.kv, block.k).transpose(1, 2)
        if kv_cache is not None and "k" in kv_cache:
            k = torch.cat([kv_cache["k"], k], dim=2)
            v = torch.cat([kv_cache["v"], v], dim=2)
        new_cache = {"k": k, "v": v}
        k_rep = k.repeat_interleave(block.h // block.kv, dim=1)
        v_rep = v.repeat_interleave(block.h // block.kv, dim=1)
        is_causal = attn_mask is None and (kv_cache is None or "k" not in kv_cache) and t > 1
        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=is_causal)
        x = x + block.o(attn.transpose(1, 2).reshape(b, t, d))
        z2 = block.n2(x)
        return x + block.down(F.silu(block.gate(z2)) * block.up(z2)), new_cache

    def forward_memory_trace(
        self,
        input_ids: torch.Tensor,
        r: int = 2,
        s: int = 1,
        mask: torch.Tensor | None = None,
        segments: torch.Tensor | None = None,
        memory_enabled: bool = True,
        thermo_enabled: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Full sequence forward preserving exact equivalence to NativeAlephModel when disabled."""
        if not memory_enabled and not thermo_enabled and segments is None:
            logits, _ = self.forward_with_trace(input_ids, r=r, s=s)
            return logits, {"beta": None, "gates": []}

        b, t = input_ids.shape
        positions = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, -1)
        attn_mask = self._packed_sdpa_mask(segments, t, t, offset=0)
        mem_vec = self.causal_memory.read(input_ids, mask=mask, segments=segments) if memory_enabled else None

        x = self.embed(input_ids)
        # Visit block 0
        x, _ = self._block_forward(self.blocks[0], x, positions, attn_mask=attn_mask)

        gates = []
        for loop_idx in range(r):
            if memory_enabled:
                g_idx = 0 if self.shared_gate else min(loop_idx, len(self.causal_memory.gates) - 1)
                g_val = torch.sigmoid(self.causal_memory.gates[g_idx](x))
                gates.append(float(g_val.mean().item()))
                x = x + g_val * mem_vec.to(x)
            for phys in range(1, 11):
                x, _ = self._block_forward(self.blocks[phys], x, positions, attn_mask=attn_mask)

        for _ in range(s):
            for phys in (11, 12):
                x, _ = self._block_forward(self.blocks[phys], x, positions, attn_mask=attn_mask)
        x, _ = self._block_forward(self.blocks[13], x, positions, attn_mask=attn_mask)

        h_pre = self.norm(x)
        logits = F.linear(h_pre, self.embed.weight)
        beta = None
        if thermo_enabled:
            l_idx = min(max(r - 1, 0), len(self.thermo_router.heads) - 1)
            logits, beta = self.thermo_router(h_pre, logits, l_idx)
        return logits, {"beta": beta, "gates": gates, "hidden_pre": h_pre}

    def init_incremental_state(self) -> dict[str, Any]:
        return {"seen_ids": None, "kv": {}}

    @torch.inference_mode()
    def forward_incremental(
        self,
        new_ids: torch.Tensor,
        state: dict[str, Any],
        r: int = 2,
        s: int = 1,
        memory_enabled: bool = True,
        thermo_enabled: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Incremental KV+n-gram-history decoding matching forward_memory_trace on unmasked sequences."""
        prev_ids = state["seen_ids"]
        offset = 0 if prev_ids is None else prev_ids.shape[1]
        full_ids = new_ids if prev_ids is None else torch.cat([prev_ids, new_ids], dim=1)
        # Only need last (max_order - 1 + new_len) tokens to compute exact causal n-grams for new tokens!
        ctx_need = max(self.causal_memory.orders) - 1 + new_ids.shape[1]
        window_ids = full_ids[:, -ctx_need:]
        q_len = new_ids.shape[1]
        positions = torch.arange(offset, offset + q_len, device=new_ids.device).unsqueeze(0).expand(new_ids.shape[0], -1)

        mem_vec = None
        if memory_enabled:
            mem_win = self.causal_memory.read(window_ids)
            mem_vec = mem_win[:, -q_len:, :]

        x = self.embed(new_ids)
        kv = state["kv"]
        x, kv[0] = self._block_forward(self.blocks[0], x, positions, kv_cache=kv.get(0))
        visit_idx = 1
        for loop_idx in range(r):
            if memory_enabled:
                x = self._apply_loop_memory(x, mem_vec, loop_idx, enabled=True)
            for phys in range(1, 11):
                x, kv[visit_idx] = self._block_forward(self.blocks[phys], x, positions, kv_cache=kv.get(visit_idx))
                visit_idx += 1
        for _ in range(s):
            for phys in (11, 12):
                x, kv[visit_idx] = self._block_forward(self.blocks[phys], x, positions, kv_cache=kv.get(visit_idx))
                visit_idx += 1
        x, kv[visit_idx] = self._block_forward(self.blocks[13], x, positions, kv_cache=kv.get(visit_idx))

        h_pre = self.norm(x)
        logits = F.linear(h_pre, self.embed.weight)
        if thermo_enabled:
            l_idx = min(max(r - 1, 0), len(self.thermo_router.heads) - 1)
            logits, _ = self.thermo_router(h_pre, logits, l_idx)
        state["seen_ids"] = full_ids
        return logits, state
