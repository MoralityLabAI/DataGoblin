"""Native Aleph Direct-A BF16 CUDA engine with Phases A/B/C execution paths.

Implements exact Aleph Direct-A architecture (14 physical blocks, 24 visits
[0, 1..10, 1..10, 11, 12, 13], interleaved RoPE base 10000, pre-RMSNorm
eps=1.1920929e-7, GQA 16Q/4KV, SwiGLU, tied embeddings, 999,352,320 params)
with:
  - C0: Eager dynamic torch.cat KV cache + full-logit return (AFG-03/04 baseline)
  - C1: Pre-allocated static per-visit KV cache + O(1) zero-copy rollback
  - C2: Compact GPU argmax + accepted-prefix return (FG-X5.10 GPU port)
  - C3: GPU-resident suffix/periodic proposal ring buffer + fused block scoring
  - C4: CUDA Graph capture for verify_step(B, W) across W in {1, 2, 4, 8, 16, 32}
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import CHECKPOINT_BYTES, PARAMETERS, PHYSICAL_BLOCKS, TARGET_WORD
from .telemetry import sha256_file

RMS_EPS = float(torch.finfo(torch.float32).eps)  # 1.1920928955078125e-07


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = RMS_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()


class DirectABlock(nn.Module):
    def __init__(self, width: int, heads: int, kv_heads: int, ff: int):
        super().__init__()
        self.h = heads
        self.kv = kv_heads
        self.k = width // heads
        self.n1 = RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kp = nn.Linear(width, kv_heads * self.k, bias=False)
        self.v = nn.Linear(width, kv_heads * self.k, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.n2 = RMSNorm(width)
        self.gate = nn.Linear(width, ff, bias=False)
        self.up = nn.Linear(width, ff, bias=False)
        self.down = nn.Linear(ff, width, bias=False)


class AlephDirectA(nn.Module):
    """Exact native 14-block / 24-visit Direct-A model matching model.safetensors."""

    def __init__(
        self,
        width: int = 2048,
        vocab: int = 49152,
        heads: int = 16,
        kv_heads: int = 4,
        shell_ff: int = 8192,
        core_ff: int = 8960,
    ):
        super().__init__()
        self.width = width
        self.vocab = vocab
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            DirectABlock(width, heads, kv_heads, core_ff if 1 <= i <= 10 else shell_ff)
            for i in range(PHYSICAL_BLOCKS)
        )
        self.norm = RMSNorm(width)

    def schedule_word(self, loops: int = 2) -> tuple[int, ...]:
        core = tuple(range(1, 11)) * loops
        return (0, *core, 11, 12, 13)


def mini_model(seed: int = 404) -> AlephDirectA:
    """Compact width-64 model with the exact 14-block / 24-visit topology for CPU CI."""
    torch.manual_seed(seed)
    m = AlephDirectA(width=64, vocab=128, heads=4, kv_heads=2, shell_ff=160, core_ff=192)
    return m.eval().requires_grad_(False)


def weights_digest(model: nn.Module) -> str:
    """Fast deterministic digest over frozen weights (handles BF16 cleanly via uint16 view)."""
    h = hashlib.sha256()
    for name in sorted(model.state_dict()):
        t = model.state_dict()[name].detach().cpu().contiguous()
        h.update(f"{name}:{t.dtype}:{tuple(t.shape)}".encode())
        raw = t.view(torch.uint16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes()
        h.update(raw)
    return h.hexdigest()


def load_native_checkpoint(
    path: Path,
    expected_sha256: str | None = None,
    *,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    max_cuda_gib: float = 10.0,
) -> tuple[AlephDirectA, dict]:
    """Strict native load; streams tensors straight to GPU and pre-casts linear weights to BF16."""
    from safetensors import safe_open

    path = Path(path).resolve()
    size = path.stat().st_size
    if size != CHECKPOINT_BYTES:
        raise ValueError(f"unexpected native checkpoint size {size} != {CHECKPOINT_BYTES}")
    actual_sha = sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"checkpoint sha256 mismatch: {actual_sha} != {expected_sha256}")

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        frac = min(0.95, max(0.1, max_cuda_gib / total_gib))
        torch.cuda.set_per_process_memory_fraction(frac, dev)

    with torch.device("meta"):
        model = AlephDirectA()
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    state = {}
    t0 = time.perf_counter()
    with safe_open(str(path), framework="pt", device=str(dev)) as f:
        if set(f.keys()) != set(expected):
            raise ValueError("native state_dict key mismatch")
        for k in expected:
            v = f.get_tensor(k)
            if tuple(v.shape) != expected[k] or v.dtype != torch.float32:
                raise ValueError(f"native tensor geometry/precision mismatch: {k}")
            # INFER-PRECAST-BF16: keep tiny RMSNorm weights FP32, pre-cast dense matrices to target dtype
            is_norm = k.endswith(".n1.weight") or k.endswith(".n2.weight") or k == "norm.weight"
            state[k] = v if is_norm else v.to(dtype)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("native parameter count mismatch")
    model.eval().requires_grad_(False)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    meta = {
        "checkpoint_sha256": actual_sha,
        "checkpoint_bytes": size,
        "parameters": PARAMETERS,
        "dtype": str(dtype),
        "device": str(dev),
        "load_seconds": round(time.perf_counter() - t0, 3),
        "weights_digest": weights_digest(model),
    }
    return model, meta


class RoPETable:
    """Precomputed interleaved RoPE cos/sin table (zero allocation, CUDA-Graph safe)."""

    def __init__(self, head_dim: int, max_seq: int, device: torch.device, dtype: torch.dtype):
        freq = 10000.0 ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        pos = torch.arange(max_seq, device=device, dtype=torch.float32)
        phase = pos[:, None] * freq[None, :]
        self.cos = phase.cos().to(dtype)  # [max_seq, head_dim // 2]
        self.sin = phase.sin().to(dtype)

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, K]; positions: [T] or [B, T]
        if positions.ndim == 1:
            c = self.cos.index_select(0, positions)[None, None, :, :]
            s = self.sin.index_select(0, positions)[None, None, :, :]
        else:
            c = self.cos[positions][:, None, :, :]
            s = self.sin[positions][:, None, :, :]
        a = x[..., ::2]
        b = x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


def _bf16_tc_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Bit-invariant BF16 TensorCore linear: routes M=1 through the same M>=2 cuBLAS GEMM tile."""
    if x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0] == 1 and x.shape[1] == 1:
        return F.linear(x.expand(1, 2, -1).contiguous(), weight)[:, :1, :]
    return F.linear(x, weight)


def _gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    is_causal: bool = False,
    fp32_scores: bool = True,
) -> torch.Tensor:
    """Exact GQA attention; fp32_scores keeps attention matmuls M-invariant for exact greedy parity across W."""
    _b, h, tq, d = q.shape
    kv = k.shape[1]
    rep = h // kv
    k_exp = k.repeat_interleave(rep, dim=1)
    v_exp = v.repeat_interleave(rep, dim=1)
    if fp32_scores:
        scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * (d ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        elif is_causal:
            cm = torch.ones((tq, k_exp.shape[2]), device=q.device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~cm[None, None], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v_exp.float()).to(q.dtype)
    return F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, is_causal=is_causal and mask is None)


class StaticKVCache:
    """Pre-allocated static per-visit KV cache with O(1) zero-copy rollback."""

    def __init__(
        self,
        num_visits: int,
        batch_size: int,
        kv_heads: int,
        max_seq: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_visits = num_visits
        self.batch_size = batch_size
        self.kv_heads = kv_heads
        self.max_seq = max_seq
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.k = torch.zeros((num_visits, batch_size, kv_heads, max_seq, head_dim), device=device, dtype=dtype)
        self.v = torch.zeros((num_visits, batch_size, kv_heads, max_seq, head_dim), device=device, dtype=dtype)
        self.length = 0

    def reset(self) -> None:
        self.length = 0

    def rollback(self, new_len: int) -> None:
        if not 0 <= new_len <= self.length:
            raise ValueError(f"invalid rollback {new_len} (current {self.length})")
        self.length = new_len

    @property
    def allocated_bytes(self) -> int:
        return int(self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size())


class EagerDynamicCache:
    """C0 baseline: list-based torch.cat KV cache matching AFG-03/04 eager semantics."""

    def __init__(self, num_visits: int):
        self.num_visits = num_visits
        self.k: list[torch.Tensor | None] = [None] * num_visits
        self.v: list[torch.Tensor | None] = [None] * num_visits
        self.length = 0

    def rollback(self, new_len: int) -> None:
        if not 0 <= new_len <= self.length:
            raise ValueError(f"invalid rollback {new_len} (current {self.length})")
        for i in range(self.num_visits):
            if self.k[i] is not None:
                self.k[i] = self.k[i][:, :, :new_len, :].contiguous()
                self.v[i] = self.v[i][:, :, :new_len, :].contiguous()
        self.length = new_len


@dataclass
class StepGraph:
    """Captured CUDA Graph for static-capacity verify_step(B, W)."""
    graph: torch.cuda.CUDAGraph
    batch_size: int
    width: int
    cap: int
    in_ids: torch.Tensor
    in_pos: torch.Tensor
    in_mask: torch.Tensor
    out_argmax: torch.Tensor
    out_margins: torch.Tensor
    out_entropy: torch.Tensor


class NativeGPUFloodgatesEngine:
    """Unified BF16 CUDA engine supporting C0..C4, incremental K, adapters, and subspace probes."""

    def __init__(
        self,
        model: AlephDirectA,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_seq: int = 2304,
        fp32_attn_scores: bool = True,
    ):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.max_seq = max_seq
        self.fp32_attn_scores = fp32_attn_scores
        self.rope = RoPETable(model.head_dim, max_seq, device, dtype)
        self._graphs: dict[tuple[int, int, int, int, bool], StepGraph] = {}
        self._cache_pool: dict[tuple[int, int], StaticKVCache] = {}
        self._proposer_pool: dict[int, GPUSuffixProposer] = {}
        self.col_idx = torch.arange(max_seq, device=device, dtype=torch.long)

    def get_gpu_proposer(self, batch_size: int) -> GPUSuffixProposer:
        """Return a pooled GPU suffix proposer (stable addresses for CUDA Graph reuse)."""
        prop = self._proposer_pool.get(batch_size)
        if prop is None:
            prop = GPUSuffixProposer(batch_size, self.max_seq + 16, self.device)
            self._proposer_pool[batch_size] = prop
        return prop

    def get_static_cache(self, batch_size: int, needed_seq: int) -> StaticKVCache:
        """Return a pooled StaticKVCache (stable GPU addresses for CUDA Graph reuse)."""
        cap = self._bucket_cap(needed_seq)
        key = (batch_size, cap)
        cache = self._cache_pool.get(key)
        if cache is None:
            cache = StaticKVCache(
                len(TARGET_WORD),
                batch_size,
                self.model.kv_heads,
                cap,
                self.model.head_dim,
                self.device,
                self.dtype,
            )
            self._cache_pool[key] = cache
        cache.reset()
        return cache

    def _run_block_eager(
        self,
        block: DirectABlock,
        h: torch.Tensor,
        positions: torch.Tensor,
        cache: EagerDynamicCache,
        visit: int,
    ) -> torch.Tensor:
        b, t, d = h.shape
        z = block.n1(h).to(self.dtype)
        q = self.rope.apply(_bf16_tc_linear(z, block.q.weight).view(b, t, block.h, block.k).transpose(1, 2), positions)
        k_new = self.rope.apply(
            _bf16_tc_linear(z, block.kp.weight).view(b, t, block.kv, block.k).transpose(1, 2), positions
        )
        v_new = _bf16_tc_linear(z, block.v.weight).view(b, t, block.kv, block.k).transpose(1, 2)
        if cache.k[visit] is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat((cache.k[visit], k_new), dim=2)
            v_all = torch.cat((cache.v[visit], v_new), dim=2)
        cache.k[visit], cache.v[visit] = k_all, v_all
        total = k_all.shape[2]
        old = total - t
        row = torch.arange(old, total, device=h.device)[:, None]
        col = torch.arange(total, device=h.device)[None, :]
        mask = (col <= row)[None, None]
        a = _gqa_attention(q, k_all, v_all, mask, fp32_scores=self.fp32_attn_scores)
        h = h + _bf16_tc_linear(a.transpose(1, 2).reshape(b, t, d), block.o.weight).float()
        z2 = block.n2(h).to(self.dtype)
        g = F.silu(_bf16_tc_linear(z2, block.gate.weight))
        u = _bf16_tc_linear(z2, block.up.weight)
        return h + _bf16_tc_linear(g * u, block.down.weight).float()

    @torch.inference_mode()
    def forward_eager(
        self,
        ids: torch.Tensor,
        cache: EagerDynamicCache,
        *,
        word: tuple[int, ...] = TARGET_WORD,
    ) -> torch.Tensor:
        _b, t = ids.shape
        old = cache.length
        positions = torch.arange(old, old + t, device=self.device, dtype=torch.long)
        h = self.model.embed(ids).float()
        for visit, phys in enumerate(word):
            h = self._run_block_eager(self.model.blocks[phys], h, positions, cache, visit)
        cache.length = old + t
        return _bf16_tc_linear(self.model.norm(h).to(self.dtype), self.model.embed.weight).float()

    def _run_block_static(
        self,
        block: DirectABlock,
        h: torch.Tensor,
        positions: torch.Tensor,
        cache: StaticKVCache,
        visit: int,
        cap: int,
        mask: torch.Tensor,
        *,
        adapter_core=None,
        kv_transport=None,
        kv_source_visit: int | None = None,
    ) -> torch.Tensor:
        b, t, d = h.shape
        z = block.n1(h).to(self.dtype)
        q_lin = _bf16_tc_linear(z, block.q.weight)
        k_lin = _bf16_tc_linear(z, block.kp.weight)
        v_lin = _bf16_tc_linear(z, block.v.weight)
        if adapter_core is not None:
            q_lin = q_lin + adapter_core.q(z).to(self.dtype)
            v_lin = v_lin + adapter_core.v(z).to(self.dtype)
        q = self.rope.apply(q_lin.view(b, t, block.h, block.k).transpose(1, 2), positions)
        k_new = self.rope.apply(k_lin.view(b, t, block.kv, block.k).transpose(1, 2), positions)
        v_new = v_lin.view(b, t, block.kv, block.k).transpose(1, 2)

        if kv_source_visit is None:
            cache.k[visit].index_copy_(2, positions, k_new)
            cache.v[visit].index_copy_(2, positions, v_new)
            k_all = cache.k[visit, :, :, :cap, :]
            v_all = cache.v[visit, :, :, :cap, :]
        else:
            # Mature-cache read for shallow-loop drafting (does not mutate target KV!)
            k_pre = cache.k[kv_source_visit, :, :, :cap, :]
            v_pre = cache.v[kv_source_visit, :, :, :cap, :]
            if kv_transport is not None:
                k_pre, v_pre = kv_transport(k_pre, v_pre)
            k_all = torch.cat((k_pre, k_new), dim=2)
            v_all = torch.cat((v_pre, v_new), dim=2)
        a = _gqa_attention(q, k_all, v_all, mask, fp32_scores=self.fp32_attn_scores)
        o_in = a.transpose(1, 2).reshape(b, t, d)
        o_out = _bf16_tc_linear(o_in, block.o.weight)
        if adapter_core is not None:
            o_out = o_out + adapter_core.o(o_in).to(self.dtype)
        h = h + o_out.float()
        z2 = block.n2(h).to(self.dtype)
        g = F.silu(_bf16_tc_linear(z2, block.gate.weight))
        u = _bf16_tc_linear(z2, block.up.weight)
        return h + _bf16_tc_linear(g * u, block.down.weight).float()

    @torch.inference_mode()
    def prefill_static(
        self,
        ids: torch.Tensor,
        cache: StaticKVCache,
        *,
        word: tuple[int, ...] = TARGET_WORD,
        capture_visits: tuple[int, ...] = (),
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Prefill prompt into static KV cache; optionally captures per-visit hidden states."""
        _b, t = ids.shape
        old = cache.length
        end = old + t
        positions = torch.arange(old, end, device=self.device, dtype=torch.long)
        mask = (self.col_idx[:end][None, :] <= positions[:, None])[None, None]
        h = self.model.embed(ids).float()
        captured: dict[int, torch.Tensor] = {}
        for visit, phys in enumerate(word):
            h = self._run_block_static(self.model.blocks[phys], h, positions, cache, visit, end, mask)
            if visit in capture_visits:
                captured[visit] = h.clone()
        cache.length = end
        if return_logits:
            logits = _bf16_tc_linear(self.model.norm(h).to(self.dtype), self.model.embed.weight).float()
            return logits, captured
        last_logits = _bf16_tc_linear(self.model.norm(h[:, -1:, :]).to(self.dtype), self.model.embed.weight).float()
        return last_logits.argmax(dim=-1), captured

    @torch.inference_mode()
    def step_static(
        self,
        ids: torch.Tensor,
        cache: StaticKVCache,
        *,
        word: tuple[int, ...] = TARGET_WORD,
        compact: bool = False,
        return_margins: bool = False,
        capture_visits: tuple[int, ...] = (),
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Incremental decode/verify step using static KV cache."""
        _b, t = ids.shape
        old = cache.length
        end = old + t
        positions = torch.arange(old, end, device=self.device, dtype=torch.long)
        mask = (self.col_idx[:end][None, :] <= positions[:, None])[None, None]
        h = self.model.embed(ids).float()
        captured: dict[int, torch.Tensor] = {}
        for visit, phys in enumerate(word):
            h = self._run_block_static(self.model.blocks[phys], h, positions, cache, visit, end, mask)
            if visit in capture_visits:
                captured[visit] = h.clone()
        cache.length = end
        logits = _bf16_tc_linear(self.model.norm(h).to(self.dtype), self.model.embed.weight).float()
        if compact:
            if return_margins:
                top2 = torch.topk(logits, 2, dim=-1).values
                captured["margins"] = top2[..., 0] - top2[..., 1]
                return logits.argmax(dim=-1), captured
            return logits.argmax(dim=-1), captured
        return logits, captured

    @torch.inference_mode()
    def incremental_depth_prefill(
        self,
        ids: torch.Tensor,
        max_loops: int = 4,
    ) -> dict[int, dict]:
        """Shared-entry incremental multi-depth K=1..max_loops qualification (Phase A)."""
        b, t = ids.shape
        positions = torch.arange(t, device=self.device, dtype=torch.long)
        mask = (self.col_idx[:t][None, :] <= positions[:, None])[None, None]
        cache = StaticKVCache(1 + 10 * max_loops + 3, b, self.model.kv_heads, t, self.model.head_dim,
                              self.device, self.dtype)
        # Prelude block 0 shared across all K
        h = self.model.embed(ids).float()
        h = self._run_block_static(self.model.blocks[0], h, positions, cache, 0, t, mask)
        results = {}
        visit_cursor = 1
        for k_loop in range(1, max_loops + 1):
            for phys in range(1, 11):
                h = self._run_block_static(self.model.blocks[phys], h, positions, cache, visit_cursor, t, mask)
                visit_cursor += 1
            # Coda readout for loop k_loop without mutating core state h
            hc = h
            coda_base = 1 + 10 * max_loops
            for ci, phys in enumerate((11, 12, 13)):
                hc = self._run_block_static(self.model.blocks[phys], hc, positions, cache, coda_base + ci, t, mask)
            logits = F.linear(self.model.norm(hc).to(self.dtype), self.model.embed.weight).float()
            results[k_loop] = {
                "logits_last": logits[:, -1, :].clone(),
                "argmax_last": logits[:, -1, :].argmax(dim=-1).tolist(),
                "core_state_norm": float(h[:, -1, :].norm().item()),
            }
        # Verify per-visit KV distinctness between pass 1 (visit 1..10) and pass 2 (visit 11..20)
        kv_diff = 0.0
        if max_loops >= 2:
            kv_diff = float((cache.k[1] - cache.k[11]).abs().max().item())
        results["pass1_vs_pass2_kv_max_abs"] = kv_diff
        return results

    def _bucket_cap(self, needed: int) -> int:
        for c in (64, 256, 768, 2304):
            if needed <= c and c <= self.max_seq:
                return c
        return self.max_seq

    def get_or_capture_graph(
        self, cache: StaticKVCache, width: int, cap: int, *, row_stats: bool = False
    ) -> StepGraph:
        """Capture or reuse a CUDA Graph for static-capacity verify_step(B, W, cap)."""
        key = (id(cache), cache.batch_size, width, cap, row_stats)
        if key in self._graphs:
            return self._graphs[key]
        if self.device.type != "cuda":
            raise RuntimeError("CUDA Graph capture requires CUDA device")

        b = cache.batch_size
        in_ids = torch.zeros((b, width), device=self.device, dtype=torch.long)
        in_pos = torch.arange(0, width, device=self.device, dtype=torch.long)
        in_mask = torch.ones((1, 1, width, cap), device=self.device, dtype=torch.bool)
        out_argmax = torch.zeros((b, width), device=self.device, dtype=torch.long)
        stats_shape = (b, width) if row_stats else (b,)
        out_margins = torch.zeros(stats_shape, device=self.device, dtype=torch.float32)
        out_entropy = torch.zeros(stats_shape, device=self.device, dtype=torch.float32)

        def body():
            h = self.model.embed(in_ids).float()
            for visit, phys in enumerate(TARGET_WORD):
                h = self._run_block_static(self.model.blocks[phys], h, in_pos, cache, visit, cap, in_mask)
            logits = _bf16_tc_linear(self.model.norm(h).to(self.dtype), self.model.embed.weight).float()
            out_argmax.copy_(logits.argmax(dim=-1))
            stat_logits = logits if row_stats else logits[:, -1, :]
            top2 = torch.topk(stat_logits, 2, dim=-1).values
            out_margins.copy_(top2[..., 0] - top2[..., 1])
            logp = torch.log_softmax(stat_logits, dim=-1)
            out_entropy.copy_(-(logp.exp() * logp).sum(dim=-1))

        # Preserve cache contents across warmup + capture
        saved_len = cache.length
        saved_k = cache.k[:, :, :, :width, :].clone()
        saved_v = cache.v[:, :, :, :width, :].clone()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                body()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.inference_mode():
            body()
        torch.cuda.synchronize(self.device)

        cache.k[:, :, :, :width, :].copy_(saved_k)
        cache.v[:, :, :, :width, :].copy_(saved_v)
        cache.length = saved_len

        sg = StepGraph(g, b, width, cap, in_ids, in_pos, in_mask, out_argmax, out_margins, out_entropy)
        self._graphs[key] = sg
        return sg

    @torch.inference_mode()
    def step_graph(
        self, ids: torch.Tensor, cache: StaticKVCache, *, row_stats: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute captured verification; opt-in row statistics exclude graph padding.

        Legacy callers receive last graph-row statistics. Rowwise callers receive
        [B, actual_width] margins and entropy, including on the eager fallback.
        """
        _b, width = ids.shape
        g_width = next((gw for gw in (1, 2, 3, 5, 9, 17, 33) if gw >= width), None)
        if g_width is None or cache.length + g_width > cache.max_seq:
            logits, _ = self.step_static(ids, cache, compact=False)
            stat_logits = logits if row_stats else logits[:, -1, :]
            top2 = torch.topk(stat_logits, 2, dim=-1).values
            logp = torch.log_softmax(stat_logits, dim=-1)
            return logits.argmax(dim=-1), top2[..., 0] - top2[..., 1], -(logp.exp() * logp).sum(dim=-1)
        old = cache.length
        end = old + width
        g_end = old + g_width
        cap = self._bucket_cap(g_end)
        sg = self.get_or_capture_graph(cache, g_width, cap, row_stats=row_stats)
        if width == g_width:
            sg.in_ids.copy_(ids)
        else:
            sg.in_ids[:, :width].copy_(ids)
            sg.in_ids[:, width:].copy_(ids[:, -1:].expand(-1, g_width - width))
        pos = self.col_idx[old:g_end]
        sg.in_pos.copy_(pos)
        sg.in_mask.copy_((self.col_idx[:cap][None, :] <= pos[:, None])[None, None])
        sg.graph.replay()
        cache.length = end
        if row_stats:
            return sg.out_argmax[:, :width], sg.out_margins[:, :width], sg.out_entropy[:, :width]
        return sg.out_argmax[:, :width], sg.out_margins, sg.out_entropy


class GPUSuffixProposer:
    """C3/C4: Single-pass zero-alloc GPU-resident suffix/periodic ring buffer proposer (CUDA-Graphable)."""

    def __init__(self, batch_size: int, max_seq: int, device: torch.device, max_order: int = 8):
        self.batch_size = batch_size
        self.max_seq = max_seq
        self.device = device
        self.max_order = max_order
        self.history = torch.zeros((batch_size, max_seq), device=device, dtype=torch.long)
        self.arange_buf = torch.arange(max_seq, device=device, dtype=torch.long)
        self.w_grid = torch.arange(64, device=device, dtype=torch.long)[None, :]
        self.zero_b = torch.zeros((batch_size,), device=device, dtype=torch.long)
        self.tail_offs = torch.tensor([[8, 7, 6, 5, 4, 3, 2, 1]], device=device, dtype=torch.long)
        self.neg_one = torch.tensor(-1, device=device, dtype=torch.long)
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.length = 0

    def reset(self, prompt_ids: torch.Tensor) -> None:
        b, t = prompt_ids.shape
        self.history[:b, :8].fill_(-1)
        self.history[:b, 8:8 + t].copy_(prompt_ids)
        self.length = 8 + t

    def append_tokens(self, tokens: torch.Tensor) -> None:
        b, k = tokens.shape
        self.history[:b, self.length:self.length + k].copy_(tokens)
        self.length += k

    def _cap(self, n: int) -> int:
        for c in (128, 256, 768, 2304):
            if n <= c and c <= self.max_seq:
                return c
        return self.max_seq

    def _get_graph(self, width: int, cap: int):
        key = (width, cap)
        if key in self._graphs:
            return self._graphs[key]
        b = self.batch_size
        in_n = torch.tensor([min(16, cap)], device=self.device, dtype=torch.long)
        out_drafts = torch.zeros((b, width), device=self.device, dtype=torch.long)
        out_order = torch.zeros((b,), device=self.device, dtype=torch.long)
        hist_cap = self.history[:b, :cap]
        pos_j = self.arange_buf[:cap - 8][None, :] + 8
        w_grid = self.w_grid[:, :width]

        def body():
            n_val = in_n[0]
            tail_pos = (n_val - self.tail_offs).clamp(min=0, max=cap - 1).expand(b, 8)
            tail = hist_cap.gather(1, tail_pos)
            m1 = (hist_cap[:, 7:cap - 1] == tail[:, 7:8]) & (pos_j < n_val) & (pos_j >= 10)
            m2 = m1 & (hist_cap[:, 6:cap - 2] == tail[:, 6:7])
            m3 = m2 & (hist_cap[:, 5:cap - 3] == tail[:, 5:6])
            m4 = m3 & (hist_cap[:, 4:cap - 4] == tail[:, 4:5])
            m5 = m4 & (hist_cap[:, 3:cap - 5] == tail[:, 3:4])
            m6 = m5 & (hist_cap[:, 2:cap - 6] == tail[:, 2:3])
            m7 = m6 & (hist_cap[:, 1:cap - 7] == tail[:, 1:2])
            m8 = m7 & (hist_cap[:, 0:cap - 8] == tail[:, 0:1])
            order = (
                m2.to(torch.long) * 2
                + m3.to(torch.long)
                + m4.to(torch.long)
                + m5.to(torch.long)
                + m6.to(torch.long)
                + m7.to(torch.long)
                + m8.to(torch.long)
            )
            score = torch.where(m2, order * self.max_seq + pos_j, self.neg_one)
            best_val, best_idx = score.max(dim=-1)
            has_match = (best_val >= 0) & (n_val >= 9)
            start = torch.where(has_match, best_idx + 8, self.zero_b[:b])
            period = (n_val - start).clamp(min=1)
            offs = (start[:, None] + (w_grid % period[:, None])).clamp(max=cap - 1)
            cand = hist_cap.gather(1, offs)
            fallback = tail[:, 7:8].expand(b, width)
            out_drafts.copy_(torch.where(has_match[:, None], cand, fallback))
            out_order.copy_(torch.where(has_match, best_val // self.max_seq, self.zero_b[:b]))

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(2):
                body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.inference_mode():
            body()
        torch.cuda.synchronize(self.device)
        entry = (g, in_n, out_drafts, out_order)
        self._graphs[key] = entry
        return entry

    @torch.inference_mode()
    def propose_batch(self, width: int, *, use_graph: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass vectorized GPU suffix/periodic matcher (orders 2..8, CUDA-Graph accelerated)."""
        b = self.batch_size
        n = self.length
        if width <= 0:
            return torch.empty((b, 0), device=self.device, dtype=torch.long), self.zero_b[:b]
        if use_graph and self.device.type == "cuda" and self.max_seq >= 16 and width <= 32:
            cap = self._cap(n)
            g, in_n, out_drafts, out_order = self._get_graph(32, cap)
            in_n.copy_(self.arange_buf[n:n + 1])
            g.replay()
            return out_drafts[:, :width], out_order
        if n < 12:
            drafts = self.history[:b, max(n - 1, 0):max(n, 1)].expand(b, width).clone()
            return drafts, self.zero_b[:b]

        hist = self.history[:b, :n]  # [B, n]
        m1 = (hist[:, 7:n - 1] == hist[:, n - 1:n]) & (self.arange_buf[:n - 8][None, :] + 8 >= 10)
        m2 = m1 & (hist[:, 6:n - 2] == hist[:, n - 2:n - 1])
        m3 = m2 & (hist[:, 5:n - 3] == hist[:, n - 3:n - 2])
        m4 = m3 & (hist[:, 4:n - 4] == hist[:, n - 4:n - 3])
        m5 = m4 & (hist[:, 3:n - 5] == hist[:, n - 5:n - 4])
        m6 = m5 & (hist[:, 2:n - 6] == hist[:, n - 6:n - 5])
        m7 = m6 & (hist[:, 1:n - 7] == hist[:, n - 7:n - 6])
        m8 = m7 & (hist[:, 0:n - 8] == hist[:, n - 8:n - 7])
        order = (
            m2.to(torch.long) * 2
            + m3.to(torch.long)
            + m4.to(torch.long)
            + m5.to(torch.long)
            + m6.to(torch.long)
            + m7.to(torch.long)
            + m8.to(torch.long)
        )
        pos = self.arange_buf[:m2.shape[1]][None, :] + 8
        score = torch.where(m2, order * self.max_seq + pos, self.neg_one)
        best_val, best_idx = score.max(dim=-1)
        has_match = best_val >= 0
        start = torch.where(has_match, best_idx + 8, self.zero_b[:b])
        period = (n - start).clamp(min=1)
        offs = start[:, None] + (self.w_grid[:, :width] % period[:, None])
        cand = hist.gather(1, offs)
        fallback = hist[:, n - 1:n].expand(b, width)
        drafts = torch.where(has_match[:, None], cand, fallback)
        best_order = torch.where(has_match, best_val // self.max_seq, self.zero_b[:b])
        return drafts, best_order


@torch.inference_mode()
def committed_graph_stats(
    margins: torch.Tensor, entropy: torch.Tensor, row: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select lane-0 stats for the last committed prediction, not a rejected/padded row.

    Scalar row is a device tensor, so gather introduces no separate host sync.
    Legacy [B] graph statistics are returned unchanged.
    """
    if margins.ndim == 1 and entropy.ndim == 1:
        return margins[0], entropy[0]
    if margins.ndim != 2 or entropy.shape != margins.shape:
        raise ValueError("inconsistent graph statistic shapes")
    idx = row.to(device=margins.device, dtype=torch.long).reshape(1)
    return margins[0].gather(0, idx)[0], entropy[0].gather(0, idx)[0]


def fused_score_block(drafts: torch.Tensor, preds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU prefix-match scoring: returns (accepted_count [B], bonus_token [B])."""
    # drafts: [B, W], preds: [B, W+1] where preds[:, j] predicts token after input[j]
    eq = preds[:, :-1] == drafts
    prefix_ok = eq.to(torch.int32).cumprod(dim=-1)
    acc = prefix_ok.sum(dim=-1).to(torch.long)  # [B] in 0..W
    bonus = preds.gather(1, acc.unsqueeze(1)).squeeze(1)
    return acc, bonus


@torch.inference_mode()
def decode_autoregressive(
    engine: NativeGPUFloodgatesEngine,
    prompt_ids: torch.Tensor,
    max_new: int,
    *,
    use_static: bool = True,
    use_graph: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Native CUDA greedy autoregressive baseline (exact reference for all Floodgates arms)."""
    b, plen = prompt_ids.shape
    is_cuda = engine.device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()
    step_ms: list[float] = []
    step_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    if use_static:
        cache = engine.get_static_cache(b, plen + max_new + 32)
        out_id, _ = engine.prefill_static(prompt_ids, cache, return_logits=False)
        next_tok = out_id[:, -1:]
    else:
        cache = EagerDynamicCache(len(TARGET_WORD))
        logits = engine.forward_eager(prompt_ids, cache)
        next_tok = logits[:, -1:].argmax(dim=-1)

    emitted = [next_tok]
    for _ in range(max_new - 1):
        if is_cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        ts = time.perf_counter()
        if use_static and use_graph and is_cuda:
            pred, _, _ = engine.step_graph(next_tok, cache)
            next_tok = pred.clone()
        elif use_static:
            pred, _ = engine.step_static(next_tok, cache, compact=True)
            next_tok = pred
        else:
            logits = engine.forward_eager(next_tok, cache)
            next_tok = logits.argmax(dim=-1)
        if is_cuda:
            ev1.record()
            step_events.append((ev0, ev1))
        else:
            step_ms.append((time.perf_counter() - ts) * 1000.0)
        emitted.append(next_tok)
    if is_cuda:
        torch.cuda.synchronize(engine.device)
        step_ms = [e0.elapsed_time(e1) for e0, e1 in step_events]
    wall = time.perf_counter() - t0
    seq = torch.cat(emitted, dim=1)
    return seq, {
        "wall_seconds": wall,
        "committed_tokens": int(b * max_new),
        "tokens_per_second": float(b * max_new / max(wall, 1e-9)),
        "verifier_calls": max_new,
        "step_ms": step_ms,
    }


def _cpu_suffix_propose(history: list[int], width: int) -> list[int]:
    """Host-side suffix/periodic proposal (C0/C1/C2 baseline matching FG-X6 SuffixIndex)."""
    n = len(history)
    if n < 4 or width <= 0:
        return [history[-1]] * width
    for k in range(min(12, n - 1), 1, -1):
        needle = history[n - k:n]
        for pos in range(n - k - 1, -1, -1):
            if history[pos:pos + k] == needle:
                suffix = history[pos + k:n]
                if suffix:
                    return (suffix * (math.ceil(width / len(suffix)) + 1))[:width]
    return [history[-1]] * width


@torch.inference_mode()
def decode_floodgates(
    engine: NativeGPUFloodgatesEngine,
    prompt_ids: torch.Tensor,
    max_new: int,
    *,
    width: int = 4,
    mode: str = "C4",
    proposer_fn=None,
    oracle_tokens: torch.Tensor | None = None,
    margin_guard_tau: float | None = None,
    graph_row_stats: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Speculative Floodgates decode supporting C0, C1, C2, C3, C4, custom policies, and oracle.

    For B > 1, uses lockstep batch verification committing the minimum accepted prefix across
    batch lanes (exact greedy parity for every lane!) and rolling back unused provisional KV.
    A positive margin_guard_tau enables an empirical single-row ambiguity fallback.
    It is not a certificate of exact parity: accepted grouped KV and undetected
    drift can differ from ordinary AR. The default remains disabled.
    """
    b, plen = prompt_ids.shape
    is_cuda = engine.device.type == "cuda"
    use_static = mode != "C0"
    use_compact = mode in ("C2", "C3", "C4")
    use_gpu_prop = mode in ("C3", "C4") and proposer_fn is None and oracle_tokens is None
    use_graph = mode == "C4" and is_cuda
    if margin_guard_tau is None:
        margin_guard_tau = 0.0
    use_guard = margin_guard_tau > 0.0
    row_stats = graph_row_stats or use_guard

    def _ev():
        return torch.cuda.Event(enable_timing=True) if is_cuda else None

    timers = {"prefill_ms": 0.0, "draft_ms": 0.0, "verify_ms": 0.0, "score_sync_ms": 0.0, "rollback_ms": 0.0}
    ev_log: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {k: [] for k in timers}
    round_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    if is_cuda:
        torch.cuda.synchronize(engine.device)
    wall_t0 = time.perf_counter()

    # Prefill
    e0, e1, ts = _ev(), _ev(), time.perf_counter()
    if is_cuda:
        e0.record()
    if use_static:
        cache = engine.get_static_cache(b, plen + max_new + 32)
        if use_compact:
            first_ids, _ = engine.prefill_static(prompt_ids, cache, return_logits=False)
            last_tok = first_ids[:, -1:]
        else:
            logits, _ = engine.prefill_static(prompt_ids, cache, return_logits=True)
            last_tok = logits[:, -1:].argmax(dim=-1)
    else:
        cache = EagerDynamicCache(len(TARGET_WORD))
        logits = engine.forward_eager(prompt_ids, cache)
        last_tok = logits[:, -1:].argmax(dim=-1)
    if is_cuda:
        e1.record()
        ev_log["prefill_ms"].append((e0, e1))
    else:
        timers["prefill_ms"] = (time.perf_counter() - ts) * 1000.0

    # Track history
    gpu_prop = engine.get_gpu_proposer(b) if use_gpu_prop else None
    if gpu_prop is not None:
        gpu_prop.reset(prompt_ids)
        gpu_prop.append_tokens(last_tok)
    host_hist = (
        [[*prompt_ids[bi].tolist(), int(last_tok[bi, 0].item())] for bi in range(b)]
        if not use_gpu_prop
        else None
    )

    out_buf = torch.zeros((b, max_new), device=engine.device, dtype=torch.long)
    out_buf[:, 0:1].copy_(last_tok)
    committed = 1
    verifier_calls = 1
    guard_resolutions = 0
    total_drafted = 0
    total_accepted = 0
    round_ms: list[float] = []
    chosen_widths: list[int] = []
    last_margin = 1.0
    last_entropy = 1.0

    while committed < max_new:
        rem = max_new - committed
        re_s, re_e, rt0 = _ev(), _ev(), time.perf_counter()
        if is_cuda:
            re_s.record()
        # 1. Draft proposal
        de0, de1, dts = _ev(), _ev(), time.perf_counter()
        if is_cuda:
            de0.record()
        if oracle_tokens is not None:
            w = min(width, rem - 1) if rem > 1 else 0
            drafts = oracle_tokens[:, committed:committed + w] if w > 0 else None
        elif proposer_fn is not None:
            w_prop, drafts = proposer_fn(
                host_hist if host_hist is not None else [out_buf[bi, :committed].tolist() for bi in range(b)],
                rem - 1,
                cache,
                last_tok,
                last_margin,
                last_entropy,
            )
            w = min(w_prop, rem - 1) if drafts is not None and w_prop > 0 else 0
            if w > 0 and drafts.shape[1] > w:
                drafts = drafts[:, :w]
        elif gpu_prop is not None:
            w = min(width, rem - 1) if rem > 1 else 0
            drafts = gpu_prop.propose_batch(w, use_graph=use_graph)[0] if w > 0 else None
        else:
            w = min(width, rem - 1) if rem > 1 else 0
            if w > 0:
                dlist = [_cpu_suffix_propose(host_hist[bi], w) for bi in range(b)]
                drafts = torch.tensor(dlist, device=engine.device, dtype=torch.long)
            else:
                drafts = None
        if is_cuda:
            de1.record()
            ev_log["draft_ms"].append((de0, de1))
        else:
            timers["draft_ms"] += (time.perf_counter() - dts) * 1000.0
        chosen_widths.append(w)

        # 2. Verification
        ve0, ve1, vts = _ev(), _ev(), time.perf_counter()
        if is_cuda:
            ve0.record()
        verify_in = last_tok if w == 0 else torch.cat((last_tok, drafts), dim=1)
        kv_before = cache.length
        margins_t = None
        ent_t = None
        if use_graph:
            preds, margins_t, ent_t = engine.step_graph(verify_in, cache, row_stats=row_stats)
        elif use_static and use_compact:
            preds, cap_d = engine.step_static(verify_in, cache, compact=True, return_margins=use_guard)
            margins_t = cap_d.get("margins")
        elif use_static:
            vlogits, _ = engine.step_static(verify_in, cache, compact=False)
            preds = vlogits.argmax(dim=-1)
            if use_guard:
                top2 = torch.topk(vlogits, 2, dim=-1).values
                margins_t = top2[..., 0] - top2[..., 1]
        else:
            vlogits = engine.forward_eager(verify_in, cache)
            preds = vlogits.argmax(dim=-1)
            if use_guard:
                top2 = torch.topk(vlogits, 2, dim=-1).values
                margins_t = top2[..., 0] - top2[..., 1]
        if is_cuda:
            ve1.record()
            ev_log["verify_ms"].append((ve0, ve1))
        else:
            timers["verify_ms"] += (time.perf_counter() - vts) * 1000.0
        verifier_calls += 1

        # 3. Scoring + BF16 margin-certified exact-parity guard + commit
        se0, se1, sts = _ev(), _ev(), time.perf_counter()
        if is_cuda:
            se0.record()
        if w == 0:
            emit = preds  # [B, 1]
            acc_min = 0
            emit_n = 1
            if proposer_fn is not None and margins_t is not None and ent_t is not None:
                m_val, e_val = committed_graph_stats(margins_t, ent_t, engine.col_idx[0])
                stats_cpu = torch.stack((m_val, e_val)).cpu().tolist()
                last_margin, last_entropy = float(stats_cpu[0]), float(stats_cpu[1])
        elif mode in ("C3", "C4"):
            acc_vec, _ = fused_score_block(drafts, preds)
            if use_guard and margins_t is not None and margins_t.ndim == 2:
                low_m = margins_t.min(dim=0).values < margin_guard_tau
                pos_idx = engine.col_idx[:w + 1]
                first_amb_t = torch.where(low_m, pos_idx, torch.full_like(pos_idx, w + 1)).min()
            else:
                first_amb_t = torch.tensor(w + 1, device=engine.device, dtype=torch.long)
            if proposer_fn is not None and margins_t is not None and ent_t is not None:
                last_row = torch.minimum(acc_vec.min(), first_amb_t)
                m_val, e_val = committed_graph_stats(margins_t, ent_t, last_row)
                pkt = torch.stack(
                    (acc_vec.min().float(), acc_vec.sum().float(), first_amb_t.float(), m_val, e_val)
                ).cpu().tolist()
                acc_min = int(pkt[0])
                acc_sum = int(pkt[1])
                first_amb = int(pkt[2])
                last_margin, last_entropy = float(pkt[3]), float(pkt[4])
            else:
                pkt = torch.stack((acc_vec.min(), acc_vec.sum(), first_amb_t)).cpu().tolist()
                acc_min = int(pkt[0])
                acc_sum = int(pkt[1])
                first_amb = int(pkt[2])
            emit_n = min(acc_min + 1, rem)
            if first_amb < emit_n:
                # Empirical single-row fallback; grouped prefix KV may still differ.
                cache.rollback(kv_before + first_amb)
                tok_in = verify_in[:, first_amb:first_amb + 1]
                if use_graph:
                    exact_tok, exact_m, exact_e = engine.step_graph(tok_in, cache, row_stats=row_stats)
                    if proposer_fn is not None:
                        m_val, e_val = committed_graph_stats(exact_m, exact_e, engine.col_idx[0])
                        last_margin, last_entropy = torch.stack((m_val, e_val)).cpu().tolist()
                else:
                    exact_tok, _ = engine.step_static(tok_in, cache, compact=True)
                emit_n = first_amb + 1
                emit = exact_tok if first_amb == 0 else torch.cat((preds[:, :first_amb], exact_tok), dim=1)
                verifier_calls += 1
                guard_resolutions += 1
                acc_sum = min(acc_sum, first_amb * b)
            else:
                emit = preds[:, :emit_n]
            total_drafted += w * b
            total_accepted += acc_sum
        else:
            # C0/C1/C2 host comparison path (syncs preds to CPU)
            p_cpu = preds.cpu().tolist()
            d_cpu = drafts.cpu().tolist()
            accs = []
            for bi in range(b):
                a = 0
                while a < w and p_cpu[bi][a] == d_cpu[bi][a]:
                    a += 1
                accs.append(a)
            acc_min = min(accs)
            emit_n = min(acc_min + 1, rem)
            first_amb = w + 1
            if use_guard and margins_t is not None:
                m_min = margins_t.min(dim=0).values.cpu().tolist()
                for j in range(emit_n):
                    if m_min[j] < margin_guard_tau:
                        first_amb = j
                        break
            if first_amb < emit_n:
                cache.rollback(kv_before + first_amb)
                tok_in = verify_in[:, first_amb:first_amb + 1]
                if use_static:
                    exact_tok, _ = engine.step_static(tok_in, cache, compact=True)
                else:
                    exact_tok = engine.forward_eager(tok_in, cache).argmax(dim=-1)
                emit_n = first_amb + 1
                emit = exact_tok if first_amb == 0 else torch.cat((preds[:, :first_amb], exact_tok), dim=1)
                verifier_calls += 1
                guard_resolutions += 1
                total_accepted += min(sum(accs), first_amb * b)
            else:
                emit = preds[:, :emit_n]
                total_accepted += sum(accs)
            total_drafted += w * b
        out_buf[:, committed:committed + emit_n].copy_(emit)
        committed += emit_n
        last_tok = emit[:, -1:].clone()
        if gpu_prop is not None:
            gpu_prop.append_tokens(emit)
        elif host_hist is not None:
            e_cpu = emit.cpu().tolist()
            for bi in range(b):
                host_hist[bi].extend(e_cpu[bi])
        if is_cuda:
            se1.record()
            ev_log["score_sync_ms"].append((se0, se1))
        else:
            timers["score_sync_ms"] += (time.perf_counter() - sts) * 1000.0

        # 4. Cache rollback (exact KV length = kv_before + emit_n)
        re0, re1, rts = _ev(), _ev(), time.perf_counter()
        if is_cuda:
            re0.record()
        target_kv = kv_before + emit_n
        if cache.length != target_kv:
            cache.rollback(target_kv)
        if is_cuda:
            re1.record()
            ev_log["rollback_ms"].append((re0, re1))
            re_e.record()
            round_events.append((re_s, re_e))
        else:
            timers["rollback_ms"] += (time.perf_counter() - rts) * 1000.0
            round_ms.append((time.perf_counter() - rt0) * 1000.0)

    if is_cuda:
        torch.cuda.synchronize(engine.device)
        for k, pairs in ev_log.items():
            timers[k] = sum(a.elapsed_time(b_ev) for a, b_ev in pairs)
        round_ms = [a.elapsed_time(b_ev) for a, b_ev in round_events]
    wall = time.perf_counter() - wall_t0
    return out_buf, {
        "mode": mode,
        "width": width,
        "wall_seconds": wall,
        "committed_tokens": int(b * max_new),
        "tokens_per_second": float(b * max_new / max(wall, 1e-9)),
        "verifier_calls": verifier_calls,
        "guard_resolutions": guard_resolutions,
        "margin_guard_tau": margin_guard_tau,
        "graph_row_stats": row_stats and use_graph,
        "tokens_per_verifier_call": float((b * max_new) / max(verifier_calls * b, 1)),
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "acceptance_rate": float(total_accepted / total_drafted) if total_drafted > 0 else 0.0,
        "mean_accepted_prefix": float(total_accepted / max((verifier_calls - 1) * b, 1)),
        "timers_ms": {k: round(v, 3) for k, v in timers.items()},
        "round_ms": round_ms,
        "chosen_widths": chosen_widths,
    }
