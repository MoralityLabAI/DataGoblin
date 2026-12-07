"""Opt-in full-first-pass drafting for the existing Direct-A verifier.

The reference implementation deliberately recomputes a short causal suffix
in serial mode; it is not yet a CUDA-Graph draft kernel. Both modes read
only committed mature target KV and never write target cache or weights.
"""
from __future__ import annotations

import random
import time
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import CoreLoRA, mature_kv_source
from .engine import NativeGPUFloodgatesEngine, StaticKVCache, weights_digest
from .telemetry import SessionBudget

FIRST_WORD = (0, *range(1, 11), 11, 12, 13)
RANKS = (4, 16, 64)
MAX_GUESSES = 16


class FirstPassAdapter(nn.Module):
    """Draft-only LoRA on every first-pass core Q/V/O; unchanged answer tail."""

    def __init__(self, engine: NativeGPUFloodgatesEngine, rank: int, *, parallel: bool, seed: int = 4042):
        super().__init__()
        if rank not in RANKS:
            raise ValueError("unsupported rank")
        model = engine.model
        self.rank = rank
        self.parallel = parallel
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.core = nn.ModuleDict({
                str(p): CoreLoRA(model.width, model.kv_heads * model.head_dim, rank)
                for p in range(1, 11)
            })
            self.mask_embed = (
                nn.Parameter(torch.randn(MAX_GUESSES - 1, model.width) * 0.02)
                if parallel else None
            )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def first_pass_logits(
    engine: NativeGPUFloodgatesEngine,
    cache: StaticKVCache,
    prefix_len: int,
    ids: torch.Tensor,
    adapter: FirstPassAdapter,
    *,
    horizon: int | None = None,
) -> torch.Tensor:
    """Read-only causal forward over anchor/known guesses or anchor/mask slots.

    Each physical block reads the corresponding mature target visit for the
    strictly earlier prefix. Provisional keys/values are local to that call.
    Training may use an archived longer teacher cache, sliced at prefix_len.
    """
    if ids.ndim != 2 or ids.shape[0] != 1 or cache.batch_size != 1 or ids.shape[1] < 1:
        raise ValueError("first-pass pilot requires one nonempty token row")
    if not 0 <= prefix_len <= cache.length:
        raise ValueError("draft would read beyond committed prefix")
    if engine.model.schedule_word(1) != FIRST_WORD:
        raise ValueError("unexpected first-pass schedule")
    t = ids.shape[1] if horizon is None else horizon
    if not 1 <= t <= MAX_GUESSES or prefix_len + t > min(cache.max_seq, engine.max_seq):
        raise ValueError("draft exceeds horizon/cache capacity")
    if adapter.parallel:
        if ids.shape[1] != 1:
            raise ValueError("parallel proposal expects one anchor")
        if adapter.mask_embed is None:
            raise ValueError("missing mask embeddings")
        h = engine.model.embed(ids).float()
        if t > 1:
            h = torch.cat((h, adapter.mask_embed[:t - 1].unsqueeze(0)), dim=1)
    else:
        if ids.shape[1] != t:
            raise ValueError("serial proposal requires actual causal input tokens")
        h = engine.model.embed(ids).float()
    positions = torch.arange(prefix_len, prefix_len + t, device=engine.device, dtype=torch.long)
    mask = (engine.col_idx[:prefix_len + t][None, :] <= positions[:, None])[None, None]
    for phys in FIRST_WORD:
        src = mature_kv_source(phys)
        core = adapter.core[str(phys)] if str(phys) in adapter.core else None
        h = engine._run_block_static(
            engine.model.blocks[phys], h, positions, cache,
            visit=src, cap=prefix_len, mask=mask,
            adapter_core=core, kv_source_visit=src,
        )
    return F.linear(engine.model.norm(h).to(engine.dtype), engine.model.embed.weight).float()


@torch.inference_mode()
def draft_ids(
    engine: NativeGPUFloodgatesEngine,
    cache: StaticKVCache,
    anchor: torch.Tensor,
    adapter: FirstPassAdapter,
    width: int,
    *,
    min_margin: float | None = None,
) -> torch.Tensor:
    """Return a causal proposal, possibly empty; never includes the anchor.

    Serial mode recomputes anchor plus earlier proposed IDs. Charge all
    repeated work. A margin stop is optional and incurs device/host sync.
    Parallel mode uses mask slots and truncates at the first low-margin row.
    """
    if adapter.training:
        raise ValueError("draft adapter must be in eval mode")
    if anchor.shape != (1, 1):
        raise ValueError("expected one anchor")
    if not 0 <= width <= MAX_GUESSES:
        raise ValueError("invalid draft width")
    width = max(0, min(width, cache.max_seq - cache.length, engine.max_seq - cache.length))
    if not width:
        return anchor[:, :0]
    if adapter.parallel:
        z = first_pass_logits(engine, cache, cache.length, anchor, adapter, horizon=width)
        proposed = z.argmax(dim=-1)
        if min_margin is not None:
            top = z.topk(2, dim=-1).values
            low = (top[0, :, 0] - top[0, :, 1] < min_margin).nonzero()
            if low.numel():
                proposed = proposed[:, :int(low[0, 0].item())]
        return proposed
    current = anchor
    for _ in range(width):
        z = first_pass_logits(engine, cache, cache.length, current, adapter)[:, -1, :]
        if min_margin is not None:
            top = z.topk(2, dim=-1).values
            if float((top[0, 0] - top[0, 1]).item()) < min_margin:
                break
        current = torch.cat((current, z.argmax(dim=-1, keepdim=True)), dim=1)
    return current[:, 1:]


def train_first_pass(
    engine: NativeGPUFloodgatesEngine,
    fit_trajs: list[dict],
    *,
    rank: int,
    parallel: bool,
    updates: int = 160,
    horizon: int = 4,
    seed: int = 4042,
    lr: float = 3e-4,
    budget: SessionBudget | None = None,
) -> tuple[FirstPassAdapter, dict]:
    """Matched teacher-token CE; all source roots must belong to fit."""
    if not 1 <= updates <= 256 or not 1 <= horizon <= MAX_GUESSES:
        raise ValueError("invalid fit budget")
    roots = [tr["root"] for tr in fit_trajs]
    if not roots or len(set(roots)) != len(roots) or any(tr["split"] != "fit" for tr in fit_trajs):
        raise ValueError("fit roots must be unique and fit-only")
    if engine.model.training or any(p.requires_grad for p in engine.model.parameters()):
        raise ValueError("target must already be frozen and in eval mode")
    for tr in fit_trajs:
        if not 1 <= tr["prompt_len"] <= len(tr["full_ids"]) - horizon:
            raise ValueError("fit trajectory is too short")
    adapter = FirstPassAdapter(engine, rank, parallel=parallel, seed=seed).to(engine.device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(updates):
        if budget is not None:
            budget.check(f"selfspec_fit:{step}")
        tr = fit_trajs[rng.randrange(len(fit_trajs))]
        seq = tr["full_ids"]
        cut = rng.randint(tr["prompt_len"], len(seq) - horizon)
        src = seq[cut - 1:cut] if parallel else seq[cut - 1:cut + horizon - 1]
        inp = torch.tensor([src], device=engine.device, dtype=torch.long)
        target = torch.tensor([seq[cut:cut + horizon]], device=engine.device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        z = first_pass_logits(engine, tr["cache"], cut - 1, inp, adapter, horizon=horizon)
        loss = F.cross_entropy(z.flatten(0, 1), target.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite adapter loss")
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach().item()))
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
    adapter.eval().requires_grad_(False)
    return adapter, {
        "rank": rank, "parallel": parallel, "trainable_params": adapter.param_count(),
        "updates": updates, "processed_tokens": updates * horizon,
        "fit_roots": len(roots), "horizon": horizon, "seed": seed, "lr": lr,
        "losses": losses, "adapter_sha256": weights_digest(adapter),
        "train_seconds": time.perf_counter() - t0,
    }


def make_fallback_proposer(
    incumbent,
    engine: NativeGPUFloodgatesEngine,
    adapter: FirstPassAdapter,
    *,
    width: int,
    counts: Counter,
    min_margin: float | None = None,
):
    """Invoke trained drafting only where the X6 incumbent abstains.

    Incumbent must be freshly initialized per request. No replacement of a
    nonempty context/copy proposal; its pending acceptance receipt remains valid.
    """
    if not 1 <= width <= MAX_GUESSES:
        raise ValueError("invalid fallback width")

    def propose(hist, remaining, cache, anchor, margin, entropy):
        n, ids = incumbent(hist, remaining, cache, anchor, margin, entropy)
        if n:
            counts["incumbent"] += 1
            return n, ids
        if remaining <= 0:
            return 0, None
        guessed = draft_ids(engine, cache, anchor, adapter, min(width, remaining), min_margin=min_margin)
        n = guessed.shape[1]
        counts["learned" if n else "abstain"] += 1
        return n, guessed if n else None

    return propose
