"""Phase D: Rank-4 shallow-loop adapters with mature-cache access and horizon sweep (2/4/8/16/32).

Compares five matched arms under equal processed tokens, equal optimizer updates (<= 256),
and matched trainable parameter budgets:
  1. ordinary            - rank-4 LoRA on shallow core blocks, identity start
  2. learned_transport   - parameter-matched LoRA + learned rank-4 KV cache transport
  3. bpd_causal          - BPD causal singular component selection (|u_c^T G v_c|)
  4. gradient_selection  - top-r gradient SVD / Fisher selection
  5. random_norm_matched - norm-matched random subspace control
"""
from __future__ import annotations

import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from .engine import AlephDirectA, NativeGPUFloodgatesEngine, StaticKVCache, _gqa_attention, weights_digest
from .telemetry import SessionBudget

SHALLOW_WORD = (0, 1, 2, 13)
CORE_BLOCKS = (1, 2)
HORIZONS = (2, 4, 8, 16, 32)
MAX_HORIZON = 32
INIT_NORM = 0.01


def mature_kv_source(phys: int) -> int:
    """Mature pass-2 KV cache visit index for shallow-loop drafting."""
    if phys == 0:
        return 0
    if 1 <= phys <= 10:
        return phys + 10  # pass-2 visit index (11..20)
    return phys + 10      # coda visit index (21..23)


class LoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.a = nn.Linear(in_dim, rank, bias=False)
        self.b = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.a.weight, std=0.02)
        nn.init.zeros_(self.b.weight)
        self.scale = 1.0 / max(rank, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x.float())) * self.scale


class CoreLoRA(nn.Module):
    def __init__(self, width: int, kv_dim: int, rank: int):
        super().__init__()
        self.q = LoRALinear(width, width, rank)
        self.v = LoRALinear(width, kv_dim, rank)
        self.o = LoRALinear(width, width, rank)


class LowRankKVTransport(nn.Module):
    """Parameter-matched low-rank residual transport on mature pass-2 K/V tensors."""

    def __init__(self, kv_heads: int, head_dim: int, rank: int):
        super().__init__()
        dim = kv_heads * head_dim
        self.ka = nn.Linear(dim, rank, bias=False)
        self.kb = nn.Linear(rank, dim, bias=False)
        self.va = nn.Linear(dim, rank, bias=False)
        self.vb = nn.Linear(rank, dim, bias=False)
        nn.init.normal_(self.ka.weight, std=0.02)
        nn.init.normal_(self.va.weight, std=0.02)
        nn.init.zeros_(self.kb.weight)
        nn.init.zeros_(self.vb.weight)
        self.scale = 1.0 / max(rank, 1)

    def forward(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # k, v: [B, KV, T, D]
        b, kv, t, d = k.shape
        kf = k.transpose(1, 2).reshape(b, t, kv * d).float()
        vf = v.transpose(1, 2).reshape(b, t, kv * d).float()
        dk = (self.kb(self.ka(kf)) * self.scale).to(k.dtype).reshape(b, t, kv, d).transpose(1, 2)
        dv = (self.vb(self.va(vf)) * self.scale).to(v.dtype).reshape(b, t, kv, d).transpose(1, 2)
        return k + dk, v + dv


class ShallowDraftAdapter(nn.Module):
    """Shallow-loop rank-4 multi-token drafter reading mature pass-2 target KV cache."""

    def __init__(
        self,
        model: AlephDirectA,
        *,
        rank: int = 4,
        with_transport: bool = False,
        max_horizon: int = MAX_HORIZON,
        seed: int = 4041,
    ):
        super().__init__()
        torch.manual_seed(seed)
        w = model.width
        kv_dim = model.kv_heads * model.head_dim
        self.max_horizon = max_horizon
        self.with_transport = with_transport
        self.mask_embed = nn.Parameter(torch.randn(max_horizon, w) * 0.02)
        if with_transport:
            # Parameter-matched budget: allocate core_r = rank - 1 and size kv_rank so total <= ordinary
            core_r = max(1, rank - 1)
            saved_per_block = (rank - core_r) * (4 * w + w + kv_dim)
            kv_rank = min(rank, max(1, saved_per_block // max(4 * kv_dim, 1)))
            self.core = nn.ModuleDict({str(p): CoreLoRA(w, kv_dim, core_r) for p in CORE_BLOCKS})
            self.transport = nn.ModuleDict(
                {str(p): LowRankKVTransport(model.kv_heads, model.head_dim, kv_rank) for p in CORE_BLOCKS}
            )
        else:
            self.core = nn.ModuleDict({str(p): CoreLoRA(w, kv_dim, rank) for p in CORE_BLOCKS})
            self.transport = None

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def draft_forward(
    engine: NativeGPUFloodgatesEngine,
    anchor_ids: torch.Tensor,
    cache: StaticKVCache,
    prefix_len: int,
    adapter: ShallowDraftAdapter,
    horizon: int,
    *,
    word: tuple[int, ...] = SHALLOW_WORD,
    extra_hidden_delta: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run causal-aligned shallow-loop drafter for `horizon` parallel tokens reading mature pass-2 KV."""
    b = anchor_ids.shape[0]
    emb = engine.model.embed(anchor_ids).float()  # [B, 1, D] at position prefix_len -> predicts token prefix_len+1
    if horizon > 1:
        masks = adapter.mask_embed[:horizon - 1][None, :, :].expand(b, horizon - 1, -1)
        h = torch.cat((emb, masks), dim=1)  # [B, H, D]
    else:
        h = emb
    t = horizon
    positions = torch.arange(prefix_len, prefix_len + t, device=engine.device, dtype=torch.long)
    total = prefix_len + t
    mask = (engine.col_idx[:total][None, :] <= positions[:, None])[None, None]
    for phys in word:
        block = engine.model.blocks[phys]
        src_visit = mature_kv_source(phys)
        core_ad = adapter.core[str(phys)] if str(phys) in adapter.core else None  # noqa: SIM401
        trans = (
            adapter.transport[str(phys)]
            if (adapter.transport is not None and str(phys) in adapter.transport)
            else None
        )
        h = engine._run_block_static(
            block, h, positions, cache, visit=src_visit, cap=prefix_len, mask=mask,
            adapter_core=core_ad, kv_transport=trans, kv_source_visit=src_visit,
        )
        if extra_hidden_delta is not None and phys in extra_hidden_delta:
            h = h + extra_hidden_delta[phys]
    return F.linear(engine.model.norm(h).to(engine.dtype), engine.model.embed.weight).float()


def _compute_gradient_attribution(
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter,
    trajectories: list[dict],
    *,
    horizon: int = 8,
    draws: int = 16,
    seed: int = 511,
) -> dict[tuple[int, str], torch.Tensor]:
    """Compute first-order gradient attribution G = dL/dW on frozen core weights for BPD/grad selection."""
    rng = random.Random(seed)
    grads: dict[tuple[int, str], torch.Tensor] = {}
    for p in CORE_BLOCKS:
        blk = engine.model.blocks[p]
        for mname, weight in (("q", blk.q.weight), ("v", blk.v.weight), ("o", blk.o.weight)):
            grads[(p, mname)] = torch.zeros(weight.shape, device=engine.device, dtype=torch.float32)

    for _ in range(draws):
        tr = trajectories[rng.randrange(len(trajectories))]
        seq = tr["full_ids"]
        plen = tr["prompt_len"]
        if len(seq) - plen <= horizon + 1:
            continue
        cut = rng.randrange(plen, len(seq) - horizon)
        cache = tr["cache"]
        anchor = torch.tensor([[seq[cut - 1]]], device=engine.device, dtype=torch.long)
        target = torch.tensor([seq[cut:cut + horizon]], device=engine.device, dtype=torch.long)

        # Lightweight differentiable hooks on frozen blocks {1, 2} without mutating weights
        deltas: dict[tuple[int, str], nn.Parameter] = {}
        for p in CORE_BLOCKS:
            blk = engine.model.blocks[p]
            for mname, weight in (("q", blk.q.weight), ("v", blk.v.weight), ("o", blk.o.weight)):
                deltas[(p, mname)] = nn.Parameter(torch.zeros(weight.shape, device=engine.device, dtype=torch.float32))

        b = 1
        emb = engine.model.embed(anchor).float()
        h = torch.cat((emb, adapter.mask_embed[:horizon - 1][None]), dim=1) if horizon > 1 else emb
        t = horizon
        prefix_len = cut - 1
        positions = torch.arange(prefix_len, prefix_len + t, device=engine.device, dtype=torch.long)
        total = prefix_len + t
        mask = (engine.col_idx[:total][None, :] <= positions[:, None])[None, None]
        for phys in SHALLOW_WORD:
            block = engine.model.blocks[phys]
            src_visit = mature_kv_source(phys)
            z = block.n1(h).to(engine.dtype)
            q_lin = F.linear(z, block.q.weight)
            k_lin = F.linear(z, block.kp.weight)
            v_lin = F.linear(z, block.v.weight)
            if phys in CORE_BLOCKS:
                q_lin = q_lin + F.linear(z.float(), deltas[(phys, "q")]).to(engine.dtype)
                v_lin = v_lin + F.linear(z.float(), deltas[(phys, "v")]).to(engine.dtype)
            q = engine.rope.apply(q_lin.view(b, t, block.h, block.k).transpose(1, 2), positions)
            k_new = engine.rope.apply(k_lin.view(b, t, block.kv, block.k).transpose(1, 2), positions)
            v_new = v_lin.view(b, t, block.kv, block.k).transpose(1, 2)
            k_all = torch.cat((cache.k[src_visit, :, :, :prefix_len, :], k_new), dim=2)
            v_all = torch.cat((cache.v[src_visit, :, :, :prefix_len, :], v_new), dim=2)
            a = _gqa_attention(q, k_all, v_all, mask, fp32_scores=engine.fp32_attn_scores)
            o_in = a.transpose(1, 2).reshape(b, t, engine.model.width)
            o_out = F.linear(o_in, block.o.weight)
            if phys in CORE_BLOCKS:
                o_out = o_out + F.linear(o_in.float(), deltas[(phys, "o")]).to(engine.dtype)
            h = h + o_out.float()
            z2 = block.n2(h).to(engine.dtype)
            h = h + F.linear(F.silu(F.linear(z2, block.gate.weight)) * F.linear(z2, block.up.weight),
                             block.down.weight).float()
        logits = F.linear(engine.model.norm(h).to(engine.dtype), engine.model.embed.weight).float()
        loss = F.cross_entropy(logits.reshape(-1, engine.model.vocab), target.reshape(-1))
        gs = torch.autograd.grad(loss, list(deltas.values()))
        for key, gval in zip(deltas.keys(), gs, strict=True):
            grads[key].add_(gval.detach())
    for k in grads:
        grads[k].div_(max(draws, 1))
    return grads


def _scale_lora(lora: LoRALinear, a_mat: torch.Tensor, b_mat: torch.Tensor, target_norm: float) -> None:
    prod_norm = float((b_mat @ a_mat).norm().item()) * lora.scale
    if prod_norm <= 0 or not math.isfinite(prod_norm):
        return
    with torch.no_grad():
        lora.a.weight.copy_(a_mat.to(lora.a.weight.dtype))
        lora.b.weight.copy_((b_mat * (target_norm / prod_norm)).to(lora.b.weight.dtype))


def initialize_adapter_arm(
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter,
    method: str,
    grads: dict[tuple[int, str], torch.Tensor] | None = None,
    svd_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict:
    """Initialize LoRA subspace according to the Phase D arm specification."""
    if method in ("ordinary", "learned_transport"):
        return {"method": method, "init_norm": 0.0}
    gen = torch.Generator(device="cpu").manual_seed(911)
    selected_idx: dict[str, list[int]] = {}
    for p in CORE_BLOCKS:
        blk = engine.model.blocks[p]
        ad = adapter.core[str(p)]
        for mname, weight in (("q", blk.q.weight), ("v", blk.v.weight), ("o", blk.o.weight)):
            lora: LoRALinear = getattr(ad, mname)
            r = lora.a.weight.shape[0]
            w_f = weight.detach().float()
            target_norm = INIT_NORM * float(w_f.norm().item())
            if method == "random_norm_matched":
                a = torch.randn(lora.a.weight.shape, generator=gen).to(w_f.device)
                b = torch.randn(lora.b.weight.shape, generator=gen).to(w_f.device)
                _scale_lora(lora, a, b, target_norm)
            elif method == "bpd_causal":
                assert grads is not None and svd_cache is not None
                if (p, mname) not in svd_cache:
                    u, _, vh = torch.linalg.svd(w_f, full_matrices=False)
                    svd_cache[(p, mname)] = (u, vh)
                u, vh = svd_cache[(p, mname)]
                g = grads[(p, mname)]
                scores = ((u.T @ g) * vh).sum(dim=-1)  # u_c^T G v_c
                idx = torch.argsort(scores.abs(), descending=True)[:r]
                sign = -torch.sign(scores[idx])
                sign[sign == 0] = 1.0
                selected_idx[f"{p}.{mname}"] = [int(x) for x in idx.tolist()]
                _scale_lora(lora, vh[idx], u[:, idx] * sign[None, :], target_norm)
            elif method == "gradient_selection":
                assert grads is not None
                g = grads[(p, mname)]
                ug, _, vhg = torch.linalg.svd(g, full_matrices=False)
                _scale_lora(lora, vhg[:r], -ug[:, :r], target_norm)
            else:
                raise ValueError(f"unknown init method: {method}")
    return {"method": method, "init_norm": INIT_NORM, "selected_components": selected_idx or None}


def train_adapter_arm(
    engine: NativeGPUFloodgatesEngine,
    arm_name: str,
    trajectories: list[dict],
    *,
    updates: int = 160,
    lr: float = 3e-4,
    train_horizon: int = 8,
    grads: dict | None = None,
    svd_cache: dict | None = None,
    budget: SessionBudget | None = None,
) -> tuple[ShallowDraftAdapter, dict]:
    """Train one Phase D adapter arm under exact matched updates, tokens, and parameter cap."""
    if updates > 256:
        raise ValueError("Phase D hard cap: adapter updates must be <= 256")
    adapter = ShallowDraftAdapter(
        engine.model,
        rank=4,
        with_transport=(arm_name == "learned_transport"),
        max_horizon=MAX_HORIZON,
    ).to(engine.device)
    init_info = initialize_adapter_arm(engine, adapter, arm_name, grads=grads, svd_cache=svd_cache)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(438)
    losses: list[float] = []
    processed_tokens = 0
    t0 = time.perf_counter()

    # Train across mixed horizons up to 32 (matching equal processed tokens across every arm!)
    horizon_cycle = (4, 8, 16, 32)
    for step in range(updates):
        if budget is not None:
            budget.check(f"phase_d:{arm_name}:{step}")
        h_step = horizon_cycle[step % len(horizon_cycle)]
        tr = trajectories[rng.randrange(len(trajectories))]
        seq = tr["full_ids"]
        plen = tr["prompt_len"]
        max_cut = len(seq) - h_step
        if max_cut <= plen:
            h_step = min(train_horizon, max(2, len(seq) - plen - 1))
            max_cut = len(seq) - h_step
        cut = rng.randrange(plen, max(plen + 1, max_cut))
        anchor = torch.tensor([[seq[cut - 1]]], device=engine.device, dtype=torch.long)
        target = torch.tensor([seq[cut:cut + h_step]], device=engine.device, dtype=torch.long)
        logits = draft_forward(engine, anchor, tr["cache"], cut - 1, adapter, h_step)
        loss = F.cross_entropy(logits.reshape(-1, engine.model.vocab), target.reshape(-1))
        if not torch.isfinite(loss):
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))
        processed_tokens += h_step

    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
    adapter.eval().requires_grad_(False)
    receipt = {
        "arm": arm_name,
        "trainable_params": adapter.param_count(),
        "optimizer_updates": len(losses),
        "processed_tokens": processed_tokens,
        "lr": lr,
        "train_seconds": round(time.perf_counter() - t0, 3),
        "init": init_info,
        "first_loss": round(losses[0], 5) if losses else None,
        "last_loss": round(losses[-1], 5) if losses else None,
        "mean_last16_loss": round(sum(losses[-16:]) / max(len(losses[-16:]), 1), 5) if losses else None,
        "adapter_sha256": weights_digest(adapter),
    }
    return adapter, receipt


@torch.inference_mode()
def evaluate_adapter_horizons(
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter,
    eval_trajectories: list[dict],
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, dict]:
    """Evaluate exact teacher-forced accepted prefix length across horizons 2/4/8/16/32."""
    out: dict[str, dict] = {}
    for h in horizons:
        accs: list[int] = []
        top1_hits = 0
        total_cuts = 0
        t0 = time.perf_counter()
        for tr in eval_trajectories:
            seq = tr["full_ids"]
            plen = tr["prompt_len"]
            stride = max(1, (len(seq) - plen - h) // 4)
            for cut in range(plen, len(seq) - h + 1, stride):
                anchor = torch.tensor([[seq[cut - 1]]], device=engine.device, dtype=torch.long)
                logits = draft_forward(engine, anchor, tr["cache"], cut - 1, adapter, h)
                preds = logits[0].argmax(dim=-1).tolist()
                gold = seq[cut:cut + h]
                n = 0
                for x, y in zip(preds, gold, strict=True):
                    if x != y:
                        break
                    n += 1
                accs.append(n)
                top1_hits += int(preds[0] == gold[0])
                total_cuts += 1
        if engine.device.type == "cuda":
            torch.cuda.synchronize(engine.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mean_acc = sum(accs) / max(len(accs), 1)
        out[str(h)] = {
            "cuts": total_cuts,
            "mean_accepted_prefix": round(mean_acc, 4),
            "acceptance_rate": round(mean_acc / h, 4),
            "pos1_top1": round(top1_hits / max(total_cuts, 1), 4),
            "draft_ms_per_call": round(elapsed_ms / max(total_cuts, 1), 3),
        }
    return out
