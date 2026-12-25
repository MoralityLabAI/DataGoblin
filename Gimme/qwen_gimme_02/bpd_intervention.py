"""AdamW-non-invariant BPD-informed SFT intervention & matched shuffled-visit control for QWEN-GIMME-02.

Scientific rationale (directly informed by prior BabyGoblin 2x2 BPD findings):
  - Static pre-AdamW gradient scalars are absorbed by AdamW's `1/sqrt(v_t)` normalization.
  - Therefore, QWEN-GIMME-02 implements an **AdamW-non-invariant** BPD-informed SFT intervention
    with ZERO extra inference parameters (exported checkpoints remain 100% compatible with
    `RecurrentQwen35ForCausalLM.load_exported_checkpoint`):
      1. **Stage A Fit-Only BPD Conflict & Stability Atlas** (computed strictly on a fixed
         train-only calibration slice from the 10M parent checkpoint — NEVER touching eval data!):
         Measures per-physical-block cross-visit hidden-update cosine (`delta_cos`) and cross-visit
         backward gradient alignment (`grad_cos`) across repeated visits of each physical block
         in `A4`, `B4`, and `M4`.
         Derives per-physical-block **LR multipliers** `w_p` normalized to `mean(w_p) = 1.000`
         and clipped to `[min_mult, max_mult]` (default `[0.65, 1.35]`), which directly modulate
         AdamW parameter-group learning rates (`lr_p = lr_base * w_p`) and CANNOT be canceled by
         `1/sqrt(v_t)`.
      2. **Differentiable Visit-Resolved BPD Trajectory Regularizer** (`L_bpd_traj`, weight
         `lambda_bpd = 0.02`):
         Operates on differentiable visit-exit residual updates during training ONLY:
           - Penalizes destructive negative cross-visit update cosine (`relu(-cos(dh_cur, dh_prev))`)
             and unbounded step expansion (`relu(||dh_cur|| / (||dh_prev|| + eps) - 1.25)^2`)
             at repeated visits of the same physical block (`A4`, `B4`, `M4`).
           - Penalizes destructive meta-coda cycle rotation (`relu(0.2 - cos(h_M2, h_M1))`)
             between the two `M4` exits (`v31<->v35` on Q1, `v19<->v35` on Q2).
      3. **Matched Shuffled-Visit Control (`shuf`)**:
         - Deterministic derangement of the repeated-block LR multipliers `{w_p}` with EXACT
           matched `mean`, `std`, `L1`, `L2`, and Shannon entropy (`|r(w, w_shuf)| < 0.15`).
         - Identical `lambda_bpd` trajectory regularizer applied across a deterministic derangement
           of mismatched visit pairs (identical pair count, identical FLOPs, wrong visit structure).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from Gimme.qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from Gimme.qwen_gimme_01.schedules import ExecutionSchedule
from Gimme.qwen_gimme_01.tpu_backend import AcceleratorBackend, autocast_context, sync_device
from Gimme.qwen_gimme_01.xla_delta_rule import use_xla_delta_rule


@dataclass(frozen=True)
class BPDBlockAtlas:
    arm: str
    schedule_fingerprint: str
    num_calibration_batches: int
    repeated_physical_blocks: tuple[int, ...]
    per_block_grad_cos: dict[int, float]
    per_block_delta_cos: dict[int, float]
    per_block_conflict: dict[int, float]
    bpd_lr_multipliers: dict[int, float]
    shuffled_lr_multipliers: dict[int, float]
    shuffled_correlation: float
    bpd_visit_pairs: tuple[tuple[int, int], ...]
    bpd_metacoda_pairs: tuple[tuple[int, int], ...]
    shuffled_visit_pairs: tuple[tuple[int, int], ...]
    shuffled_metacoda_pairs: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "schedule_fingerprint": self.schedule_fingerprint,
            "num_calibration_batches": self.num_calibration_batches,
            "repeated_physical_blocks": list(self.repeated_physical_blocks),
            "per_block_grad_cos": {str(k): round(v, 6) for k, v in sorted(self.per_block_grad_cos.items())},
            "per_block_delta_cos": {str(k): round(v, 6) for k, v in sorted(self.per_block_delta_cos.items())},
            "per_block_conflict": {str(k): round(v, 6) for k, v in sorted(self.per_block_conflict.items())},
            "bpd_lr_multipliers": {str(k): round(v, 6) for k, v in sorted(self.bpd_lr_multipliers.items())},
            "shuffled_lr_multipliers": {str(k): round(v, 6) for k, v in sorted(self.shuffled_lr_multipliers.items())},
            "shuffled_correlation": round(self.shuffled_correlation, 6),
            "lr_mult_moments_bpd": compute_multiplier_moments(self.bpd_lr_multipliers, self.repeated_physical_blocks),
            "lr_mult_moments_shuf": compute_multiplier_moments(
                self.shuffled_lr_multipliers, self.repeated_physical_blocks
            ),
            "bpd_visit_pairs": [list(p) for p in self.bpd_visit_pairs],
            "bpd_metacoda_pairs": [list(p) for p in self.bpd_metacoda_pairs],
            "shuffled_visit_pairs": [list(p) for p in self.shuffled_visit_pairs],
            "shuffled_metacoda_pairs": [list(p) for p in self.shuffled_metacoda_pairs],
        }


def compute_multiplier_moments(mults: dict[int, float], blocks: tuple[int, ...]) -> dict[str, float]:
    vals = [float(mults[b]) for b in blocks]
    n = max(1, len(vals))
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(max(0.0, var))
    l1 = sum(abs(v) for v in vals)
    l2 = math.sqrt(sum(v * v for v in vals))
    total = sum(max(v, 1e-12) for v in vals)
    probs = [max(v, 1e-12) / total for v in vals]
    ent = -sum(p * math.log(p) for p in probs)
    return {
        "mean": round(mean, 8),
        "std": round(std, 8),
        "l1": round(l1, 8),
        "l2": round(l2, 8),
        "entropy": round(ent, 8),
        "min": round(min(vals), 8),
        "max": round(max(vals), 8),
    }


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def _normalize_lr_multipliers(
    conflicts: dict[int, float],
    repeated_blocks: tuple[int, ...],
    num_physical_layers: int,
    *,
    min_mult: float = 0.65,
    max_mult: float = 1.35,
    strength: float = 0.30,
) -> dict[int, float]:
    """Map conflict scores -> AdamW-non-invariant per-block LR multipliers (mean=1.000 over repeated blocks).

    Lower conflict (higher cross-visit coherence) -> higher multiplier (up to max_mult);
    higher conflict (oscillatory / antagonistic visits) -> damped multiplier (down to min_mult).
    Non-repeated blocks (P4, C8) stay pinned at 1.000.
    """
    mults: dict[int, float] = {p: 1.0 for p in range(num_physical_layers)}
    if not repeated_blocks:
        return mults

    c_vals = [float(conflicts[p]) for p in repeated_blocks]
    c_mean = sum(c_vals) / len(c_vals)
    c_std = math.sqrt(sum((v - c_mean) ** 2 for v in c_vals) / len(c_vals))

    raw: dict[int, float] = {}
    if c_std < 1e-9:
        # Fallback deterministic mild gradient if all conflicts tie identically
        for idx, p in enumerate(repeated_blocks):
            raw[p] = 1.0 + 0.05 * math.cos(idx)
    else:
        for p in repeated_blocks:
            z = (conflicts[p] - c_mean) / c_std
            # High conflict (+z) -> damped LR; high coherence (-z) -> boosted LR
            raw[p] = max(min_mult, min(max_mult, 1.0 - strength * z))

    # Iteratively project onto mean == 1.000 while respecting [min_mult, max_mult]
    vals = dict(raw)
    for _ in range(30):
        cur_mean = sum(vals.values()) / len(vals)
        shift = 1.0 - cur_mean
        if abs(shift) < 1e-10:
            break
        for p in vals:
            vals[p] = max(min_mult, min(max_mult, vals[p] + shift))

    for p, w in vals.items():
        mults[p] = float(w)
    return mults


def build_matched_shuffled_multipliers(
    bpd_mults: dict[int, float],
    repeated_blocks: tuple[int, ...],
    *,
    seed: int = 20261224,
    max_abs_corr: float = 0.15,
) -> tuple[dict[int, float], float]:
    """Build a deterministic derangement of `bpd_mults` on `repeated_blocks` with exact moment parity."""
    shuf = dict(bpd_mults)
    if len(repeated_blocks) < 2:
        return shuf, 0.0

    orig_vec = [bpd_mults[p] for p in repeated_blocks]
    rng = random.Random(seed)
    best_perm = list(repeated_blocks)
    best_corr = 2.0

    for _ in range(256):
        cand = list(repeated_blocks)
        rng.shuffle(cand)
        # Strict derangement (no fixed point)
        if any(a == b for a, b in zip(cand, repeated_blocks, strict=True)):
            continue
        cand_vec = [bpd_mults[p] for p in cand]
        corr = abs(_pearson_corr(orig_vec, cand_vec))
        if corr < best_corr:
            best_corr = corr
            best_perm = cand
        if corr < max_abs_corr:
            break

    for target_p, donor_p in zip(repeated_blocks, best_perm, strict=True):
        shuf[target_p] = bpd_mults[donor_p]
    signed_corr = _pearson_corr(orig_vec, [shuf[p] for p in repeated_blocks])
    return shuf, float(signed_corr)


def extract_schedule_bpd_pairs(
    schedule: ExecutionSchedule,
    *,
    seed: int = 20261224,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
]:
    """Return true BPD visit pairs (same physical block + metacoda exits) and matched shuffled pairs."""
    last_seen_visit: dict[int, int] = {}
    true_pairs: list[tuple[int, int]] = []
    for v in schedule.visits:
        if v.physical_layer_idx in last_seen_visit:
            true_pairs.append((last_seen_visit[v.physical_layer_idx], v.visit_idx))
        last_seen_visit[v.physical_layer_idx] = v.visit_idx

    mc_exits = schedule.metacoda_exit_visit_indices
    true_mc_pairs = tuple((mc_exits[i - 1], mc_exits[i]) for i in range(1, len(mc_exits)))

    # Shuffled-visit control: exact same pair counts, strictly mismatched physical blocks
    phys_by_visit = {v.visit_idx: v.physical_layer_idx for v in schedule.visits}
    all_repeated_visits = [
        v.visit_idx for v in schedule.visits if schedule.physical_visit_counts[v.physical_layer_idx] > 1
    ]
    rng = random.Random(seed + 7919)
    shuf_pairs: list[tuple[int, int]] = []
    used_set = set(true_pairs)
    for v_a, v_b in true_pairs:
        # Pair v_b with a different repeated visit belonging to a DIFFERENT physical block
        cands = [
            u
            for u in all_repeated_visits
            if u < v_b and phys_by_visit[u] != phys_by_visit[v_b] and (u, v_b) not in used_set
        ]
        if not cands:
            cands = [u for u in range(v_b) if phys_by_visit[u] != phys_by_visit[v_b]]
        u_pick = rng.choice(cands) if cands else v_a
        shuf_pairs.append((u_pick, v_b))
        used_set.add((u_pick, v_b))

    shuf_mc_pairs: list[tuple[int, int]] = []
    for m_a, m_b in true_mc_pairs:
        cands = [u for u in all_repeated_visits if u < m_b and u != m_a and phys_by_visit[u] != phys_by_visit[m_b]]
        u_pick = rng.choice(cands) if cands else max(0, m_a - 1)
        shuf_mc_pairs.append((u_pick, m_b))

    return tuple(true_pairs), true_mc_pairs, tuple(shuf_pairs), tuple(shuf_mc_pairs)


def fit_stage_a_bpd_atlas(
    model: RecurrentQwen35ForCausalLM,
    input_ids_np: np.ndarray,
    loss_mask_np: np.ndarray,
    *,
    backend: AcceleratorBackend,
    dtype: torch.dtype,
    num_batches: int = 8,
    batch_size: int = 2,
    seq_cap: int = 512,
    min_mult: float = 0.65,
    max_mult: float = 1.35,
    seed: int = 20261224,
) -> BPDBlockAtlas:
    """Fit Stage A BPD Conflict Atlas strictly on train-only calibration batches (zero eval leakage!).

    Computes both:
      - Forward cross-visit update cosine (`delta_cos`) across repeated visits of each physical block
      - Backward cross-visit gradient alignment (`grad_cos`) using detached retained visit-output grads
    Restores model grad state cleanly (zero weight mutation).
    """
    sched = model.schedule
    repeated_blocks = tuple(p for p, c in sorted(sched.physical_visit_counts.items()) if c > 1)
    true_pairs, true_mc, shuf_pairs, shuf_mc = extract_schedule_bpd_pairs(sched, seed=seed)

    delta_cos_accum: dict[int, list[float]] = {p: [] for p in repeated_blocks}
    grad_cos_accum: dict[int, list[float]] = {p: [] for p in repeated_blocks}

    orig_training = model.training
    orig_gc = model._gradient_checkpointing
    orig_obs = model.bpd_observer
    model.bpd_observer = None
    # Disable gradient checkpointing briefly for clean per-visit retain_grad hooks on short seq_cap
    if orig_gc:
        model.set_gradient_checkpointing(False)
    model.train()

    use_autocast = (dtype == torch.bfloat16) and (backend.kind in ("cuda", "xla", "tpu"))
    n_avail = int(input_ids_np.shape[0])
    actual_batches = max(1, min(num_batches, max(1, n_avail // batch_size)))

    try:
        for b_idx in range(actual_batches):
            model.zero_grad(set_to_none=True)
            row0 = (b_idx * batch_size) % n_avail
            idxs = [(row0 + i) % n_avail for i in range(batch_size)]
            ids_np = input_ids_np[idxs, :seq_cap].astype(np.int64)
            mask_np = loss_mask_np[idxs, :seq_cap]
            # Guarantee at least some supervised tokens in calibration slice
            if int(mask_np[:, 1:].sum()) == 0:
                mask_np = np.ones_like(mask_np, dtype=np.bool_)

            batch_ids = torch.from_numpy(ids_np).to(device=backend.device)
            batch_mask = torch.from_numpy(mask_np).to(device=backend.device)
            batch_labels = torch.where(batch_mask, batch_ids, torch.full_like(batch_ids, -100))

            visit_h_outs: dict[int, torch.Tensor] = {}
            visit_deltas_cpu: dict[int, torch.Tensor] = {}

            with autocast_context(backend, dtype, enabled=use_autocast):
                text_model = model.backbone.model
                hidden_states = text_model.embed_tokens(batch_ids)
                pos = torch.arange(hidden_states.shape[1], device=hidden_states.device)
                position_ids = pos.view(1, 1, -1).expand(4, hidden_states.shape[0], -1)
                text_pos = position_ids[0]
                rope_pos = position_ids[1:]

                from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

                mask_kw = {
                    "config": model.config,
                    "inputs_embeds": hidden_states,
                    "attention_mask": None,
                    "cache": None,
                    "position_ids": text_pos,
                }
                causal_map = {
                    "full_attention": create_causal_mask(**mask_kw),
                    "linear_attention": create_recurrent_attention_mask(**mask_kw),
                }
                pos_emb = text_model.rotary_emb(hidden_states, rope_pos)

                with use_xla_delta_rule(model.xla_delta_rule):
                    for visit in sched.visits:
                        h_in = hidden_states
                        layer = text_model.layers[visit.physical_layer_idx]
                        hidden_states = layer(
                            hidden_states,
                            position_embeddings=pos_emb,
                            attention_mask=causal_map[visit.layer_type],
                            position_ids=text_pos,
                            cache=None,
                            use_cache=False,
                        )
                        if visit.physical_layer_idx in delta_cos_accum:
                            hidden_states.retain_grad()
                            visit_h_outs[visit.visit_idx] = hidden_states
                            # Mean-pooled delta vector across sequence on CPU FP32
                            d_vec = (hidden_states - h_in).detach().float().mean(dim=(0, 1)).cpu()
                            visit_deltas_cpu[visit.visit_idx] = d_vec

                hidden_states = text_model.norm(hidden_states)
                from Gimme.qwen_gimme_01.xla_delta_rule import compute_static_chunked_causal_lm_loss

                loss, _ = compute_static_chunked_causal_lm_loss(
                    hidden_states,
                    model.backbone.lm_head.weight,
                    batch_labels,
                    chunk_size=128,
                )

            loss.backward()
            sync_device(backend)

            for v_prev, v_cur in true_pairs:
                phys = sched.visits[v_cur].physical_layer_idx
                if phys not in delta_cos_accum:
                    continue
                d1 = visit_deltas_cpu.get(v_prev)
                d2 = visit_deltas_cpu.get(v_cur)
                if d1 is not None and d2 is not None:
                    n1 = float(torch.linalg.vector_norm(d1).item())
                    n2 = float(torch.linalg.vector_norm(d2).item())
                    if n1 > 1e-8 and n2 > 1e-8:
                        dc = float(F.cosine_similarity(d1.unsqueeze(0), d2.unsqueeze(0)).item())
                        if math.isfinite(dc):
                            delta_cos_accum[phys].append(dc)

                h1 = visit_h_outs.get(v_prev)
                h2 = visit_h_outs.get(v_cur)
                if h1 is not None and h2 is not None and h1.grad is not None and h2.grad is not None:
                    g1 = h1.grad.detach().float().mean(dim=(0, 1)).cpu()
                    g2 = h2.grad.detach().float().mean(dim=(0, 1)).cpu()
                    gn1 = float(torch.linalg.vector_norm(g1).item())
                    gn2 = float(torch.linalg.vector_norm(g2).item())
                    if gn1 > 1e-12 and gn2 > 1e-12:
                        gc_val = float(F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item())
                        if math.isfinite(gc_val):
                            grad_cos_accum[phys].append(gc_val)

            model.zero_grad(set_to_none=True)
            del visit_h_outs
    finally:
        model.zero_grad(set_to_none=True)
        model.bpd_observer = orig_obs
        if orig_gc:
            model.set_gradient_checkpointing(True)
        model.train(orig_training)

    per_block_grad_cos: dict[int, float] = {}
    per_block_delta_cos: dict[int, float] = {}
    per_block_conflict: dict[int, float] = {}
    for p in repeated_blocks:
        g_vals = grad_cos_accum[p]
        d_vals = delta_cos_accum[p]
        g_m = sum(g_vals) / len(g_vals) if g_vals else 0.0
        d_m = sum(d_vals) / len(d_vals) if d_vals else 0.0
        per_block_grad_cos[p] = g_m
        per_block_delta_cos[p] = d_m
        # Conflict score in [0, 2]: 1 - 0.5*(grad_cos + delta_cos)
        per_block_conflict[p] = 1.0 - 0.5 * (g_m + d_m)

    bpd_mults = _normalize_lr_multipliers(
        per_block_conflict,
        repeated_blocks,
        sched.num_physical_layers,
        min_mult=min_mult,
        max_mult=max_mult,
    )
    shuf_mults, shuf_corr = build_matched_shuffled_multipliers(
        bpd_mults,
        repeated_blocks,
        seed=seed,
    )

    return BPDBlockAtlas(
        arm=sched.arm,
        schedule_fingerprint=sched.fingerprint,
        num_calibration_batches=actual_batches,
        repeated_physical_blocks=repeated_blocks,
        per_block_grad_cos=per_block_grad_cos,
        per_block_delta_cos=per_block_delta_cos,
        per_block_conflict=per_block_conflict,
        bpd_lr_multipliers=bpd_mults,
        shuffled_lr_multipliers=shuf_mults,
        shuffled_correlation=shuf_corr,
        bpd_visit_pairs=true_pairs,
        bpd_metacoda_pairs=true_mc,
        shuffled_visit_pairs=shuf_pairs,
        shuffled_metacoda_pairs=shuf_mc,
    )


def build_block_param_groups(
    model: RecurrentQwen35ForCausalLM,
    *,
    base_lr: float,
    weight_decay: float,
    lr_multipliers: dict[int, float] | None,
) -> list[dict[str, Any]]:
    """Build per-physical-block AdamW param groups carrying explicit `lr_mult` (AdamW-non-invariant)."""
    if lr_multipliers is None:
        return [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": base_lr,
                "lr_mult": 1.0,
                "weight_decay": weight_decay,
                "group_name": "all_uniform",
            }
        ]

    grouped: dict[str, list[torch.nn.Parameter]] = {}
    mult_for_group: dict[str, float] = {}
    for name, param in model.backbone.named_parameters():
        if not param.requires_grad:
            continue
        # Match `model.layers.<idx>.*`
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
            layer_idx = int(parts[2])
            gkey = f"layer_{layer_idx:02d}"
            m = float(lr_multipliers.get(layer_idx, 1.0))
        else:
            gkey = "non_layer_shared"
            m = 1.0
        grouped.setdefault(gkey, []).append(param)
        mult_for_group[gkey] = m

    return [
        {
            "params": grouped[k],
            "lr": base_lr * mult_for_group[k],
            "lr_mult": mult_for_group[k],
            "weight_decay": weight_decay,
            "group_name": k,
        }
        for k in sorted(grouped.keys())
    ]


def forward_with_bpd_trajectory_regularizer(
    model: RecurrentQwen35ForCausalLM,
    input_ids: torch.LongTensor,
    labels: torch.LongTensor,
    *,
    visit_pairs: tuple[tuple[int, int], ...],
    metacoda_pairs: tuple[tuple[int, int], ...],
    loss_chunk_size: int = 128,
    max_expansion_ratio: float = 1.25,
    min_metacoda_cos: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run differentiable recurrent forward returning `(ce_loss, bpd_traj_reg_loss)`.

    Adds ZERO extra parameters to the model. Operates on mean-pooled visit exit states & residual
    updates (`dh_v = h_out - h_in`) so memory overhead is negligible (`O(num_visits * B * D)`).
    """
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    from Gimme.qwen_gimme_01.xla_delta_rule import compute_static_chunked_causal_lm_loss

    text_model = model.backbone.model
    hidden_states = text_model.embed_tokens(input_ids)
    bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
    pos = torch.arange(seq_len, device=hidden_states.device)
    position_ids = pos.view(1, 1, -1).expand(4, bsz, -1)
    text_pos = position_ids[0]
    rope_pos = position_ids[1:]

    mask_kw = {
        "config": model.config,
        "inputs_embeds": hidden_states,
        "attention_mask": None,
        "cache": None,
        "position_ids": text_pos,
    }
    causal_map = {
        "full_attention": create_causal_mask(**mask_kw),
        "linear_attention": create_recurrent_attention_mask(**mask_kw),
    }
    pos_emb = text_model.rotary_emb(hidden_states, rope_pos)

    need_delta_visits = {v for pair in visit_pairs for v in pair}
    need_h_visits = {v for pair in metacoda_pairs for v in pair}

    pooled_deltas: dict[int, torch.Tensor] = {}
    pooled_h: dict[int, torch.Tensor] = {}

    with use_xla_delta_rule(model.xla_delta_rule):
        for visit in model.schedule.visits:
            need_d = visit.visit_idx in need_delta_visits
            h_in_pool = hidden_states.float().mean(dim=1) if need_d else None
            layer = text_model.layers[visit.physical_layer_idx]
            hidden_states = layer(
                hidden_states,
                position_embeddings=pos_emb,
                attention_mask=causal_map[visit.layer_type],
                position_ids=text_pos,
                cache=None,
                use_cache=False,
            )
            if need_d and h_in_pool is not None:
                h_out_pool = hidden_states.float().mean(dim=1)
                pooled_deltas[visit.visit_idx] = h_out_pool - h_in_pool
                if visit.visit_idx in need_h_visits:
                    pooled_h[visit.visit_idx] = h_out_pool
            elif visit.visit_idx in need_h_visits:
                pooled_h[visit.visit_idx] = hidden_states.float().mean(dim=1)

    hidden_states = text_model.norm(hidden_states)
    ce_loss, _ = compute_static_chunked_causal_lm_loss(
        hidden_states,
        model.backbone.lm_head.weight,
        labels,
        chunk_size=loss_chunk_size,
    )

    # Differentiable visit-resolved trajectory regularizer (pure FP32 scalar)
    reg_terms: list[torch.Tensor] = []
    eps = 1e-6
    for v_prev, v_cur in visit_pairs:
        d_prev = pooled_deltas.get(v_prev)
        d_cur = pooled_deltas.get(v_cur)
        if d_prev is None or d_cur is None:
            continue
        cos_d = F.cosine_similarity(d_cur, d_prev, dim=-1, eps=eps)
        anti_osc = F.relu(-cos_d).mean()
        n_prev = torch.linalg.vector_norm(d_prev, dim=-1).clamp_min(eps)
        n_cur = torch.linalg.vector_norm(d_cur, dim=-1)
        exp_pen = F.relu((n_cur / n_prev) - max_expansion_ratio).pow(2).mean()
        reg_terms.append(anti_osc + 0.25 * exp_pen)

    for m_prev, m_cur in metacoda_pairs:
        h_prev = pooled_h.get(m_prev)
        h_cur = pooled_h.get(m_cur)
        if h_prev is None or h_cur is None:
            continue
        cos_m = F.cosine_similarity(h_cur, h_prev, dim=-1, eps=eps)
        reg_terms.append(F.relu(min_metacoda_cos - cos_m).mean())

    if reg_terms:
        bpd_reg = torch.stack(reg_terms).mean()
    else:
        bpd_reg = torch.zeros((), device=ce_loss.device, dtype=torch.float32)

    return ce_loss, bpd_reg
