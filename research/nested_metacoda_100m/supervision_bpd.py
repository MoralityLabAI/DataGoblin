"""Matched-budget supervision regimes for the 7-arm Nested Meta-Coda Tournament,
plus causal BPD visit-credit attribution and read-only Floodgates observer.

Supervision arms (all on exact 14-block, 24-visit SharedCoreNestedLM):
  1. ordinary_ce (direct, a2, flat_matched, nested_ce):
       L = L_CE(final)
  2. generic_aux (nested_generic_aux):
       L = L_CE(final) + lambda_aux * L_generic
       where L_generic = mean_{v in (4, 8, 12, 16)} CE(head(h_v), y).
  3. bpd_metacoda (nested_bpd_metacoda):
       L = L_CE(final) + lambda_aux * (alpha_obs * meta_obs_gain * L_meta_obs + (1 - alpha_obs) * L_bpd_visit)
       - L_meta_obs supervises the explicit K=6 observable M1 summary channels m_c = RMSNorm(h_{M_c})[..., :6]
         against exact detached, cycle-aligned visit-level progress, remaining gap, final entropy,
         top-1 error indicator, inner A2 convergence, and fast-to-slow BPD update alignment.
       - L_bpd_visit weights the 4 nested stage readouts (4, 8, 12, 16) by strictly causal BPD visit-credit
         weights w_bpd (sum=1), updated from detached positive marginal NLL drop * cross-stage coherence
         during pretraining, or frozen from the nmc_fit_atlas BPD atlas during SFT.
  4. shuffled_credit (nested_shuffled_credit):
       EXACT SAME lambda_aux, alpha_obs, meta_obs_gain, loss functional, target marginal distribution,
       and weight multiset as bpd_metacoda, EXCEPT:
         - w_shuf reverses the rank assignment of w_bpd across visits (wrong-visit control, identical
           L1/L2/mean/std/entropy), and
         - meta-coda targets swap outer cycles (c=0 <-> c=1) and deterministically permute across
           supervised token positions (identical marginal distribution, destroyed visit credit).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lsa_schedules import (
    NOMINAL_K_INNER,
    NOMINAL_K_OUTER,
    block_role,
    get_arm_order,
    get_arm_spec,
    nested_cycle_boundaries,
    nested_stage_visits,
)
from model_nested import METACODA_CHANNELS, METACODA_DIM, SharedCoreNestedLM

DEFAULT_LAMBDA_AUX = 0.10
DEFAULT_ALPHA_OBS = 0.50
DEFAULT_META_OBS_GAIN = 2.0


def required_collect_visits(supervision: str, *, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> set[int] | None:
    if supervision == "ordinary_ce":
        return None
    stages = set(nested_stage_visits(k_outer=k_outer, k_inner=k_inner))
    if supervision == "generic_aux":
        return stages
    if supervision in ("bpd_metacoda", "shuffled_credit"):
        needed = set(stages)
        for cyc in nested_cycle_boundaries(k_outer=k_outer, k_inner=k_inner):
            needed.add(int(cyc["entry_visit"]))
            needed.update(int(v) for v in cyc["a_pass_ends"])
            needed.add(int(cyc["b_end"]))
            needed.add(int(cyc["m_visit"]))
        return needed
    raise ValueError(f"Unknown supervision mode: {supervision!r}")


def wrong_visit_weight_permutation(weights: list[float]) -> list[float]:
    """Deterministic anti-aligned wrong-visit permutation preserving exact weight multiset.

    Assigns the highest BPD weight to the lowest-credit visit and vice versa. When all weights
    are tied (step 0 uniform init), reverses the sequence deterministically.
    """
    n = len(weights)
    order_asc = sorted(range(n), key=lambda i: (weights[i], i))
    sorted_desc = sorted(weights, reverse=True)
    out = [0.0] * n
    for rank_idx, orig_idx in enumerate(order_asc):
        out[orig_idx] = sorted_desc[rank_idx]
    return out


class BPDVisitCreditTracker:
    """Strictly causal online EMA tracker for BPD visit-level credit weights across nested stages.

    Only uses detached statistics from completed steps (step t updates weights used at step t+1),
    preventing any intra-step or future-batch leakage. Can also be frozen to an external SFT atlas.
    """

    def __init__(
        self,
        stage_visits: tuple[int, ...] = (4, 8, 12, 16),
        *,
        ema_beta: float = 0.90,
        min_weight: float = 0.08,
        max_weight: float = 0.55,
        frozen_weights: list[float] | None = None,
    ) -> None:
        self.stage_visits = tuple(stage_visits)
        self.ema_beta = float(ema_beta)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        n = len(self.stage_visits)
        self.ema_scores: list[float] = [1.0 / n] * n
        self.frozen = frozen_weights is not None
        if frozen_weights is not None:
            if len(frozen_weights) != n:
                raise ValueError(f"frozen_weights length {len(frozen_weights)} != {n}")
            s = sum(frozen_weights)
            self._weights = [float(w) / s for w in frozen_weights]
        else:
            self._weights = [1.0 / n] * n
        self.updates = 0

    def current_weights(self, *, shuffled: bool = False) -> list[float]:
        return wrong_visit_weight_permutation(self._weights) if shuffled else list(self._weights)

    def update(self, stage_marginal_gains: list[float], stage_coherences: list[float]) -> None:
        """Update causal credit weights AFTER step t using detached marginal NLL drops & coherences."""
        if self.frozen:
            return
        n = len(self.stage_visits)
        if len(stage_marginal_gains) != n or len(stage_coherences) != n:
            raise ValueError("stage gain/coherence length mismatch")
        raw_scores: list[float] = []
        for g, coh in zip(stage_marginal_gains, stage_coherences):
            pos_gain = max(0.0, float(g))
            coh_factor = 0.5 + 0.5 * max(-1.0, min(1.0, float(coh)))
            raw_scores.append(pos_gain * coh_factor + 0.05)
        tot = sum(raw_scores)
        normed = [s / tot for s in raw_scores]
        if self.updates == 0:
            self.ema_scores = normed
        else:
            b = self.ema_beta
            self.ema_scores = [b * prev + (1.0 - b) * cur for prev, cur in zip(self.ema_scores, normed)]
        clamped = [max(self.min_weight, min(self.max_weight, v)) for v in self.ema_scores]
        cs = sum(clamped)
        self._weights = [v / cs for v in clamped]
        self.updates += 1


def _masked_token_ce(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (per_token_ce_on_valid [N_valid], valid_mask_flat [B*T])."""
    flat_targets = targets.reshape(-1)
    valid = flat_targets != -100
    flat_logits = logits.reshape(-1, logits.shape[-1])[valid]
    y_valid = flat_targets[valid]
    if y_valid.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=logits.device), valid
    ce_tok = F.cross_entropy(flat_logits.float(), y_valid, reduction="none")
    return ce_tok, valid


def _compute_cycle_targets_detached(
    model: SharedCoreNestedLM,
    final_logits: torch.Tensor,
    targets: torch.Tensor,
    captured: dict[int, torch.Tensor],
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> tuple[list[torch.Tensor], dict[int, torch.Tensor], list[float], list[float]]:
    """Compute exact detached meta-coda targets per outer cycle & stage metrics for BPD credit.

    Returns:
      - cycle_targets: list (len k_outer) of [N_valid, 6] FP32 tensors on model device
      - stage_ce_tok_detached: dict[visit_idx -> detached per-token CE [N_valid]]
      - stage_marginal_gains: list (len 2*k_outer) of mean detached marginal NLL reduction
      - stage_coherences: list (len 2*k_outer) of mean detached cross-stage residual cosine
    """
    cycles = nested_cycle_boundaries(k_outer=k_outer, k_inner=k_inner)
    vocab = final_logits.shape[-1]
    log_v = math.log(max(2, vocab))

    with torch.no_grad():
        flat_targets = targets.reshape(-1)
        valid = flat_targets != -100
        y_valid = flat_targets[valid]
        n_valid = int(y_valid.numel())
        if n_valid == 0:
            empty = torch.zeros((0, METACODA_DIM), dtype=torch.float32, device=final_logits.device)
            return [empty for _ in cycles], {}, [0.0] * (2 * len(cycles)), [0.0] * (2 * len(cycles))

        z_final = final_logits.reshape(-1, vocab)[valid].float()
        ce_final = F.cross_entropy(z_final, y_valid, reduction="none")
        log_p = F.log_softmax(z_final, dim=-1)
        p = log_p.exp()
        entropy_norm = (-(p * log_p).sum(dim=-1) / log_v).clamp(0.0, 1.0)
        err_ind = (z_final.argmax(dim=-1) != y_valid).float()

        def ce_at(vi: int) -> torch.Tensor:
            h_v = captured[vi].reshape(-1, captured[vi].shape[-1])[valid]
            lg_v = model.project_logits(h_v)
            return F.cross_entropy(lg_v, y_valid, reduction="none")

        def flat_h(vi: int) -> torch.Tensor:
            return captured[vi].reshape(-1, captured[vi].shape[-1])[valid].float()

        ce_cache: dict[int, torch.Tensor] = {}
        for vi in {int(c["entry_visit"]) for c in cycles} | {int(c["a_end"]) for c in cycles} | {int(c["m_visit"]) for c in cycles}:
            ce_cache[vi] = ce_at(vi)

        cycle_targets: list[torch.Tensor] = []
        stage_marginal_gains: list[float] = []
        stage_coherences: list[float] = []

        for cyc in cycles:
            v_entry = int(cyc["entry_visit"])
            a_ends = [int(v) for v in cyc["a_pass_ends"]]
            v_a_end = int(cyc["a_end"])
            v_b_end = int(cyc["b_end"])
            v_m = int(cyc["m_visit"])

            ce_entry = ce_cache[v_entry]
            ce_a = ce_cache[v_a_end]
            ce_m = ce_cache[v_m]

            # 0: progress_nll in [-1, 1]
            t_prog = ((ce_entry - ce_m) / 4.0).clamp(-1.0, 1.0)
            # 1: remaining_gap to C7 in [0, 1]
            t_rem = ((ce_m - ce_final) / 4.0).clamp(0.0, 4.0) / 4.0
            # 2: normalized predictive entropy in [0, 1]
            t_ent = entropy_norm
            # 3: binary top-1 final error indicator in {0, 1}
            t_err = err_ind
            # 4: inner A2 convergence (1 - cos between last two inner passes, or vs entry if k_inner==1)
            h_a_last = flat_h(a_ends[-1])
            h_a_prev = flat_h(a_ends[-2]) if len(a_ends) >= 2 else flat_h(v_entry)
            t_conv = (1.0 - F.cosine_similarity(h_a_last, h_a_prev, dim=-1, eps=1e-6)).clamp(0.0, 2.0)
            # 5: fast-to-slow BPD alignment cos(delta_A, delta_B) in [-1, 1]
            h_entry = flat_h(v_entry)
            h_b_end = flat_h(v_b_end)
            delta_a = h_a_last - h_entry
            delta_b = h_b_end - h_a_last
            t_align = F.cosine_similarity(delta_a, delta_b, dim=-1, eps=1e-6).clamp(-1.0, 1.0)

            cycle_targets.append(torch.stack([t_prog, t_rem, t_ent, t_err, t_conv, t_align], dim=-1))

            # Causal stage metrics for BPD credit tracker: A_end stage, then M1 stage
            a_coh = float(F.cosine_similarity(h_a_last, h_a_prev, dim=-1, eps=1e-6).mean().item())
            m_coh = float(t_align.mean().item())
            stage_marginal_gains.append(float((ce_entry - ce_a).mean().item()))
            stage_coherences.append(a_coh)
            stage_marginal_gains.append(float((ce_a - ce_m).mean().item()))
            stage_coherences.append(m_coh)

    return cycle_targets, ce_cache, stage_marginal_gains, stage_coherences


def _shuffle_cycle_targets(cycle_targets: list[torch.Tensor], step_seed: int) -> list[torch.Tensor]:
    """Wrong-visit / shuffled-credit target permutation preserving exact marginal distributions.

    1. Reverses outer cycle order (cycle 0 <-> cycle 1 for k_outer=2, or cyclic shift by 1),
    2. Applies a deterministic non-identity roll across valid supervised tokens per step.
    Every channel keeps its exact empirical multiset, mean, std, min, and max!
    """
    k = len(cycle_targets)
    if k <= 1:
        swapped = list(cycle_targets)
    else:
        swapped = [cycle_targets[(i + 1) % k] for i in range(k)]

    out: list[torch.Tensor] = []
    for ci, tgt in enumerate(swapped):
        n = int(tgt.shape[0])
        if n <= 1:
            out.append(tgt.clone())
        else:
            # Non-identity deterministic shift in [1, n-1]
            shift = 1 + ((step_seed * 131 + ci * 37 + n // 2) % (n - 1))
            out.append(torch.roll(tgt, shifts=shift, dims=0).clone())
    return out


def compute_arm_loss(
    model: SharedCoreNestedLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    pos_ids: torch.Tensor | None = None,
    grad_ckpt: bool = False,
    lambda_aux: float = DEFAULT_LAMBDA_AUX,
    alpha_obs: float = DEFAULT_ALPHA_OBS,
    meta_obs_gain: float = DEFAULT_META_OBS_GAIN,
    bpd_tracker: BPDVisitCreditTracker | None = None,
    step_idx: int = 0,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute exact training loss and budget/credit telemetry for any of the 7 tournament arms."""
    sup = model.arm_spec.supervision
    collect = required_collect_visits(sup, k_outer=k_outer, k_inner=k_inner)
    logits, captured = model(
        input_ids,
        attn_mask=attn_mask,
        pos_ids=pos_ids,
        k_outer=k_outer,
        k_inner=k_inner,
        grad_ckpt=grad_ckpt,
        collect_visits=collect,
    )
    ce_tok, valid = _masked_token_ce(logits, targets)
    n_valid = int(ce_tok.numel())
    if n_valid == 0:
        zero = logits.sum() * 0.0
        return zero, {
            "ce_loss": 0.0,
            "aux_loss_raw": 0.0,
            "aux_loss_weighted": 0.0,
            "meta_obs_loss": 0.0,
            "stage_visit_loss": 0.0,
            "total_loss": 0.0,
            "n_valid_targets": 0,
            "lambda_aux": 0.0 if sup == "ordinary_ce" else float(lambda_aux),
            "visit_weights": None,
        }

    ce_loss = ce_tok.mean()
    if sup == "ordinary_ce":
        ce_val = float(ce_loss.detach().cpu())
        return ce_loss, {
            "ce_loss": ce_val,
            "aux_loss_raw": 0.0,
            "aux_loss_weighted": 0.0,
            "meta_obs_loss": 0.0,
            "stage_visit_loss": 0.0,
            "total_loss": ce_val,
            "n_valid_targets": n_valid,
            "lambda_aux": 0.0,
            "visit_weights": None,
        }

    stages = nested_stage_visits(k_outer=k_outer, k_inner=k_inner)
    y_valid = targets.reshape(-1)[valid]

    def _stage_ce(hv_in: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(model.project_logits(hv_in), y_valid, reduction="mean")

    if sup == "generic_aux":
        w_unif = [1.0 / len(stages)] * len(stages)
        stage_loss = torch.zeros((), dtype=torch.float32, device=logits.device)
        for w, vi in zip(w_unif, stages):
            hv = captured[vi].reshape(-1, captured[vi].shape[-1])[valid]
            ce_v = checkpoint(_stage_ce, hv, use_reentrant=False) if (grad_ckpt and model.training) else _stage_ce(hv)
            stage_loss = stage_loss + w * ce_v
        aux_raw = stage_loss
        aux_weighted = float(lambda_aux) * aux_raw
        total = ce_loss + aux_weighted
        return total, {
            "ce_loss": float(ce_loss.detach().cpu()),
            "aux_loss_raw": float(aux_raw.detach().cpu()),
            "aux_loss_weighted": float(aux_weighted.detach().cpu()),
            "meta_obs_loss": 0.0,
            "stage_visit_loss": float(stage_loss.detach().cpu()),
            "total_loss": float(total.detach().cpu()),
            "n_valid_targets": n_valid,
            "lambda_aux": float(lambda_aux),
            "visit_weights": w_unif,
        }

    if sup in ("bpd_metacoda", "shuffled_credit"):
        is_shuffled = sup == "shuffled_credit"
        if bpd_tracker is None:
            bpd_tracker = BPDVisitCreditTracker(stage_visits=stages)

        # 1. Causal weights BEFORE step update
        visit_weights = bpd_tracker.current_weights(shuffled=is_shuffled)

        # 2. Detached exact cycle targets + causal stage metrics
        cycle_targets, _, stage_gains, stage_cohs = _compute_cycle_targets_detached(
            model, logits, targets, captured, k_outer=k_outer, k_inner=k_inner
        )
        used_targets = _shuffle_cycle_targets(cycle_targets, step_seed=step_idx + 17) if is_shuffled else cycle_targets

        # 3. Explicit observable M1 meta-coda summary loss (progress + uncertainty + convergence + BPD alignment)
        cycles = nested_cycle_boundaries(k_outer=k_outer, k_inner=k_inner)
        meta_obs_loss = torch.zeros((), dtype=torch.float32, device=logits.device)
        cont_idx = (0, 1, 2, 4, 5)
        for cyc, tgt in zip(cycles, used_targets):
            h_m = captured[int(cyc["m_visit"])].reshape(-1, captured[int(cyc["m_visit"])].shape[-1])[valid]
            m_pred = model.extract_metacoda_summary(h_m)  # [N_valid, 6]
            loss_cont = F.smooth_l1_loss(m_pred[:, cont_idx], tgt[:, cont_idx], beta=0.25, reduction="mean")
            loss_err = F.binary_cross_entropy_with_logits(m_pred[:, 3], tgt[:, 3], reduction="mean")
            meta_obs_loss = meta_obs_loss + (0.5 * loss_cont + 0.5 * loss_err) / len(cycles)

        # 4. BPD (or wrong-visit shuffled) weighted stage readout CE (checkpointed to cap aux VRAM)
        stage_loss = torch.zeros((), dtype=torch.float32, device=logits.device)
        for w, vi in zip(visit_weights, stages):
            hv = captured[vi].reshape(-1, captured[vi].shape[-1])[valid]
            ce_v = checkpoint(_stage_ce, hv, use_reentrant=False) if (grad_ckpt and model.training) else _stage_ce(hv)
            stage_loss = stage_loss + float(w) * ce_v

        aux_raw = float(alpha_obs) * float(meta_obs_gain) * meta_obs_loss + (1.0 - float(alpha_obs)) * stage_loss
        aux_weighted = float(lambda_aux) * aux_raw
        total = ce_loss + aux_weighted

        # 5. Update causal BPD tracker AFTER computing loss for step t (applies to step t+1)
        bpd_tracker.update(stage_gains, stage_cohs)

        return total, {
            "ce_loss": float(ce_loss.detach().cpu()),
            "aux_loss_raw": float(aux_raw.detach().cpu()),
            "aux_loss_weighted": float(aux_weighted.detach().cpu()),
            "meta_obs_loss": float(meta_obs_loss.detach().cpu()),
            "stage_visit_loss": float(stage_loss.detach().cpu()),
            "total_loss": float(total.detach().cpu()),
            "n_valid_targets": n_valid,
            "lambda_aux": float(lambda_aux),
            "visit_weights": [round(float(w), 6) for w in visit_weights],
            "stage_marginal_gains": [round(float(g), 6) for g in stage_gains],
            "stage_coherences": [round(float(c), 6) for c in stage_cohs],
        }

    raise ValueError(f"Unsupported supervision mode: {sup!r}")


@torch.no_grad()
def fit_sft_bpd_atlas(
    model: SharedCoreNestedLM,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> dict[str, Any]:
    """Fit frozen BPD visit-credit weights strictly on nmc_fit_atlas prior to SFT.

    Measures per nested stage visit v in (4, 8, 12, 16):
      - positive marginal NLL improvement over previous stage on answer tokens,
      - fast-to-slow / cross-visit cosine coherence.
    Returns both the BPD weights and the exact anti-aligned wrong-visit permutation.
    """
    model.eval()
    stages = nested_stage_visits(k_outer=k_outer, k_inner=k_inner)
    collect = required_collect_visits("bpd_metacoda", k_outer=k_outer, k_inner=k_inner)
    gain_sums = [0.0] * len(stages)
    coh_sums = [0.0] * len(stages)
    n_used = 0

    for ids, tgt in batches:
        logits, cap = model(ids, k_outer=k_outer, k_inner=k_inner, collect_visits=collect)
        _, _, gains, cohs = _compute_cycle_targets_detached(model, logits, tgt, cap, k_outer=k_outer, k_inner=k_inner)
        for i in range(len(stages)):
            gain_sums[i] += gains[i]
            coh_sums[i] += cohs[i]
        n_used += 1

    if n_used == 0:
        bpd_w = [1.0 / len(stages)] * len(stages)
        mean_gains = [0.0] * len(stages)
        mean_cohs = [0.0] * len(stages)
    else:
        mean_gains = [g / n_used for g in gain_sums]
        mean_cohs = [c / n_used for c in coh_sums]
        tracker = BPDVisitCreditTracker(stage_visits=stages)
        tracker.update(mean_gains, mean_cohs)
        bpd_w = tracker.current_weights(shuffled=False)

    shuf_w = wrong_visit_weight_permutation(bpd_w)
    return {
        "schema": "nested_metacoda.sft_bpd_atlas.v1",
        "fit_split": "nmc_fit_atlas",
        "n_batches": n_used,
        "stage_visits": list(stages),
        "stage_mean_marginal_gains": [round(g, 6) for g in mean_gains],
        "stage_mean_coherences": [round(c, 6) for c in mean_cohs],
        "bpd_visit_weights": [round(w, 6) for w in bpd_w],
        "shuffled_visit_weights": [round(w, 6) for w in shuf_w],
    }


def _seeded_sketch(in_dim: int, sketch_dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((in_dim, sketch_dim), generator=gen, dtype=torch.float32) / math.sqrt(sketch_dim)


@dataclass
class _SiteAccumulator:
    visit_idx: int
    block_id: int
    role: str
    visit_num: int
    token_count: int = 0
    sum_sq_norm: float = 0.0
    gram: torch.Tensor | None = field(default=None, repr=False)
    sum_proj: torch.Tensor | None = field(default=None, repr=False)

    def update(self, proj: torch.Tensor, norms: torch.Tensor) -> None:
        n = int(proj.shape[0])
        if n == 0:
            return
        self.token_count += n
        self.sum_sq_norm += float(norms.square().sum().item())
        k = proj.shape[-1]
        if self.gram is None:
            self.gram = torch.zeros((k, k), dtype=torch.float32)
            self.sum_proj = torch.zeros(k, dtype=torch.float32)
        self.gram.add_(proj.T @ proj)
        self.sum_proj.add_(proj.sum(dim=0))

    def summarize(self) -> dict[str, Any]:
        if self.token_count == 0 or self.gram is None or self.sum_proj is None:
            return {
                "visit_idx": self.visit_idx,
                "block_id": self.block_id,
                "role": self.role,
                "visit_num": self.visit_num,
                "token_count": 0,
                "rms_norm": 0.0,
                "eff_rank": 0.0,
            }
        mean = self.sum_proj / float(self.token_count)
        cov = (self.gram / float(self.token_count)) - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        tot = float(eigvals.sum().item())
        if tot > 0.0:
            p = (eigvals / tot).clamp(min=1e-12)
            eff_rank = math.exp(float(-(p * p.log()).sum().item()))
        else:
            eff_rank = 0.0
        return {
            "visit_idx": self.visit_idx,
            "block_id": self.block_id,
            "role": self.role,
            "visit_num": self.visit_num,
            "token_count": self.token_count,
            "rms_norm": round(math.sqrt(self.sum_sq_norm / self.token_count), 4),
            "eff_rank": round(eff_rank, 3),
        }


class ReadOnlyFloodgatesObserver:
    """Strictly read-only Floodgates observer (sketch_dim=64, seed=20261208; never in decision path)."""

    def __init__(self, arm: str, *, sketch_dim: int = 64, seed: int = 20261208) -> None:
        self.arm = arm
        self.family = get_arm_spec(arm).family
        self.order = get_arm_order(arm)
        self.sketch_dim = int(sketch_dim)
        self.seed = int(seed)
        self.writes_enabled = False
        self.in_decision_path = False
        self._proj: torch.Tensor | None = None
        self._sites: dict[int, _SiteAccumulator] = {}
        self._cross_cos_sum: dict[int, float] = {}
        self._cross_cos_cnt: dict[int, int] = {}

    @torch.no_grad()
    def observe_batch(self, captured: dict[int, torch.Tensor]) -> None:
        first_unit: dict[int, torch.Tensor] = {}
        visit_counts: dict[int, int] = {}
        for vi, bid in enumerate(self.order):
            if vi not in captured:
                continue
            vnum = visit_counts.get(bid, 0) + 1
            visit_counts[bid] = vnum
            x = captured[vi].detach().to(device="cpu", dtype=torch.float32).reshape(-1, captured[vi].shape[-1])
            if x.shape[0] == 0:
                continue
            if self._proj is None:
                self._proj = _seeded_sketch(x.shape[-1], min(self.sketch_dim, x.shape[-1]), self.seed)
            if vi not in self._sites:
                self._sites[vi] = _SiteAccumulator(
                    visit_idx=vi,
                    block_id=bid,
                    role=block_role(self.family, bid),
                    visit_num=vnum,
                )
            proj = x @ self._proj
            norms = x.norm(dim=-1)
            self._sites[vi].update(proj, norms)

            unit = F.normalize(x, dim=-1, eps=1e-6)
            if bid not in first_unit:
                first_unit[bid] = unit
            else:
                cos_val = float((unit * first_unit[bid]).sum(dim=-1).mean().item())
                self._cross_cos_sum[bid] = self._cross_cos_sum.get(bid, 0.0) + cos_val
                self._cross_cos_cnt[bid] = self._cross_cos_cnt.get(bid, 0) + 1

    def report(self) -> dict[str, Any]:
        by_block = {
            str(bid): round(self._cross_cos_sum[bid] / max(1, self._cross_cos_cnt[bid]), 5)
            for bid in sorted(self._cross_cos_sum)
        }
        all_cos = list(by_block.values())
        sites = [self._sites[k].summarize() for k in sorted(self._sites)]
        ranks = [s["eff_rank"] for s in sites if s["token_count"] > 0]
        return {
            "mode": "read_only_observer",
            "writes_enabled": self.writes_enabled,
            "in_decision_path": self.in_decision_path,
            "sketch_dim": self.sketch_dim,
            "seed": self.seed,
            "mean_cross_visit_cos": round(sum(all_cos) / max(1, len(all_cos)), 5) if all_cos else None,
            "mean_effective_rank": round(sum(ranks) / max(1, len(ranks)), 3) if ranks else None,
            "cross_visit_cos_by_block": by_block,
            "sites": sites,
        }
