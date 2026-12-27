#!/usr/bin/env python3
"""Centipede Verified Transition Protocol (`centipede.verified_transition.v1`).

Non-compensatory intermediate trajectory verification & transition-labeled training loss:
  - At every visit v, inspect the externally verified intermediate readout
    s_v in {VERIFIED_OK, VERIFIED_WRONG, UNCERTAIN} using a fixed pre-registered
    probability margin threshold tau = 0.25 (top1_prob - top2_prob >= tau).
    NEVER infer intermediate correctness from terminal correctness!
  - Label every transition v-1 -> v:
      * RESOLUTION:   {VERIFIED_WRONG, UNCERTAIN} -> VERIFIED_OK
      * PRESERVATION: VERIFIED_OK -> VERIFIED_OK
      * REGRESSION:   VERIFIED_OK -> {VERIFIED_WRONG, UNCERTAIN}
      * UNKNOWN:      {VERIFIED_WRONG, UNCERTAIN} -> {VERIFIED_WRONG, UNCERTAIN}
  - Separately measure:
      1. Information retention (PRESERVATION rate + rewrite invariance / 1 - rewrite_drift),
      2. Actual semantic progress (local_resolution_rate on inner visits,
         global_revision_resolution_rate on outer visits for G >= 1, net RESOLUTION - REGRESSION,
         counterfactual flip accuracy, quad exact accuracy),
      3. Premature convergence (early confident |margin| >= tau commitment to VERIFIED_WRONG
         or Act-0 decoy h_0 that fails to revise in subsequent outer passes).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA_VERSION = "centipede.verified_transition.v1"
TAU_MARGIN = 0.25

# Discrete state codes
STATE_UNCERTAIN = 0
STATE_VERIFIED_OK = 1
STATE_VERIFIED_WRONG = 2

# Discrete transition codes
TRANS_UNKNOWN = 0
TRANS_RESOLUTION = 1
TRANS_PRESERVATION = 2
TRANS_REGRESSION = 3

TRANS_NAMES = {
    TRANS_UNKNOWN: "UNKNOWN",
    TRANS_RESOLUTION: "RESOLUTION",
    TRANS_PRESERVATION: "PRESERVATION",
    TRANS_REGRESSION: "REGRESSION",
}

# Exact 12-visit core schedule alignment (visits v = 1..12; v = 0 is post-Prelude P):
#   Act 0: v=1 (local a=0, hop1), v=2 (local a=0, hop2), v=3 (local a=0, hop3), v=4 (global h_0)
#   Act 1: v=5 (local a=1, hop1), v=6 (local a=1, hop2), v=7 (local a=1, hop3), v=8 (global h_1)
#   Act 2: v=9 (local a=2, hop1), v=10 (local a=2, hop2), v=11 (local a=2, hop3), v=12 (global h_2)
CORE_VISIT_SPEC: tuple[tuple[int, str, int, int], ...] = (
    # (visit_idx, kind, act_idx_or_neg1, hop_or_stage_idx)
    (1, "local", 0, 1),
    (2, "local", 0, 2),
    (3, "local", 0, 3),
    (4, "global", -1, 0),
    (5, "local", 1, 1),
    (6, "local", 1, 2),
    (7, "local", 1, 3),
    (8, "global", -1, 1),
    (9, "local", 2, 1),
    (10, "local", 2, 2),
    (11, "local", 2, 3),
    (12, "global", -1, 2),
)


def classify_verified_state_np(logits: np.ndarray, targets: np.ndarray, tau: float = TAU_MARGIN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify logits [..., C] vs integer targets [...] into {UNCERTAIN, VERIFIED_OK, VERIFIED_WRONG}.

    Returns (states, margins, preds). Never uses terminal accuracy to label intermediate states.
    """
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    probs = np.exp(z_shift)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    sorted_p = np.sort(probs, axis=-1)
    margins = sorted_p[..., -1] - sorted_p[..., -2]
    preds = np.argmax(probs, axis=-1)
    correct = preds == np.asarray(targets, dtype=np.int64)

    states = np.full(preds.shape, STATE_UNCERTAIN, dtype=np.int64)
    confident = margins >= tau
    states[confident & correct] = STATE_VERIFIED_OK
    states[confident & (~correct)] = STATE_VERIFIED_WRONG
    return states, margins, preds


def classify_verified_state_torch(
    logits: torch.Tensor, targets: torch.Tensor, tau: float = TAU_MARGIN
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detached external state verification for Centipede transition-gated supervision."""
    with torch.no_grad():
        probs = torch.softmax(logits.detach().float(), dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1).values
        margins = top2[..., 0] - top2[..., 1]
        preds = probs.argmax(dim=-1)
        confident = margins >= tau
        correct = preds == targets
        states = torch.full_like(targets, STATE_UNCERTAIN)
        states[confident & correct] = STATE_VERIFIED_OK
        states[confident & (~correct)] = STATE_VERIFIED_WRONG
    return states, margins


def label_transition_np(s_prev: np.ndarray, s_curr: np.ndarray) -> np.ndarray:
    """Label transition s_prev -> s_curr into {RESOLUTION, PRESERVATION, REGRESSION, UNKNOWN}."""
    prev_ok = s_prev == STATE_VERIFIED_OK
    curr_ok = s_curr == STATE_VERIFIED_OK
    out = np.full(s_prev.shape, TRANS_UNKNOWN, dtype=np.int64)
    out[(~prev_ok) & curr_ok] = TRANS_RESOLUTION
    out[prev_ok & curr_ok] = TRANS_PRESERVATION
    out[prev_ok & (~curr_ok)] = TRANS_REGRESSION
    return out


def label_transition_torch(s_prev: torch.Tensor, s_curr: torch.Tensor) -> torch.Tensor:
    prev_ok = s_prev == STATE_VERIFIED_OK
    curr_ok = s_curr == STATE_VERIFIED_OK
    out = torch.full_like(s_prev, TRANS_UNKNOWN)
    out[(~prev_ok) & curr_ok] = TRANS_RESOLUTION
    out[prev_ok & curr_ok] = TRANS_PRESERVATION
    out[prev_ok & (~curr_ok)] = TRANS_REGRESSION
    return out


def compute_centipede_transition_loss(
    local_logits_seq: list[torch.Tensor],   # len 14: each [B, 3, 4]
    global_logits_seq: list[torch.Tensor],  # len 14: each [B, 4]
    local_hop_targets: torch.Tensor,        # [B, 3, 4] -> (u0, u1, u2, u3)
    global_hyp_targets: torch.Tensor,       # [B, 3]    -> (h0, h1, h2)
    *,
    tau: float = TAU_MARGIN,
    shuffle_targets: bool = False,
    shuffle_perm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Centipede verified-transition supervision loss across the 12 core visits.

    NOT intermediate next-token CE:
      - Evaluates external verified state transitions (s_{v-1} -> s_v) on detached logits.
      - Applies event-specific non-compensatory transition weights:
          * REGRESSION   (OK -> WRONG/UNC): w = 2.0  (anti-forgetting retention guard)
          * PREMATURE    (WRONG -> WRONG):  w = 1.6  (escape decoy attractors)
          * UNKNOWN      (UNC -> WRONG/UNC): w = 1.25 (active resolution drive)
          * RESOLUTION   (WRONG/UNC -> OK): w = 1.0  (reinforce verified progress)
          * PRESERVATION (OK -> OK):        w = 0.25 (gentle anchor; avoids over-sharpening tax!)
      - Adds explicit progress-margin hinge encouraging verified logit margin improvement
        across each inner hop and each outer global hypothesis revision, plus retention anchors
        on previously resolved acts' local registers.
    """
    loc_t = local_hop_targets
    glob_t = global_hyp_targets
    if shuffle_targets:
        if shuffle_perm is None:
            bsz = loc_t.shape[0]
            shuffle_perm = torch.roll(torch.arange(bsz, device=loc_t.device), shifts=1)
        loc_t = loc_t[shuffle_perm]
        glob_t = glob_t[shuffle_perm]

    total_loss = torch.zeros((), device=global_logits_seq[0].device, dtype=torch.float32)
    n_terms = 0
    res_count = 0.0
    pres_count = 0.0
    reg_count = 0.0
    unk_count = 0.0
    total_events = 0.0

    for visit_idx, kind, act_idx, stage_idx in CORE_VISIT_SPEC:
        if kind == "local":
            logits_prev = local_logits_seq[visit_idx - 1][:, act_idx, :]
            logits_curr = local_logits_seq[visit_idx][:, act_idx, :]
            target = loc_t[:, act_idx, stage_idx]
        else:
            logits_prev = global_logits_seq[visit_idx - 1]
            logits_curr = global_logits_seq[visit_idx]
            target = glob_t[:, stage_idx]

        s_prev, _ = classify_verified_state_torch(logits_prev, target, tau=tau)
        s_curr, _ = classify_verified_state_torch(logits_curr, target, tau=tau)
        tr = label_transition_torch(s_prev, s_curr)

        # Event-specific non-compensatory weights
        weights = torch.full_like(target, 1.25, dtype=torch.float32)
        weights[tr == TRANS_RESOLUTION] = 1.0
        weights[tr == TRANS_PRESERVATION] = 0.25
        weights[tr == TRANS_REGRESSION] = 2.0
        premature_stuck = (s_prev == STATE_VERIFIED_WRONG) & (s_curr == STATE_VERIFIED_WRONG)
        weights[premature_stuck] = 1.6

        ce_per_ex = F.cross_entropy(logits_curr, target, reduction="none")
        # Verified progress-margin hinge: target logit minus best competitor must improve or clear margin
        target_logit_curr = logits_curr.gather(1, target.unsqueeze(1)).squeeze(1)
        masked_curr = logits_curr.clone()
        masked_curr.scatter_(1, target.unsqueeze(1), -1e4)
        best_other_curr = masked_curr.max(dim=-1).values
        margin_curr = target_logit_curr - best_other_curr

        with torch.no_grad():
            target_logit_prev = logits_prev.gather(1, target.unsqueeze(1)).squeeze(1)
            masked_prev = logits_prev.detach().clone()
            masked_prev.scatter_(1, target.unsqueeze(1), -1e4)
            best_other_prev = masked_prev.max(dim=-1).values
            margin_prev = target_logit_prev - best_other_prev

        # Require margin_curr >= min(1.5, max(0.5, margin_prev + 0.35))
        desired_margin = torch.clamp(margin_prev + 0.35, min=0.5, max=1.5)
        progress_hinge = F.relu(desired_margin - margin_curr)

        step_loss = (weights * (ce_per_ex + 0.25 * progress_hinge)).mean()
        total_loss = total_loss + step_loss
        n_terms += 1

        # Information retention anchor: once Act a's local state is resolved, preserve it at outer & later visits
        if kind == "global" and stage_idx >= 0:
            for prev_act in range(stage_idx + 1):
                ret_logits = local_logits_seq[visit_idx][:, prev_act, :]
                ret_target = loc_t[:, prev_act, 3]
                s_ret_prev, _ = classify_verified_state_torch(
                    local_logits_seq[visit_idx - 1][:, prev_act, :], ret_target, tau=tau
                )
                s_ret_curr, _ = classify_verified_state_torch(ret_logits, ret_target, tau=tau)
                ret_tr = label_transition_torch(s_ret_prev, s_ret_curr)
                ret_w = torch.where(ret_tr == TRANS_REGRESSION, 1.5, 0.20)
                total_loss = total_loss + 0.25 * (ret_w * F.cross_entropy(ret_logits, ret_target, reduction="none")).mean()

        with torch.no_grad():
            res_count += float((tr == TRANS_RESOLUTION).sum().item())
            pres_count += float((tr == TRANS_PRESERVATION).sum().item())
            reg_count += float((tr == TRANS_REGRESSION).sum().item())
            unk_count += float((tr == TRANS_UNKNOWN).sum().item())
            total_events += float(tr.numel())

    mean_loss = total_loss / float(n_terms)
    stats = {
        "resolution_rate": res_count / max(1.0, total_events),
        "preservation_rate": pres_count / max(1.0, total_events),
        "regression_rate": reg_count / max(1.0, total_events),
        "unknown_rate": unk_count / max(1.0, total_events),
    }
    return mean_loss, stats


def audit_trajectory_transitions(
    local_logits_seq: np.ndarray,   # [N, V, 3, 4] (V=14 for recurrent; V=4 for output_only)
    global_logits_seq: np.ndarray,  # [N, V, 4]
    local_hop_targets: np.ndarray,  # [N, 3, 4] -> (u0, u1, u2, u3)
    global_hyp_targets: np.ndarray, # [N, 3]    -> (h0, h1, h2)
    G_arr: np.ndarray,              # [N]       -> global revision depth in {0, 1, 2}
    *,
    tau: float = TAU_MARGIN,
) -> dict[str, Any]:
    """Audit full Centipede verified transition metrics on evaluation trajectories.

    Explicitly separates:
      1. Information retention (preservation_rate)
      2. Actual semantic progress (local_resolution_rate, global_revision_resolution_rate,
         net_resolution_minus_regression)
      3. Premature convergence (early |margin| >= tau commitment to VERIFIED_WRONG that
         fails to revise to VERIFIED_OK at the terminal visit; plus decoy lock-in rate on G >= 1).
    """
    n_ex, n_visits, _ = global_logits_seq.shape
    final_targets = global_hyp_targets[:, 2]
    final_states, final_margins, final_preds = classify_verified_state_np(
        global_logits_seq[:, -1, :], final_targets, tau=tau
    )

    if n_visits < 14:
        # Single-pass output_only_baseline: no 12-visit recurrent core; report terminal confidence audit honestly
        early_wrong = final_states == STATE_VERIFIED_WRONG
        decoy_h0 = global_hyp_targets[:, 0]
        g_pos = G_arr >= 1
        decoy_lock = (final_preds == decoy_h0) & (final_margins >= tau) & g_pos
        return {
            "schema": SCHEMA_VERSION,
            "tau": tau,
            "has_intermediate_recurrence": False,
            "local_resolution_rate": 0.0,
            "local_preservation_rate": 0.0,
            "local_regression_rate": 0.0,
            "global_resolution_rate": 0.0,
            "global_revision_resolution_rate": 0.0,
            "global_preservation_rate": 0.0,
            "global_regression_rate": 0.0,
            "overall_resolution_rate": 0.0,
            "overall_preservation_rate": 0.0,
            "overall_regression_rate": 0.0,
            "overall_unknown_rate": 1.0,
            "net_progress_res_minus_reg": 0.0,
            "premature_convergence_rate": float(early_wrong.mean()),
            "decoy_lock_in_rate_g_pos": float(decoy_lock[g_pos].mean()) if g_pos.any() else 0.0,
            "per_example_premature_convergence": early_wrong.astype(np.float64),
            "per_example_net_progress": np.zeros(n_ex, dtype=np.float64),
            "per_example_preservation": np.zeros(n_ex, dtype=np.float64),
        }

    # Recurrent models (V == 14: v=0 prelude, v=1..12 core, v=13 coda)
    local_counts = np.zeros(4, dtype=np.float64)
    global_counts = np.zeros(4, dtype=np.float64)
    global_rev_res = 0.0
    global_rev_den = 0.0

    per_ex_res = np.zeros(n_ex, dtype=np.float64)
    per_ex_pres = np.zeros(n_ex, dtype=np.float64)
    per_ex_reg = np.zeros(n_ex, dtype=np.float64)

    # Track global verified state trajectory at outer checkpoints v=4 (h0), v=8 (h1), v=12 (h2)
    outer_states_vs_final: list[np.ndarray] = []
    outer_margins: list[np.ndarray] = []
    outer_preds: list[np.ndarray] = []

    for visit_idx, kind, act_idx, stage_idx in CORE_VISIT_SPEC:
        if kind == "local":
            s_prev, _, _ = classify_verified_state_np(
                local_logits_seq[:, visit_idx - 1, act_idx, :], local_hop_targets[:, act_idx, stage_idx], tau=tau
            )
            s_curr, _, _ = classify_verified_state_np(
                local_logits_seq[:, visit_idx, act_idx, :], local_hop_targets[:, act_idx, stage_idx], tau=tau
            )
            tr = label_transition_np(s_prev, s_curr)
            for code in range(4):
                local_counts[code] += float((tr == code).sum())
        else:
            stage_target = global_hyp_targets[:, stage_idx]
            s_prev, _, _ = classify_verified_state_np(global_logits_seq[:, visit_idx - 1, :], stage_target, tau=tau)
            s_curr, m_curr, p_curr = classify_verified_state_np(global_logits_seq[:, visit_idx, :], stage_target, tau=tau)
            tr = label_transition_np(s_prev, s_curr)
            for code in range(4):
                global_counts[code] += float((tr == code).sum())

            # Measure genuine outer global revision resolution specifically on active revision stages:
            # stage 1 when G >= 1 (h0 -> h1 != h0), stage 2 when G == 2 (h1 -> h2 != h1)
            if stage_idx == 1:
                rev_mask = G_arr >= 1
            elif stage_idx == 2:
                rev_mask = G_arr == 2
            else:
                rev_mask = np.zeros(n_ex, dtype=bool)
            if rev_mask.any():
                global_rev_res += float((tr[rev_mask] == TRANS_RESOLUTION).sum())
                global_rev_den += float(rev_mask.sum())

            # Also track early commitment relative to FINAL ground truth (for premature convergence!)
            s_vs_final, _, _ = classify_verified_state_np(global_logits_seq[:, visit_idx, :], final_targets, tau=tau)
            outer_states_vs_final.append(s_vs_final)
            outer_margins.append(m_curr)
            outer_preds.append(p_curr)

        per_ex_res += (tr == TRANS_RESOLUTION).astype(np.float64)
        per_ex_pres += (tr == TRANS_PRESERVATION).astype(np.float64)
        per_ex_reg += (tr == TRANS_REGRESSION).astype(np.float64)

    # Also measure preservation of resolved local states across outer transitions (v=4, 8, 12)
    ret_pres = 0.0
    ret_reg = 0.0
    ret_total = 0.0
    for visit_idx, stage_idx in ((4, 0), (8, 1), (12, 2)):
        for prev_act in range(stage_idx + 1):
            t_act = local_hop_targets[:, prev_act, 3]
            sp, _, _ = classify_verified_state_np(local_logits_seq[:, visit_idx - 1, prev_act, :], t_act, tau=tau)
            sc, _, _ = classify_verified_state_np(local_logits_seq[:, visit_idx, prev_act, :], t_act, tau=tau)
            tr = label_transition_np(sp, sc)
            ret_pres += float((tr == TRANS_PRESERVATION).sum())
            ret_reg += float((tr == TRANS_REGRESSION).sum())
            ret_total += float(tr.size)

    # Premature convergence:
    # Early confident commitment (|margin| >= tau) at outer visit 1 (v=4) or outer visit 2 (v=8)
    # to a VERIFIED_WRONG final hypothesis that FAILS to revise to VERIFIED_OK at terminal visit v=13!
    early_wrong_committed = (outer_states_vs_final[0] == STATE_VERIFIED_WRONG) | (
        outer_states_vs_final[1] == STATE_VERIFIED_WRONG
    )
    failed_to_revise = final_states != STATE_VERIFIED_OK
    premature_conv = early_wrong_committed & failed_to_revise

    # Decoy lock-in rate specifically on G >= 1 (confident commitment to Act-0 decoy h_0 at v=4 that stays wrong at final)
    g_pos = G_arr >= 1
    decoy_h0 = global_hyp_targets[:, 0]
    committed_to_h0_early = (outer_preds[0] == decoy_h0) & (outer_margins[0] >= tau)
    stayed_on_h0_final = (final_preds == decoy_h0) & g_pos
    decoy_lock = committed_to_h0_early & stayed_on_h0_final

    all_counts = local_counts + global_counts
    tot_all = max(1.0, float(all_counts.sum()))
    tot_loc = max(1.0, float(local_counts.sum()))
    tot_glob = max(1.0, float(global_counts.sum()))

    return {
        "schema": SCHEMA_VERSION,
        "tau": tau,
        "has_intermediate_recurrence": True,
        "local_resolution_rate": float(local_counts[TRANS_RESOLUTION] / tot_loc),
        "local_preservation_rate": float(local_counts[TRANS_PRESERVATION] / tot_loc),
        "local_regression_rate": float(local_counts[TRANS_REGRESSION] / tot_loc),
        "global_resolution_rate": float(global_counts[TRANS_RESOLUTION] / tot_glob),
        "global_revision_resolution_rate": float(global_rev_res / max(1.0, global_rev_den)),
        "global_preservation_rate": float(global_counts[TRANS_PRESERVATION] / tot_glob),
        "global_regression_rate": float(global_counts[TRANS_REGRESSION] / tot_glob),
        "retention_anchor_preservation_rate": float(ret_pres / max(1.0, ret_total)),
        "retention_anchor_regression_rate": float(ret_reg / max(1.0, ret_total)),
        "overall_resolution_rate": float(all_counts[TRANS_RESOLUTION] / tot_all),
        "overall_preservation_rate": float(all_counts[TRANS_PRESERVATION] / tot_all),
        "overall_regression_rate": float(all_counts[TRANS_REGRESSION] / tot_all),
        "overall_unknown_rate": float(all_counts[TRANS_UNKNOWN] / tot_all),
        "net_progress_res_minus_reg": float(
            (all_counts[TRANS_RESOLUTION] - all_counts[TRANS_REGRESSION]) / tot_all
        ),
        "premature_convergence_rate": float(premature_conv.mean()),
        "decoy_lock_in_rate_g_pos": float(decoy_lock[g_pos].mean()) if g_pos.any() else 0.0,
        "per_example_premature_convergence": premature_conv.astype(np.float64),
        "per_example_net_progress": (per_ex_res - per_ex_reg) / 12.0,
        "per_example_preservation": per_ex_pres / 12.0,
    }
