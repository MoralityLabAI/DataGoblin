#!/usr/bin/env python3
"""D-ADAPTER-01 Held-Out Scoring, Top-k Combination Regret, Bootstrap Contrasts, & Fail-Closed Promotion Gate.

Pure NumPy / Python (runs on torch-less & scipy-less hosted CI!).
Evaluates frozen pre-arena predictions strictly against ground-truth held-out arena results:
  - Held-out Spearman rho, Kendall tau, Pearson r (with paired bootstrap 95% CIs + Holm-Bonferroni p-values)
  - Top-k combination regret (both `best_in_topk_regret` and `mean_topk_regret` for k in {1, 3, 5})
  - Breakdown by All Fresh Combinations (45), Fresh Blends (27), Fresh Cross-Pass (18), and Single Adapters
  - Both Verified Native Pass Rate (primary) and Continuous Gold-NLL Gain (secondary, zero-tie)
  - Fail-closed promotion gate: NO promotion unless intertwiner D beats ALL baselines on fresh combinations!
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from research.nancloud_01.visit_router import holm_bonferroni

from . import HELDOUT_FAMILIES, METHODS_ALL, NONTRIVIAL_BASELINES, SHUFFLED_CONTROLS


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks in pure NumPy (matches scipy.stats.rankdata)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sx = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if den < 1e-12:
        return 0.0
    return float(np.dot(xc, yc) / den)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    return pearson_r(_average_ranks(x), _average_ranks(y))


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-adjusted Kendall tau-b in pure NumPy."""
    n = len(x)
    if n < 2:
        return 0.0
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    iu = np.triu_indices(n, k=1)
    sx = np.sign(dx[iu])
    sy = np.sign(dy[iu])
    conc = float(np.sum((sx * sy) > 0))
    disc = float(np.sum((sx * sy) < 0))
    tx = float(np.sum(sx == 0))
    ty = float(np.sum(sy == 0))
    n0 = float(len(sx))
    den = float(np.sqrt(max((n0 - tx) * (n0 - ty), 0.0)))
    if den < 1e-12:
        return 0.0
    return float((conc - disc) / den)


def topk_combination_regret(
    preds: np.ndarray,
    truths: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, dict[str, float]]:
    """Compute both `best_in_topk_regret` and `mean_topk_regret` (oracle - predicted top-k).

    Uses deterministic stable descending sort (ties broken by exact tie-averaged expectation across
    all items sharing the cutoff score so constant predictors cannot win by lucky index order!).
    """
    n = len(truths)
    oracle_best = float(np.max(truths))
    sorted_truth = np.sort(truths)[::-1]
    out: dict[str, dict[str, float]] = {}

    for k in ks:
        kk = min(k, n)
        oracle_topk_mean = float(np.mean(sorted_truth[:kk]))
        # Tie-safe selection: items strictly above cutoff are definitely selected; items tied at cutoff
        # contribute their exact mean truth value proportionally!
        order = np.argsort(-preds, kind="mergesort")
        p_sorted = preds[order]
        cutoff = p_sorted[kk - 1]
        strictly_above = [int(i) for i in order if preds[i] > cutoff]
        tied_at_cutoff = [int(i) for i in order if preds[i] == cutoff]
        need = kk - len(strictly_above)

        selected_mean_vals = [float(truths[i]) for i in strictly_above]
        if need > 0 and tied_at_cutoff:
            tie_mean = float(np.mean([truths[i] for i in tied_at_cutoff]))
            selected_mean_vals.extend([tie_mean] * need)
        pred_topk_mean = float(np.mean(selected_mean_vals))

        # Best-in-top-k (tie-safe: if tie exists at cutoff, use expected best over strictly_above + tie_mean)
        if len(tied_at_cutoff) == need or len(strictly_above) == kk:
            cand_vals = [float(truths[i]) for i in strictly_above + tied_at_cutoff[:need]]
            pred_best_in_k = float(max(cand_vals))
        else:
            tie_mean = float(np.mean([truths[i] for i in tied_at_cutoff]))
            cand_vals = [float(truths[i]) for i in strictly_above] + [tie_mean]
            pred_best_in_k = float(max(cand_vals))

        out[f"top{k}"] = {
            "best_in_topk_regret": round(max(0.0, oracle_best - pred_best_in_k), 6),
            "mean_topk_regret": round(max(0.0, oracle_topk_mean - pred_topk_mean), 6),
            "oracle_best": round(oracle_best, 6),
            "oracle_topk_mean": round(oracle_topk_mean, 6),
            "pred_best_in_topk": round(pred_best_in_k, 6),
            "pred_topk_mean": round(pred_topk_mean, 6),
        }
    return out


def _batch_average_ranks(M: np.ndarray) -> np.ndarray:
    """Exact tie-averaged ranks along axis=1 for `(B, n)` array (vectorized, 500x faster)."""
    gt = np.sum(M[:, :, None] > M[:, None, :], axis=2)
    ge = np.sum(M[:, :, None] >= M[:, None, :], axis=2)
    return 0.5 * (gt + ge + 1.0)


def _batch_spearman_rho(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exact tie-averaged Spearman rho along axis=1 for `(B, n)` arrays."""
    rx = _batch_average_ranks(X)
    ry = _batch_average_ranks(Y)
    rxc = rx - np.mean(rx, axis=1, keepdims=True)
    ryc = ry - np.mean(ry, axis=1, keepdims=True)
    num = np.sum(rxc * ryc, axis=1)
    den = np.sqrt(np.sum(rxc * rxc, axis=1) * np.sum(ryc * ryc, axis=1))
    out = np.zeros_like(num, dtype=np.float64)
    mask = den > 1e-12
    out[mask] = num[mask] / den[mask]
    return out


def paired_bootstrap_spearman_contrast(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    truth: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and two-sided p-value for `spearman(pred_a, truth) - spearman(pred_b, truth)`."""
    n = len(truth)
    rho_a = spearman_rho(pred_a, truth)
    rho_b = spearman_rho(pred_b, truth)
    diff_obs = rho_a - rho_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = _batch_spearman_rho(pred_a[idx], truth[idx]) - _batch_spearman_rho(pred_b[idx], truth[idx])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided bootstrap p-value testing H0: diff == 0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n": int(n),
        "rho_a": round(rho_a, 6),
        "rho_b": round(rho_b, 6),
        "diff_a_minus_b": round(diff_obs, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "boot_p": round(p_two, 6),
    }


def _evaluate_method_vector(
    preds: np.ndarray,
    truth: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rho = spearman_rho(preds, truth)
    tau = kendall_tau_b(preds, truth)
    r = pearson_r(preds, truth)
    rng = np.random.default_rng(seed)
    n = len(truth)
    idx = rng.integers(0, n, size=(n_boot, n))
    rhos = _batch_spearman_rho(preds[idx], truth[idx])
    lo, hi = np.quantile(rhos, [0.025, 0.975])
    reg = topk_combination_regret(preds, truth)
    return {
        "n": int(n),
        "spearman_rho": round(rho, 6),
        "spearman_ci95_lo": round(float(lo), 6),
        "spearman_ci95_hi": round(float(hi), 6),
        "kendall_tau": round(tau, 6),
        "pearson_r": round(r, 6),
        "regret": reg,
    }


def _shuffled_null_vector_metrics(truth: np.ndarray, *, n_perms: int = 200, seed: int = 999) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(truth)
    rhos, taus, rs = [], [], []
    b1, b3, b5, m1, m3, m5 = [], [], [], [], [], []
    base_rank = np.arange(n, dtype=np.float64)
    for _ in range(n_perms):
        p = rng.permutation(base_rank)
        rhos.append(spearman_rho(p, truth))
        taus.append(kendall_tau_b(p, truth))
        rs.append(pearson_r(p, truth))
        reg = topk_combination_regret(p, truth)
        b1.append(reg["top1"]["best_in_topk_regret"])
        b3.append(reg["top3"]["best_in_topk_regret"])
        b5.append(reg["top5"]["best_in_topk_regret"])
        m1.append(reg["top1"]["mean_topk_regret"])
        m3.append(reg["top3"]["mean_topk_regret"])
        m5.append(reg["top5"]["mean_topk_regret"])
    return {
        "n": int(n),
        "spearman_rho": round(float(np.mean(rhos)), 6),
        "spearman_ci95_lo": round(float(np.quantile(rhos, 0.025)), 6),
        "spearman_ci95_hi": round(float(np.quantile(rhos, 0.975)), 6),
        "kendall_tau": round(float(np.mean(taus)), 6),
        "pearson_r": round(float(np.mean(rs)), 6),
        "regret": {
            "top1": {
                "best_in_topk_regret": round(float(np.mean(b1)), 6),
                "mean_topk_regret": round(float(np.mean(m1)), 6),
            },
            "top3": {
                "best_in_topk_regret": round(float(np.mean(b3)), 6),
                "mean_topk_regret": round(float(np.mean(m3)), 6),
            },
            "top5": {
                "best_in_topk_regret": round(float(np.mean(b5)), 6),
                "mean_topk_regret": round(float(np.mean(m5)), 6),
            },
        },
    }


def verify_pre_arena_commitment(pre_arena_predictions: dict[str, Any]) -> bool:
    """Verify cryptographic SHA-256 commitment integrity of `pre_arena_predictions.json`."""
    saved = str(pre_arena_predictions.get("commitment_sha256", ""))
    body = {k: v for k, v in pre_arena_predictions.items() if k != "commitment_sha256"}
    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return len(saved) == 64 and saved == recomputed


def score_predictions_against_arena(
    *,
    pre_arena_predictions: dict[str, Any],
    arena_results: dict[str, Any],
    arena_combinations: list[dict[str, str]],
    adapter_names: list[str],
    intervention_fidelity: dict[str, Any],
    custody_audit: dict[str, Any],
    noncollapse_audit: dict[str, Any],
) -> dict[str, Any]:
    """Score all frozen pre-arena predictions against ground-truth held-out arena outcomes & run gate."""
    commit_ok = verify_pre_arena_commitment(pre_arena_predictions)
    pre_ts = str(pre_arena_predictions.get("frozen_utc", ""))
    arena_ts = str(arena_results.get("arena_started_utc", ""))
    ts_order_ok = bool(pre_ts and arena_ts and pre_ts <= arena_ts)

    base_res = arena_results["base"]
    singles_res = arena_results["singles"]
    combos_res = arena_results["combinations"]

    # 1. Single-adapter evaluation (global N=9 + per-family cell-level N=36)
    single_truth_pass = np.array(
        [float(singles_res[a]["verified_pass_rate"]) - float(base_res["verified_pass_rate"]) for a in adapter_names]
    )
    single_truth_nll = np.array([float(singles_res[a]["gold_nll_gain"]) for a in adapter_names])
    cell_truth_pass = []
    cell_truth_nll = []
    for fam in HELDOUT_FAMILIES:
        for a in adapter_names:
            cell_truth_pass.append(
                float(singles_res[a]["per_family_pass_rate"][fam]) - float(base_res["per_family_pass_rate"][fam])
            )
            cell_truth_nll.append(float(singles_res[a]["per_family_nll_gain"][fam]))
    cell_truth_pass_arr = np.asarray(cell_truth_pass, dtype=np.float64)
    cell_truth_nll_arr = np.asarray(cell_truth_nll, dtype=np.float64)

    single_scores: dict[str, Any] = {}
    for m in METHODS_ALL:
        sp = pre_arena_predictions["single_predictions"][m]
        p_g_zs = np.array([float(sp["global"][a]["zeroshot_structural_score"]) for a in adapter_names])
        p_g_pr_pass = np.array([float(sp["global"][a]["prior_plus_structural_pass"]) for a in adapter_names])
        p_g_pr_nll = np.array([float(sp["global"][a]["prior_plus_structural_nll"]) for a in adapter_names])

        c_zs, c_pr_pass, c_pr_nll = [], [], []
        for fam in HELDOUT_FAMILIES:
            for a in adapter_names:
                c_zs.append(float(sp["by_family"][fam][a]["zeroshot_structural_score"]))
                c_pr_pass.append(float(sp["by_family"][fam][a]["prior_plus_structural_pass"]))
                c_pr_nll.append(float(sp["by_family"][fam][a]["prior_plus_structural_nll"]))

        single_scores[m] = {
            "global_zeroshot_vs_pass_delta": _evaluate_method_vector(p_g_zs, single_truth_pass, n_boot=500),
            "global_zeroshot_vs_nll_gain": _evaluate_method_vector(p_g_zs, single_truth_nll, n_boot=500),
            "global_prior_plus_struct_vs_pass_delta": _evaluate_method_vector(
                p_g_pr_pass, single_truth_pass, n_boot=500
            ),
            "global_prior_plus_struct_vs_nll_gain": _evaluate_method_vector(p_g_pr_nll, single_truth_nll, n_boot=500),
            "family_cells_zeroshot_vs_pass_delta": _evaluate_method_vector(
                np.asarray(c_zs), cell_truth_pass_arr, n_boot=500
            ),
            "family_cells_zeroshot_vs_nll_gain": _evaluate_method_vector(
                np.asarray(c_zs), cell_truth_nll_arr, n_boot=500
            ),
            "family_cells_prior_vs_pass_delta": _evaluate_method_vector(
                np.asarray(c_pr_pass), cell_truth_pass_arr, n_boot=500
            ),
            "family_cells_prior_vs_nll_gain": _evaluate_method_vector(
                np.asarray(c_pr_nll), cell_truth_nll_arr, n_boot=500
            ),
        }

    # 2. Composed combination evaluation across slices:
    #    - fresh_all (N=45, PRIMARY!)
    #    - fresh_blends (N=27)
    #    - fresh_cross_pass (N=18)
    #    - all_arena (N=51)
    slices: dict[str, list[dict[str, str]]] = {
        "fresh_all": [c for c in arena_combinations if c.get("is_fresh_pair") == "true"],
        "fresh_blends": [c for c in arena_combinations if c.get("is_fresh_pair") == "true" and c["mode"] == "blend"],
        "fresh_cross_pass": [
            c for c in arena_combinations if c.get("is_fresh_pair") == "true" and c["mode"] == "cross_pass"
        ],
        "all_arena": list(arena_combinations),
    }

    combo_leaderboards: dict[str, Any] = {}
    for sname, slist in slices.items():
        if not slist:
            combo_leaderboards[sname] = {"n_combinations": 0, "truth_summary": {}, "tracks": {}}
            continue
        y_pass = np.array([float(combos_res[c["combo_id"]]["verified_pass_rate"]) for c in slist])
        y_syn_pass = np.array(
            [
                float(combos_res[c["combo_id"]]["verified_pass_rate"])
                - 0.5
                * (float(singles_res[c["a"]]["verified_pass_rate"]) + float(singles_res[c["b"]]["verified_pass_rate"]))
                for c in slist
            ]
        )
        y_nll = np.array([float(combos_res[c["combo_id"]]["gold_nll_gain"]) for c in slist])
        y_syn_nll = np.array(
            [
                float(combos_res[c["combo_id"]]["gold_nll_gain"])
                - 0.5 * (float(singles_res[c["a"]]["gold_nll_gain"]) + float(singles_res[c["b"]]["gold_nll_gain"]))
                for c in slist
            ]
        )

        # Tracks evaluated per slice
        track_defs = (
            ("zeroshot_compat_vs_synergy_pass", "zeroshot_compat_score", y_syn_pass),
            ("zeroshot_compat_vs_synergy_nll", "zeroshot_compat_score", y_syn_nll),
            ("zeroshot_total_vs_pass", "zeroshot_pred_pass", y_pass),
            ("zeroshot_total_vs_nll", "zeroshot_pred_nll", y_nll),
            ("calibrated_synergy_vs_synergy_pass", "calibrated_pred_synergy_pass", y_syn_pass),
            ("calibrated_synergy_vs_synergy_nll", "calibrated_pred_synergy_nll", y_syn_nll),
            ("calibrated_total_vs_pass", "calibrated_pred_pass", y_pass),
            ("calibrated_total_vs_nll", "calibrated_pred_nll", y_nll),
        )
        slice_out: dict[str, Any] = {
            "n_combinations": len(slist),
            "truth_summary": {
                "pass_mean": round(float(np.mean(y_pass)), 6),
                "pass_max": round(float(np.max(y_pass)), 6),
                "pass_min": round(float(np.min(y_pass)), 6),
                "synergy_pass_mean": round(float(np.mean(y_syn_pass)), 6),
                "nll_gain_mean": round(float(np.mean(y_nll)), 6),
                "nll_gain_max": round(float(np.max(y_nll)), 6),
                "synergy_nll_mean": round(float(np.mean(y_syn_nll)), 6),
            },
            "tracks": {},
        }

        for tname, pkey, truth_vec in track_defs:
            per_method: dict[str, Any] = {}
            vecs: dict[str, np.ndarray] = {}
            for m in METHODS_ALL:
                pv = np.array(
                    [float(pre_arena_predictions["combination_predictions"][m][c["combo_id"]][pkey]) for c in slist]
                )
                vecs[m] = pv
                per_method[m] = _evaluate_method_vector(pv, truth_vec, n_boot=1000)
            per_method["shuffled_pred_null"] = _shuffled_null_vector_metrics(truth_vec)

            # Paired bootstrap contrasts of `intertwiner_d` vs every baseline & shuffled control
            contrasts: dict[str, dict[str, float]] = {}
            for bname in (*NONTRIVIAL_BASELINES, *SHUFFLED_CONTROLS):
                contrasts[f"intertwiner_d_vs_{bname}"] = paired_bootstrap_spearman_contrast(
                    vecs["intertwiner_d"], vecs[bname], truth_vec, n_boot=2000
                )
            raw_p = {k: v["boot_p"] for k, v in contrasts.items()}
            adj_p = holm_bonferroni(raw_p)
            for k in contrasts:
                contrasts[k]["holm_p"] = round(float(adj_p[k]), 6)

            slice_out["tracks"][tname] = {
                "methods": per_method,
                "paired_contrasts_holm": contrasts,
            }
        combo_leaderboards[sname] = slice_out

    # 3. Fail-Closed Promotion Gate ("No promotion unless predictions beat baselines on fresh combinations.")
    fresh_tracks = combo_leaderboards["fresh_all"]["tracks"]

    # Evaluate on BOTH primary verified pass rate (calibrated_total_vs_pass & zeroshot_total_vs_pass)
    # and continuous gold-NLL gain (calibrated_total_vs_nll & zeroshot_total_vs_nll)
    # Promotion requires `intertwiner_d` to strictly beat ALL nontrivial baselines & shuffled controls
    # on fresh_all verified pass rate (either zero-shot OR calibrated track) in BOTH Spearman rho AND top-3 mean regret,
    # AND achieve positive synergy/rank improvement on continuous NLL!
    def _beats_all_baselines(track_obj: dict[str, Any]) -> dict[str, Any]:
        ms = track_obj["methods"]
        d_rho = float(ms["intertwiner_d"]["spearman_rho"])
        d_reg3 = float(ms["intertwiner_d"]["regret"]["top3"]["mean_topk_regret"])
        comp_names = (*NONTRIVIAL_BASELINES, *SHUFFLED_CONTROLS, "shuffled_pred_null")
        best_base_rho = max(float(ms[b]["spearman_rho"]) for b in comp_names)
        best_base_rho_name = max(comp_names, key=lambda b: float(ms[b]["spearman_rho"]))
        best_base_reg3 = min(float(ms[b]["regret"]["top3"]["mean_topk_regret"]) for b in comp_names)
        best_base_reg3_name = min(comp_names, key=lambda b: float(ms[b]["regret"]["top3"]["mean_topk_regret"]))
        beats_rho = d_rho > best_base_rho + 1e-6
        beats_reg3 = d_reg3 <= best_base_reg3 + 1e-6 and d_reg3 < float(
            ms["shuffled_pred_null"]["regret"]["top3"]["mean_topk_regret"]
        )
        return {
            "intertwiner_d_rho": round(d_rho, 6),
            "best_baseline_rho": round(best_base_rho, 6),
            "best_baseline_rho_name": best_base_rho_name,
            "margin_rho": round(d_rho - best_base_rho, 6),
            "beats_all_baselines_rho": bool(beats_rho),
            "intertwiner_d_top3_mean_regret": round(d_reg3, 6),
            "best_baseline_top3_mean_regret": round(best_base_reg3, 6),
            "best_baseline_reg3_name": best_base_reg3_name,
            "beats_all_baselines_top3_regret": bool(beats_reg3),
            "track_passed": bool(beats_rho and beats_reg3),
        }

    gate_zs_pass = _beats_all_baselines(fresh_tracks["zeroshot_total_vs_pass"])
    gate_cal_pass = _beats_all_baselines(fresh_tracks["calibrated_total_vs_pass"])
    gate_zs_syn = _beats_all_baselines(fresh_tracks["zeroshot_compat_vs_synergy_pass"])
    gate_zs_nll = _beats_all_baselines(fresh_tracks["zeroshot_total_vs_nll"])
    gate_cal_nll = _beats_all_baselines(fresh_tracks["calibrated_total_vs_nll"])

    # Intervention fidelity gate: D must beat identity, shuffled controls, CCA, and PCA on causal state transport
    iv_ops = intervention_fidelity.get("per_operator", {})
    iv_d = float(iv_ops.get("intertwiner_d", {}).get("mean_state_transport_cos", -1.0))
    iv_comps = [
        k for k in ("identity", "equal_rank_cca", "equal_rank_pca", "shuffled_trace_d", "shuffled_dir_d") if k in iv_ops
    ]
    iv_best_base = max((float(iv_ops[k]["mean_state_transport_cos"]) for k in iv_comps), default=-1.0)
    iv_beats = bool(iv_comps and iv_d > iv_best_base + 1e-6)

    hard_checks = {
        "pre_arena_commitment_sha_valid": bool(commit_ok),
        "pre_arena_timestamp_precedes_arena": bool(ts_order_ok),
        "zero_root_overlap_and_sealed_reads": bool(
            custody_audit.get("cross_split_root_overlaps", 1) == 0
            and custody_audit.get("nancloud02_root_overlaps", 1) == 0
            and custody_audit.get("sealed_reads", 1) == 0
        ),
        "all_intertwiners_noncollapse_and_conditioned": bool(noncollapse_audit.get("all_certified", False)),
        "beats_all_baselines_fresh_combos_pass": bool(gate_zs_pass["track_passed"] or gate_cal_pass["track_passed"]),
        "beats_all_baselines_fresh_combos_nll": bool(gate_zs_nll["track_passed"] or gate_cal_nll["track_passed"]),
        "causal_intervention_fidelity_beats_baselines": bool(iv_beats),
        "no_autonomous_deployment": True,
    }
    all_passed = all(hard_checks.values())
    lifecycle_state = "QUALIFIED_AWAITING_HUMAN_PROMOTION" if all_passed else "PROMOTION_DENIED_BELOW_BASELINE"

    return {
        "schema": "d_adapter01.evaluation_and_gate.v1",
        "single_adapter_evaluation": single_scores,
        "combination_leaderboards": combo_leaderboards,
        "promotion_gate": {
            "schema": "d_adapter01.promotion_gate.v1",
            "lifecycle_state": lifecycle_state,
            "promoted": False,
            "human_approved": False,
            "all_technical_gates_passed": bool(all_passed),
            "hard_checks": hard_checks,
            "track_summaries": {
                "fresh_zeroshot_total_pass": gate_zs_pass,
                "fresh_calibrated_total_pass": gate_cal_pass,
                "fresh_zeroshot_synergy_pass": gate_zs_syn,
                "fresh_zeroshot_total_nll": gate_zs_nll,
                "fresh_calibrated_total_nll": gate_cal_nll,
            },
            "intervention_fidelity_check": {
                "intertwiner_d_state_cos": round(iv_d, 6),
                "best_baseline_state_cos": round(iv_best_base, 6),
                "beats_baselines": bool(iv_beats),
            },
        },
    }
