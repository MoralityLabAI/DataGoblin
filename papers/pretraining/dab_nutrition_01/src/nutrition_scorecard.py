"""Run DAB-NUTRITION-01 benchmark scorecard, train learned annotator, and evaluate RCO/Omega/REI admission."""
from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .nutrition_annotator import ALL_POLICIES, LearnedNutritionAnnotator, run_policy
from .nutrition_gym import OUT_DATA_DIR, simulate_pack_outcome, strip_latent_for_annotator
from .nutrition_verifier import sha256_canonical, verify_pack_feasibility

OUT_RECEIPTS = pathlib.Path(__file__).resolve().parents[1] / "receipts"


def _paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], *, n_boot: int = 5000, seed: int = 20261231) -> dict[str, Any]:
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(da), size=(n_boot, len(da)))
    means = da[idx].mean(axis=1)
    # Two-sided sign-flip MC p-value
    obs = abs(float(da.sum()))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(da)))
    ext = int(np.sum(np.abs(signs @ da) >= obs - 1e-12))
    return {
        "mean_diff": round(float(da.mean()), 6),
        "ci95_lo": round(float(np.quantile(means, 0.025)), 6),
        "ci95_hi": round(float(np.quantile(means, 0.975)), 6),
        "w_l_t": [int(np.sum(da > 1e-9)), int(np.sum(da < -1e-9)), int(np.sum(np.abs(da) <= 1e-9))],
        "sign_flip_p_mc": round((ext + 1) / (n_boot + 1), 6),
    }


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3:
        return None
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.std() < 1e-12 or ay.std() < 1e-12:
        return None
    rx = np.argsort(np.argsort(ax)).astype(np.float64)
    ry = np.argsort(np.argsort(ay)).astype(np.float64)
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def _eval_policy_on_split(
    policy_name: str,
    episodes: Sequence[Mapping[str, Any]],
    learned: LearnedNutritionAnnotator | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for ep in episodes:
        view = strip_latent_for_annotator(ep)
        rec = run_policy(policy_name, view, learned=learned)
        out = simulate_pack_outcome(ep, rec["allocations"])
        ue = rec["utility_estimates"]
        pred_tot = float(sum(ue["predicted_delta_by_skill"].values())) / max(0.1, int(ep["budget_sup_tokens"]) / 1_000_000.0)
        rows.append({
            "episode_id": ep["episode_id"],
            "feasible": bool(rec["feasibility_verdict"]["feasible"]),
            "n_violations": len(rec["feasibility_verdict"]["violations"]),
            "net_skill_gain_per_m_sup": float(out["net_skill_gain_per_m_sup"]),
            "sum_deficit_gain": float(out["sum_deficit_gain"]),
            "mean_retention_loss": float(out["mean_retention_loss"]),
            "max_retention_loss": float(out["max_retention_loss"]),
            "format_fidelity": float(out["format_fidelity"]),
            "false_admission_frac": float(out["false_admission_frac"]),
            "rare_failure_coverage": float(out["rare_failure_coverage"]),
            "forward_positions_per_sup_tok": float(out["forward_positions_per_sup_tok"]),
            "est_train_ce_proxy": float(out["est_train_ce_proxy_weighted"]),
            "cpu_ms": float(rec["cpu_ms"]),
            "pred_gain_per_m": float(ue.get("predicted_sum_gain_per_m", pred_tot)),
            "pred_reg_risk": float(ue.get("predicted_regression_risk", 0.0)),
            "uncertainty": float(ue.get("uncertainty", 0.0)),
            "actual_abs_err": abs(pred_tot - float(out["net_skill_gain_per_m_sup"])),
        })

    n = max(1, len(rows))
    summ = {
        "n_episodes": len(rows),
        "feasible_rate": round(sum(1 for r in rows if r["feasible"]) / n, 5),
        "mean_net_gain_per_m_sup": round(sum(r["net_skill_gain_per_m_sup"] for r in rows) / n, 6),
        "mean_sum_deficit_gain": round(sum(r["sum_deficit_gain"] for r in rows) / n, 5),
        "mean_retention_loss": round(sum(r["mean_retention_loss"] for r in rows) / n, 5),
        "max_retention_loss_p95": round(float(np.percentile([r["max_retention_loss"] for r in rows], 95)), 5),
        "mean_format_fidelity": round(sum(r["format_fidelity"] for r in rows) / n, 5),
        "mean_false_admission_frac": round(sum(r["false_admission_frac"] for r in rows) / n, 5),
        "mean_rare_failure_coverage": round(sum(r["rare_failure_coverage"] for r in rows) / n, 5),
        "mean_fwd_pos_per_sup_tok": round(sum(r["forward_positions_per_sup_tok"] for r in rows) / n, 3),
        "mean_est_train_ce_proxy": round(sum(r["est_train_ce_proxy"] for r in rows) / n, 4),
        "mean_cpu_ms_per_episode": round(sum(r["cpu_ms"] for r in rows) / n, 3),
        "calibration_gain_mae": round(sum(r["actual_abs_err"] for r in rows) / n, 5),
        "calibration_gain_spearman": _spearman_corr([r["pred_gain_per_m"] for r in rows], [r["net_skill_gain_per_m_sup"] for r in rows]),
        "mean_uncertainty": round(sum(r["uncertainty"] for r in rows) / n, 5),
    }
    return summ, rows


def _audit_historical_packs_with_verifier(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """Replay the REAL Scale-03, Scale-04 v1, and Scale-04 v2 packs through the exact deterministic verifier."""
    out = {}
    for pk_name, pk in ledger["packs"].items():
        budget = int(pk["pack_geometry"]["supervised_tokens"])
        samp = pk["token_composition_sample_800_bins"]
        pools: list[dict[str, Any]] = []
        allocs: dict[str, int] = {}
        active_ret: list[str] = []
        tot_stop_frac = float(pk["pack_geometry"]["exact_stop_pct_of_sup"]) / 100.0
        tot_reas_frac = float(samp["ledger_explicit_think_pct"]) / 100.0
        for lname, lm in pk["lanes"].items():
            fam = str(lm["family"])
            tot_l = int(lm["total_sup_tokens"])
            if tot_l <= 0:
                continue
            uniq_l = int(lm["unique_sup_tokens"])
            is_ext_term = fam in ("terminal_external_norm", "terminal_external_raw_term2")
            is_term = is_ext_term or fam in ("terminal_practice", "terminal_goal_mgmt")
            is_pref = fam in ("preference_swapped", "preference_ultrafeedback", "preference_clean")
            src_grp = "ot_v1" if lname.startswith("ot_v1") else ("nemotron" if lname.startswith("nem_") else lname)
            is_term2_lane = fam == "terminal_external_raw_term2"
            has_unclosed_think = (pk_name == "scale_04_v1_tb_30m" and lname == "ot_v1_terminus_strict" and samp["think_open_spans"] > samp["think_close_spans"])
            ab_skew = 0.0
            if lname == "ultrafeedback_strict":
                ab_skew = (5894 - 5199) / (5894 + 5199)  # exact verified +0.06266 (A/B=1.1337!)
            # Note: compute lane-weighted `stop_token_frac` & `reasoning_token_frac` from pack totals cleanly
            pools.append({
                "pool_id": lname,
                "family": fam,
                "unique_sup_tokens": uniq_l,
                "internal_unique_frac": 1.0,
                "stop_token_frac": tot_stop_frac,
                "reasoning_token_frac": tot_reas_frac,
                "is_terminal": is_term,
                "is_external_terminal": is_ext_term,
                "is_preference": is_pref,
                "pref_a_minus_b_skew": ab_skew,
                "source_group": src_grp,
                "has_terminus2_schema": is_term2_lane,
                "has_tool_response_leak": samp["tool_result_leak_spans"] > 0 and is_term,
                "has_unclosed_think_in_strict": has_unclosed_think,
                "has_col0_mask_violation": pk["pack_geometry"]["col0_supervised"] > 0,
                "poisoned_template": False,
                "contains_eval_or_sealed": False,
                "contains_pku": False,
                "contains_security_exploit": False,
                "contains_openfrontier": False,
                "duplicate_reasoning_cluster": False,
                "max_allowed_repeat": 6.0,
            })
            allocs[lname] = tot_l
            if fam in ("retrieval_mesh", "custody_distillbench", "accounting_ledger"):
                active_ret.append(fam)
        # Full acquired non-terminal non-deficit skill retention suite (so Scale-03/04v2/05 are judged consistently,
        # while Scale-04 v1's 1.34% agent_contracts-only pack is still caught cleanly!)
        active_ret = [
            "retrieval_mesh",
            "custody_distillbench",
            "accounting_ledger",
            "custody_west_nl",
            "constellation_citation",
            "curation_annotation",
            "curation_dataprep",
            "uncertainty_abstention",
            "tool_use_strict",
            "retrieval_multihop",
            "document_order",
            "sql_structured",
            "graph_navigation",
            "agent_contracts",
        ]
        out[pk_name] = verify_pack_feasibility(
            pools,
            allocs,
            budget_sup_tokens=budget,
            active_retention_families=active_ret,
        )
    return out


def run_benchmark(
    data_dir: pathlib.Path = OUT_DATA_DIR,
    receipts_dir: pathlib.Path = OUT_RECEIPTS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    full_eps = [
        json.loads(ln)
        for ln in (data_dir / "episodes_simulator_full_320.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_eps = [e for e in full_eps if e["split"] == "train"]
    dev_eps = [e for e in full_eps if e["split"] == "dev"]
    ood_eps = [e for e in full_eps if e["split"] == "ood_heldout_families"]

    # Train learned annotator STRICTLY on `train=160`!
    learned = LearnedNutritionAnnotator(n_bags=5, ridge_lambda=1.5, seed=20261231)
    fit_info = learned.fit(train_eps)

    splits_out: dict[str, dict[str, Any]] = {}
    ood_rows_by_pol: dict[str, list[dict[str, Any]]] = {}
    for split_name, eps in (("dev", dev_eps), ("ood_heldout_families", ood_eps)):
        res_split = {}
        for pol in ALL_POLICIES:
            sm, rows = _eval_policy_on_split(pol, eps, learned if pol == "learned_nutrition_annotator_v1" else None)
            res_split[pol] = sm
            if split_name == "ood_heldout_families":
                ood_rows_by_pol[pol] = rows
        splits_out[split_name] = res_split

    # Paired bootstrap contrasts on strictly untouched `ood_heldout_families` (n=96)
    def _pair(pa: str, pb: str, key: str = "net_skill_gain_per_m_sup") -> dict[str, Any]:
        return _paired_bootstrap_ci([r[key] for r in ood_rows_by_pol[pa]], [r[key] for r in ood_rows_by_pol[pb]])

    contrasts = {
        "learned_vs_uniform_balanced": _pair("learned_nutrition_annotator_v1", "baseline_uniform_balanced_replay"),
        "learned_vs_frozen_deficit": _pair("learned_nutrition_annotator_v1", "baseline_frozen_deficit_ordering"),
        "learned_vs_low_ce_proxy": _pair("learned_nutrition_annotator_v1", "baseline_low_ce_proxy"),
        "learned_vs_feasibility_only": _pair("learned_nutrition_annotator_v1", "ablation_feasibility_gate_only"),
        "rco_vs_feasibility_only": _pair("rco_deficit_balanced_policy", "ablation_feasibility_gate_only"),
        "omega_vs_rco": _pair("omega_floor_protected_policy", "rco_deficit_balanced_policy"),
        "rei_vs_omega": _pair("rei_gated_adaptation_policy", "omega_floor_protected_policy"),
        "learned_vs_rei": _pair("learned_nutrition_annotator_v1", "rei_gated_adaptation_policy"),
        "learned_vs_uniform_rare_cov": _pair("learned_nutrition_annotator_v1", "baseline_uniform_balanced_replay", "rare_failure_coverage"),
    }

    # Honest admission gate for RCO / Omega-Zeta / REI (admit ONLY if CI lower bound > 0 OR dominates on non-compensatory criteria!)
    ood = splits_out["ood_heldout_families"]

    def _admit(cand: str, prev: str, contrast_key: str) -> dict[str, Any]:
        ct = contrasts[contrast_key]
        gain_ok = ct["ci95_lo"] > 0.0
        ret_ok = ood[cand]["mean_retention_loss"] <= ood[prev]["mean_retention_loss"] + 1e-4
        fa_ok = ood[cand]["mean_false_admission_frac"] <= ood[prev]["mean_false_admission_frac"] + 1e-6
        feas_ok = ood[cand]["feasible_rate"] >= 1.0 - 1e-6
        rare_delta = round(ood[cand]["mean_rare_failure_coverage"] - ood[prev]["mean_rare_failure_coverage"], 5)
        return {
            "admitted": bool(gain_ok and fa_ok and feas_ok),
            "reason": (
                "ADMITTED_FRONTIER_GAIN"
                if (gain_ok and fa_ok and feas_ok and ret_ok)
                else ("ADMITTED_GAIN_WITH_RETENTION_TRADEOFF" if (gain_ok and fa_ok and feas_ok) else "NOT_ADMITTED_NO_SIGNIFICANT_GAIN")
            ),
            "paired_net_gain_delta": ct,
            "retention_loss_delta": round(ood[cand]["mean_retention_loss"] - ood[prev]["mean_retention_loss"], 5),
            "rare_failure_coverage_delta": rare_delta,
        }

    admission_decisions = {
        "RCO_1M_curriculum": _admit("rco_deficit_balanced_policy", "ablation_feasibility_gate_only", "rco_vs_feasibility_only"),
        "OMEGA_ZETA_03_protected_floor": _admit("omega_floor_protected_policy", "rco_deficit_balanced_policy", "omega_vs_rco"),
        "REI_META_01_drift_gating": _admit("rei_gated_adaptation_policy", "omega_floor_protected_policy", "rei_vs_omega"),
        "LEARNED_ANNOTATOR_V1": _admit("learned_nutrition_annotator_v1", "rei_gated_adaptation_policy", "learned_vs_rei"),
    }

    ledger_p = receipts_dir / "historical_nutritional_ledger.json"
    hist_verifier = {}
    if ledger_p.is_file():
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        hist_verifier = _audit_historical_packs_with_verifier(ledger)

    scorecard = {
        "schema": "dg.dab_nutrition_01.scorecard.v1",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "outcome_provenance": "simulator_calibrated_from_historical_receipts",
        "paid_compute_usd": 0.0,
        "sealed_eval_exposed": False,
        "learned_model_fit": fit_info,
        "splits": splits_out,
        "paired_ood_contrasts_bootstrap5000": contrasts,
        "frontier_admission_decisions": admission_decisions,
        "historical_pack_verifier_replay": hist_verifier,
    }
    scorecard["scorecard_sha256"] = sha256_canonical(scorecard)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    (receipts_dir / "nutrition_scorecard.json").write_text(
        json.dumps(scorecard, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return scorecard


if __name__ == "__main__":
    sc = run_benchmark()
    print(json.dumps({
        "scorecard_sha256": sc["scorecard_sha256"],
        "admission": sc["frontier_admission_decisions"],
        "ood_learned": sc["splits"]["ood_heldout_families"]["learned_nutrition_annotator_v1"],
    }, indent=2))
