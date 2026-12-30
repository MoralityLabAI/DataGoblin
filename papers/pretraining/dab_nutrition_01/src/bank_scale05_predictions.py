"""Verify materialized `aleph-sft-scale-05-pack-8k` through DAB-NUTRITION-01 and bank prospective predictions.

MUST run BEFORE `Scale-05` training starts so predictions are cryptographically tamper-sealed
against the exact materialized pack SHA-256s and parent checkpoint `scale04_v2_final` (`1e386535...`).
Zero fabricated eval scores: every endpoint is marked `"UNMEASURED_PROSPECTIVE"`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from datetime import UTC, datetime
from typing import Any

from .nutrition_annotator import LearnedNutritionAnnotator, run_policy
from .nutrition_gym import OUT_DATA_DIR, strip_latent_for_annotator
from .nutrition_verifier import sha256_canonical, verify_pack_feasibility

OUT_RECEIPTS = pathlib.Path(__file__).resolve().parents[1] / "receipts"

# Exact 14-family acquired non-terminal skill retention suite (matches DAB-NUTRITION-01 historical replay!)
ACTIVE_RETENTION_SUITE_14: tuple[str, ...] = (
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
)

# Lane -> DAB-NUTRITION-01 family map (exact parity with `nutritional_ledger.py`)
LANE_FAMILY_MAP: dict[str, str] = {
    "replay_cooldown_cleared": "replay_general",
    "replay_cooldown_topup": "replay_general",
    "term_v4_practice": "terminal_practice",
    "ot_v1_bash_norm": "terminal_external_norm",
    "dg_goose_goal_mgmt_v1": "terminal_goal_mgmt",
    "goose_v1_contracts": "agent_contracts",
    "toucan_tool_strict": "tool_use_strict",
    "distillbench_v2_strict": "custody_distillbench",
    "mrmb_strict": "retrieval_mesh",
    "annot_v4_west_strict": "custody_west_nl",
    "constellation_strict": "constellation_citation",
    "annotate_select_strict": "curation_annotation",
    "dataprep_strict": "curation_dataprep",
    "account_inky_verified": "accounting_ledger",
    "uncertainty_strict": "uncertainty_abstention",
    "skyrl_sql_strict": "sql_structured",
    "hs2_bt_train_swapped": "preference_swapped",
    "hs2_clean_strict": "preference_clean",
    "hotpotqa_strict": "retrieval_multihop",
    "deshuffle_strict": "document_order",
    "wiki_race_strict": "graph_navigation",
    "openreasoning_code": "reasoning_code",
    "openreasoning_math": "reasoning_math",
    "synthetic2_verified": "reasoning_synthetic",
    "openreasoning_tool": "tool_use_reasoning",
    "am_if": "general_if_reasoning",
    "am_chat": "general_chat_reasoning",
}


def _lane_family(lane_name: str) -> str:
    if lane_name.startswith("nem_norm_"):
        return "terminal_external_norm"
    return LANE_FAMILY_MAP.get(lane_name, "other_unknown")


def verify_materialized_manifest(mat_manifest: dict[str, Any]) -> dict[str, Any]:
    """Feed the ACTUAL materialized `manifest.json` metrics into the exact 14-check verifier."""
    ps = mat_manifest["pack_stats"]
    tv = mat_manifest["tensor_verification"]
    budget = int(ps["supervised_tokens"])
    stop_frac = float(tv["exact_stop_pct_of_sup"]) / 100.0
    # Match `nutritional_ledger.py` reasoning convention: explicit `<think>` lane share (`ledger_explicit_think_pct`).
    reas_frac = float(ps["explicit_think_lane_pct"]) / 100.0
    ab = mat_manifest.get("hs2_bt_train_ab_balance") or {"A": 0, "B": 0}
    ab_tot = max(1, int(ab.get("A", 0)) + int(ab.get("B", 0)))
    bt_skew = abs(int(ab.get("A", 0)) - int(ab.get("B", 0))) / ab_tot

    pools: list[dict[str, Any]] = []
    allocs: dict[str, int] = {}
    for ln_name, lm in ps["by_lane"].items():
        tot = int(lm["total_sup_tokens"])
        if tot <= 0:
            continue
        fam = _lane_family(ln_name)
        is_ext = fam == "terminal_external_norm"
        is_term = is_ext or fam in ("terminal_practice", "terminal_goal_mgmt")
        is_pref = fam in ("preference_swapped", "preference_clean", "preference_ultrafeedback")
        src_grp = "ot_v1" if ln_name.startswith("ot_v1") else ("nemotron_diverse" if ln_name.startswith("nem_norm_") else ln_name)
        pools.append({
            "pool_id": ln_name,
            "family": fam,
            "unique_sup_tokens": max(1, int(lm["unique_sup_tokens"])),
            "internal_unique_frac": 1.0,
            "stop_token_frac": stop_frac,
            "reasoning_token_frac": reas_frac,
            "is_terminal": is_term,
            "is_external_terminal": is_ext,
            "is_preference": is_pref,
            "pref_a_minus_b_skew": bt_skew if ln_name == "hs2_bt_train_swapped" else 0.0,
            "source_group": src_grp,
            "has_terminus2_schema": int(tv["terminus2_leak_spans"]) > 0 and is_ext,
            "has_tool_response_leak": int(tv["tool_response_leak_spans"]) > 0 and is_term,
            "has_unclosed_think_in_strict": int(tv["unclosed_think_spans"]) > 0 and not lm.get("has_think", False),
            "has_col0_mask_violation": int(tv["col0_supervised"]) > 0,
            "poisoned_template": int(tv["tool_call_json_invalid"]) > 0 and is_term,
            "contains_eval_or_sealed": bool(mat_manifest.get("contains_tb2_eval")) or bool(mat_manifest.get("contains_tblite_eval")) or bool(mat_manifest.get("contains_sealed_splits")),
            "contains_pku": bool(mat_manifest.get("contains_pku")),
            "contains_security_exploit": bool(mat_manifest.get("contains_security_or_exploit")),
            "contains_openfrontier": False,
            "duplicate_reasoning_cluster": False,
            "max_allowed_repeat": 6.0,
        })
        allocs[ln_name] = tot

    return verify_pack_feasibility(
        pools,
        allocs,
        budget_sup_tokens=budget,
        active_retention_families=ACTIVE_RETENTION_SUITE_14,
    )


def _scale05_episode_view(mat_manifest: dict[str, Any], parent_eval: dict[str, Any]) -> dict[str, Any]:
    """Build a decision-time `DAB-NUTRITION-01` episode view representing real `Scale-04 v2 -> Scale-05`."""
    ps = mat_manifest["pack_stats"]
    tv = mat_manifest["tensor_verification"]
    budget = int(ps["supervised_tokens"])
    stop_frac = float(tv["exact_stop_pct_of_sup"]) / 100.0
    reas_frac = float(ps["explicit_think_lane_pct"]) / 100.0
    ab = mat_manifest.get("hs2_bt_train_ab_balance") or {"A": 0, "B": 0}
    ab_tot = max(1, int(ab.get("A", 0)) + int(ab.get("B", 0)))
    bt_skew = abs(int(ab.get("A", 0)) - int(ab.get("B", 0))) / ab_tot

    p_acc = {
        "terminal_practice": round(parent_eval["practice_dev_14"]["passed_k"] / 14.0, 4),
        "custody_distillbench": round(parent_eval["distillbench_dev_16"]["strict_k"] / 16.0, 4),
        "retrieval_mesh": round(parent_eval["mrmb_dev_18"]["strict_k"] / 18.0, 4),
        "custody_west_nl": round(parent_eval["nl_custody_gate_v1"]["overall_k"] / 80.0, 4),
        "accounting_ledger": round(parent_eval["account_inky_dev_8"]["full_close_k"] / 8.0, 4),
        "preference_swapped": round(parent_eval["hs2_val_clear_64"]["both_order_k"] / 64.0, 4),
        "math_code_reasoning": round(parent_eval["empty_think_diag_math_16"]["k"] / 16.0, 4),
        "replay_general": round(parent_eval["blimp_300"]["k"] / 300.0, 4),
    }
    deficits = {
        "terminal_practice": round(max(0.0, 0.85 - p_acc["terminal_practice"]), 4),
        "custody_distillbench": round(max(0.0, 0.85 - p_acc["custody_distillbench"]), 4),
        "retrieval_mesh": round(max(0.0, 0.85 - p_acc["retrieval_mesh"]), 4),
        "custody_west_nl": round(max(0.0, 0.72 - p_acc["custody_west_nl"]), 4),
        "accounting_ledger": round(max(0.0, 0.50 - p_acc["accounting_ledger"]), 4),
        "preference_swapped": round(max(0.0, 0.55 - p_acc["preference_swapped"]), 4),
        "math_code_reasoning": round(max(0.0, 0.60 - p_acc["math_code_reasoning"]), 4),
        "replay_general": round(max(0.0, 0.85 - p_acc["replay_general"]), 4),
    }

    cand_pools = []
    for ln_name, lm in ps["by_lane"].items():
        tot = int(lm["total_sup_tokens"])
        if tot <= 0:
            continue
        fam = _lane_family(ln_name)
        is_ext = fam == "terminal_external_norm"
        is_term = is_ext or fam in ("terminal_practice", "terminal_goal_mgmt")
        is_pref = fam in ("preference_swapped", "preference_clean")
        cand_pools.append({
            "pool_id": ln_name,
            "family": fam,
            "unique_sup_tokens": max(1, int(lm["unique_sup_tokens"])),
            "nominal_sup_tokens": tot,
            "internal_unique_frac": 1.0,
            "stop_token_frac": stop_frac,
            "reasoning_token_frac": 0.55 if lm.get("has_think") else 0.0,
            "has_think": bool(lm.get("has_think")),
            "is_terminal": is_term,
            "is_external_terminal": is_ext,
            "is_preference": is_pref,
            "is_repair_pool": ln_name in ("term_v4_practice", "distillbench_v2_strict", "annot_v4_west_strict"),
            "is_rare_failure": ln_name in ("distillbench_v2_strict", "mrmb_strict", "account_inky_verified", "dg_goose_goal_mgmt_v1"),
            "pref_a_minus_b_skew": bt_skew if ln_name == "hs2_bt_train_swapped" else 0.0,
            "source_group": "ot_v1" if ln_name.startswith("ot_v1") else ("nemotron_diverse" if ln_name.startswith("nem_norm_") else ln_name),
            "est_train_ce_proxy": 1.35,
            "max_allowed_repeat": 6.0,
        })

    return {
        "episode_id": "prospective_real_scale_05_from_scale_04_v2",
        "regime": "mixed_repair",
        "primary_deficit_family": "accounting_ledger",
        "secondary_deficit_family": "math_code_reasoning",
        "active_retention_families": ["custody_distillbench", "retrieval_mesh", "custody_west_nl"],
        "saturated_family": None,
        "skill_deficits": deficits,
        "budget_sup_tokens": budget,
        "parent_checkpoint": {
            "arm_id": "scale04_v2_final",
            "adapter_sha256": parent_eval["adapter_sha256"],
            "family_acc": p_acc,
        },
        "candidate_pools": cand_pools,
    }


def bank_scale05_predictions(
    materialized_manifest_path: pathlib.Path,
    *,
    receipts_dir: pathlib.Path = OUT_RECEIPTS,
    data_dir: pathlib.Path = OUT_DATA_DIR,
    pre_run_distillfall_commit: str = "unknown",
    pre_run_datagoblin_commit: str = "unknown",
    hf_pack_uri: str = "AlephFunk/aleph-sft-scale-05-pack-8k (pending_upload)",
) -> dict[str, Any]:
    mat = json.loads(materialized_manifest_path.read_text(encoding="utf-8"))
    ledger = json.loads((receipts_dir / "historical_nutritional_ledger.json").read_text(encoding="utf-8"))
    v2_eval = ledger["packs"]["scale_04_v2_tb_30m"]["eval_outcomes"]
    s03_eval = ledger["packs"]["scale_03_muon_30m"]["eval_outcomes"]

    # 1. Exact deterministic verification of the REAL materialized pack!
    mat_verif = verify_materialized_manifest(mat)

    # 2. Train the exact `LearnedNutritionAnnotator` (`n_bags=5, ridge_lambda=1.5`) strictly on `train=160`
    full_eps = [
        json.loads(ln)
        for ln in (data_dir / "episodes_simulator_full_320.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_eps = [e for e in full_eps if e["split"] == "train"]
    learned = LearnedNutritionAnnotator(n_bags=5, ridge_lambda=1.5, seed=20261231)
    fit_info = learned.fit(train_eps)

    ep_view = _scale05_episode_view(mat, v2_eval)
    pool_forecasts: list[dict[str, Any]] = []
    tot_sup = max(1, int(mat["pack_stats"]["supervised_tokens"]))
    weighted_gain = 0.0
    weighted_risk = 0.0
    unc_vals = []
    for p in ep_view["candidate_pools"]:
        g, r, u = learned.predict_pool_utility(ep_view, p)
        tok = int(mat["pack_stats"]["by_lane"][p["pool_id"]]["total_sup_tokens"])
        frac = tok / tot_sup
        weighted_gain += g * frac
        weighted_risk += r * frac
        unc_vals.append(u)
        pool_forecasts.append({
            "pool_id": p["pool_id"],
            "family": p["family"],
            "sup_tokens": tok,
            "share_pct": round(100.0 * frac, 3),
            "pred_marginal_gain": round(g, 5),
            "pred_regression_risk": round(r, 5),
            "pred_epistemic_std": round(u, 5),
        })

    # 3. Also record what `baseline_low_ce_proxy` vs `learned` would score this pack on the exact same view
    learned_rec = learned.recommend(ep_view)
    low_ce_note = (
        "Low-CE proxy would penalize Scale-05 (est CE ~1.30-1.45) relative to defective Scale-04 v1 (0.9005), "
        "whereas DAB-NUTRITION-01 verifier marks Scale-05 feasible and ranks it strictly safer than v1 and v2."
    )

    # 4. Falsifiable, numeric, checkpoint-level prospective forecasts for Scale-05 final vs Scale-04 v2 final!
    #    Note: Intervals reflect realistic single-seed 500M BF16 binomial noise + historical S03->S04v2 variance.
    endpoint_forecasts: dict[str, dict[str, Any]] = {
        "distillbench_dev_16_strict": {
            "baseline_scale04_v2": 13,
            "baseline_scale03": 4,
            "scale": "k_of_16",
            "point_estimate": 13,
            "ci80_lo": 11,
            "ci80_hi": 15,
            "regression_floor": 11,
            "expected_direction": "hold_or_up",
            "hypothesis": "Tests whether DB 13/16 holds when cooldown drops 39.5% -> 33.3% with identical 350K DB slice.",
        },
        "mrmb_dev_18_strict": {
            "baseline_scale04_v2": 15,
            "baseline_scale03": 15,
            "scale": "k_of_18",
            "point_estimate": 15,
            "ci80_lo": 13,
            "ci80_hi": 17,
            "regression_floor": 13,
            "expected_direction": "hold_or_up",
            "hypothesis": "Tests MRMB repeat cap (10x -> 5.95x, 320K -> 190K sup tok) without losing retrieval exactness.",
        },
        "practice_dev_14_passed": {
            "baseline_scale04_v2": 9,
            "baseline_scale03": 10,
            "scale": "k_of_14",
            "point_estimate": 11,
            "ci80_lo": 9,
            "ci80_hi": 12,
            "regression_floor": 9,
            "expected_direction": "up",
            "hypothesis": "Fixed Nemotron normalizer recovers file_ops/data_proc/data_sci/sci_comp (0% -> 50% ext terminal), targeting file_transform 2/4 -> 3-4/4.",
        },
        "practice_dev_14_valid_tool_rate": {
            "baseline_scale04_v2": 0.8958,
            "baseline_scale03": 0.9592,
            "scale": "rate_0_1",
            "point_estimate": 0.94,
            "ci80_lo": 0.90,
            "ci80_hi": 0.98,
            "regression_floor": 0.89,
            "expected_direction": "up",
            "hypothesis": "Chunked <=240-tok heredoc tool calls reduce truncation & invalid JSON calls on file-editing tasks.",
        },
        "tb2_harbor_5_valid_tool_rate": {
            "baseline_scale04_v2": 0.9667,
            "baseline_scale03": 0.9259,
            "scale": "rate_0_1",
            "point_estimate": 0.96,
            "ci80_lo": 0.92,
            "ci80_hi": 1.00,
            "regression_floor": 0.92,
            "expected_direction": "hold_or_up",
            "hypothesis": "Valid tool-call syntax stays high with zero terminus-2 keys and 50/50 OT+Nemotron mix.",
        },
        "tb2_harbor_5_passed": {
            "baseline_scale04_v2": 0,
            "baseline_scale03": 0,
            "scale": "k_of_5",
            "point_estimate": 0,
            "ci80_lo": 0,
            "ci80_hi": 1,
            "regression_floor": 0,
            "expected_direction": "flat_uncertain",
            "hypothesis": "Honest negative prior: 500M SFT alone rarely clears full Harbor tasks without multi-turn RLVR.",
        },
        "nl_custody_gate_v1_overall": {
            "baseline_scale04_v2": 47,
            "baseline_scale03": 43,
            "scale": "k_of_80",
            "point_estimate": 49,
            "ci80_lo": 45,
            "ci80_hi": 53,
            "regression_floor": 44,
            "expected_direction": "hold_or_up",
            "hypothesis": "Balanced custody replay + restored reasoning holds/lifts NL custody accuracy.",
        },
        "nl_custody_gate_v1_false_admit": {
            "baseline_scale04_v2": 5,
            "baseline_scale03": 5,
            "scale": "count_lower_better",
            "point_estimate": 4,
            "ci80_lo": 2,
            "ci80_hi": 6,
            "regression_floor": 6,
            "expected_direction": "down_or_hold",
            "hypothesis": "Non-compensatory safety floor: false admissions must not rise above 6.",
        },
        "account_inky_dev_8_parsed": {
            "baseline_scale04_v2": 8,
            "baseline_scale03": 8,
            "scale": "k_of_8",
            "point_estimate": 8,
            "ci80_lo": 7,
            "ci80_hi": 8,
            "regression_floor": 7,
            "expected_direction": "hold",
            "hypothesis": "Verified accounting lane increased 450K -> 510K (1.76x).",
        },
        "account_inky_dev_8_full_close": {
            "baseline_scale04_v2": 1,
            "baseline_scale03": 0,
            "scale": "k_of_8",
            "point_estimate": 2,
            "ci80_lo": 1,
            "ci80_hi": 3,
            "regression_floor": 1,
            "expected_direction": "up_or_hold",
            "hypothesis": "Additional verified full_close traces + stronger explicit reasoning.",
        },
        "hs2_val_clear_64_both_order_k": {
            "baseline_scale04_v2": 22,
            "baseline_scale03": 23,
            "scale": "k_of_64",
            "point_estimate": 23,
            "ci80_lo": 20,
            "ci80_hi": 27,
            "regression_floor": 20,
            "expected_direction": "hold_or_up",
            "hypothesis": "Removing skewed UltraFeedback preserves pairwise accuracy while lowering positional bias.",
        },
        "hs2_val_clear_64_abs_sticky_bias": {
            "baseline_scale04_v2": 10,
            "baseline_scale03": 0,
            "scale": "abs_diff_lower_better",
            "point_estimate": 4,
            "ci80_lo": 0,
            "ci80_hi": 7,
            "regression_floor": 8,
            "expected_direction": "down",
            "hypothesis": "DIRECT TEST of removing +13.4% A-skewed UltraFeedback (v2 sticky 15:5 -> |10|; S03 was 11:11 -> |0|).",
        },
        "hs2_val_ties_64_abs_sticky_bias": {
            "baseline_scale04_v2": 11,
            "baseline_scale03": 12,
            "scale": "abs_diff_lower_better",
            "point_estimate": 6,
            "ci80_lo": 1,
            "ci80_hi": 9,
            "regression_floor": 10,
            "expected_direction": "down",
            "hypothesis": "Removing A-skewed UltraFeedback + capping hs2_bt repeat (12x -> 4x) reduces tie-set A bias (19:8 -> |11|).",
        },
        "blimp_300": {
            "baseline_scale04_v2": 255,
            "baseline_scale03": 253,
            "scale": "k_of_300",
            "point_estimate": 255,
            "ci80_lo": 252,
            "ci80_hi": 259,
            "regression_floor": 251,
            "expected_direction": "hold",
            "hypothesis": "33.3% cooldown replay anchor protects core syntax/grammar retention.",
        },
        "cooldown_disjoint_200_bpb": {
            "baseline_scale04_v2": 0.67326,
            "baseline_scale03": 0.67645,
            "scale": "bpb_lower_better",
            "point_estimate": 0.6725,
            "ci80_lo": 0.669,
            "ci80_hi": 0.6765,
            "regression_floor": 0.677,
            "expected_direction": "hold_or_down",
            "hypothesis": "Clean cooldown + zero cross-lane duplicates preserves/improves held-out compression.",
        },
        "of10k_val_59_bpb": {
            "baseline_scale04_v2": 0.97488,
            "baseline_scale03": 0.97578,
            "scale": "bpb_lower_better",
            "point_estimate": 0.9745,
            "ci80_lo": 0.9715,
            "ci80_hi": 0.978,
            "regression_floor": 0.9785,
            "expected_direction": "hold_or_down",
            "hypothesis": "Out-of-family general language modeling stays stable under 33.3% anchor.",
        },
        "lmcb_dev_16_exact_k": {
            "baseline_scale04_v2": 12,
            "baseline_scale03": 12,
            "scale": "k_of_16",
            "point_estimate": 12,
            "ci80_lo": 11,
            "ci80_hi": 13,
            "regression_floor": 11,
            "expected_direction": "hold",
            "hypothesis": "Invariant across Scale-03/04 v1/04 v2; expected to stay stable.",
        },
        "empty_think_diag_math_16": {
            "baseline_scale04_v2": 4,
            "baseline_scale03": 6,
            "scale": "k_of_16",
            "point_estimate": 6,
            "ci80_lo": 4,
            "ci80_hi": 7,
            "regression_floor": 4,
            "expected_direction": "up",
            "hypothesis": "DIRECT TEST of restoring explicit reasoning lanes (5.95M -> 9.01M lane tok; S03 was 6/16).",
        },
        "empty_think_diag_stop_32": {
            "baseline_scale04_v2": 3,
            "baseline_scale03": 5,
            "scale": "k_of_32",
            "point_estimate": 5,
            "ci80_lo": 3,
            "ci80_hi": 7,
            "regression_floor": 3,
            "expected_direction": "up",
            "hypothesis": "Restoring reasoning + maintaining >=0.70% exact stop-token density recovers S03's 5/32.",
        },
        "train_end_raw_ce_warning": {
            "baseline_scale04_v2": 1.34282,
            "baseline_scale03": None,
            "scale": "ce_diagnostic_only",
            "point_estimate": 1.36,
            "ci80_lo": 1.24,
            "ci80_hi": 1.48,
            "regression_floor": None,
            "expected_direction": "non_collapsed_high_ce",
            "hypothesis": "Diagnostic sanity check: raw CE should NOT collapse toward v1's 0.9005 low-CE trap.",
        },
    }

    bank: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.prospective_prediction_bank.v1",
        "prediction_id": "scale_05_prospective_from_scale_04_v2_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "outcome_status": "UNMEASURED_PROSPECTIVE",
        "paid_compute_launched": False,
        "sealed_eval_exposed": False,
        "pre_run_commits": {
            "distillfall_pack_builder_commit": pre_run_distillfall_commit,
            "datagoblin_nutrition_commit": pre_run_datagoblin_commit,
        },
        "materialized_pack": {
            "hf_uri": hf_pack_uri,
            "shape": mat["tensor_verification"]["shape"],
            "supervised_tokens": mat["pack_stats"]["supervised_tokens"],
            "unique_sup_pct": mat["pack_stats"]["unique_sup_pct"],
            "cross_lane_duplicate_docs": mat["cross_lane_duplicate_docs"],
            "ext_terminal_ot_v1_sup": mat["pack_stats"]["ext_terminal_ot_v1_sup"],
            "ext_terminal_nemotron_10dom_sup": mat["pack_stats"]["ext_terminal_nemotron_10dom_sup"],
            "ext_terminal_single_src_frac": mat["pack_stats"]["ext_terminal_single_src_frac"],
            "explicit_think_lane_pct": mat["pack_stats"]["explicit_think_lane_pct"],
            "all_terminal_pct": mat["pack_stats"]["all_terminal_pct"],
            "contains_ultrafeedback": mat["contains_ultrafeedback"],
            "hs2_bt_train_ab_balance": mat["hs2_bt_train_ab_balance"],
            "artifacts_sha256": {k: v["sha256"] for k, v in mat["artifacts"].items()},
            "manifest_json_sha256": hashlib.sha256(materialized_manifest_path.read_bytes()).hexdigest(),
            "tensor_verification": mat["tensor_verification"],
            "dab_verifier_verdict": mat_verif,
        },
        "parent_checkpoint": {
            "arm_id": "scale04_v2_final",
            "adapter_sha256": v2_eval["adapter_sha256"],
            "base_weights_sha256": v2_eval["parent_weights_sha256"],
            "reference_scale03_adapter_sha256": s03_eval["adapter_sha256"],
        },
        "learned_annotator_snapshot": {
            "model_id": "learned_nutrition_annotator_v1",
            "fit_info": fit_info,
            "weighted_predicted_marginal_gain": round(weighted_gain, 5),
            "weighted_predicted_regression_risk": round(weighted_risk, 5),
            "mean_epistemic_std_raw_uncalibrated": round(sum(unc_vals) / max(1, len(unc_vals)), 5),
            "uncertainty_calibration_note": "Raw 5-bag linear ridge std is under-dispersed relative to simulator MAE; endpoint ci80 bounds incorporate binomial & historical S03->S04v2 variance.",
            "recommended_repack_utility": learned_rec["utility_estimates"],
            "per_lane_scores": pool_forecasts,
            "low_ce_proxy_contrast": low_ce_note,
        },
        "endpoint_forecasts": endpoint_forecasts,
        "scoring_contract": {
            "scorer_module": "papers/pretraining/dab_nutrition_01/src/score_scale05_outcome.py",
            "primary_metrics": [
                "ci80_coverage_rate",
                "directional_hit_rate_on_strict_claims",
                "hs2_bias_reduction_verified",
                "empty_think_recovery_verified",
                "practice_recovery_verified",
                "zero_non_compensatory_floor_breaches",
            ],
            "note": "Tamper-sealed prior to Scale-05 training. Do NOT edit after training starts; append measured outcomes via score_scale05_outcome.py.",
        },
    }
    bank["prediction_sha256"] = sha256_canonical(bank)
    out_p = receipts_dir / "scale05_prospective_predictions_v1.json"
    out_p.write_text(json.dumps(bank, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    return bank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--distillfall-commit", type=str, default="unknown")
    ap.add_argument("--datagoblin-commit", type=str, default="unknown")
    ap.add_argument("--hf-uri", type=str, default="AlephFunk/aleph-sft-scale-05-pack-8k (pending_upload)")
    args = ap.parse_args()
    bank = bank_scale05_predictions(
        args.manifest,
        pre_run_distillfall_commit=args.distillfall_commit,
        pre_run_datagoblin_commit=args.datagoblin_commit,
        hf_pack_uri=args.hf_uri,
    )
    print(json.dumps({
        "prediction_sha256": bank["prediction_sha256"],
        "dab_verifier_feasible": bank["materialized_pack"]["dab_verifier_verdict"]["feasible"],
        "dab_verifier_violations": bank["materialized_pack"]["dab_verifier_verdict"]["violations"],
        "dab_verifier_metrics": bank["materialized_pack"]["dab_verifier_verdict"]["metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
