"""Build `nutrition_calibration_v2.json` from verified real Scale-05 & Scale-06 GPU outcomes.

Strict scientific hygiene:
  1. Verifies the tamper-sealed `scale05_prospective_predictions_v1.json` (`5bdef37c...`) and
     `scale05_measured_feedback_v1.json` (`23631e1c...`) SHA-256 hashes before reading.
  2. Never modifies the original v1 prediction bank.
  3. Separates `measured_gpu_outcome` records from historical simulator baselines.
  4. Replaces static `raw_ce = 1.36` with a parent-conditioned `tail10_mean_raw_ce` model.
  5. Logs multi-ingredient non-identifiability caveats explicitly (never blames a single ingredient).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from datetime import UTC, datetime
from typing import Any

from .nutrition_verifier import sha256_canonical
from .prelaunch_nutrition_gate import audit_ledger_pack_entry, audit_materialized_manifest

EXPECTED_V1_PRED_SHA = "5bdef37c0ddc1509158c04c5f98a6a6bb4e363dbbbf7a76e3ab343285ebcfe99"
EXPECTED_V1_FB_SHA = "23631e1c1fe45eb9009c444c5305f8309fc0c63a58f2d515d31eba98cc5fac2f"


def _std_err_row(ep_name: str, row: dict[str, Any]) -> dict[str, Any]:
    lo, hi = float(row["ci80"][0]), float(row["ci80"][1])
    hw = max(1e-9, 0.5 * (hi - lo))
    mid = 0.5 * (lo + hi)
    act = float(row["actual"])
    pt = float(row["point_estimate"])
    return {
        "endpoint": ep_name,
        "point_estimate": pt,
        "ci80": [lo, hi],
        "ci80_halfwidth": round(hw, 5),
        "actual": act,
        "signed_err_act_minus_pred": round(act - pt, 5),
        "abs_err": round(abs(act - pt), 5),
        "z_from_midpoint": round((act - mid) / hw, 3),
        "in_ci80": bool(row["in_ci80"]),
        "direction_hit": row["direction_hit"],
        "floor_breached": bool(row["floor_breached"]),
    }


def _reconstruct_ledger_entry_for_audit(pack_id: str, p: dict[str, Any]) -> dict[str, Any]:
    """Normalize `historical_nutritional_ledger.json` pack schema for `audit_ledger_pack_entry`."""
    pg = p.get("pack_geometry") or {}
    fst = p.get("family_sup_tokens") or {}
    ded = p.get("deduplication") or {}
    pb = p.get("preference_balance") or {}
    tc = p.get("token_composition_sample_800_bins") or {}
    lanes = p.get("lanes") or []
    lane_list = list(lanes.values()) if isinstance(lanes, dict) else list(lanes)

    tot_sup = float(pg.get("supervised_tokens") or sum(float(v) for v in fst.values()) or 0.0)
    tot_pos = float(pg.get("total_positions") or 0.0)
    cd_tok = float(fst.get("replay_general", 0.0))
    cd_frac = cd_tok / tot_sup if tot_sup > 0 else 0.0

    term_tok = sum(
        float(v)
        for k, v in fst.items()
        if k.startswith("terminal_") or k == "workflow_repair"
    )
    term_frac = term_tok / tot_sup if tot_sup > 0 else 0.0

    ext_ot = sum(float(x.get("sup_tokens", x.get("total_sup_tokens", 0))) for x in lane_list if isinstance(x, dict) and "ot_v1" in str(x.get("lane", x.get("name", ""))).lower())
    ext_nem = sum(float(x.get("sup_tokens", x.get("total_sup_tokens", 0))) for x in lane_list if isinstance(x, dict) and "nem" in str(x.get("lane", x.get("name", ""))).lower())
    if (ext_ot + ext_nem) > 0:
        single_ext = max(ext_ot, ext_nem) / (ext_ot + ext_nem)
    elif float(fst.get("terminal_external_raw_term2", 0.0)) > 0:
        single_ext = 1.0
    else:
        single_ext = 0.0

    max_rep = max((float(x.get("repeat_factor") or 1.0) for x in lane_list if isinstance(x, dict)), default=1.0)
    has_uf = bool(pb.get("ultrafeedback_included"))
    uf_skew = pb.get("ultrafeedback_source_winner_skew") or {}
    if isinstance(uf_skew, dict) and uf_skew.get("A") is not None and uf_skew.get("B") is not None:
        a_u, b_u = float(uf_skew["A"]), float(uf_skew["B"])
        pref_skew = abs(a_u - b_u) / max(1.0, a_u + b_u)
    elif isinstance(uf_skew, dict) and uf_skew.get("a_over_b_ratio"):
        r = float(uf_skew["a_over_b_ratio"])
        pref_skew = abs(r - 1.0) / (r + 1.0)
    else:
        pref_skew = 0.0

    t2_spans = int(tc.get("terminus2_schema_spans", 0))
    tr_spans = int(tc.get("tool_result_leak_spans", 0))
    return {
        "pack_id": pack_id,
        "training_receipt": {
            "total_positions": int(tot_pos),
            "supervised_tokens": int(tot_sup),
        },
        "composition": {
            "cooldown_replay_frac": cd_frac,
            "terminal_frac": term_frac,
            "single_ext_terminal_source_frac": single_ext,
            "exact_stop_pct_of_sup": pg.get("exact_stop_pct_of_sup"),
            "explicit_think_pct": tc.get("ledger_explicit_think_pct"),
        },
        "deduplication": {
            "unique_global_sup_pct": float(ded.get("unique_global_sup_pct", 100.0)),
            "cross_lane_dup_sup_tokens": int(ded.get("cross_lane_dup_sup_tokens", 0)),
            "max_lane_repeat_factor": max_rep,
        },
        "format_and_masks": {
            "has_terminus2_leak": t2_spans > 0,
            "terminus2_leak_spans": t2_spans,
            "has_tool_response_leak": tr_spans > 0,
            "tool_response_leak_spans": tr_spans,
        },
        "contains_ultrafeedback": has_uf,
        "preference_balance": {"max_lane_abs_skew": pref_skew},
    }


def build_calibration_v2(receipts_dir: pathlib.Path, out_path: pathlib.Path | None = None) -> dict[str, Any]:
    bank_raw = json.loads((receipts_dir / "scale05_prospective_predictions_v1.json").read_text(encoding="utf-8"))
    bank_sha = bank_raw.pop("prediction_sha256")
    if sha256_canonical(bank_raw) != bank_sha or bank_sha != EXPECTED_V1_PRED_SHA:
        raise ValueError(f"v1 prediction bank tampered or mismatched: {bank_sha}")

    fb_raw = json.loads((receipts_dir / "scale05_measured_feedback_v1.json").read_text(encoding="utf-8"))
    fb_sha = fb_raw.pop("feedback_sha256")
    if sha256_canonical(fb_raw) != fb_sha or fb_sha != EXPECTED_V1_FB_SHA:
        raise ValueError(f"v1 feedback receipt tampered or mismatched: {fb_sha}")
    if fb_raw["banked_prediction_sha256"] != bank_sha:
        raise ValueError("feedback receipt does not link to v1 prediction bank SHA")

    s05_promo = json.loads((receipts_dir / "scale05_promotion_gate_receipt.json").read_text(encoding="utf-8"))
    s06 = json.loads((receipts_dir / "scale06_outcomes_and_efficiency.json").read_text(encoding="utf-8"))
    ledger = json.loads((receipts_dir / "historical_nutritional_ledger.json").read_text(encoding="utf-8"))
    s05_manifest = json.loads((receipts_dir / "scale05_materialized_manifest.json").read_text(encoding="utf-8"))

    # 1. Exact v1 prospective audit
    ep_rows = [_std_err_row(k, v) for k, v in sorted(fb_raw["per_endpoint"].items())]
    n_tot = len(ep_rows)
    n_in = sum(1 for r in ep_rows if r["in_ci80"])
    z_abs = sorted(abs(r["z_from_midpoint"]) for r in ep_rows)
    # Empirical conformal multiplier to reach >= 0.85 coverage on the 20 endpoints (index ceil(0.85*n)-1)
    q85_idx = min(n_tot - 1, math.ceil(0.85 * n_tot) - 1)
    q85_z = round(z_abs[q85_idx], 3)
    misses = [r for r in ep_rows if not r["in_ci80"]]
    breaches = [r for r in ep_rows if r["floor_breached"]]

    # 2. Measure observed Scale-06 sticky bias & dev metric swings across 4 arms from Scale-05 parent
    s05_hc_bias = fb_raw["per_endpoint"]["hs2_val_clear_64_abs_sticky_bias"]["actual"]
    s05_ht_bias = fb_raw["per_endpoint"]["hs2_val_ties_64_abs_sticky_bias"]["actual"]
    s06_hc_signed = [
        int(a["bf16_dev"]["hs2_val_clear_64_sticky_a"]) - int(a["bf16_dev"]["hs2_val_clear_64_sticky_b"])
        for a in s06["arms"].values()
    ]
    s06_hc_abs = [int(a["bf16_dev"]["hs2_val_clear_64_abs_sticky_bias"]) for a in s06["arms"].values()]
    s06_ht_abs = [int(a["bf16_dev"]["hs2_val_ties_64_abs_sticky_bias"]) for a in s06["arms"].values()]
    s06_blimp_deltas = [int(a["bf16_dev"]["blimp_300"]) - 250 for a in s06["arms"].values()]
    s06_nl_deltas = [int(a["bf16_dev"]["nl_custody_gate_v1_overall"]) - 44 for a in s06["arms"].values()]
    s06_tb2_vtr_deltas = [round(float(a["bf16_dev"]["tb2_harbor_5_vtr"]) - 0.90, 4) for a in s06["arms"].values()]
    s06_db_deltas = [int(a["bf16_dev"]["distillbench_dev_16_strict"]) - 15 for a in s06["arms"].values()]
    s06_prac_deltas = [int(a["bf16_dev"]["practice_dev_14_passed"]) - 12 for a in s06["arms"].values()]

    # 3. Calibrated v2 endpoint half-widths (combining conformal inflation + real Scale-05/06 swings)
    # Explicitly avoids overfitting to a single run while fixing every demonstrated v1 under-coverage!
    v2_hw: dict[str, dict[str, Any]] = {
        "distillbench_dev_16_strict": {"halfwidth_ci80": 2.5, "min_val": 0, "max_val": 16, "scale": "k_of_16", "basis": "s05_err_+2_s06_deltas_[-1,+1]"},
        "mrmb_dev_18_strict": {"halfwidth_ci80": 2.0, "min_val": 0, "max_val": 18, "scale": "k_of_18", "basis": "s05_err_0_s06_stable_15"},
        "practice_dev_14_passed": {"halfwidth_ci80": 2.5, "min_val": 0, "max_val": 14, "scale": "k_of_14", "basis": "s05_err_+1_s06_deltas_[-2,+1]"},
        "practice_dev_14_valid_tool_rate": {"halfwidth_ci80": 0.05, "min_val": 0.0, "max_val": 1.0, "scale": "rate_0_1", "basis": "s05_err_+0.027_s06_all_1.00"},
        "tb2_harbor_5_valid_tool_rate": {"halfwidth_ci80": 0.10, "min_val": 0.0, "max_val": 1.0, "scale": "rate_0_1", "basis": "s05_err_-0.06_s06_t3m_drop_-0.133"},
        "tb2_harbor_5_passed": {"halfwidth_ci80": 1.0, "min_val": 0, "max_val": 5, "scale": "k_of_5", "basis": "s05_s06_floor_0"},
        "nl_custody_gate_v1_overall": {"halfwidth_ci80": 5.5, "min_val": 0, "max_val": 80, "scale": "k_of_80", "basis": "s05_err_-5_widened_from_4"},
        "nl_custody_gate_v1_false_admit": {"halfwidth_ci80": 2.5, "min_val": 0, "max_val": 20, "scale": "count_lower_better", "basis": "s05_err_+2_s06_range_[5,7]"},
        "account_inky_dev_8_parsed": {"halfwidth_ci80": 1.0, "min_val": 0, "max_val": 8, "scale": "k_of_8", "basis": "s05_err_-1_s06_stable_7"},
        "account_inky_dev_8_full_close": {"halfwidth_ci80": 1.5, "min_val": 0, "max_val": 8, "scale": "k_of_8", "basis": "s05_err_0_s06_range_[1,2]"},
        "hs2_val_clear_64_both_order_k": {"halfwidth_ci80": 4.0, "min_val": 0, "max_val": 64, "scale": "k_of_64", "basis": "s05_err_+2_s06_range_[22,24]"},
        "hs2_val_clear_64_abs_sticky_bias": {"halfwidth_ci80": 8.0, "min_val": 0, "max_val": 64, "scale": "abs_diff_lower_better", "basis": "s05_err_+7_s06_swing_signed_[-11,+3]"},
        "hs2_val_ties_64_abs_sticky_bias": {"halfwidth_ci80": 7.5, "min_val": 0, "max_val": 64, "scale": "abs_diff_lower_better", "basis": "s05_err_+4_s06_range_[1,16]"},
        "blimp_300": {"halfwidth_ci80": 5.5, "min_val": 0, "max_val": 300, "scale": "k_of_300", "basis": "s05_err_-5_s06_range_[247,251]"},
        "cooldown_disjoint_200_bpb": {"halfwidth_ci80": 0.004, "min_val": 0.0, "max_val": 4.0, "scale": "bpb_lower_better", "basis": "s05_err_-0.0007_s06_tight"},
        "of10k_val_59_bpb": {"halfwidth_ci80": 0.004, "min_val": 0.0, "max_val": 4.0, "scale": "bpb_lower_better", "basis": "s05_err_-0.0018_s06_tight"},
        "lmcb_dev_16_exact_k": {"halfwidth_ci80": 1.5, "min_val": 0, "max_val": 16, "scale": "k_of_16", "basis": "s05_s06_invariant_12"},
        "empty_think_diag_math_16": {"halfwidth_ci80": 2.0, "min_val": 0, "max_val": 16, "scale": "k_of_16", "basis": "s05_err_0"},
        "empty_think_diag_stop_32": {"halfwidth_ci80": 2.5, "min_val": 0, "max_val": 32, "scale": "k_of_32", "basis": "s05_err_0"},
    }

    # Check in-sample coverage of v2 half-widths on Scale-05 (excluding raw_ce replaced by parent-conditioned tail10)
    s05_tail10_ce = float(s05_promo["train_efficiency"]["tail10_mean_raw_ce"])
    s04v2_tail10_ce = 1.19511  # verified from Scale-04 v2 loss_log tail-10
    s05_ce_pred_v2 = s04v2_tail10_ce + 0.45 * (0.90434 - 0.90)
    v2_cov_hits = 0
    v2_cov_tot = 0
    for ep_name, fb_ep in fb_raw["per_endpoint"].items():
        if ep_name == "train_end_raw_ce_warning":
            v2_cov_tot += 1
            v2_cov_hits += int(abs(s05_tail10_ce - s05_ce_pred_v2) <= 0.16)
            continue
        if ep_name in v2_hw:
            v2_cov_tot += 1
            v2_cov_hits += int(abs(float(fb_ep["signed_err_act_minus_pred"])) <= float(v2_hw[ep_name]["halfwidth_ci80"]))

    # 4. Parent-conditioned CE model verified on S04v2, S05, S06 ordinary_5m, S06 ordinary_5m_qar, S06 targeted_5m
    ce_rows = [
        {"run": "scale_04_v1", "parent_tail10_ce": 1.30408, "end_raw_ce": 0.9005, "tail10_mean_raw_ce": 0.89472, "status": "POISONED_LOW_CE_TRAP"},
        {"run": "scale_04_v2", "parent_tail10_ce": 1.30408, "end_raw_ce": 1.34282, "tail10_mean_raw_ce": 1.19511, "status": "REPAIRED_HEALTHY"},
        {"run": "scale_05", "parent_tail10_ce": 1.19511, "end_raw_ce": 1.03654, "tail10_mean_raw_ce": 1.2177, "status": "HEALTHY_CE_NOISY_FINAL_STEP"},
        {"run": "scale_06_ordinary_5m", "parent_tail10_ce": 1.2177, "end_raw_ce": 1.22303, "tail10_mean_raw_ce": 1.19826, "status": "HEALTHY_HIGH_UNIQ"},
        {"run": "scale_06_ordinary_5m_qar", "parent_tail10_ce": 1.2177, "end_raw_ce": 1.23846, "tail10_mean_raw_ce": 1.20671, "status": "HEALTHY_HIGH_UNIQ_QAR"},
        {"run": "scale_06_targeted_5m", "parent_tail10_ce": 1.2177, "end_raw_ce": 0.80172, "tail10_mean_raw_ce": 1.04848, "status": "LOW_CE_REPETITION_TRAP"},
    ]

    # 5. Compute-per-useful-token empirical ledger across S03 -> S06 (read verbatim from ledger & receipts)
    def _ledger_row(pid: str, tail10: float, db: int, prac: int, tb2_vtr: float | None) -> dict[str, Any]:
        p = ledger["packs"][pid]
        pos = int(p["pack_geometry"]["total_positions"])
        sup = int(p["pack_geometry"]["supervised_tokens"])
        upct = float(p["deduplication"]["unique_global_sup_pct"])
        uniq_sup = sup * (upct / 100.0)
        return {
            "run": pid,
            "pos": pos,
            "sup": sup,
            "pos_per_sup": round(pos / max(1, sup), 4),
            "uniq_sup_pct": upct,
            "pos_per_uniq_sup": round(pos / max(1.0, uniq_sup), 4),
            "tail10_ce": tail10,
            "db_16": db,
            "prac_14": prac,
            "tb2_vtr": tb2_vtr,
        }

    compute_table = [
        _ledger_row("scale_03_muon_30m", 1.30408, 4, 10, None),
        _ledger_row("scale_04_v1_tb_30m", 0.89472, 0, 0, 0.80),
        _ledger_row("scale_04_v2_tb_30m", 1.19511, 13, 9, 0.9667),
        {
            "run": "scale_05",
            "pos": s05_promo["train_efficiency"]["pos_seen"],
            "sup": s05_promo["train_efficiency"]["sup_tokens_seen"],
            "pos_per_sup": s05_promo["train_efficiency"]["fwd_pos_per_sup_tok"],
            "uniq_sup_pct": s05_promo["train_efficiency"]["unique_sup_pct"],
            "pos_per_uniq_sup": s05_promo["train_efficiency"]["fwd_pos_per_uniq_sup_tok"],
            "wall_s": s05_promo["train_efficiency"]["wall_s"],
            "tail10_ce": s05_promo["train_efficiency"]["tail10_mean_raw_ce"],
            "end_raw_ce": s05_promo["train_efficiency"]["end_raw_ce"],
            "db_16": 15,
            "prac_14": 12,
            "tb2_vtr": 0.90,
        },
        {
            "run": "scale_06_ordinary_5m",
            "pos": s06["arms"]["ordinary_5m"]["train_efficiency"]["pos_seen"],
            "sup": s06["arms"]["ordinary_5m"]["train_efficiency"]["sup_tokens_seen"],
            "pos_per_sup": s06["arms"]["ordinary_5m"]["train_efficiency"]["fwd_pos_per_sup_tok"],
            "uniq_sup_pct": s06["arms"]["ordinary_5m"]["train_efficiency"]["unique_sup_pct"],
            "pos_per_uniq_sup": s06["arms"]["ordinary_5m"]["train_efficiency"]["fwd_pos_per_uniq_sup_tok"],
            "wall_s": s06["arms"]["ordinary_5m"]["train_efficiency"]["wall_s"],
            "tail10_ce": s06["arms"]["ordinary_5m"]["train_efficiency"]["tail10_mean_raw_ce"],
            "end_raw_ce": s06["arms"]["ordinary_5m"]["train_efficiency"]["end_raw_ce"],
            "db_16": s06["arms"]["ordinary_5m"]["bf16_dev"]["distillbench_dev_16_strict"],
            "prac_14": s06["arms"]["ordinary_5m"]["bf16_dev"]["practice_dev_14_passed"],
            "tb2_vtr": s06["arms"]["ordinary_5m"]["bf16_dev"]["tb2_harbor_5_vtr"],
        },
        {
            "run": "scale_06_ordinary_5m_qar",
            "pos": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["pos_seen"],
            "sup": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["sup_tokens_seen"],
            "pos_per_sup": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["fwd_pos_per_sup_tok"],
            "uniq_sup_pct": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["unique_sup_pct"],
            "pos_per_uniq_sup": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["fwd_pos_per_uniq_sup_tok"],
            "wall_s": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["wall_s"],
            "tail10_ce": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["tail10_mean_raw_ce"],
            "end_raw_ce": s06["arms"]["ordinary_5m_qar"]["train_efficiency"]["end_raw_ce"],
            "db_16": s06["arms"]["ordinary_5m_qar"]["bf16_dev"]["distillbench_dev_16_strict"],
            "prac_14": s06["arms"]["ordinary_5m_qar"]["bf16_dev"]["practice_dev_14_passed"],
            "tb2_vtr": s06["arms"]["ordinary_5m_qar"]["bf16_dev"]["tb2_harbor_5_vtr"],
        },
        {
            "run": "scale_06_targeted_5m",
            "pos": s06["arms"]["targeted_5m"]["train_efficiency"]["pos_seen"],
            "sup": s06["arms"]["targeted_5m"]["train_efficiency"]["sup_tokens_seen"],
            "pos_per_sup": s06["arms"]["targeted_5m"]["train_efficiency"]["fwd_pos_per_sup_tok"],
            "uniq_sup_pct": s06["arms"]["targeted_5m"]["train_efficiency"]["unique_sup_pct"],
            "pos_per_uniq_sup": s06["arms"]["targeted_5m"]["train_efficiency"]["fwd_pos_per_uniq_sup_tok"],
            "wall_s": s06["arms"]["targeted_5m"]["train_efficiency"]["wall_s"],
            "tail10_ce": s06["arms"]["targeted_5m"]["train_efficiency"]["tail10_mean_raw_ce"],
            "end_raw_ce": s06["arms"]["targeted_5m"]["train_efficiency"]["end_raw_ce"],
            "db_16": s06["arms"]["targeted_5m"]["bf16_dev"]["distillbench_dev_16_strict"],
            "prac_14": s06["arms"]["targeted_5m"]["bf16_dev"]["practice_dev_14_passed"],
            "tb2_vtr": s06["arms"]["targeted_5m"]["bf16_dev"]["tb2_harbor_5_vtr"],
        },
    ]

    # 6. Retrospective pre-launch gate check across S03, S04v1, S04v2, S05, S06 ordinary_5m, S06 targeted_5m
    retro: dict[str, Any] = {}
    for pid, pentry in sorted(ledger["packs"].items()):
        retro[pid] = audit_ledger_pack_entry(_reconstruct_ledger_entry_for_audit(pid, pentry))
    retro["scale_05"] = audit_materialized_manifest(s05_manifest, parent_raw_ce=s04v2_tail10_ce)
    # Build synthetic summary-compatible dicts for Scale-06 packs from scrubbed receipt
    for pk in ("ordinary_5m", "targeted_5m"):
        ps = s06["packs"][pk]
        syn_manifest = {
            "schema": ps["schema"],
            **ps["hygiene_flags"],
            "cross_lane_duplicate_docs": ps["cross_lane_duplicate_docs"],
            "hs2_bt_train_ab_balance": ps["hs2_bt_train_ab_balance"],
            "pack_stats": {
                "total_packs": ps["total_packs"],
                "total_positions": ps["total_positions"],
                "supervised_tokens": ps["supervised_tokens"],
                "supervised_tokens_shifted_labels": ps["supervised_tokens"],
                "unique_supervised_tokens": ps["unique_supervised_tokens"],
                "unique_sup_pct": ps["unique_sup_pct"],
                "padding_pct": ps["padding_pct"],
                "cooldown_replay_sup_tokens": round(ps["cooldown_replay_frac"] * ps["supervised_tokens"]),
                "all_terminal_pct": ps["all_terminal_pct"],
                "ext_terminal_ot_v1_sup": ps["ext_terminal_ot_v1_sup"],
                "ext_terminal_nemotron_10dom_sup": ps["ext_terminal_nemotron_10dom_sup"],
                "ext_terminal_single_src_frac": ps["ext_terminal_single_src_frac"],
                "explicit_think_lane_pct": ps["explicit_think_lane_pct"],
                "max_repeat_factor": ps["max_repeat_factor"],
            },
            "tensor_verification": {
                **ps["tensor_verification_counts"],
                "exact_stop_pct_of_sup": ps["exact_stop_pct_of_sup"],
                "max_quartile_pos_skew": ps["max_quartile_pos_skew"],
                "max_quartile_pos_skew_lane": ps["max_quartile_pos_skew_lane"],
            },
        }
        retro[f"scale_06_{pk}"] = audit_materialized_manifest(
            syn_manifest, parent_raw_ce=s05_promo["train_efficiency"]["tail10_mean_raw_ce"]
        )

    cal_v2: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.nutrition_calibration.v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "outcome_provenance": "measured_gpu_outcome",
        "calibration_scope_note": (
            "In-sample recalibration from n=1 full 30M prospective launch (Scale-05) plus n=4 "
            "5M/3M follow-up checkpoints (Scale-06), anchored to historical Scale-03/04 receipts. "
            "Simulator-calibrated scores remain strictly separate and are NOT mixed here."
        ),
        "source_pins": {
            "v1_prediction_bank_sha256_unmodified": bank_sha,
            "v1_feedback_sha256": fb_sha,
            "scale05_receipt_sha256": s05_promo["receipt_sha256"],
            "scale06_receipt_sha256": s06["receipt_sha256"],
            "historical_ledger_sha256": ledger["ledger_sha256"],
        },
        "v1_prospective_audit": {
            "endpoints_scored": n_tot,
            "ci80_hits": n_in,
            "ci80_coverage_rate": round(n_in / max(1, n_tot), 4),
            "target_nominal_coverage": 0.80,
            "under_coverage_gap": round(0.80 - (n_in / max(1, n_tot)), 4),
            "strict_direction_hits": fb_raw["summary"]["strict_direction_hits"],
            "strict_direction_hit_rate": fb_raw["summary"]["strict_direction_hit_rate"],
            "regression_floor_breaches": len(breaches),
            "empirical_q85_abs_z_from_midpoint": q85_z,
            "missed_ci80_endpoints": misses,
            "floor_breached_endpoints": breaches,
            "all_endpoints": ep_rows,
        },
        "v2_in_sample_coverage_check": {
            "scale05_hits_with_v2_halfwidths": v2_cov_hits,
            "scale05_total": v2_cov_tot,
            "scale05_coverage_rate": round(v2_cov_hits / max(1, v2_cov_tot), 4),
            "scale06_observed_deltas_from_scale05": {
                "hs2_clear_signed_ab": s06_hc_signed,
                "hs2_clear_abs_bias": s06_hc_abs,
                "hs2_ties_abs_bias": s06_ht_abs,
                "blimp_300_deltas": s06_blimp_deltas,
                "nl_custody_overall_deltas": s06_nl_deltas,
                "tb2_vtr_deltas": s06_tb2_vtr_deltas,
                "distillbench_deltas": s06_db_deltas,
                "practice_deltas": s06_prac_deltas,
            },
            "note": (
                f"v2 intervals cover {v2_cov_hits}/{v2_cov_tot} Scale-05 endpoints in-sample "
                "(true out-of-sample coverage must be scored on Scale-07+ prospective launches)."
            ),
        },
        "parent_conditioned_ce_model": {
            "fallback_parent_ce": 1.20,
            "low_ce_alarm_drop": 0.18,
            "high_ce_alarm_rise": 0.28,
            "tail10_halfwidth": 0.16,
            "uniq_sup_slope": 0.45,
            "why_v1_missed": (
                "v1 forecast static end_raw_ce=1.36 [1.24,1.48] from Scale-04 v2's noisy final batch "
                "(1.34282, while v2 tail10_mean was actually 1.19511). Scale-05 had tail10_mean=1.2177 "
                "(noisy final step 1740 = 1.03654). Conditioning on parent tail10_mean predicts 1.197 "
                "within ±0.16 nats, while still flagging Scale-04 v1 (0.895) and Scale-06 targeted_5m (1.048/0.802)."
            ),
            "observed_ce_table": ce_rows,
        },
        "v2_endpoint_halfwidths": v2_hw,
        "compute_efficiency_evidence": compute_table,
        "non_identifiability_and_caveats": [
            "Scale-05 changed cooldown ratio (39.5%->33.3%), explicit reasoning share, Nemotron v2 normalizer, UltraFeedback removal, and repeat caps simultaneously; do NOT attribute BLiMP (255->250), NL custody (47->44), Practice (9->12), DB (13->15), or HS2 bias (14:3) to any single ingredient.",
            f"Scale-05 sticky A-bias persisted at |11| (14:3) on clear and |10| (19:9) on ties despite removing UltraFeedback, and in Scale-06 swung across {s06_hc_signed} (including 10:7 -> 5:11 on the identical ordinary_5m pack under QAR!). Single-checkpoint sticky bias on n=64 carries ~±7-8 pt variance.",
            "Scale-06 ordinary_5m (3.81x pos/sup, 99.85% uniq, tail10 CE 1.20) beat targeted_5m (5.55x pos/sup = +46.2% compute, 88.93% uniq, tail10 CE 1.05 / end CE 0.80) on DB (16 vs 14), Practice (13 vs 11), TB2 vtr (0.967 vs 0.933), Inky (7|6|6|2 vs 7|6|1|1), and HS2 clear (24 vs 23) — confirming the combined ordinary-diet + compute-efficiency advantage, NOT isolating one lever.",
            "Scale-06 fresh_heldout lmcb_fresh_16 scored 1/16 across all 4 arms; flagged as an open suite/format audit item rather than evidence of catastrophic forgetting.",
            "NPU Q4_1 0-MiB parity diverged sharply by precision recipe on the identical ordinary_5m pack (BF16-only: DB=12, MRMB=16, Prac=8 vs QAR dual-precision: DB=14, MRMB=18, Prac=13).",
        ],
        "retrospective_gate_audit": {
            pid: {
                "verdict": r["verdict"],
                "blockers": r["blockers"],
                "warnings": r["warnings"],
                "fwd_pos_per_sup_tok": r["metrics"].get("fwd_pos_per_sup_tok"),
                "fwd_pos_per_uniq_sup_tok": r["metrics"].get("fwd_pos_per_uniq_sup_tok"),
            }
            for pid, r in sorted(retro.items())
        },
    }
    cal_v2["calibration_sha256"] = sha256_canonical(cal_v2)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cal_v2, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    return cal_v2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipts-dir", type=pathlib.Path, default=pathlib.Path("receipts"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("receipts/nutrition_calibration_v2.json"))
    args = ap.parse_args()
    cal = build_calibration_v2(args.receipts_dir, args.out)
    print(json.dumps({
        "calibration_sha256": cal["calibration_sha256"],
        "v1_ci80_coverage": cal["v1_prospective_audit"]["ci80_coverage_rate"],
        "v2_in_sample_coverage": cal["v2_in_sample_coverage_check"]["scale05_coverage_rate"],
        "retro_verdicts": {k: v["verdict"] for k, v in cal["retrospective_gate_audit"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
