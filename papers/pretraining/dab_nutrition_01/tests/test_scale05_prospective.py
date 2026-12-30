"""Offline unit tests for prospective Scale-05 prediction banking & tamper-evident scoring."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

PKG_PARENT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from src.nutrition_verifier import sha256_canonical
from src.score_scale05_outcome import score_outcome


def test_score_scale05_detects_tamper_and_scores_clean_feedback(tmp_path: pathlib.Path):
    bank = {
        "schema": "dg.dab_nutrition_01.prospective_prediction_bank.v1",
        "prediction_id": "unit_test_bank",
        "endpoint_forecasts": {
            "distillbench_dev_16_strict": {"baseline_scale04_v2": 13, "scale": "k_of_16", "point_estimate": 13, "ci80_lo": 11, "ci80_hi": 15, "regression_floor": 11, "expected_direction": "hold_or_up"},
            "mrmb_dev_18_strict": {"baseline_scale04_v2": 15, "scale": "k_of_18", "point_estimate": 15, "ci80_lo": 13, "ci80_hi": 17, "regression_floor": 13, "expected_direction": "hold_or_up"},
            "practice_dev_14_passed": {"baseline_scale04_v2": 9, "scale": "k_of_14", "point_estimate": 11, "ci80_lo": 9, "ci80_hi": 12, "regression_floor": 9, "expected_direction": "up"},
            "practice_dev_14_valid_tool_rate": {"baseline_scale04_v2": 0.8958, "scale": "rate_0_1", "point_estimate": 0.94, "ci80_lo": 0.9, "ci80_hi": 0.98, "regression_floor": 0.89, "expected_direction": "up"},
            "tb2_harbor_5_valid_tool_rate": {"baseline_scale04_v2": 0.9667, "scale": "rate_0_1", "point_estimate": 0.96, "ci80_lo": 0.92, "ci80_hi": 1.0, "regression_floor": 0.92, "expected_direction": "hold_or_up"},
            "tb2_harbor_5_passed": {"baseline_scale04_v2": 0, "scale": "k_of_5", "point_estimate": 0, "ci80_lo": 0, "ci80_hi": 1, "regression_floor": 0, "expected_direction": "flat_uncertain"},
            "nl_custody_gate_v1_overall": {"baseline_scale04_v2": 47, "scale": "k_of_80", "point_estimate": 49, "ci80_lo": 45, "ci80_hi": 53, "regression_floor": 44, "expected_direction": "hold_or_up"},
            "nl_custody_gate_v1_false_admit": {"baseline_scale04_v2": 5, "scale": "count_lower_better", "point_estimate": 4, "ci80_lo": 2, "ci80_hi": 6, "regression_floor": 6, "expected_direction": "down_or_hold"},
            "account_inky_dev_8_parsed": {"baseline_scale04_v2": 8, "scale": "k_of_8", "point_estimate": 8, "ci80_lo": 7, "ci80_hi": 8, "regression_floor": 7, "expected_direction": "hold"},
            "account_inky_dev_8_full_close": {"baseline_scale04_v2": 1, "scale": "k_of_8", "point_estimate": 2, "ci80_lo": 1, "ci80_hi": 3, "regression_floor": 1, "expected_direction": "up_or_hold"},
            "hs2_val_clear_64_both_order_k": {"baseline_scale04_v2": 22, "scale": "k_of_64", "point_estimate": 23, "ci80_lo": 20, "ci80_hi": 27, "regression_floor": 20, "expected_direction": "hold_or_up"},
            "hs2_val_clear_64_abs_sticky_bias": {"baseline_scale04_v2": 10, "scale": "abs_diff_lower_better", "point_estimate": 4, "ci80_lo": 0, "ci80_hi": 7, "regression_floor": 8, "expected_direction": "down"},
            "hs2_val_ties_64_abs_sticky_bias": {"baseline_scale04_v2": 11, "scale": "abs_diff_lower_better", "point_estimate": 6, "ci80_lo": 1, "ci80_hi": 9, "regression_floor": 10, "expected_direction": "down"},
            "blimp_300": {"baseline_scale04_v2": 255, "scale": "k_of_300", "point_estimate": 255, "ci80_lo": 252, "ci80_hi": 259, "regression_floor": 251, "expected_direction": "hold"},
            "cooldown_disjoint_200_bpb": {"baseline_scale04_v2": 0.67326, "scale": "bpb_lower_better", "point_estimate": 0.6725, "ci80_lo": 0.669, "ci80_hi": 0.6765, "regression_floor": 0.677, "expected_direction": "hold_or_down"},
            "of10k_val_59_bpb": {"baseline_scale04_v2": 0.97488, "scale": "bpb_lower_better", "point_estimate": 0.9745, "ci80_lo": 0.9715, "ci80_hi": 0.978, "regression_floor": 0.9785, "expected_direction": "hold_or_down"},
            "lmcb_dev_16_exact_k": {"baseline_scale04_v2": 12, "scale": "k_of_16", "point_estimate": 12, "ci80_lo": 11, "ci80_hi": 13, "regression_floor": 11, "expected_direction": "hold"},
            "empty_think_diag_math_16": {"baseline_scale04_v2": 4, "scale": "k_of_16", "point_estimate": 6, "ci80_lo": 4, "ci80_hi": 7, "regression_floor": 4, "expected_direction": "up"},
            "empty_think_diag_stop_32": {"baseline_scale04_v2": 3, "scale": "k_of_32", "point_estimate": 5, "ci80_lo": 3, "ci80_hi": 7, "regression_floor": 3, "expected_direction": "up"},
            "train_end_raw_ce_warning": {"baseline_scale04_v2": 1.34282, "scale": "ce_diagnostic_only", "point_estimate": 1.36, "ci80_lo": 1.24, "ci80_hi": 1.48, "regression_floor": None, "expected_direction": "non_collapsed_high_ce"},
        },
    }
    bank["prediction_sha256"] = sha256_canonical(bank)
    bp = tmp_path / "bank.json"
    bp.write_text(json.dumps(bank), encoding="utf-8")

    ev = {
        "adapter_sha256": "deadbeef",
        "distillbench_dev_16": {"strict_k": 13},
        "mrmb_dev_18": {"strict_k": 15},
        "practice_dev_14": {"passed_k": 11, "valid_tool_rate": 0.95},
        "tb2_harbor_5": {"passed_k": 0, "valid_tool_rate": 0.97},
        "nl_custody_gate_v1": {"overall_k": 49, "false_admit": 4},
        "account_inky_dev_8": {"parsed_k": 8, "full_close_k": 2},
        "hs2_val_clear_64": {"both_order_k": 24, "sticky_a": 9, "sticky_b": 6},
        "hs2_val_ties_64": {"sticky_a": 10, "sticky_b": 5},
        "blimp_300": {"k": 256},
        "cooldown_disjoint_200_bpb": 0.6721,
        "of10k_val_59_bpb": 0.9742,
        "lmcb_dev_16": {"exact_k": 12},
        "empty_think_diag_math_16": {"k": 6},
        "empty_think_diag_stop_32": {"k": 5},
    }
    ep = tmp_path / "eval.json"
    ep.write_text(json.dumps(ev), encoding="utf-8")
    trp = tmp_path / "tr.json"
    trp.write_text(json.dumps({"end_raw_ce": 1.35}), encoding="utf-8")

    fb = score_outcome(bp, ep, train_receipt_path=trp)
    assert fb["outcome_provenance"] == "measured_gpu_outcome"
    assert fb["summary"]["ci80_coverage_rate"] == 1.0
    assert fb["summary"]["regression_floor_breaches"] == 0
    assert fb["summary"]["promote_verdict"] == "CANDIDATE_PROMOTE"

    # Mutate bank after signing -> MUST throw ValueError!
    bank["endpoint_forecasts"]["distillbench_dev_16_strict"]["point_estimate"] = 14
    bp.write_text(json.dumps(bank), encoding="utf-8")
    with pytest.raises(ValueError, match="TAMPER DETECTED"):
        score_outcome(bp, ep, train_receipt_path=trp)


def test_real_scale05_prospective_bank_if_present():
    bp = PKG_PARENT / "receipts" / "scale05_prospective_predictions_v1.json"
    if not bp.is_file():
        pytest.skip("Scale-05 prospective prediction bank not generated yet")
    bank = json.loads(bp.read_text(encoding="utf-8"))
    sha = bank.pop("prediction_sha256")
    assert sha256_canonical(bank) == sha
    assert bank["outcome_status"] == "UNMEASURED_PROSPECTIVE"
    assert bank["paid_compute_launched"] is False
    assert bank["sealed_eval_exposed"] is False
    assert bank["materialized_pack"]["contains_ultrafeedback"] is False
    assert bank["materialized_pack"]["cross_lane_duplicate_docs"] == 0
    assert bank["materialized_pack"]["dab_verifier_verdict"]["feasible"] is True
