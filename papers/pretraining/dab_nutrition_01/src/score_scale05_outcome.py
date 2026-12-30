"""Score real measured `Scale-05` GPU outcomes against the tamper-sealed prospective prediction bank.

Verifies `prediction_sha256` before scoring so predictions cannot be edited post hoc, then outputs
a `"measured_gpu_outcome"` feedback receipt ready to ingest into `DAB-NUTRITION-01`'s real-world
training ledger.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from datetime import UTC, datetime
from typing import Any

from .nutrition_verifier import sha256_canonical


def _extract_actuals(ev: dict[str, Any], train_receipt: dict[str, Any] | None = None) -> dict[str, float | int | None]:
    hc = ev.get("hs2_val_clear_64") or {}
    ht = ev.get("hs2_val_ties_64") or {}
    return {
        "distillbench_dev_16_strict": ev["distillbench_dev_16"]["strict_k"],
        "mrmb_dev_18_strict": ev["mrmb_dev_18"]["strict_k"],
        "practice_dev_14_passed": ev["practice_dev_14"]["passed_k"],
        "practice_dev_14_valid_tool_rate": ev["practice_dev_14"]["valid_tool_rate"],
        "tb2_harbor_5_valid_tool_rate": ev["tb2_harbor_5"]["valid_tool_rate"],
        "tb2_harbor_5_passed": ev["tb2_harbor_5"]["passed_k"],
        "nl_custody_gate_v1_overall": ev["nl_custody_gate_v1"]["overall_k"],
        "nl_custody_gate_v1_false_admit": ev["nl_custody_gate_v1"]["false_admit"],
        "account_inky_dev_8_parsed": ev["account_inky_dev_8"]["parsed_k"],
        "account_inky_dev_8_full_close": ev["account_inky_dev_8"]["full_close_k"],
        "hs2_val_clear_64_both_order_k": hc["both_order_k"],
        "hs2_val_clear_64_abs_sticky_bias": abs(int(hc["sticky_a"]) - int(hc["sticky_b"])),
        "hs2_val_ties_64_abs_sticky_bias": abs(int(ht["sticky_a"]) - int(ht["sticky_b"])),
        "blimp_300": ev["blimp_300"]["k"],
        "cooldown_disjoint_200_bpb": ev["cooldown_disjoint_200_bpb"],
        "of10k_val_59_bpb": ev["of10k_val_59_bpb"],
        "lmcb_dev_16_exact_k": ev["lmcb_dev_16"]["exact_k"],
        "empty_think_diag_math_16": ev["empty_think_diag_math_16"]["k"],
        "empty_think_diag_stop_32": ev["empty_think_diag_stop_32"]["k"],
        "train_end_raw_ce_warning": (train_receipt or {}).get("end_raw_ce"),
    }


def _direction_hit(direction: str, actual: float, baseline: float | None) -> bool | None:
    if baseline is None:
        return None
    if direction == "up":
        return actual > baseline
    if direction == "down":
        return actual < baseline
    if direction == "hold_or_up":
        return actual >= baseline
    if direction == "up_or_hold":
        return actual >= baseline
    if direction == "down_or_hold":
        return actual <= baseline
    if direction == "hold_or_down":
        return actual <= baseline
    if direction == "hold":
        return True
    if direction == "non_collapsed_high_ce":
        return actual >= 1.15
    return None


def score_outcome(
    bank_path: pathlib.Path,
    eval_path: pathlib.Path,
    *,
    train_receipt_path: pathlib.Path | None = None,
    out_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    bank_raw = json.loads(bank_path.read_text(encoding="utf-8"))
    bank_sha = bank_raw.pop("prediction_sha256")
    if sha256_canonical(bank_raw) != bank_sha:
        raise ValueError("TAMPER DETECTED: prospective prediction_sha256 mismatch!")

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    tr = json.loads(train_receipt_path.read_text(encoding="utf-8")) if train_receipt_path and train_receipt_path.is_file() else None
    actuals = _extract_actuals(ev, tr)

    rows: dict[str, dict[str, Any]] = {}
    ci_hits = ci_tot = dir_hits = dir_tot = floor_breaches = 0
    for ep_name, fc in bank_raw["endpoint_forecasts"].items():
        act = actuals.get(ep_name)
        if act is None:
            rows[ep_name] = {"status": "missing_in_eval", "forecast": fc}
            continue
        in_ci = float(fc["ci80_lo"]) <= float(act) <= float(fc["ci80_hi"])
        ci_tot += 1
        ci_hits += int(in_ci)
        dh = _direction_hit(str(fc["expected_direction"]), float(act), fc["baseline_scale04_v2"])
        if dh is not None and fc["expected_direction"] in ("up", "down", "hold_or_up", "down_or_hold", "hold_or_down", "non_collapsed_high_ce"):
            dir_tot += 1
            dir_hits += int(dh)
        rf = fc.get("regression_floor")
        breach = False
        if rf is not None:
            if str(fc["scale"]) in ("count_lower_better", "abs_diff_lower_better", "bpb_lower_better"):
                breach = float(act) > float(rf)
            else:
                breach = float(act) < float(rf)
        floor_breaches += int(breach)
        rows[ep_name] = {
            "baseline_scale04_v2": fc["baseline_scale04_v2"],
            "point_estimate": fc["point_estimate"],
            "ci80": [fc["ci80_lo"], fc["ci80_hi"]],
            "actual": act,
            "signed_err_act_minus_pred": round(float(act) - float(fc["point_estimate"]), 5),
            "in_ci80": in_ci,
            "direction_hit": dh,
            "regression_floor": rf,
            "floor_breached": breach,
        }

    feedback: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.real_outcome_feedback.v1",
        "scored_utc": datetime.now(UTC).isoformat(),
        "outcome_provenance": "measured_gpu_outcome",
        "prediction_id": bank_raw["prediction_id"],
        "banked_prediction_sha256": bank_sha,
        "measured_adapter_sha256": ev.get("adapter_sha256", "unknown"),
        "summary": {
            "endpoints_scored": ci_tot,
            "ci80_coverage_rate": round(ci_hits / max(1, ci_tot), 4),
            "strict_direction_hit_rate": round(dir_hits / max(1, dir_tot), 4),
            "strict_direction_hits": [dir_hits, dir_tot],
            "regression_floor_breaches": floor_breaches,
            "promote_verdict": "CANDIDATE_PROMOTE" if floor_breaches == 0 else "HOLD_FLOOR_BREACH",
        },
        "per_endpoint": rows,
    }
    feedback["feedback_sha256"] = sha256_canonical(feedback)
    if out_path is not None:
        out_path.write_text(json.dumps(feedback, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    return feedback


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=pathlib.Path, required=True)
    ap.add_argument("--eval-json", type=pathlib.Path, required=True)
    ap.add_argument("--train-receipt", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    fb = score_outcome(args.bank, args.eval_json, train_receipt_path=args.train_receipt, out_path=args.out)
    print(json.dumps(fb["summary"], indent=2))


if __name__ == "__main__":
    main()
