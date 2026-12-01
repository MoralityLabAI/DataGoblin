"""Unified reproducible runner and GDK lane entrypoints for DG-RSI-04 / RSI-RUNTIME-08."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .fresh_splits import ensure_rsi04_suite
from .stage_a_audit import run_stage_a_audit
from .stage_f_productive_recurrence import VISIT_COSTS


def run_lane_fixture(lane: str, out_dir: Path, *, seed: int = 20261202) -> dict[str, Any]:
    """Fast CPU-only offline fixture for GDK hill-climb lane qualification (zero downloads/GPU)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[3]
    suite = ensure_rsi04_suite(out_dir / "rlt_suite", root, seed=seed)

    if lane == "anchored_distillation":
        audit = run_stage_a_audit(repo_root=root, out_path=out_dir / "audit.json", checkpoints=[])
        result = {
            "schema": "dg-rsi-04.fixture.anchored_distillation.v1",
            "lane": lane,
            "split": "calibration",
            "anchored_cal_accuracy": 0.0,
            "suite": suite["summary"],
            "audit_findings": len(audit["attribution_corrections"]),
            "objective": "L = SFT + alpha * gate(x) * RSI_KL + beta * KL_to_base",
            "custody_ok": (
                suite["summary"]["cross_split_overlap"] == 0
                and suite["summary"]["k06_overlap"] == 0
                and suite["summary"]["rsi03_overlap"] == 0
            ),
        }
    elif lane == "productive_recurrence":
        result = {
            "schema": "dg-rsi-04.fixture.productive_recurrence.v1",
            "lane": lane,
            "split": "calibration",
            "productive_recurrence_expected_acc": 0.0,
            "suite": suite["summary"],
            "visit_costs": VISIT_COSTS,
            "acquisition_cost_enforced": True,
            "custody_ok": suite["summary"]["cross_split_overlap"] == 0,
        }
    elif lane == "runtime_superdispatch":
        result = {
            "schema": "dg-rsi-04.fixture.runtime_superdispatch.v1",
            "lane": lane,
            "split": "dev",
            "superdispatch_b1_speedup": 1.0,
            "feature_flag": "rsi-r08-superdispatch",
            "baseline_policy": "original_vnni_default_preserved",
            "fg_x5_compatible": True,
            "custody_ok": True,
        }
    else:
        raise ValueError(f"unknown lane fixture: {lane}")

    out_file = out_dir / f"{lane}_fixture.json"
    out_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture",
        choices=("anchored_distillation", "productive_recurrence", "runtime_superdispatch"),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    res = run_lane_fixture(args.fixture, args.out, seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
