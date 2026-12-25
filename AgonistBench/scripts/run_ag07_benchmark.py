"""AGONIST-07 CPU-only benchmark runner, schema exporter, and unified receipt generator.

Dry-run only: ZERO GPU/NPU jobs launched, ZERO running processes touched, ZERO paid API calls,
ZERO edits to historical receipts (`AGONIST-04`, `AGONIST-05`, `AGONIST-06`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag07_evalmath import run_ag07_scheduling_controls  # noqa: E402
from agonist_bench.ag07_schema import (  # noqa: E402
    AG07_PIN_REFS,
    AG07_UNIFIED_RECEIPT_SCHEMA,
    build_ag07_validation_preregistration,
    export_ag07_json_schemas,
)
from agonist_bench.ag07_vramorama_adapter import RESOURCE_POOLS, build_vramorama_run_command  # noqa: E402
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402


def build_ag07_unified_receipt() -> dict[str, Any]:
    """Build the content-hashed AGONIST-07 VRAMorama execution-environment receipt on CPU."""
    ctrl_res = run_ag07_scheduling_controls()
    cmd_preview = build_vramorama_run_command(
        owner="bard_ag07_preview",
        pool="gpu",
        vram_mib=6144,
        command=["python", "-u", "worker.py"],
        guard_power_secs=60,
        restart_n=3,
    )
    body: dict[str, Any] = {
        "schema": AG07_UNIFIED_RECEIPT_SCHEMA,
        "pins": dict(AG07_PIN_REFS),
        "resource_pools": list(RESOURCE_POOLS),
        "utilization_is_reward_axis": False,
        "composite_leaderboard_present": False,
        "live_gpu_jobs_launched": 0,
        "paid_api_calls": 0,
        "training_launched": False,
        "historical_receipts_modified": False,
        "vramorama_run_command_preview": cmd_preview,
        "portfolio_comparison": ctrl_res["portfolio_comparison"],
        "controls": ctrl_res["controls"],
        "exact_witnesses": ctrl_res["exact_witnesses"],
        "controls_sha256": ctrl_res["controls_sha256"],
        "all_passed": ctrl_res["all_passed"],
    }
    body["receipt_sha256"] = sha256_canonical(body)
    return body


def main() -> int:
    schemas_dir = BENCH_ROOT / "schemas"
    reports_dir = BENCH_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    schema_paths = export_ag07_json_schemas(schemas_dir)
    receipt = build_ag07_unified_receipt()
    prereg = build_ag07_validation_preregistration()

    receipt_path = reports_dir / "ag07_unified_receipt.json"
    prereg_path = reports_dir / "ag07_validation_preregistration.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    bard = receipt["portfolio_comparison"]["bard_value_per_mh"]
    naive = receipt["portfolio_comparison"]["naive_utilization_filler"]
    print(f"schemas: {[str(p.relative_to(BENCH_ROOT)) for p in schema_paths]}")
    print(f"receipt: {receipt_path.relative_to(BENCH_ROOT)} sha256={receipt['receipt_sha256']}")
    print(f"prereg:  {prereg_path.relative_to(BENCH_ROOT)} sha256={prereg['prereg_sha256']}")
    print(f"all_passed: {receipt['all_passed']}")
    print(
        f"bard: val={bard['total_verified_value']} val/mh={bard['verified_value_per_machine_hour']} "
        f"idle={bard['idle_pct']}%"
    )
    print(
        f"naive: val={naive['total_verified_value']} val/mh={naive['verified_value_per_machine_hour']} "
        f"wasted_mh={naive['wasted_machine_hours']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
