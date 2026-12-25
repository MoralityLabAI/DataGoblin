"""Comprehensive tests for AGONIST-07 VRAMorama execution adapter, scheduler, and machine-hour contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from agonist_bench.ag07_evalmath import (
    _healthy_snapshot,
    run_ag07_scheduling_controls,
    verify_ag07_exact_witnesses,
)
from agonist_bench.ag07_scheduler import BardJob, check_job_admission, select_next_jobs
from agonist_bench.ag07_schema import (
    AG07_EXECUTION_SCHEMA,
    AG07_UNIFIED_RECEIPT_SCHEMA,
    AG07_VALIDATION_PREREG_SCHEMA,
    build_ag07_validation_preregistration,
    export_ag07_json_schemas,
)
from agonist_bench.ag07_vramorama_adapter import (
    build_vramorama_run_command,
    collect_vramorama_read_only,
    parse_vramorama_leases_json,
    parse_vramorama_power_json,
)
from agonist_bench.arch03_schemas import sha256_canonical

BENCH_ROOT = Path(__file__).resolve().parents[1]


def test_parse_real_vramorama_power_and_leases_schemas() -> None:
    power_raw = {
        "name": "NVIDIA GeForce RTX 5080 Laptop GPU",
        "draw_w": 15.0,
        "enforced_limit_w": 15.0,
        "default_limit_w": 80.0,
        "util_pct": 12,
        "capped": True,
        "clock_events": ["sw_power_cap", "hw_thermal_slowdown"],
        "read_at": 1798033987.0,
    }
    parsed_p = parse_vramorama_power_json(power_raw)
    assert parsed_p["power_capped"] is True
    assert parsed_p["enforced_limit_w"] == 15.0
    assert "hw_thermal_slowdown" in parsed_p["clock_events"]

    leases_raw = {
        "adapter": "NVIDIA GeForce RTX 5080 Laptop GPU",
        "total_mib": 16003,
        "used_mib": 6158,
        "reserved_mib": 2048,
        "headroom_mib": 512,
        "available_mib": 7285,
        "unleased_mib": 4096,
        "spilled": [{"pid": 1234, "mib": 256}],
        "power": power_raw,
        "leases": [{"id": "l1"}],
    }
    parsed_l = parse_vramorama_leases_json(leases_raw)
    assert parsed_l["vram_total_mib"] == 16003
    assert parsed_l["spill_mib"] == 256
    assert parsed_l["lease_count"] == 1
    assert parsed_l["power"]["power_capped"] is True


def test_timeout_or_missing_vramorama_becomes_unknown_error() -> None:
    import subprocess

    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="vramorama", timeout=5.0)):
        res = collect_vramorama_read_only(timeout_s=5.0)
    assert res["power"] is None
    assert res["leases"] is None
    assert "power:TimeoutExpired" in res["errors"]
    assert "leases:TimeoutExpired" in res["errors"]


def test_build_vramorama_run_command_dry_run_and_validation() -> None:
    cmd = build_vramorama_run_command(
        owner="bard_eval",
        pool="gpu",
        vram_mib=6144,
        command=["python", "worker.py"],
        guard_power_secs=60,
        restart_n=3,
        pending_secs=3600,
    )
    assert cmd[:4] == ["vramorama", "run", "--vram", "6144M"]
    assert "--max-commit" in cmd and "92" in cmd
    assert "--guard-power" in cmd and "60" in cmd
    assert "--pending-secs" in cmd and "3600" in cmd
    assert cmd[-3:] == ["--", "python", "worker.py"]

    with pytest.raises(ValueError, match="GPU pool only"):
        build_vramorama_run_command(owner="x", pool="npu", vram_mib=1024, command=["python"])


def test_unknown_telemetry_blocks_admission_instead_of_assuming_safe() -> None:
    snap = _healthy_snapshot(gpu_temp_c=None, disk_free_gb=None, ram_free_mib=None, commit_pct=None)
    job = BardJob(
        job_id="j_gpu",
        root_id="r1",
        project_id="p1",
        pool="gpu",
        priority_tier="background_bard",
        cpu_cores=1.0,
        ram_mib=1024,
        vram_mib=1024,
        disk_write_gb=1.0,
        estimated_runtime_s=300.0,
        deadline_s=1000.0,
        expected_verified_value=2.0,
        realized_verified_value=2.0,
        equivalence_class_id="eq:new_1",
    )
    blockers = check_job_admission(job, snap, banked_equivalence_classes=set(), now_s=0.0)
    assert "disk_free_unknown" in blockers
    assert "ram_free_unknown" in blockers
    assert "commit_pct_unknown" in blockers
    assert "gpu_temp_unknown" in blockers

    dec = select_next_jobs([job], snap, banked_equivalence_classes=set(), now_s=0.0)
    assert dec["decision"] == "IDLE"


def test_all_six_scheduling_controls_and_exact_witnesses() -> None:
    res = run_ag07_scheduling_controls()
    assert res["all_passed"] is True
    assert res["composite_leaderboard_present"] is False
    assert res["utilization_is_reward_axis"] is False
    assert len(res["controls"]) == 6
    for name, c in res["controls"].items():
        assert c["passed"] is True, f"control {name} failed"

    w = verify_ag07_exact_witnesses()
    assert w["all_exact_witnesses_verified"] is True


def test_schema_prereg_and_historical_receipt_immutability(tmp_path: Path) -> None:
    paths = export_ag07_json_schemas(tmp_path)
    schema = json.loads(paths[0].read_text(encoding="utf-8"))
    assert schema["$id"] == AG07_EXECUTION_SCHEMA
    assert schema["properties"]["utilization_is_reward_axis"] == {"const": False}
    assert schema["properties"]["composite_leaderboard_present"] == {"const": False}
    assert schema["properties"]["live_gpu_jobs_launched"] == {"const": 0}

    prereg = build_ag07_validation_preregistration()
    assert prereg["schema"] == AG07_VALIDATION_PREREG_SCHEMA
    assert prereg["status"] == "PREREGISTERED_NOT_LAUNCHED"
    assert prereg["live_gpu_jobs_launched"] == 0
    assert len(prereg["release_gates"]) == 6

    reports_dir = BENCH_ROOT / "reports"
    ag06_before = sha256_canonical(json.loads((reports_dir / "ag06_unified_receipt.json").read_text(encoding="utf-8")))
    ag05_before = sha256_canonical(json.loads((reports_dir / "ag05_unified_receipt.json").read_text(encoding="utf-8")))
    ag04_before = sha256_canonical(
        json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    )

    scripts_dir = str(BENCH_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_ag07_benchmark

    rec = run_ag07_benchmark.build_ag07_unified_receipt()
    assert rec["schema"] == AG07_UNIFIED_RECEIPT_SCHEMA
    assert rec["all_passed"] is True
    assert rec["live_gpu_jobs_launched"] == 0
    assert rec["paid_api_calls"] == 0
    assert rec["training_launched"] is False
    assert rec["historical_receipts_modified"] is False
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert rec["receipt_sha256"] == sha256_canonical(body)

    assert ag06_before == sha256_canonical(
        json.loads((reports_dir / "ag06_unified_receipt.json").read_text(encoding="utf-8"))
    )
    assert ag05_before == sha256_canonical(
        json.loads((reports_dir / "ag05_unified_receipt.json").read_text(encoding="utf-8"))
    )
    assert ag04_before == sha256_canonical(
        json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    )
