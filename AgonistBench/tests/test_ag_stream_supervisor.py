"""Unit tests for AGONIST-08 streaming supervisor NPU RAM budget & Inky JSON parsing."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ag_stream_supervisor as sup  # noqa: E402


def test_npu_ram_budget_reserves_8gb_os_buffer_and_filters_models() -> None:
    digest = {
        "npu_os_buffer_mib": 8192,
        "npu_runtime_overhead_factor": 2.0,
        "local_npu_models": [
            {"name": "basil-1b-npu", "disk_gib": 0.67, "role": "controller"},
            {"name": "dory-1.0-4b-npu", "disk_gib": 2.47, "role": "teacher"},
            {"name": "qwen3-embedding-8b-npu", "disk_gib": 4.67, "role": "embed"},
        ],
    }
    # 16.5 GiB free - 8 GiB buffer = 8.5 GiB NPU budget.
    res = sup.compute_npu_ram_budget({"ram_free_mib": 16896}, digest)
    assert res["os_buffer_mib"] == 8192
    assert res["npu_ram_budget_mib"] == 8704
    assert res["npu_ram_budget_gib"] == 8.5
    fitting_names = [m["name"] for m in res["fitting_npu_models"]]
    over_names = [m["name"] for m in res["over_budget_npu_models"]]
    assert fitting_names == ["basil-1b-npu", "dory-1.0-4b-npu"]
    assert over_names == ["qwen3-embedding-8b-npu"]
    assert "--enforce-ram 8G" in res["vramorama_npu_guard_hint"]


def test_npu_ram_budget_handles_low_or_missing_ram_safely() -> None:
    digest = {
        "npu_os_buffer_mib": 8192,
        "npu_runtime_overhead_factor": 2.0,
        "local_npu_models": [{"name": "basil-1b-npu", "disk_gib": 0.67}],
    }
    low = sup.compute_npu_ram_budget({"ram_free_mib": 4096}, digest)
    assert low["npu_ram_budget_mib"] == 0
    assert low["fitting_npu_models"] == []
    assert len(low["over_budget_npu_models"]) == 1
    assert low["vramorama_npu_guard_hint"] is None

    miss = sup.compute_npu_ram_budget({"ram_free_mib": None}, digest)
    assert miss["npu_ram_budget_mib"] is None
    assert miss["fitting_npu_models"] == []
    assert miss["vramorama_npu_guard_hint"] is None


def test_parse_inky_json_handles_raw_fenced_and_invalid() -> None:
    obj, ok = sup.parse_inky_json('{"decision":"DISPATCH","abstention_or_alert":null}')
    assert ok and obj == {"decision": "DISPATCH", "abstention_or_alert": None}

    fenced, ok2 = sup.parse_inky_json('<think>plan</think>\n```json\n{"decision":"IDLE"}\n```')
    assert ok2 and fenced == {"decision": "IDLE"}

    bad, ok3 = sup.parse_inky_json("not valid json")
    assert not ok3 and bad is None


def test_pause_resume_inky_instruction_toggle() -> None:
    assert sup._update_inky_pause([{"instruction": {"target": "inky_director", "action": "pause_inky"}}], False)
    assert not sup._update_inky_pause([{"instruction": {"target": "all", "action": "resume_inky"}}], True)
    assert sup._update_inky_pause([{"instruction": {"target": "other", "action": "resume_inky"}}], True)
