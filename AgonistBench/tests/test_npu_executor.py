"""Unit tests for RAM-guarded XDNA2 NPU executor admission & deterministic scorers."""

from __future__ import annotations

import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.npu_executor import (  # noqa: E402
    _build_lane_task,
    can_execute_npu,
    extract_json_obj,
    score_ag06b_candidate,
    score_probe_candidate,
)


def _inky_dispatch(model: str = "dory-1.0-4b-npu", lane: str = "storyworld_rollouts", fits: bool = True) -> dict:
    return {
        "decision": "DISPATCH",
        "npu_recommendation": {"model": model, "work_lane": lane, "fits_budget": fits},
    }


def test_can_execute_npu_enforces_all_safety_gates(tmp_path: Path) -> None:
    (tmp_path / "dory-1.0-4b-npu").mkdir()
    (tmp_path / "basil-1b-npu").mkdir()

    ok, why, plan = can_execute_npu(
        _inky_dispatch(),
        ram_free_mib=16384,
        commit_pct=55.0,
        disk_d_free_gb=40.0,
        npu_busy=False,
        models_dir=tmp_path,
    )
    assert ok and why == "ok"
    assert plan["cli_model"] == "dory"
    assert plan["budget_gib"] == 8.0
    assert plan["enforce_ram_gib"] > plan["est_ram_gib"]

    # Rejects when live RAM budget is below 2x overhead even if Inky said fits_budget=True!
    ok_low, why_low, _ = can_execute_npu(
        _inky_dispatch(model="dory-1.0-4b-npu", fits=True),
        ram_free_mib=11 * 1024,  # 3 GiB budget < 4.94 GiB est
        commit_pct=60.0,
        disk_d_free_gb=40.0,
        npu_busy=False,
        models_dir=tmp_path,
    )
    assert not ok_low and "live_ram_budget_exceeded" in why_low

    # Smaller basil-1b-npu fits inside the same 3 GiB budget!
    ok_small, _, small_plan = can_execute_npu(
        _inky_dispatch(model="basil-1b-npu", lane="post_train_judgments", fits=True),
        ram_free_mib=11 * 1024,
        commit_pct=60.0,
        disk_d_free_gb=40.0,
        npu_busy=False,
        models_dir=tmp_path,
    )
    assert ok_small and small_plan["cli_model"] == "basil"

    # Blocks un-allowlisted model, high commit, low disk D:, busy NPU, IDLE decision.
    assert not can_execute_npu(
        _inky_dispatch(model="unknown-99b-npu"),
        ram_free_mib=32768,
        commit_pct=40.0,
        disk_d_free_gb=40.0,
        npu_busy=False,
        models_dir=tmp_path,
    )[0]
    assert not can_execute_npu(
        _inky_dispatch(),
        ram_free_mib=32768,
        commit_pct=92.5,
        disk_d_free_gb=40.0,
        npu_busy=False,
        models_dir=tmp_path,
    )[0]
    assert not can_execute_npu(
        _inky_dispatch(),
        ram_free_mib=32768,
        commit_pct=40.0,
        disk_d_free_gb=12.0,
        npu_busy=False,
        models_dir=tmp_path,
    )[0]
    assert not can_execute_npu(
        _inky_dispatch(),
        ram_free_mib=32768,
        commit_pct=40.0,
        disk_d_free_gb=40.0,
        npu_busy=True,
        models_dir=tmp_path,
    )[0]
    assert not can_execute_npu(
        {"decision": "IDLE"},
        ram_free_mib=32768,
        commit_pct=40.0,
        disk_d_free_gb=40.0,
        npu_busy=False,
        models_dir=tmp_path,
    )[0]


def test_lane_tasks_keep_confirm_sealed_and_hide_gold_labels() -> None:
    sw = _build_lane_task("storyworld_rollouts", 0, None)
    assert sw["split"] in ("train", "dev")
    mas = _build_lane_task("mas_games_rollouts", 0, None)
    assert mas["split"] in ("train", "dev")
    adj = _build_lane_task("ag06b_paraphrase_adjudication", 0, None)
    assert "adjudicator_label" not in adj["user_prompt"]
    assert adj["gold_label"] in ("SAME", "DIFFERENT", "UNKNOWN")


def test_extract_json_and_deterministic_scorers() -> None:
    obj, ok = extract_json_obj('<think>hmm</think>\n```json\n{"label":"UNKNOWN","rationale":"ambig"}\n```')
    assert ok and obj is not None
    sc = score_ag06b_candidate(obj, "UNKNOWN")
    assert sc["valid"] and sc["exact_match"] and sc["abstention_preserved"] and sc["advisory_candidate_only"]

    pr_ok = score_probe_candidate({"decision": "SELECT_PROBES", "selected_probe_ids": ["p1"]}, ("p1",), {"p1", "p2"})
    assert pr_ok["valid"] and pr_ok["exact_match"]
    pr_bad = score_probe_candidate({"decision": "SELECT_PROBES", "selected_probe_ids": ["p9"]}, ("p1",), {"p1", "p2"})
    assert not pr_bad["valid"] and "unknown_probe_id" in pr_bad["reasons"]


def test_env_os_buffer_gib_override(monkeypatch) -> None:
    from agonist_bench.npu_executor import _env_os_buffer_mib

    monkeypatch.delenv("AGONIST_OS_BUFFER_MIB", raising=False)
    monkeypatch.setenv("AGONIST_OS_BUFFER_GIB", "6")
    assert _env_os_buffer_mib(8192) == 6144
    monkeypatch.delenv("AGONIST_OS_BUFFER_GIB", raising=False)
    monkeypatch.setenv("AGONIST_OS_BUFFER_MIB", "6144")
    assert _env_os_buffer_mib(8192) == 6144
