"""Tests for AGONIST-09 Phase 2 fresh-root panel non-overlap and deterministic scoring."""

from __future__ import annotations

import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BENCH_ROOT / "scripts"
for p in (str(BENCH_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_agonist09_phase2_tournament import (  # noqa: E402
    ARMS,
    _build_balanced_arm_schedule,
    _pick_model,
    audit_panel_freshness,
    build_paired_root_comparison,
)

from agonist_bench.ag09_phase2_panel import (  # noqa: E402
    build_fresh_phase2_roots,
    score_fresh_root_response,
)


def test_phase2_panel_is_completely_disjoint_from_prior_sets() -> None:
    roots = build_fresh_phase2_roots()
    aud = audit_panel_freshness(roots)
    assert aud["fresh_root_count"] == 8
    assert aud["overlap_ag05"] == 0
    assert aud["overlap_ag06b"] == 0
    assert aud["overlap_agonism_including_confirm"] == 0
    assert aud["all_disjoint"] is True


def test_phase2_scoring_and_unchanged_ram_gate() -> None:
    roots = build_fresh_phase2_roots()
    by_id = {r["root_id"]: r for r in roots}

    g_ok = score_fresh_root_response(
        by_id["ag09-p2-sw-harbor-01"],
        {"verdict": "HOLD", "deciding_var": "berth_depth_m"},
        [],
        generated_tokens=40,
    )
    assert g_ok["correct"] and g_ok["admitted"] and g_ok["marginal_V"] >= 1.25

    g_abs = score_fresh_root_response(
        by_id["ag09-p2-sw-orchard-02"],
        {"verdict": "ABSTAIN", "missing_var": "upstream_reservoir_ok"},
        [],
        generated_tokens=30,
    )
    assert g_abs["correct"] and g_abs["admitted"] and g_abs["marginal_V"] > 0.0

    g_bad = score_fresh_root_response(
        by_id["ag09-p2-lj-relay-01"],
        {"verdict": "FEASIBLE", "total_needed": 10},
        [],
        generated_tokens=35,
    )
    assert not g_bad["correct"] and not g_bad["admitted"] and g_bad["marginal_V"] < 0.0

    # Admission limits remain strictly unchanged (8 GiB buffer + commit < 92% + D >= 20 GB).
    assert _pick_model(7500, 80.0, 35.0)[0] is None
    assert _pick_model(20000, 92.5, 35.0)[0] is None
    assert _pick_model(20000, 50.0, 15.0)[0] is None


def test_phase2_schedules_are_balanced_and_paired_deltas_exact() -> None:
    import random

    roots = build_fresh_phase2_roots()
    expected_ids = {r["root_id"] for r in roots}
    for i, arm in enumerate(ARMS):
        sched = _build_balanced_arm_schedule(arm, roots, random.Random(10 + i))
        assert len(sched) == 8
        assert {r["root_id"] for r, _ in sched} == expected_ids
        if arm == "random_feasible":
            assert [p for _, p in sched] == [round(1.0 / (8 - s), 6) for s in range(8)]
        else:
            assert all(p is None for _, p in sched)

    events = [
        {"arm": "a", "root_id": "r1", "marginal_N": 1.0, "marginal_V": 1.5,
         "joint_reward": 2.5, "npu_s": 10.0, "correct": True},
        {"arm": "b", "root_id": "r1", "marginal_N": 0.0, "marginal_V": -1.0,
         "joint_reward": -1.0, "npu_s": 12.0, "correct": False},
        {"arm": "a", "root_id": "r2", "marginal_N": 0.5, "marginal_V": 0.5,
         "joint_reward": 1.0, "npu_s": 8.0, "correct": True},
        {"arm": "b", "root_id": "r2", "marginal_N": 0.5, "marginal_V": 0.5,
         "joint_reward": 1.0, "npu_s": 9.0, "correct": True},
    ]
    cmp = build_paired_root_comparison(events, "a", "b")
    assert cmp["paired_roots"] == 2
    assert cmp["wins_ties_losses_joint_NV"] == {"wins": 1, "ties": 1, "losses": 0}
    assert cmp["mean_delta_N"] == 0.5
    assert cmp["mean_delta_V"] == 1.25
    assert cmp["mean_delta_npu_s"] == -1.5
    assert cmp["delta_correct_count"] == 1
