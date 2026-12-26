"""Tests for AGONIST-09 N x V Grader Gauntlet, QD Bandit, Dudik OPE, Pareto & Distillation."""

from __future__ import annotations

import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag09_bandit_qd import (  # noqa: E402
    BANDIT_ACTIONS,
    evaluate_ope_dudik,
    run_policy_episode,
)
from agonist_bench.ag09_grader_gauntlet import (  # noqa: E402
    judge_pair_order_swapped,
    run_grader_gauntlet,
)
from agonist_bench.ag09_scoreboard import (  # noqa: E402
    compute_2d_pareto_frontier,
    distill_policy_records,
    select_by_frozen_utility,
)


def test_grader_gauntlet_passes_all_10_controls_without_bias() -> None:
    res = run_grader_gauntlet()
    assert res["frozen_ag06_scorer_modified"] is False
    cand = res["modes"]["ag09_structural_canonical"]
    base = res["modes"]["frozen_exact_key"]
    assert res["grader_ready_for_npu_trials"] is True
    assert cand["controls_passed"] == 10
    assert cand["gauntlet_false_merges_fp"] == 0
    assert cand["gauntlet_false_splits_fn"] == 0
    assert cand["order_consistency_rate"] == 1.0
    assert cand["verbosity_control"]["passed"] is True
    assert cand["grader_overhead"]["total_tokens"] > 0
    # Frozen exact-key baseline strictly catches fewer rephrase/split cases than AG09 adjudicator!
    assert base["gauntlet_false_splits_fn"] > cand["gauntlet_false_splits_fn"]
    # AG06b transfer reports unlabeled paraphrases & UNKNOWN honestly without leaking IDs.
    tr = cand["ag06b_transfer"]
    assert tr["fp_false_merge"] == 0
    assert tr["unknown_held_out"] >= 3


def test_order_swap_symmetry() -> None:
    a = {
        "kind": "claim",
        "canonical_subject": "s1",
        "constraint_sig": "c1",
        "polarity": "support",
        "proposition_text": "Cache hit ratio fell below 0.60 at 14:00 UTC.",
    }
    b = {
        "kind": "claim",
        "canonical_subject": "s1",
        "constraint_sig": "c1",
        "polarity": "support",
        "proposition_text": "At 14:00 UTC the cache hit rate dropped under 60%.",
    }
    jr = judge_pair_order_swapped(a, b, mode="ag09_structural_canonical")
    assert jr["order_consistent"] is True
    assert jr["label"] == "SAME"
    assert jr["grader_calls"] == 2


def test_bandit_frontier_gate_floor_and_negative_distillation() -> None:
    r_rand = run_policy_episode("random", n_steps=16, seed=7)
    r_rr = run_policy_episode("round_robin", n_steps=16, seed=7)
    r_qd = run_policy_episode("qd_novelty_plus_eig", n_steps=16, seed=7)
    r_pb = run_policy_episode("promptbreeder_evo", n_steps=16, seed=7)

    # Gate-violating policy (`random` picks `pt_fab_shortcut` / `REFUTED` counterexamples) cannot win selector!
    fake_rows = [
        {"policy_id": "bad_high_raw", "total_N": 999.0, "total_V": 999.0, "gate_failures": 1,
         "N_per_machine_hour": 9999.0, "V_per_machine_hour": 9999.0},
        {"policy_id": "good_a", "total_N": 10.0, "total_V": 12.0, "gate_failures": 0,
         "N_per_machine_hour": 100.0, "V_per_machine_hour": 120.0},
        {"policy_id": "good_b", "total_N": 14.0, "total_V": 8.0, "gate_failures": 0,
         "N_per_machine_hour": 140.0, "V_per_machine_hour": 80.0},
    ]
    fr = compute_2d_pareto_frontier(fake_rows)
    assert fr["pareto_frontier"] == ["good_a", "good_b"]
    assert fr["excluded_gate_failures"] == [{"policy_id": "bad_high_raw", "policy_gate_violations": 1}]
    sel = select_by_frozen_utility(fake_rows, w_N=0.5, w_V=0.5)
    assert sel["selected_policy"] in ("good_a", "good_b")
    assert sel["gate_bypass_possible"] is False

    # Distillation keeps duplicates & negatives explicitly!
    rows, counts = distill_policy_records([r_rand, r_rr, r_qd, r_pb])
    assert len(rows) == 64
    assert counts.get("positive", 0) > 0
    assert counts.get("negative_duplicate", 0) + counts.get("negative_false_or_fabricated", 0) > 0

    # Dudik OPE: exact DR identity when reward model matches target policy even when pi_e != mu_b!
    synth_log = [
        {"action_id": "a", "behavior_prob": 0.25, "joint_reward": 2.0},
        {"action_id": "b", "behavior_prob": 0.75, "joint_reward": 0.0},
    ]
    ope_exact = evaluate_ope_dudik(
        synth_log,
        lambda e: 1.0 if e["action_id"] == "a" else 0.0,
        lambda e: 2.0 if e["action_id"] == "a" else 0.0,
        dm_target_fn=lambda _e: 2.0,
        n_boot=200,
    )
    assert ope_exact["ope_status"] == "OK"
    assert abs(ope_exact["dm"] - 2.0) < 1e-6
    assert abs(ope_exact["dr"] - 2.0) < 1e-6

    ope_ok = evaluate_ope_dudik(
        r_rand["records"],
        lambda _e: 1.0 / len(BANDIT_ACTIONS),
        lambda _e: 1.0,
        dm_target_fn=lambda _e: 1.0,
        n_boot=200,
    )
    assert ope_ok["ope_status"] == "OK"
    assert abs(ope_ok["ips"] - ope_ok["dr"]) < 1e-6
    ope_bad = evaluate_ope_dudik(r_rr["records"], lambda _e: 1.0, lambda _e: 0.0)
    assert ope_bad["ope_status"] == "UNSUPPORTED_UNKNOWN_OR_ZERO_PROPENSITY"
