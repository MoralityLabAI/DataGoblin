"""Unit tests for DG-GP-02 whole-stack vs. coda-only persona SFT verification & statistics."""

from __future__ import annotations

import pytest

from datagoblin.goblin_persona.coda_experiment import (
    ALEPH_CODA_BLOCKS,
    ALEPH_CORE_BLOCKS,
    ALEPH_SCHEDULE_R2,
    adjudicate_position_swapped_preferences,
    blinded_preference_schedule,
    compute_matched_lora_ranks,
    evaluate_dg_gp_02_decision,
    extract_gb5_episode_metrics,
    map_physical_to_visits,
    paired_binary_stats,
    paired_root_clustered_stats,
    score_exact_receipt_hash_copying,
    verify_prose_only_custody,
)


def test_map_physical_to_visits_proves_independent_coda() -> None:
    vmap = map_physical_to_visits(ALEPH_SCHEDULE_R2)
    assert len(vmap) == 24
    # Prelude: visit 0 -> block 0, non-recurrent
    assert vmap[0]["physical_block"] == 0
    assert vmap[0]["is_recurrent"] is False
    assert vmap[0]["role"] == "prelude_non_looped"
    # Core: visits 1..10 (pass 1) and 11..20 (pass 2) -> blocks 1..10, recurrent
    for i in range(1, 11):
        assert vmap[i]["physical_block"] == i
        assert vmap[i]["is_recurrent"] is True
        assert vmap[i]["role"] == "core_recurrent_pass1"
    for i in range(11, 21):
        assert vmap[i]["physical_block"] == i - 10
        assert vmap[i]["is_recurrent"] is True
        assert vmap[i]["role"] == "core_recurrent_pass2"
    # Coda: visits 21..23 -> blocks 11..13, non-recurrent and never executed earlier
    early_blocks = {row["physical_block"] for row in vmap[:21]}
    assert not (early_blocks & set(ALEPH_CODA_BLOCKS))
    for offset, blk in enumerate(ALEPH_CODA_BLOCKS):
        row = vmap[21 + offset]
        assert row["physical_block"] == blk
        assert row["is_recurrent"] is False
        assert row["visit_count_for_block"] == 1
        assert row["role"] == "coda_non_looped"
    assert set(ALEPH_CORE_BLOCKS) == set(range(1, 11))


def test_compute_matched_lora_ranks_matches_non_uniform_core_and_coda() -> None:
    spec = compute_matched_lora_ranks(whole_rank=12, alpha_mult=2.0)
    assert spec.whole_rank == 12
    assert spec.coda_rank == 58
    assert spec.whole_trainable_params == 7_673_856
    assert spec.coda_trainable_params == 7_661_568
    assert spec.param_gap_coda_minus_whole == -12_288
    assert abs(spec.param_gap_pct) < 0.2
    assert spec.coda_blocks == (11, 12, 13)


def test_verify_prose_only_custody_rejects_action_and_eval_overlap() -> None:
    prose = [
        {
            "record_id": "p1",
            "root_id": "r1",
            "pass_group": "prose",
            "lane": "ui_recap_paired",
            "mode": "plain",
            "prompt": "Plain Q1",
        },
        {
            "record_id": "p2",
            "root_id": "r1",
            "pass_group": "prose",
            "lane": "ui_recap_paired",
            "mode": "goblin",
            "prompt": "Goblin Q1",
        },
    ]
    eval_clean = {"frozen": [{"record_id": "e1", "root_id": "r99", "prompt": "Holdout Q"}]}
    res = verify_prose_only_custody(prose, eval_clean)
    assert res["custody_verified"] is True
    assert res["action_or_verdict_rows"] == 0

    with pytest.raises(ValueError, match="Non-prose"):
        verify_prose_only_custody(
            [
                *prose,
                {
                    "record_id": "a1",
                    "root_id": "r2",
                    "pass_group": "action",
                    "lane": "role_storyworld_action",
                    "prompt": "X",
                },
            ],
            eval_clean,
        )

    with pytest.raises(ValueError, match="Eval custody violation"):
        verify_prose_only_custody(prose, {"frozen": [{"record_id": "e1", "root_id": "r1", "prompt": "Different"}]})


def test_score_exact_receipt_hash_copying_catches_mutations() -> None:
    records = [
        {
            "record_id": "g1",
            "root_id": "exp1",
            "mode": "goblin",
            "fact_list": [{"predicate": "receipt_bound", "value": "6960c1c15884"}],
            "response": "Kept in the Ledger under receipt 6960c1c15884.",
        },
        {
            "record_id": "g2",
            "root_id": "exp2",
            "mode": "plain",
            "fact_list": [{"predicate": "receipt_bound", "value": "b4775747a6b2"}],
            "response": "Logged under receipt b4775747a6b9 instead.",
        },
    ]
    sc = score_exact_receipt_hash_copying(records)
    assert sc["rows_with_receipt_hash"] == 2
    assert sc["exact_copy_rows"] == 1
    assert sc["exact_hash_copy_rate"] == 0.5
    assert sc["rows_with_fabricated_or_mutated_hash"] == 1
    assert sc["rows"][1]["fabricated_hashes"] == ["b4775747a6b9"]


def test_extract_gb5_episode_metrics_computes_recovery_and_cost() -> None:
    pack = {
        "split": "public_test",
        "mode": "native_api",
        "roots_sha256": "abc123",
        "wall_s": 60.0,
        "rows": [
            {
                "root_id": "r1",
                "family": "f1",
                "task_success": True,
                "public_success": True,
                "replay_ok": True,
                "tool_calls": 4,
                "valid_tool_calls": 3,
                "total_tokens": 2000,
            },
            {
                "root_id": "r2",
                "family": "f2",
                "task_success": True,
                "public_success": True,
                "replay_ok": True,
                "tool_calls": 3,
                "valid_tool_calls": 3,
                "total_tokens": 1000,
            },
            {
                "root_id": "r3",
                "family": "f3",
                "task_success": False,
                "public_success": False,
                "replay_ok": True,
                "tool_calls": 5,
                "valid_tool_calls": 3,
                "total_tokens": 3000,
            },
        ],
    }
    m = extract_gb5_episode_metrics(pack)
    assert m["verified_success"] == 2
    assert m["episodes_with_failed_call"] == 2
    assert m["episodes_recovered_after_failure"] == 1
    assert m["failure_recovery_rate"] == 0.5
    assert m["tokens_per_verified_job"] == 3000.0
    assert m["wall_s_per_verified_job"] == 30.0
    assert m["replay_failures"] == 0


def test_paired_stats_and_position_swapped_preferences() -> None:
    a = {f"r{i}": (i < 27) for i in range(32)}
    b = {f"r{i}": (i < 27) for i in range(32)}
    st = paired_binary_stats(a, b, label_a="armA", label_b="coda")
    assert st["delta_b_minus_a"] == 0.0
    assert st["mcnemar_exact_p"] == 1.0
    # Bonett-Price conservative interval must NOT collapse to [0, 0] on n=32
    assert st["ci95_bonett_price"][0] < -0.05 < 0.05 < st["ci95_bonett_price"][1]

    sched = blinded_preference_schedule(["i1", "i2", "i3"], arm_left="whole_stack", arm_right="coda_only")
    assert len(sched) == 6
    # Construct judgments: i1 consistent coda win, i2 consistent whole win, i3 position-biased (always picks A -> TIE)
    judgments = []
    for entry in sched:
        item = entry["item_id"]
        if item == "i1":
            w = "A" if entry["response_a_arm"] == "coda_only" else "B"
        elif item == "i2":
            w = "A" if entry["response_a_arm"] == "whole_stack" else "B"
        else:
            w = "A"  # pure position bias
        judgments.append({**entry, "root_id": item, "winner": w})
    adj = adjudicate_position_swapped_preferences(judgments, arm_a="whole_stack", arm_b="coda_only")
    assert adj["strict_wins_b"] == 1
    assert adj["strict_wins_a"] == 1
    assert adj["strict_ties"] == 1
    assert adj["position_inconsistent_pairs"] == 1
    assert adj["delta_pref_b_minus_a_ties_split"] == 0.0

    rc = paired_root_clustered_stats({f"r{i}": [0.0, 0.0] for i in range(32)})
    assert rc["mean_delta_b_minus_a"] == 0.0
    assert rc["ci95_conservative_primary"][0] < -0.05


def test_evaluate_dg_gp_02_decision_rule() -> None:
    adv = evaluate_dg_gp_02_decision(
        voice_delta=0.01,
        voice_ci95=(-0.03, 0.05),
        gb5_delta=0.0,
        gb5_ci95=(-0.04, 0.04),
        new_critical_tool_policy_failures=0,
    )
    assert adv["verdict"] == "ADVANCE_CODA_ONLY_BETA_CANDIDATE"
    assert adv["alpha_promotion_authorized"] is False
    assert adv["merge_authorized"] is False

    inc = evaluate_dg_gp_02_decision(
        voice_delta=0.0,
        voice_ci95=(-0.08, 0.08),
        gb5_delta=0.0,
        gb5_ci95=(-0.077, 0.077),
        new_critical_tool_policy_failures=0,
    )
    assert inc["verdict"] == "INCONCLUSIVE"

    rej_crit = evaluate_dg_gp_02_decision(
        voice_delta=0.02,
        voice_ci95=(-0.01, 0.05),
        gb5_delta=0.02,
        gb5_ci95=(-0.01, 0.05),
        new_critical_tool_policy_failures=1,
    )
    assert rej_crit["verdict"] == "DO_NOT_ADVANCE"

    rej_drop = evaluate_dg_gp_02_decision(
        voice_delta=-0.12,
        voice_ci95=(-0.18, -0.06),
        gb5_delta=0.0,
        gb5_ci95=(-0.04, 0.04),
        new_critical_tool_policy_failures=0,
    )
    assert rej_drop["verdict"] == "DO_NOT_ADVANCE"
