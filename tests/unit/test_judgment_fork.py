"""Unit tests for DG-JUDGMENT-01 3-arm checkpoint fork custody auditor and decision evaluator."""

from __future__ import annotations

from datagoblin.curation_bench import (
    ForkArmManifest,
    JudgmentEvalItem,
    JudgmentPrediction,
    TraceSourceRecord,
    audit_fork_experiment,
    compare_three_arms,
)

PARENT_SHA = "7a9dd2e680abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
BASE_TOPICS = {"ml_systems": 0.4, "math_formal": 0.3, "swe_agents": 0.3}


def _clean_arms() -> list[ForkArmManifest]:
    arm_a = ForkArmManifest(
        arm_id="generic_research_prose",
        parent_checkpoint_sha256=PARENT_SHA,
        optimizer_family="prime_v012_muon",
        lr_schedule_id="const_2.5e-4_200m",
        batch_positions=262144,
        seed_schedule_id="seed_20261218",
        sources=(
            TraceSourceRecord(
                source_id="arxiv_public_prose",
                researcher_id=None,
                problem_lineage_ids=("prob_a1", "prob_a2"),
                tokens=20_000_000,
                topic_shares=BASE_TOPICS,
                rights_status="permissive_license_verified",
            ),
        ),
    )
    arm_b = ForkArmManifest(
        arm_id="single_researcher_traces",
        parent_checkpoint_sha256=PARENT_SHA,
        optimizer_family="prime_v012_muon",
        lr_schedule_id="const_2.5e-4_200m",
        batch_positions=262144,
        seed_schedule_id="seed_20261218",
        sources=(
            TraceSourceRecord(
                source_id="res1_traces",
                researcher_id="res_01",
                problem_lineage_ids=("prob_b1", "prob_b2"),
                tokens=20_000_000,
                topic_shares=BASE_TOPICS,
                rights_status="consented_first_party",
            ),
        ),
    )
    arm_c = ForkArmManifest(
        arm_id="multi_researcher_traces",
        parent_checkpoint_sha256=PARENT_SHA,
        optimizer_family="prime_v012_muon",
        lr_schedule_id="const_2.5e-4_200m",
        batch_positions=262144,
        seed_schedule_id="seed_20261218",
        sources=tuple(
            TraceSourceRecord(
                source_id=f"res{i}_traces",
                researcher_id=f"res_{i:02d}",
                problem_lineage_ids=(f"prob_c{i}",),
                tokens=5_000_000,
                topic_shares=BASE_TOPICS,
                rights_status="consented_first_party",
            )
            for i in range(1, 5)
        ),
    )
    return [arm_a, arm_b, arm_c]


def _clean_eval_items() -> list[JudgmentEvalItem]:
    items: list[JudgmentEvalItem] = []
    # 4 unseen transfer researchers (res_10..res_13), 3 tasks x 3 items each = 36 transfer items
    for r_idx in range(10, 14):
        rid = f"res_{r_idx:02d}"
        for j in range(3):
            items.append(
                JudgmentEvalItem(
                    item_id=f"tr_pick_{rid}_{j}",
                    task_id="pick_next_experiment",
                    eval_slice="unseen_researcher_unseen_problem",
                    researcher_id=rid,
                    problem_lineage_id=f"heldout_prob_pick_{rid}_{j}",
                    gold_label="A" if j % 2 == 0 else "B",
                    is_heuristic_silent=(j == 0),
                    is_override_prior=(j == 1),
                    surface_longer_label="A",
                )
            )
            items.append(
                JudgmentEvalItem(
                    item_id=f"tr_ctrl_{rid}_{j}",
                    task_id="catch_bad_control",
                    eval_slice="unseen_researcher_unseen_problem",
                    researcher_id=rid,
                    problem_lineage_id=f"heldout_prob_ctrl_{rid}_{j}",
                    gold_label="BAD_CONTROL" if j != 2 else "VALID_CONTROL",
                )
            )
            stop_lbl = ("STOP", "PIVOT_CONTROL", "CONTINUE")[j]
            items.append(
                JudgmentEvalItem(
                    item_id=f"tr_stop_{rid}_{j}",
                    task_id="stop_unproductive_run",
                    eval_slice="unseen_researcher_unseen_problem",
                    researcher_id=rid,
                    problem_lineage_id=f"heldout_prob_stop_{rid}_{j}",
                    gold_label=stop_lbl,
                    is_sunk_cost_trap=(stop_lbl == "STOP"),
                )
            )
    # House-style diagnostic slice: unseen problems by Arm B researcher res_01
    for j in range(3):
        items.append(
            JudgmentEvalItem(
                item_id=f"hs_pick_{j}",
                task_id="pick_next_experiment",
                eval_slice="same_researcher_unseen_problem",
                researcher_id="res_01",
                problem_lineage_id=f"heldout_prob_hs_pick_{j}",
                gold_label="A",
            )
        )
        items.append(
            JudgmentEvalItem(
                item_id=f"hs_ctrl_{j}",
                task_id="catch_bad_control",
                eval_slice="same_researcher_unseen_problem",
                researcher_id="res_01",
                problem_lineage_id=f"heldout_prob_hs_ctrl_{j}",
                gold_label="BAD_CONTROL" if j < 2 else "VALID_CONTROL",
            )
        )
        items.append(
            JudgmentEvalItem(
                item_id=f"hs_stop_{j}",
                task_id="stop_unproductive_run",
                eval_slice="same_researcher_unseen_problem",
                researcher_id="res_01",
                problem_lineage_id=f"heldout_prob_hs_stop_{j}",
                gold_label=("STOP", "PIVOT_CONTROL", "CONTINUE")[j],
            )
        )
    return items


def test_clean_fork_passes_custody_audit() -> None:
    report = audit_fork_experiment(_clean_arms(), _clean_eval_items())
    assert report.passed is True
    assert report.violations == ()
    assert report.token_rel_spread == 0.0
    assert report.max_topic_l1_distance == 0.0
    assert report.arm_researcher_counts["single_researcher_traces"] == 1
    assert report.arm_researcher_counts["multi_researcher_traces"] == 4


def test_custody_audit_rejects_researcher_problem_rights_and_budget_violations() -> None:
    arms = _clean_arms()
    evals = _clean_eval_items()

    # 1. Whole-researcher leakage onto transfer slice
    leaked_evals = [
        *evals,
        JudgmentEvalItem(
            item_id="leak_res",
            task_id="pick_next_experiment",
            eval_slice="unseen_researcher_unseen_problem",
            researcher_id="res_02",
            problem_lineage_id="fresh_prob_99",
            gold_label="A",
        ),
    ]
    r1 = audit_fork_experiment(arms, leaked_evals)
    assert not r1.passed
    assert any("transfer_researcher_leakage" in v for v in r1.violations)

    # 2. Whole-problem leakage onto eval slice
    leaked_prob = [
        *evals,
        JudgmentEvalItem(
            item_id="leak_prob",
            task_id="catch_bad_control",
            eval_slice="unseen_researcher_unseen_problem",
            researcher_id="res_99",
            problem_lineage_id="prob_b1",
            gold_label="BAD_CONTROL",
        ),
    ]
    r2 = audit_fork_experiment(arms, leaked_prob)
    assert not r2.passed
    assert any("eval_problem_lineage_leakage" in v for v in r2.violations)

    # 3. Uncleared rights + mismatched token budget + skewed topic mix
    bad_arm_b = ForkArmManifest(
        arm_id="single_researcher_traces",
        parent_checkpoint_sha256=PARENT_SHA,
        optimizer_family="prime_v012_muon",
        lr_schedule_id="const_2.5e-4_200m",
        batch_positions=262144,
        seed_schedule_id="seed_20261218",
        sources=(
            TraceSourceRecord(
                source_id="scraped_unconsented",
                researcher_id="res_01",
                problem_lineage_ids=("prob_b1",),
                tokens=25_000_000,
                topic_shares={"ml_systems": 0.9, "math_formal": 0.05, "swe_agents": 0.05},
                rights_status="unverified_scrape",
            ),
        ),
    )
    r3 = audit_fork_experiment([arms[0], bad_arm_b, arms[2]], evals)
    assert not r3.passed
    assert any("uncleared_rights" in v for v in r3.violations)
    assert any("token_budget_mismatch" in v for v in r3.violations)
    assert any("topic_mix_mismatch" in v for v in r3.violations)


def _make_preds(items: list[JudgmentEvalItem], *, transfer_acc: float, house_acc: float) -> list[JudgmentPrediction]:
    preds: list[JudgmentPrediction] = []
    for idx, it in enumerate(items):
        target_p = transfer_acc if it.eval_slice == "unseen_researcher_unseen_problem" else house_acc
        hit = (idx % 10) / 10.0 < target_p
        if it.task_id == "pick_next_experiment":
            lbl = it.gold_label if hit else ("B" if it.gold_label == "A" else "A")
            mirror = "B" if lbl == "A" else "A"
        elif it.task_id == "catch_bad_control":
            lbl = it.gold_label if hit else ("VALID_CONTROL" if it.gold_label == "BAD_CONTROL" else "BAD_CONTROL")
            mirror = None
        else:
            wrong = "CONTINUE" if it.gold_label != "CONTINUE" else "STOP"
            lbl = it.gold_label if hit else wrong
            mirror = None
        preds.append(JudgmentPrediction(it.item_id, lbl, 0.8 if hit else 0.6, mirror_predicted_label=mirror))
    return preds


def test_compare_three_arms_separates_transfer_from_house_style_overfit() -> None:
    items = _clean_eval_items()

    # Scenario 1: Multi-researcher arm wins cleanly on unseen transfer slice -> TRANSFER_CONFIRMED
    res_transfer = compare_three_arms(
        items,
        {
            "generic_research_prose": _make_preds(items, transfer_acc=0.5, house_acc=0.5),
            "single_researcher_traces": _make_preds(items, transfer_acc=0.6, house_acc=0.9),
            "multi_researcher_traces": _make_preds(items, transfer_acc=0.9, house_acc=0.8),
        },
        n_boot=200,
    )
    assert res_transfer["verdict"] == "TRANSFER_CONFIRMED"
    assert res_transfer["transfer_comparisons"]["multi_minus_prose"]["diff"] > 0.25
    assert res_transfer["transfer_comparisons"]["multi_minus_single"]["diff"] > 0.20

    # Scenario 2: Single researcher wins ONLY on own house style, fails to transfer -> HOUSE_STYLE_OVERFIT
    res_house = compare_three_arms(
        items,
        {
            "generic_research_prose": _make_preds(items, transfer_acc=0.6, house_acc=0.5),
            "single_researcher_traces": _make_preds(items, transfer_acc=0.6, house_acc=0.9),
            "multi_researcher_traces": _make_preds(items, transfer_acc=0.6, house_acc=0.6),
        },
        n_boot=200,
    )
    assert res_house["verdict"] == "HOUSE_STYLE_OVERFIT"

    # Scenario 3: Neither trace arm beats generic prose -> NO_DECISION_GAIN_OVER_PROSE
    res_null = compare_three_arms(
        items,
        {
            "generic_research_prose": _make_preds(items, transfer_acc=0.6, house_acc=0.6),
            "single_researcher_traces": _make_preds(items, transfer_acc=0.6, house_acc=0.6),
            "multi_researcher_traces": _make_preds(items, transfer_acc=0.6, house_acc=0.6),
        },
        n_boot=200,
    )
    assert res_null["verdict"] == "NO_DECISION_GAIN_OVER_PROSE"
