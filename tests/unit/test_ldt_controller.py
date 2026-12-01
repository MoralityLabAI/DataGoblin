"""Matched controller branches and grouped policy qualification."""
import pytest

from datagoblin.ldt.controller_bench import (
    ACTIONS,
    benchmark,
    choose,
    extra_words,
    feature_keys,
    fit,
    prefix_events,
    run_arm,
    split_groups,
    utility,
)
from datagoblin.ldt.joint_bench import task


def test_acquisition_is_novel_and_affordable():
    state = {"ledger": [[[], 0], [[0], 1]], "alphabet": 2, "remaining_symbols": 3,
             "remaining_queries": 3, "max_word_length": 2}
    assert extra_words(state) == [[1], [0, 0]]
    assert extra_words({**state, "remaining_queries": 0}) == []


def test_abstention_and_exact_utility():
    assert utility({"verified": True, "queries": 2, "symbols": 3, "tools": 4}, 100) == 981


def test_counterfactual_prefix_and_reproducible_cost(tmp_path):
    config = {**task(46001), "query_budget": 64, "query_price_us": 100, "tool_budget": 128}
    for i, (events, state) in enumerate(prefix_events(config, tmp_path / "prefix")):
        arms = {a: run_arm(config, events, state, a, tmp_path / f"{i}-{a}") for a in ACTIONS}
        assert arms["abstain"]["queries"] == 0
        assert arms["abstain"]["symbols"] == 0
        assert arms["abstain"]["tools"] == 1
        assert not arms["abstain"]["verified"]
        assert all(v["total_queries"] <= 64 for v in arms.values())
        assert arms["repair"] == run_arm(config, events, state, "repair", tmp_path / f"repeat-{i}")


def test_semantic_groups_never_cross():
    assert split_groups(["a", "a", "b", "c", "d", "e"]) == {"a", "e"}
    assert fit([]) == {}


def test_small_panel_is_grouped_and_oracle_bounds_policies():
    result = benchmark(8, budgets=(64,), prices=(0,))
    assert result["fit_groups"] > 0 and result["heldout_groups"] > 0
    assert not result["training_ready"] and not result["promotion_eligible"]
    assert result["branches"] == (result["fit_decisions"] + result["heldout_decisions"]) * len(ACTIONS)
    heldout = result["heldout"]
    assert heldout["oracle"]["regret"] == 0
    assert all(v["regret"] >= 0 for v in heldout.values())


def test_prefix_mismatch_fails_closed(tmp_path):
    cfg = {**task(46001), "query_budget": 64, "query_price_us": 100, "tool_budget": 128}
    events, state = prefix_events(cfg, tmp_path / "prefix")[0]
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        run_arm(cfg, events, {**state, "remaining_queries": 63}, "cold", tmp_path / "wrong")


def test_controller_features_exclude_private_metadata(tmp_path):
    cfg = {**task(46001), "query_budget": 64, "query_price_us": 100, "tool_budget": 128}
    _, state = prefix_events(cfg, tmp_path / "prefix")[0]
    poisoned = {**state, "teacher": cfg["teacher"], "family": "oracle", "future": {"utility": 999}}
    assert feature_keys(state) == feature_keys(poisoned)
    assert choose({}, state) == "abstain"
