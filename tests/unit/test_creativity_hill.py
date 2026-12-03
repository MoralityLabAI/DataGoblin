from copy import deepcopy

import pytest

from datagoblin.creative_induction import creativity
from datagoblin.creative_induction.hill_train import aggregate, paired


@pytest.fixture(scope="module")
def suite():
    return creativity.generate(72313, per_kind=(4, 2, 4))


def test_generated_labels_replay_and_splits_are_disjoint(suite):
    creativity.validate_splits(suite)
    assert any(row["domain"] == "transducer" for row in suite["confirmation"])
    assert all(row["domain"] != "transducer" for row in suite["train"])
    for task in [*suite["train"], *suite["development"], *suite["confirmation"]]:
        verdict = creativity.score(task, task["answer"])
        assert verdict["pass"]
        assert verdict["status"] == "finite_exhaustive"
        assert verdict["cases"] > 0

    contaminated = deepcopy(suite)
    contaminated["train"][0]["semantics"] = contaminated["confirmation"][0]["semantics"]
    with pytest.raises(ValueError, match="split integrity"):
        creativity.validate_splits(contaminated)


def test_abstraction_requires_macro_reuse_and_positive_net_savings(suite):
    task = next(t for t in suite["train"] if t["kind"] == "abstraction")
    assert creativity.score(task, task["answer"])["nodes_saved"] > 0
    bypass = {"definition": task["answer"]["definition"], "rewrites": task["public"]["programs"]}
    assert not creativity.score(task, bypass)["pass"]


def test_conceptarc_requires_exact_integer_grids_and_all_outputs():
    task = {"kind": "conceptarc", "target": [[[1, 0]], [[2]]]}
    assert creativity.score(task, {"outputs": [[[1, 0]], [[2]]]})["pass"]
    assert not creativity.score(task, {"outputs": [[[True, 0]], [[2]]]})["pass"]
    assert not creativity.score(task, {"outputs": [[[1, 0]]]})["pass"]


def test_paired_scores_keep_negative_outcomes_and_match_task_identity():
    def row(i, passed):
        return {"id": i, "kind": "repair", "prompt_tokens": 3, "completion_tokens": 4,
                "stop_reason": "stop", "verdict": {"pass": passed, "status": "scored", "cases": 4}}

    base = [row(1, True), row(2, False)]
    adapted = [row(1, False), row(2, True)]
    assert paired(base, adapted) == {"wins": 1, "losses": 1, "ties": 0}
    assert aggregate(adapted)["exact"] == 1
    with pytest.raises(ValueError, match="order"):
        paired(base, list(reversed(adapted)))


def test_research_action_admits_only_the_verified_result(suite):
    from datagoblin.creative_induction import routing_task

    task = next(row for row in suite["confirmation"] if row["kind"] == "abstraction")
    task = {**task, "budget": 400}
    verdict = routing_task.score(task, {"action": "compress"})
    assert verdict["pass"] and verdict["nodes_saved"] > 0
    assert routing_task.score(task, {"action": "quotient"})["status"] == "inapplicable"
    assert routing_task.score(task, {"action": "compress", "program": {}})["status"] == "malformed_action"
    assert routing_task.score(task, {"action": "stop"})["search_work"] == 0
