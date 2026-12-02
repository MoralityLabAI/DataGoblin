from types import SimpleNamespace

import pytest


def test_native_intersection_finds_three_way_conflict_and_preserves_valid_ties():
    pytest.importorskip("hyperon")
    from metta_research_bench.courier_hybrid.ambiguity_export import analyze_groups

    labels = {"a": (0, 1), "b": (1, 2), "c": (0, 2), "d": (0, 1), "e": (1, 2)}
    frames = {k: SimpleNamespace(root=k, views={"sensors": (int(k in ("d", "e")),)}) for k in labels}
    groups = analyze_groups(frames, labels, "sensors")
    assert groups[(0,)]["common"] == ()
    assert groups[(0,)]["pairless_conflict"]
    assert set(groups[(0,)]["witness"]) == {"a", "b", "c"}
    assert groups[(1,)]["common"] == (1,)


def test_equal_observations_can_supply_an_abstention_or_a_common_action():
    pytest.importorskip("hyperon")
    pytest.importorskip("sklearn")
    from metta_research_bench.courier_hybrid.ambiguity_curation import ABSTAIN, choices
    from metta_research_bench.courier_hybrid.ambiguity_export import analyze_groups

    labels = {"a": (1,), "b": (2,), "c": (1,), "d": (1, 2), "e": (2, 3)}
    frames = {k: SimpleNamespace(root=k, views={"sensors": (int(k in ("d", "e")),)}) for k in labels}
    groups = analyze_groups(frames, labels, "sensors")

    def select(arm):
        return choices(list(labels), frames, labels, "sensors", groups, arm)

    assert len(select("random")) == 5
    assert len(select("dedup")) == 4
    assert select("aware") == [("a", (ABSTAIN,)), ("d", (2,))]


def test_hidden_legal_menu_cannot_change_sensor_only_prediction():
    pytest.importorskip("hyperon")
    pytest.importorskip("sklearn")
    import numpy as np

    from metta_research_bench.courier_hybrid.ambiguity_curation import ABSTAIN, decisions
    from metta_research_bench.courier_hybrid.ambiguity_evaluation import grade

    scores = np.zeros((1, ABSTAIN + 1))
    scores[0, 1:3] = [0.4, 0.6]
    frames = [SimpleNamespace(legal=(1,))]
    assert decisions(scores, "sensors", frames) == [[2, 2]]
    assert decisions(scores, "sensors_menu", frames) == [[1, ABSTAIN]]
    assert grade(2, (2,), ())["combined_correct"] == 0
    assert grade(2, (2,), ())["action_correct"] == 1
    assert grade(ABSTAIN, (2,), ())["appropriate_abstentions"] == 1
