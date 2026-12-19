import pytest

from datagoblin.catloop.information_audit import information, score
from datagoblin.hillclimb.lanes import Registry


def test_information_invariant_under_inversion():
    clean = [[[10, 0], [0, 10]], [[10, 0], [0, 10]]]
    inverted = [[list(reversed(b)) for b in a] for a in clean]
    assert information(clean) == (1.0, 1.0, 1.0)
    assert information(inverted) == (1.0, 1.0, 0.0)


def test_independent_target():
    assert information([[[5, 5], [5, 5]], [[5, 5], [5, 5]]]) == (0.0, 1.0, 0.5)


def test_invalid_count():
    with pytest.raises(ValueError):
        information([[[True, 0], [0, 1]], [[1, 0], [0, 1]]])


def test_score_replay():
    row = {"outcomes": ["110"] * 192, "accuracy": 1.0, "semantic": 1.0}
    assert score(row) == (1.0, 1.0)
    row["semantic"] = 0.5
    with pytest.raises(ValueError):
        score(row)


def test_offline_nonpromoting():
    registry = Registry.load()
    recipe = registry.recipes["catloop_information_audit"]
    assert registry.lanes_using(recipe.name) == ["research_loop"]
    assert recipe.tier == "offline"
    assert not recipe.produces
    assert registry.lanes["research_loop"].metric is None
