import pytest

from datagoblin.catloop.valuation_audit import predict, selection
from datagoblin.hillclimb.lanes import Registry


def test_centered_prediction_and_selection():
    rows = [{"target": str(i), "actual": i, "h4": i} for i in range(5)]
    model = {"keys": ["h4"], "scales": [2], "coef": [1]}
    assert predict(model, rows) == [-1, -0.5, 0, 0.5, 1]
    assert selection(rows, predict(model, rows)) == ("4", 0)
    assert selection(rows, [0] * 5) == ("0", 4)


def test_nonfinite_selection_rejected():
    rows = [{"target": str(i), "actual": i} for i in range(5)]
    with pytest.raises(ValueError):
        selection(rows, [0, 0, float("nan"), 0, 0])


def test_offline_nonpromoting():
    registry = Registry.load()
    recipe = registry.recipes["catloop_valuation_audit"]
    assert registry.lanes_using(recipe.name) == ["research_loop"]
    assert recipe.tier == "offline"
    assert not recipe.produces
    assert registry.lanes["research_loop"].metric is None
