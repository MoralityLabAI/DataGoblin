from itertools import product

import pytest

from datagoblin.catloop.counterexample_audit import SCALE, certificate, label, predict
from datagoblin.hillclimb.lanes import Registry


def test_exact_oracle():
    q = [0, SCALE, 0, SCALE, SCALE, 0, 0, 0, 0, 0]
    flags, depth = certificate(q)
    assert depth == 64
    assert all(flags)


@pytest.mark.parametrize("q", [[0] * 10, [500_000] * 10,
                              [5, 800_000, 25, 900_000, 999_999, 2, 3, 6, 7, 10]])
def test_small_exhaustive(q):
    flags, _ = certificate(q, 4)
    assert flags == [
        all(predict(q, list(w)) == label(list(w)) for w in product(range(5), repeat=d))
        for d in range(1, 5)
    ]


def test_bad_endpoints():
    with pytest.raises(ValueError):
        certificate([False] * 10)


def test_offline_nonpromoting():
    registry = Registry.load()
    recipe = registry.recipes["catloop_counterexample_audit"]
    assert registry.lanes_using(recipe.name) == ["research_loop"]
    assert recipe.tier == "offline"
    assert not recipe.produces
    assert registry.lanes["research_loop"].metric is None
