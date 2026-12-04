from functools import cache
from random import Random

import pytest

from datagoblin.environments import surgeon_correlated as sc


def test_predicate_irrelevant_proxy_is_informative():
    weights = tuple(int(bool(w & 4) == (w & 3 == 3)) for w in range(8))
    model = sc.Model(3, ((0, (1, 2)),), weights)
    assert not model.relevant[2]
    assert sc.Planner(model, 'syntactic').solve(model.support, 1) == sc.HALT
    assert sc.Planner(model, 'independent').solve(model.support, 1) == sc.Claim(1, -4, 2)


def test_conditional_factorization_and_biased_noise():
    model = sc.fixture(sc.RULES[0], 'noisy')
    edges = {i: (lo, hi) for i, lo, hi in model.branches(model.support)}
    assert not model.independent(model.support, 4, *edges[4])
    assert model.independent(model.support, 6, *edges[6])
    assert model.mass(model.support) == sum(model.weights)


def explicit_reference(weights):
    @cache
    def reference(worlds, h):
        mass = sum(weights[w] for w in worlds)
        if all(w & 3 == 3 for w in worlds) or all(not w & 1 and w & 4 for w in worlds):
            return mass, 0
        best = (0, 0)
        if h:
            for i in range(4):
                lo = tuple(w for w in worlds if not w & (1 << i))
                hi = tuple(w for w in worlds if w & (1 << i))
                if lo and hi:
                    a, b = reference(lo, h - 1)
                    c, d = reference(hi, h - 1)
                    best = max(best, (a + c, b + d - mass))
        return best

    return reference


def test_random_small_priors_against_explicit_world_recurrence():
    rng = Random(42)
    for _ in range(30):
        weights = tuple(rng.randrange(4) for _ in range(16))
        model = sc.Model(4, ((0, (1, 2)), (1, (-1, 3))), weights)
        reference = explicit_reference(weights)
        worlds = tuple(w for w, p in enumerate(weights) if p)
        for h in range(5):
            for capacity, policy in ((0, 'lru'), (5, 'lru'), (5, 'depth'), (None, 'lru')):
                planner = sc.Planner(model, 'independent', capacity, policy)
                assert planner.solve(model.support, h)[:2] == reference(worlds, h)
                if capacity is not None:
                    assert planner.memo.peak <= capacity


def test_invalid_inputs_and_eviction():
    with pytest.raises(ValueError):
        sc.Model(2, (), (0, 0, 0, 0))
    model = sc.fixture(sc.RULES[0], 'uniform')
    with pytest.raises(ValueError):
        sc.Planner(model).solve(0, 1)
    for policy in ('lru', 'depth'):
        memo = sc.Memo(1, policy)
        memo.put((1, 2), sc.HALT)
        memo.put((2, 1), sc.HALT)
        assert memo.peak == memo.evictions == 1
        assert memo.get((1, 2) if policy == 'depth' else (2, 1)) == sc.HALT


def test_campaign():
    rows = sc.campaign()
    assert len(rows) == 63
    assert sum(r['roots'] for r in rows) == 6426
    assert sum(r['recovery_losses'] for r in rows if r['mode'] == 'syntactic') == 162
    assert all(r['recovery_losses'] == r['cost_losses'] == r['witness_errors'] == 0
               for r in rows if r['mode'] != 'syntactic')
    assert all(r['peak_entries'] <= int(r['mode'].lstrip('lrudepth'))
               for r in rows if r['mode'].startswith(('lru', 'depth')))
