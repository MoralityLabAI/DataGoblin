from dataclasses import replace
from functools import cache
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_recipes as sr


def oracle(p, s, h):
    worlds = tuple(w for w in range(1 << p.n) if s & (1 << w))

    @cache
    def solve(ws, depth):
        mass = sum(p.weights[w] for w in ws)
        if any(all(m & (1 << w) for w in ws) for m in p.masks):
            return p.b * mass
        best = 0
        if depth:
            for i in range(p.n):
                left = tuple(w for w in ws if not w & (1 << i))
                right = tuple(w for w in ws if w & (1 << i))
                if left and right:
                    best = max(best, solve(left, depth - 1) + solve(right, depth - 1) - p.a * mass)
        return best

    return solve(worlds, h)


def test_random_intervals_and_recomputation():
    rng = Random(52)
    checks = 0
    for _ in range(20):
        p = sr.Problem(4, (0x8888, 0x3030), tuple(rng.randrange(4) for _ in range(16)), (1, 10))
        for h, cap, budget in product(range(5), (0, 4, 16), (16, 128, 100000)):
            opt = oracle(p, p.support, h)
            got, recipes, stats = sr.search(p, p.support, h, cap, budget)
            assert got[0] <= opt <= got[1]
            assert stats.get('peak', 0) <= cap
            assert stats.get('work', 0) <= budget
            assert sr.check(p, p.support, h, recipes, cap)[0] == got
            assert sr.replay(p, p.support, h, recipes, cap) == got[0]
            if budget == 100000:
                assert got[0] == opt == got[1]
            checks += 1
    assert checks == 900


def test_invalid_recipes_and_unseen_bound():
    p = sr.Problem(3, (0x88,), (1,) * 8)
    got, recipes, _ = sr.search(p, p.support, 2, 4, 3)
    assert len(recipes) == 1 and got[0] < got[1]
    r = recipes[0]
    for altered in (replace(r, upper=r.upper - 1), replace(r, depth=3), replace(r, query=99)):
        with pytest.raises(ValueError):
            sr.check(p, p.support, 2, (altered,), 4)
    with pytest.raises(ValueError):
        sr.check(p, p.support, 2, (r, r), 4)
    assert sr.check(p, p.support, 2, (), 0)[0] == p.base(p.support, 2)


def test_eviction_changes_work_not_exact_result():
    p = sr.fixture(6, 8, 20, 'triple')
    optimum = oracle(p, p.support, 3)
    for cap in (0, 8, 32, 4096):
        got, recipes, stats = sr.search(p, p.support, 3, cap, 100000)
        assert got[0] == got[1] == optimum
        assert sr.check(p, p.support, 3, recipes, 0)[0] == got
        if cap in (8, 32):
            assert stats['evictions'] > 0


def test_campaign():
    r = sr.campaign()
    assert r['training_examples'] == 200
    assert len(r['rows']) == 144
    assert all(0 <= x['regret'] <= x['gap'] and x.get('work', 0) <= x['budget'] for x in r['rows'])
