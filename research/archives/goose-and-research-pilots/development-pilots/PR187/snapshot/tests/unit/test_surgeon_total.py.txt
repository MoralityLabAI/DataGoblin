from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_total as st


def test_shared_budget_and_transaction_prefix():
    p = sr.fixture(6, 8, 20, 'triple')
    old, _ = sr.fit()
    total, _ = st.fit_total()
    opt = sr.Engine(p, 4096).solve(p.support, 3, 3)[0]
    for mode, cap in product(('round', 'gap', 'learned', 'total'), (0, 8)):
        previous = p.base(p.support, 3)
        for budget in (2, 3, 8, 16, 64, 256, 1024, 100000):
            got, recipes, stats = st.search(p, p.support, 3, cap, budget, mode,
                                            old if mode == 'learned' else total)
            assert previous[0] <= got[0] <= opt <= got[1] <= previous[1]
            assert stats['used'] == sum(stats['phases'].values()) <= budget
            assert stats['peak_search'] <= cap
            assert sr.check(p, p.support, 3, recipes, 0)[0] == got
            assert sr.replay(p, p.support, 3, recipes, 0) == got[0]
            previous = got
        assert previous[0] == previous[1] == opt


def test_charge_every_hit_and_reject_bad_recipe():
    p = sr.Problem(2, (8,), (1, 1, 1, 1))
    ledger = st.Ledger(2)
    engine = st.Engine(p, 2, ledger, 'search')
    engine.solve(p.support, 1, 0)
    engine.solve(p.support, 1, 0)
    assert ledger.used == 2 and engine.stats['hits'] == 1
    with pytest.raises(sr.Exhausted):
        engine.solve(p.support, 1, 0)
    assert ledger.used == 2
    edge = p.edges(p.support)[0]
    with pytest.raises(ValueError, match='recipe mismatch'):
        st.admit(p, 0, st.Ledger(100), p.support, 1, edge, sr.Recipe(0, 1, 999, 999), p.base(p.support, 1)[1])


def test_random_supports_and_budget():
    rng = Random(442)
    for _ in range(20):
        p = sr.Problem(4, (0x8888, 0x3030), tuple(rng.randrange(4) for _ in range(16)), (1, 10))
        for h, budget in product(range(5), (2, 32, 256, 100000)):
            got, recipes, stats = st.search(p, p.support, h, 4, budget)
            opt = sr.Engine(p, 4096).solve(p.support, h, h)[0]
            assert got[0] <= opt <= got[1]
            assert sr.check(p, p.support, h, recipes, 0)[0] == got
            assert sr.replay(p, p.support, h, recipes, 0) == got[0]
            assert stats['used'] <= budget
            if budget == 100000:
                assert got[0] == got[1] == opt


def test_campaign():
    report = st.campaign()
    assert report['old_examples'] == report['total_examples'] == 200
    assert len(report['rows']) == 288
    assert all(0 <= r['regret'] <= r['gap'] and r['used'] <= r['budget'] for r in report['rows'])
