from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_reuse as su
from datagoblin.environments import surgeon_total as st


def test_closure_reuse_scores_and_witnesses():
    rng = Random(47)
    for _ in range(12):
        p = sr.Problem(4, (0x8888, 0x3030), tuple(rng.randrange(4) for _ in range(16)))
        roots = (p.support, *(p.support & a for a in p.axes), *(p.support & ~a for a in p.axes))
        exact = sr.Engine(p, 4096)
        for cap in (0, 4, 32):
            engine = su.ClosureEngine(p, cap, st.Ledger(1000000), 'check')
            for s, h in product((r for r in roots if r), range(5)):
                for depth in range(h + 1):
                    got = engine.solve(s, h, depth)
                    expected = exact.solve(s, h, depth)
                    assert got[:2] == expected[:2]
                    if got[2] >= 0:
                        assert st.replay(engine, s, h, depth, p.edges(s)[got[2]]) == got[0]
                    assert len(engine.cache) <= cap


def test_closed_subproblem_skips_deeper_work():
    p = sr.Problem(3, (0xAA,), (1,) * 8)
    ledger = st.Ledger(1000)
    engine = su.ClosureEngine(p, 16, ledger, 'check')
    shallow = engine.solve(p.support, 3, 1)
    assert shallow[0] == shallow[1] > 0
    before = ledger.used
    assert engine.solve(p.support, 3, 3) == shallow
    assert ledger.used == before + 1
    assert engine.stats['closure_hits'] == 1


def test_cached_admission_rejects_tampering_and_preserves_budget():
    p = sr.fixture(6, 8, 20, 'triple')
    h, s = 3, p.support
    edge = p.edges(s)[0]
    upper = p.base(s, h)[1]
    exact = sr.Engine(p, 4096)
    a, b = exact.alternative(s, h, 2, edge)
    b = min(upper, max(0, b))
    for reuse in (False, True, 'closed'):
        ledger = st.Ledger(100000)
        admission = su.Admission(p, 8, ledger, reuse)
        admission.admit(s, h, edge, sr.Recipe(0, 2, a, b), upper)
        with pytest.raises(ValueError, match='recipe mismatch'):
            admission.admit(s, h, edge, sr.Recipe(0, 2, a, b + 1), upper)
        assert admission.peak <= 16
    for budget in (2, 8, 32, 256, 1024):
        got, receipts, stats = su.search(p, s, h, 0, budget, reuse='closed')
        assert stats['used'] <= budget
        assert stats['peak_search'] == stats['peak_check_replay'] == 0
        assert sr.check(p, s, h, receipts, 0)[0] == got
        assert sr.replay(p, s, h, receipts, 0) == got[0]


def test_campaign():
    report = su.campaign()
    assert report['old_examples'] == 200
    assert report['global_examples'] == 2903
    assert report['positive_labels'] == 1008
    assert len(report['rows']) == 432 and len(report['deeper']) == 72
    assert any(r['closure_hits'] for r in report['deeper'])
    for r in (*report['rows'], *report['deeper']):
        assert 0 <= r['regret'] <= r['gap']
        assert r['used'] == sum(r['phases'].values()) <= r['budget']
        assert r['peak_search'] <= r['cap'] and r['peak_check_replay'] <= 2 * r['cap']
