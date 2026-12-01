import numpy as np
import pytest

from datagoblin.hillclimb import filtration_branch as b
from datagoblin.hillclimb import filtration_compact as c
from datagoblin.hillclimb import filtration_distill as d
from datagoblin.hillclimb import filtration_followup as f


def fixture(budget=5):
    return b.State((.5,)*3, ((1, 0, 1), (0, 0, 0), (0, 0, 0)), ((),)*3, budget)


def test_delayed_evidence():
    s = fixture()
    assert b.terminal_value(s) == pytest.approx(.54)
    assert b.probe_value(s, 0, 'delayed', 1) == pytest.approx(.5622)
    assert b.probe_value(s, 0, 'delayed', 2) == pytest.approx(.8656)
    assert f.exact(s, 'delayed') == pytest.approx(.8656)


def test_correlated_evidence():
    s, _ = b.update(fixture(), 0, -1, 1, 'correlated')
    for outcome in (0, 1):
        nxt, _ = b.update(s, 0, -1, outcome, 'correlated')
        assert nxt.belief == pytest.approx(s.belief)


def test_certificate_bayes_and_count_quotient():
    s = fixture(6)
    nxt, mass = b.update(s, 0, 0, 1, 'direct')
    assert mass == pytest.approx(.54)
    assert nxt.belief[0] == pytest.approx(.17/(.91+.17))
    assert nxt.remaining[0] == (0, 0, 1)
    assert f.exact(s, 'direct') >= b.terminal_value(s)
    perm = b.State(s.belief[::-1], s.remaining[::-1], s.history[::-1], s.budget)
    assert f.exact(s, 'direct') == pytest.approx(f.exact(perm, 'direct'))
    with pytest.raises(ValueError):
        b.update(s, 1, 0, 1, 'direct')


def test_budget_determinism():
    for regime in b.REGIMES:
        for arm in f.ARMS:
            row = f.episode(regime, 5, 'dev', arm, 10)
            assert row == f.episode(regime, 5, 'dev', arm, 10)
            assert row['work'] <= 10
            assert 3*(row['admitted']+row['failures'])+row['probes'] == row['work']


def test_distilled_policy():
    x, y = d.collect(2)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    weights = {a: d.fit(x, y, a == 'quadratic') for a in d.ARMS[-2:]}
    assert len(weights['quadratic']) == 378
    for arm in d.ARMS[-2:]:
        row = b.episode('direct', 1, 'dev', arm, weights, budget=10, policy=d.policy)
        assert row['work'] <= 10


def test_compact_bound():
    assert len(c.exact_audit()) == 80
