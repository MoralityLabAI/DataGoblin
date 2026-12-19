"""Delayed utility qualification."""
from copy import deepcopy

import pytest

from datagoblin.training_gym import taste_delayed as d


def fixture(weights, budget=3, steps=2):
    p, _ = d.generate('public-delayed-handcheck', 'dev', 1, 0, 22)
    return {**p, 'prior_tenths': [5]*5, 'target_weights': [weights, weights],
            'budget': budget, 'compile_steps': steps, 'abstain_price': .25}


def test_xor_complement():
    w = d.World(fixture([1, 0, 0], 2))
    s = w.initial
    assert w.risk(s)[0] == .125
    assert w.q(s, 0, lambda c: w.risk(c)[0]) == pytest.approx(.129)
    for _, child, _ in w.branches(s, 0):
        assert w.risk(child)[0] == .125
        for _, last, _ in w.branches(child, 1):
            assert w.risk(last)[0] == 0
    assert d.expected(w, 'greedy') == .25
    assert w.opt(s)[0] == pytest.approx(.133)
    assert d.expected(w, 'lookahead2') == pytest.approx(.133)


def test_compile_and_reuse():
    w = d.World(fixture([0, 0, 1]))
    s = w.initial
    assert 3 not in w.available(s)
    for _ in range(2):
        [(prob, s, result)] = w.branches(s, 2)
        assert prob == 1 and result is None
        assert w.risk(s)[0] == .125
    assert 3 in w.available(s)
    for _, child, _ in w.branches(s, 3):
        assert w.risk(child)[0] == 0
        [(prob, nxt, result)] = w.branches(child, d.SUBMIT)
        assert w.risk(nxt)[0] == 0
        assert prob == 1 and result is None
        assert 3 not in w.available(nxt)
    assert w.opt(w.initial)[0] == pytest.approx(.01)
    assert d.expected(w, 'lookahead2') == .25


@pytest.mark.parametrize('level', (22, 23, 24))
def test_trace_and_labels(level):
    p, hidden = d.generate('public-delayed-fixture', 'train', 1, 0, level)
    w = d.World(p)
    rec = d.trace(w, hidden)
    assert d.verify(p, hidden, rec)
    assert not d.verify(p, hidden, rec[:-1])
    bad = deepcopy(rec)
    bad[0]['regret'] += 1
    assert not d.verify(p, hidden, bad)
    assert not d.verify(p, hidden, [None])
    assert sum(x['action'] == d.SUBMIT for x in rec) == 2
    assert d.expected(w, 'oracle') == pytest.approx(w.opt(w.initial)[0])
    assert all(len(x['features']) == 26 for x in w.labels())
    assert p['id'] != d.generate('public-delayed-fixture', 'test', 1, 0, level)[0]['id']


def test_fit():
    report = d.campaign({s: 'public-small-'+s for s in ('train', 'dev', 'test')}, 1, [22])
    assert report['worlds']['test'] == 12
    assert all(v >= report['mean_loss']['oracle']-1e-12 for v in report['mean_loss'].values())
    assert all(r['spend'] <= 5+1e-12 for r in report['resources'].values())
    with pytest.raises(ValueError):
        d.campaign(dict.fromkeys(('train', 'dev', 'test'), 'same'), 1, [22])
