from fractions import Fraction
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_adaptive as ad
from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_connected as sc


def test_conditional_certificate_against_previous_product_prior():
    for strength in (1, 2, 16):
        p = sa.fixture(6, strength)
        for s in (p.support, p.support & p.axes[0], p.support & ~p.axes[4]):
            conditioned = sa.Problem(p.n, p.masks, tuple(w if s & (1 << i) else 0
                                                       for i, w in enumerate(p.weights)))
            for drop in ((4,), (5,), (4, 5)):
                _, expected = sa.product_prior(conditioned, drop)
                assert ad.tv_certificate(p, s, drop) == expected
    p = sa.Problem(2, (10,), (1, 0, 0, 1))
    assert ad.tv_certificate(p, p.support, (1,)) is None
    with pytest.raises(ValueError):
        ad.tv_certificate(p, p.support, (0,))


def test_random_intervals_and_replay_with_support_zeros():
    rng = Random(42)
    for _ in range(20):
        p = sa.Problem(4, (0x8888,), tuple(rng.randrange(4) for _ in range(16)))
        for eps, h in product((Fraction(0), Fraction(1, 4), Fraction(1)), range(4)):
            planner = ad.Adaptive(p, eps)
            got = planner.solve(p.support, h)
            oracle = sa.Planner(p, penalty=planner.penalty).solve(p.support, h)
            assert ad.replay(p, p.support, h, got.policy) == got.claim
            lower, opt = planner.score(got.claim), planner.score(oracle)
            assert lower <= opt <= got.upper <= lower + eps * p.mass(p.support)


def test_replay_rejects_unsafe_or_invalid_policy():
    p = sa.Problem(2, (8,), (1, 1, 1, 1))
    for policy in (ad.Policy(recover=True), ad.Policy(-2), ad.Policy(0, children=(ad.Policy(),))):
        with pytest.raises(ValueError):
            ad.replay(p, p.support, 1, policy)


def test_indexed_eviction_reproduces_old_policy():
    p = sa.fixture(7, 4)
    coeff, _ = sc.fit_eviction()
    rng = Random(98)
    roots = (p.support, *(p.support & a for a in p.axes), *(p.support & ~a for a in p.axes))
    for cap in (0, 1, 16, 64):
        old, new = sc.LearnedMemo(p, cap, coeff), ad.IndexedMemo(p, cap, coeff)
        for _ in range(1500):
            key = rng.choice(roots), rng.randrange(4)
            assert old.get(key) == new.get(key)
            if rng.randrange(2):
                value = rng.randrange(100)
                old.put(key, value)
                new.put(key, value)
            assert old.size == new.size == len(new.index) <= cap
            assert old.evictions == new.evictions
            assert {k[0]: v for table in old.buckets for k, v in table.items()} == {
                k: v for table in new.buckets for k, v in table.items()}


def test_campaign():
    rows = ad.approximation_campaign()
    assert sum(r['roots'] for r in rows) == 240
    assert any(r.get('backups', 0) and r.get('projected', 0) for r in rows)
    assert any(r['max_regret'] > 0 for r in rows)
    assert all(r['max_regret'] <= r['max_gap'] <= r['epsilon'] for r in rows)
    eviction = ad.eviction_campaign()['rows']
    for strength, capacity in product((4, 8), (64, 256)):
        selected = {r['mode']: r for r in eviction if r['strength'] == strength and r['capacity'] == capacity}
        for key in ('backups', 'evictions', 'hits', 'states'):
            assert selected['old'][key] == selected['indexed'][key]
