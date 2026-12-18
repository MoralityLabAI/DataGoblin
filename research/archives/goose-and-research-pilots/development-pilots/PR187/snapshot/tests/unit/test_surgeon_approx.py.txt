from fractions import Fraction
from random import Random

import pytest

from datagoblin.environments import surgeon_approx as sa


def test_bucket_matches_scan_under_mixed_trace():
    rng = Random(19)
    for cap in (0, 1, 16, 64):
        scan, bucket = (sa.Memo(cap, mode, 6) for mode in ('scan', 'bucket'))
        for _ in range(3000):
            key = rng.randrange(50), rng.randrange(7)
            assert scan.get(key) == bucket.get(key)
            if rng.randrange(2):
                value = rng.randrange(100)
                scan.put(key, value)
                bucket.put(key, value)
            assert scan.size == bucket.size <= cap
            assert scan.evictions == bucket.evictions
            assert dict(scan.data) == {k: v for table in bucket.buckets for k, v in table.items()}


def test_support_change_rejected_and_safety_discontinuity():
    # Proxy X2 exactly equals X1: product introduces impossible worlds.
    p = sa.Problem(2, (10,), (1, 0, 0, 1))
    with pytest.raises(ValueError, match='support'):
        sa.product_prior(p, (1,))
    # Arbitrarily small mass changes whether zero-query recovery is certified.
    p = sa.Problem(1, (2,), (1, 999999))
    q = sa.Problem(1, (2,), (0, 1))
    assert sa.Planner(p).solve(p.support, 0)[0] == 0
    assert sa.Planner(q).solve(q.support, 0)[0] == 1


def test_marginalization_preserves_restricted_values_with_support_zeros():
    rng = Random(91)
    for _ in range(30):
        weights = tuple(rng.randrange(5) for _ in range(16))
        p = sa.Problem(4, (0xAAAA, 0xCCCC), weights)
        q, live = sa.marginalize(p, (2, 3))
        assert live == (0, 1)
        assert q.mass(q.support) == p.mass(p.support)
        for h in range(5):
            for penalty in (Fraction(0), Fraction(1, 20)):
                a = sa.Planner(p, (2, 3), penalty=penalty).solve(p.support, h)
                b = sa.Planner(q, penalty=penalty).solve(q.support, min(h, 2))
                assert a[:2] == b[:2]


def test_tv_bound_random_full_support():
    rng = Random(83)
    for _ in range(30):
        p = sa.Problem(4, (0x8888, 0x3333), tuple(rng.randrange(1, 20) for _ in range(16)))
        for h in range(4):
            for penalty in (Fraction(0), Fraction(1, 20)):
                tv, regret, bound = sa.bound_audit(p, (2, 3), h, penalty)
                assert 0 <= regret <= bound
                assert 0 <= tv <= 1


def test_campaign():
    r = sa.campaign()
    assert len(r['bounds']) == 24
    assert any(row['regret'] > 0 for row in r['bounds'])
    assert len(r['cache']) == 6
    assert r['retained_fields'] == (0, 1, 2, 3)
