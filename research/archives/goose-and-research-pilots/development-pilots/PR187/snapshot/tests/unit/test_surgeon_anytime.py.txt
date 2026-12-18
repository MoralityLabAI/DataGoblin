from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_adaptive as ad
from datagoblin.environments import surgeon_anytime as at
from datagoblin.environments import surgeon_approx as sa


def test_random_weighted_intervals_and_replay():
    rng = Random(21)
    for _ in range(24):
        p = sa.Problem(4, (0x8888, 0x3300), tuple(rng.randrange(5) for _ in range(16)))
        for h, penalty in product(range(5), (Fraction(0), Fraction(1, 10))):
            root = p.support, h
            planner = at.Anytime(p, penalty)
            opt = sa.Planner(p, penalty=penalty).solve(*root)
            den = penalty.denominator
            num = penalty.numerator
            expected = den * opt[0] + num * opt[1]
            last = planner.refine(*root, max_expansions=0)
            for eps in (Fraction(1, 4), Fraction(1, 10), Fraction(0)):
                got = planner.refine(*root, eps)
                assert last.lower <= got.lower <= expected <= got.upper <= last.upper
                assert got.upper - got.lower <= eps * den * p.mass(root[0])
                assert at.check(p, penalty, root, planner.certificate(root)) == got
                replay = ad.replay(p, *root, planner.policy(root))
                assert den * replay[0] + num * replay[1] == got.lower
                last = got


def test_budget_exhaustion_is_resumable_and_never_claims_false_tolerance():
    p = sa.fixture(7, 4)
    root = p.support, 4
    planner = at.Anytime(p)
    prior = planner.refine(*root, max_expansions=0)
    assert prior.upper > prior.lower == 0
    got = planner.refine(*root, max_expansions=1)
    assert planner.stats['expansions'] == 1
    assert prior.lower <= got.lower <= got.upper <= prior.upper
    assert at.check(p, planner.domain.penalty, root, planner.certificate(root)) == got
    exact = planner.refine(*root)
    assert exact.lower == exact.upper
    assert planner.stats['expansions'] > 1


def test_tampered_certificate_rejected():
    p = sa.fixture(6, 4)
    root = p.support, 3
    planner = at.Anytime(p)
    planner.refine(*root, Fraction(1, 10))
    cert = planner.certificate(root)
    for record in (replace(cert[root], upper=cert[root].upper + 1), replace(cert[root], query=99),
                   replace(cert[root], lower=cert[root].lower - 1)):
        changed = dict(cert)
        changed[root] = record
        with pytest.raises(ValueError, match='interval'):
            at.check(p, planner.domain.penalty, root, changed)
    changed = dict(cert)
    del changed[next(k for k in cert if k != root)]
    with pytest.raises(ValueError, match='missing'):
        at.check(p, planner.domain.penalty, root, changed)


def test_malicious_hint_cannot_change_value_or_certificate():
    p = sa.fixture(7, 16)
    root = p.support, 4

    def fail(_):
        raise RuntimeError('unavailable model')

    expected = at.IntegerExact(p, Fraction(1, 20)).solve(*root)
    for proposer in (lambda _: 99, lambda _: True, fail, at.shallow):
        planner = at.Anytime(p, proposer=proposer)
        got = planner.refine(*root)
        assert got.lower == got.upper == expected
        assert at.check(p, planner.domain.penalty, root, planner.certificate(root)) == got
        if proposer is not at.shallow:
            assert planner.stats['rejected_hints'] > 0


def test_campaign():
    rows = at.campaign()
    assert len(rows) == 288
    assert all(0 <= r['regret'] <= r['gap'] <= r['epsilon'] for r in rows)
    for mode in ('gap', 'small_mass'):
        exact = [r for r in rows if r['mode'] == mode and r['epsilon'] == 0]
        assert all(r['regret'] == r['gap'] == 0 for r in exact)
    assert all(r['states'] <= r['exact_states'] for r in rows if r['mode'] == 'gap')
