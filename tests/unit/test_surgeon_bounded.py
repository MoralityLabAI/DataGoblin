from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_adaptive as ad
from datagoblin.environments import surgeon_anytime as at
from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_bounded as sb
from datagoblin.environments import surgeon_factor as sf


def explicit(n, factors, rules):
    weights = []
    for world in range(1 << n):
        value = 1
        for f in factors:
            j = sum(((world >> i) & 1) << k for k, i in enumerate(f.scope))
            value *= f.table[j]
        weights.append(value)
    masks = {}
    for a, literals in rules:
        mask = sum(1 << w for w in range(1 << n) if all(
            bool(w & (1 << (abs(lit) - 1))) == (lit > 0) for lit in literals))
        masks[a] = masks.get(a, 0) | mask
    return sa.Problem(n, tuple(masks.values()), weights)


def test_bounded_factor_matches_explicit_worlds():
    rng = Random(74)
    rules = ((0, (1, 2)), (0, (-1, 3)), (1, (2, 4)))
    for _ in range(8):
        factors = tuple(sf.Factor(scope, tuple(rng.randrange(1, 5) for _ in range(4)))
                        for scope in ((0, 1), (1, 2), (2, 3)))
        p = explicit(4, factors, rules)
        for h, penalty in product(range(4), (Fraction(0), Fraction(1, 20))):
            g = sf.Graph(4, factors, rules)
            expected = sa.Planner(p, penalty=penalty).solve(p.support, h)
            opt = penalty.denominator * expected[0] + penalty.numerator * expected[1]
            root = (0, 0), h
            planner = sb.Bounded(sb.FactorDomain(g, penalty, count_capacity=16), 8)
            previous = planner.refine(*root)
            for cap in (32, 256):
                planner.grow(cap)
                got = planner.refine(*root)
                assert previous.lower <= got.lower <= opt <= got.upper <= previous.upper
                assert len(planner.records) <= cap
                fresh = sb.FactorDomain(sf.Graph(4, factors, rules), penalty)
                assert sb.check(fresh, root, planner.certificate(root)) == got
                assert sb.replay(fresh, root, planner.policy(root)) == got.lower
                assert len(planner.domain.counts) <= 16
                previous = got
            assert previous.lower == previous.upper == opt


def test_cap_rejects_whole_expansion_and_resumes():
    root = (0, 0), 2
    d = sb.FactorDomain(sb.make_graph(8, 'chain'))
    p = sb.Bounded(d, 16)
    first = p.refine(*root)
    assert p.reason == 'state_limit'
    assert len(p.records) == 1 and not p.graph
    assert first == sb.check(d, root, p.certificate(root))
    p.grow(256)
    stopped = p.refine(*root, max_expansions=1)
    assert p.reason in ('expansion_limit', 'tolerance')
    assert p.stats['expansions'] == 1
    got = p.refine(*root)
    assert first.lower <= stopped.lower <= got.lower == got.upper <= stopped.upper <= first.upper
    assert p.reason == 'tolerance'
    with pytest.raises(ValueError):
        p.grow(2)


def test_union_bound_scope_fallback_and_unsafe_policy():
    rules = ((0, (1, 2)), (1, (2, 3)), (2, (1, 3)))
    g = sf.Graph(3, (), rules, max_scope=2)
    domain = sb.FactorDomain(g)
    root = (0, 0), 2
    planner = sb.Bounded(domain, 128)
    got = planner.refine(*root)
    assert domain.stats['union_fallbacks'] > 0
    exact = sa.Planner(explicit(3, (), rules), penalty=Fraction(1, 20)).solve(255, 2)
    assert got.lower == got.upper == exact[0] * 20 + exact[1]
    with pytest.raises(ValueError, match='uncertified'):
        sb.replay(domain, root, ad.Policy(recover=True))


def test_corrupted_certificate_and_impossible_evidence():
    g, _ = sf.fixture(6, 0)
    domain = sb.FactorDomain(g)
    root = (0, 0), 2
    planner = sb.Bounded(domain, 128)
    planner.refine(*root, max_expansions=1)
    cert = planner.certificate(root)
    bad = dict(cert)
    bad[root] = replace(bad[root], upper=bad[root].upper + 1)
    with pytest.raises(ValueError, match='interval'):
        sb.check(domain, root, bad)
    del cert[next(k for k in cert if k != root)]
    with pytest.raises(ValueError, match='missing'):
        sb.check(domain, root, cert)
    with pytest.raises(ValueError, match='impossible'):
        domain.base((19, 16), 1)


def test_explicit_domain_and_invalid_hint():
    p = sa.fixture(6, 4)
    domain = at.Domain(p, Fraction(1, 20))
    planner = sb.Bounded(domain, 512, proposer=lambda _: 99)
    root = p.support, 3
    got = planner.refine(*root)
    assert got.lower == got.upper == at.IntegerExact(p, Fraction(1, 20)).solve(*root)
    assert sb.check(domain, root, planner.certificate(root)) == got
    assert planner.stats['rejected_hints'] > 0
