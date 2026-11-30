from fractions import Fraction
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_factor as sf


def explicit(graph, rules):
    weights = []
    for w in range(1 << graph.n):
        mass = 1
        for f in graph.factors:
            j = sum(int(bool(w & (1 << v))) << k for k, v in enumerate(f.scope))
            mass *= f.table[j]
        weights.append(mass)
    masks = {}
    for a, ls in rules:
        m = sum(1 << w for w in range(1 << graph.n)
                if all(bool(w & (1 << (abs(lit) - 1))) == (lit > 0) for lit in ls))
        masks[a] = masks.get(a, 0) | m
    return sa.Problem(graph.n, tuple(masks.values()), weights)


def test_counts_against_explicit_worlds():
    rng = Random(42)
    rules = ((0, (1, 2)), (0, (-1, 3)), (1, (2, -4)))
    checks = 0
    for _ in range(12):
        graph = sf.Graph(4, (sf.Factor((0, 1, 2), tuple(rng.randrange(1, 4) for _ in range(8))),
                             sf.Factor((2, 3), tuple(rng.randrange(1, 4) for _ in range(4)))), rules)
        p = explicit(graph, rules)
        for obs in product((-1, 0, 1), repeat=4):
            known = sum(1 << i for i, v in enumerate(obs) if v >= 0)
            ones = sum(1 << i for i, v in enumerate(obs) if v == 1)
            support = sum(1 << w for w in range(16) if w & known == ones)
            assert graph.count(known, ones) == p.mass(support)
            for extra, mask in zip(graph.violations, (0, 1), strict=True):
                terms = [ls for a, ls in rules if a == mask]
                viol = sum(1 << w for w in range(16)
                           if not any(all(bool(w & (1 << (abs(lit) - 1))) == (lit > 0)
                                          for lit in ls) for ls in terms))
                assert graph.count(known, ones, extra) == p.mass(support & viol)
            checks += 3
    assert checks == 2916


def test_weighted_plans_match_explicit_oracle():
    rules = ((0, (1, 2)), (1, (3, 4)))
    for strength in (0, 1, 4):
        g, _ = sf.fixture(8, strength)
        p = explicit(g, rules)
        for known, ones in ((0, 0), (1, 1), (1 << 6, 0), (1 << 4, 1 << 4)):
            support = p.support & sum(1 << w for w in range(256) if w & known == ones)
            planner = sf.Planner(g)
            oracle = sa.Planner(p)
            for h in range(4):
                got = planner.solve(known, ones, h)
                expected = oracle.solve(support, h)
                assert got[:2] == expected[:2]
                if got[2] >= 0:
                    axis = p.axes[got[2]]
                    a = oracle.solve(support & ~axis, h - 1)
                    b = oracle.solve(support & axis, h - 1)
                    assert got[:2] == (a[0] + b[0], a[1] + b[1] - p.mass(support))


def test_proxy_certifies_only_when_supported():
    deterministic, _ = sf.fixture(6, 0)
    noisy, _ = sf.fixture(6, 4)
    d, n = sf.Planner(deterministic), sf.Planner(noisy)
    assert d.solve(16, 16, 0)[0] == d.count(16, 16)
    assert n.solve(16, 16, 0)[0] == 0
    assert Fraction(d.solve(0, 0, 1)[0], d.count(0, 0)) == Fraction(1, 4)
    assert n.solve(0, 0, 1)[0] == 0
    with pytest.raises(ValueError, match='impossible'):
        d.solve(19, 16, 1)


def test_guard_on_elimination_width_and_free_coordinates():
    g = sf.Graph(64, (), ((0, (1,)),))
    assert g.count(0, 0) == 1 << 64
    assert sf.Planner(g).solve(0, 0, 1) == (1 << 63, -(1 << 64), 0)
    triangle = sf.Graph(3, tuple(sf.Factor(scope, (1, 2, 3, 4)) for scope in ((0, 1), (1, 2), (0, 2))),
                        (), max_scope=2)
    with pytest.raises(RuntimeError, match='scope cap'):
        triangle.count(0, 0)


def test_campaign_preserves_wide_values():
    rows = sf.campaign()
    assert len(rows) == 10
    assert all(r['peak_scope'] <= 3 and r['active'] == 6 for r in rows)
    for strength in (0, 4):
        pruned = [r for r in rows if r['strength'] == strength and r['prune']]
        assert len({r['backups'] for r in pruned}) == 1
        assert pruned[-1]['width'] == 64
