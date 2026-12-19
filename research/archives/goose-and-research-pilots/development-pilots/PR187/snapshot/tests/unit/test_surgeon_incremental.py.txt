from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_adaptive as ad
from datagoblin.environments import surgeon_anytime as at
from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_bounded as sb
from datagoblin.environments import surgeon_incremental as si


def test_weighted_oracle_resume_and_replay():
    rng = Random(38)
    for _ in range(24):
        weights = tuple(rng.randrange(4) for _ in range(16))
        p = sa.Problem(4, (0x8888, 0x3030), weights)
        for h, penalty in product(range(5), (Fraction(0), Fraction(1, 10))):
            domain = at.Domain(p, penalty)
            root = p.support, h
            planner = si.Incremental(domain, 1, 0)
            expected = sa.Planner(p, penalty=penalty).solve(*root)
            opt = domain.b * expected[0] + domain.a * expected[1]
            previous = planner.refine(root)
            for cap, summaries, limit in ((1, 4, 2), (5, 16, 8), (256, 4096, None)):
                planner.grow(cap, summaries)
                got = planner.refine(root, max_steps=limit)
                assert previous.lower <= got.lower <= opt <= got.upper <= previous.upper
                cert = planner.certificate(root)
                assert len(planner.states) <= cap
                assert sum(len(v.screened) for v in cert.values()) <= summaries
                assert si.check(at.Domain(p, penalty), root, cert, cap, summaries) == got
                claim = ad.replay(p, *root, planner.policy(root))
                assert domain.b * claim[0] + domain.a * claim[1] == got.lower
                previous = got
            assert previous.lower == previous.upper == opt


def test_screening_improves_nonzero_lower_without_child_records():
    p = sa.Problem(3, (0xAA,), (1,) * 8)
    domain = at.Domain(p, Fraction(1, 20))
    root = p.support, 1
    planner = si.Incremental(domain, 1, 3)
    assert planner.refine(root, max_steps=0).lower == 0
    got = planner.refine(root, max_steps=1)
    assert got.lower == got.upper == 72
    assert planner.reason == 'tolerance'
    assert len(planner.states) == 1
    assert planner.stats['screens'] == 1
    cert = planner.certificate(root)
    assert si.check(domain, root, cert, 1, 3) == got
    recovered, negcost, _ = ad.replay(p, *root, planner.policy(root))
    assert 20 * recovered + negcost == got.lower


def test_unseen_bound_and_independent_capacity_checks():
    p = sa.Problem(3, (0x88,), (1,) * 8)
    domain = at.Domain(p, Fraction(0))
    root = p.support, 1
    planner = si.Incremental(domain, 1, 1)
    got = planner.refine(root)
    assert planner.reason == 'summary_limit'
    assert got.lower == 0 and got.upper > 0
    cert = planner.certificate(root)
    assert si.check(domain, root, cert, 1, 1) == got
    forged = {root: replace(cert[root], record=replace(got, upper=0))}
    with pytest.raises(ValueError, match='interval'):
        si.check(domain, root, forged, 1, 1)
    with pytest.raises(ValueError, match='summary cap'):
        si.check(domain, root, cert, 1, 0)
    with pytest.raises(ValueError):
        planner.grow(1, 0)
    planner.grow(1, 3)
    assert planner.refine(root).upper == 0
    assert len(planner.states) == 1


def test_factor_domain_partial_proofs_and_admitted_children():
    root = (0, 0), 2
    domain = sb.FactorDomain(sb.make_graph(8, 'chain'))
    planner = si.Incremental(domain, 3, 128)
    first = planner.refine(root)
    assert planner.reason == 'state_limit'
    assert len(planner.states) == 3
    cert = planner.certificate(root)
    assert si.check(domain, root, cert, 3, 128) == first
    assert sb.replay(domain, root, planner.policy(root)) == first.lower
    assert cert[root].admitted
    bad = dict(cert)
    del bad[next(k for k in bad if k != root)]
    with pytest.raises(ValueError, match='missing'):
        si.check(domain, root, bad, 3, 128)
    bad = dict(cert)
    bad[root] = replace(bad[root], screened=(*bad[root].screened, bad[root].screened[0]))
    with pytest.raises(ValueError, match='alternative'):
        si.check(domain, root, bad, 3, 128)
    with pytest.raises(ValueError, match='record cap'):
        si.check(domain, root, cert, 2, 128)
    planner.grow(512, 4096)
    got = planner.refine(root)
    opt, _, _ = sb.exact(domain, root)
    assert first.lower <= got.lower == opt == got.upper <= first.upper
    assert si.check(domain, root, planner.certificate(root), 512, 4096) == got


def test_campaign():
    rows = si.campaign()
    assert len(rows) == 24
    assert all(r['records'] <= r['capacity'] for r in rows)
    wide = [r for r in rows if r['width'] == 64]
    assert all(r['gap'] > 0 and r['stop'] == 'state_limit' for r in wide if r['mode'] == 'full')
    assert all(r['gap'] == 0 and r['records'] == 1 and r['screens'] == 64
               for r in wide if r['mode'] == 'incremental')
