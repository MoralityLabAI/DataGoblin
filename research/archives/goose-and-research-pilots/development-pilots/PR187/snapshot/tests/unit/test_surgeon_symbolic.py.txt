from fractions import Fraction
from random import Random

import pytest

from datagoblin.environments import surgeon_symbolic as ss
from datagoblin.environments import surgeon_wide as sw


def evaluate(t, world):
    while t[0] == 2:
        t = t[2 + ((world >> t[1]) & 1)]
    return bool(t[0])


def test_bdd_predicates_and_cofactors_against_bitsets():
    rng = Random(402)
    for n in (3, 4, 5, 6, 7):
        for _ in range(12):
            rules = tuple((i % 3, tuple(j * rng.choice((-1, 1)) for j in rng.sample(range(1, n + 1), 3)))
                          for i in range(6))
            roots = ss.build(n, rules)
            masks = sw.build(n, rules)
            actual = sw.normalize(sum(int(evaluate(t, w)) << w for w in range(1 << n)) for t in roots)
            assert actual == ((sw.full(n),) if sw.full(n) in masks else masks)
            for t in roots:
                for i in range(n):
                    for bit in (0, 1):
                        child = ss.restrict(t, i, bit)
                        for w in range(1 << n):
                            updated = (w & ~(1 << i)) | (bit << i)
                            assert evaluate(child, w) == evaluate(t, updated)
            for h in range(1, 4):
                a, b, _ = sw.Planner(False).solve(n, masks, h)
                got = ss.Planner().solve(roots, h)
                assert got[:2] == (Fraction(a, 1 << n), Fraction(b, 1 << n))


def test_admission_rejects_tampering_and_missing_children():
    roots = ss.build(4, ss.TRAIN[0])
    planner = ss.Planner()
    planner.solve(roots, 3)
    key, _ = ss.key_for(roots, 3)
    entries = dict(planner.memo)
    admitted, stats = ss.admit(tuple(entries.items()))
    assert stats['states'] == len(entries)
    with pytest.raises(TypeError):
        admitted[key] = ss.HALT
    for bad in (ss.HALT, entries[key]._replace(query=99)):
        modified = dict(entries)
        modified[key] = bad
        with pytest.raises(ValueError, match='Bellman'):
            ss.admit(tuple(modified.items()))
    missing = next(k for k in entries if k != key)
    del entries[missing]
    with pytest.raises(ValueError, match='missing child'):
        ss.admit(tuple(entries.items()))


def test_nonordered_diagram_rejected():
    t = (2, 1, ss.FALSE, (2, 0, ss.FALSE, ss.TRUE))
    with pytest.raises(ValueError, match='decision diagram'):
        ss.admit(((((t,), 1), ss.HALT),))


def test_64_field_transport_and_full_relevance_control():
    planner = ss.Planner()
    small = ss.build(6, ss.TRAIN[1])
    expected = planner.solve(small, 5)
    admitted, _ = ss.admit(tuple(planner.memo.items()))
    wide = ss.build(64, ss.embed(64, ss.TRAIN[1]))
    reuse = ss.Planner(admitted=admitted)
    got = reuse.solve(wide, 5)
    assert got[:2] == expected[:2]
    assert got.query in ss.active(wide)
    assert reuse.stats['library_hits'] == 1
    assert not reuse.stats['expanded']
    dense = ss.build(64, ((0, tuple(range(1, 65))),))
    assert len(ss.active(dense)) == 64
    assert ss.Planner().solve(dense, 2) == ss.HALT


def test_campaign_matches_local_optimal_witnesses():
    report = ss.campaign()
    assert report['comparisons'] == 432
    assert report['library_entries'] == 631
    rows = {(r['cohort'], r['mode']): r for r in report['rows']}
    assert rows['renamed', 'admitted']['library_hits'] == 72
    assert rows['structural', 'admitted']['backups'] < rows['structural', 'canonical']['backups']
