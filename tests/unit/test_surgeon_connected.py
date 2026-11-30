from itertools import product

import pytest

from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_connected as sc
from datagoblin.environments import surgeon_factor as sf


def test_schedule_reuse_and_scope_cap():
    factors, rules = sc.connected(16, 'star')
    graph = sc.ScheduledGraph(16, factors, rules, 'minscope', capacity=2)
    for known, ones in ((0, 0), (1, 0), (1, 1), (2, 0), (2, 2)):
        assert graph.count(known, ones) == sc.tree_count(16, factors, known, ones)
        assert len(graph.schedules) <= 2
    with pytest.raises(RuntimeError, match='scope cap'):
        sc.ScheduledGraph(16, factors, rules, 'natural').count(0, 0)


def test_exact_counts_with_evidence_and_zero_factors():
    factors = (sf.Factor((0, 1), (0, 2, 3, 4)), sf.Factor((1, 2), (3, 0, 1, 2)))
    rules = ((0, (1, 2)), (0, (-1, 3)), (1, (-2,)))
    for mode in ('natural', 'minscope', 'minfill'):
        graph = sc.ScheduledGraph(3, factors, rules, mode)
        for obs in product((-1, 0, 1), repeat=3):
            known = sum(1 << i for i, v in enumerate(obs) if v >= 0)
            ones = sum(1 << i for i, v in enumerate(obs) if v == 1)
            for action in (-1, 0, 1):
                expected = 0
                for w in range(8):
                    if w & known != ones:
                        continue
                    weight = factors[0].table[w & 3] * factors[1].table[w >> 1]
                    if action == 0 and (w & 3 == 3 or (not w & 1 and w & 4)):
                        continue
                    if action == 1 and not w & 2:
                        continue
                    expected += weight
                extra = () if action < 0 else graph.violations[action]
                assert graph.count(known, ones, extra) == expected


def test_connected_width_and_schedule_differential():
    rows = sc.count_campaign()
    assert len(rows) == 36
    passed = [r for r in rows if r['status'] == 'pass']
    assert len(passed) == 31
    assert sum(r['queries'] for r in passed) == 1178
    assert all(r['peak_scope'] <= 3 for r in passed if r['mode'] != 'natural')
    assert all(r['schedule_hits'] > 0 for r in passed)


def test_learned_cache_values_and_capacity():
    p = sa.fixture(7, 4)
    coeff, examples = sc.fit_eviction()
    assert examples == 986
    reference = sa.Planner(p)
    planner = sa.Planner(p, capacity=8)
    planner.memo = sc.LearnedMemo(p, 8, coeff)
    for h in (1, 2, 3):
        assert planner.solve(p.support, h) == reference.solve(p.support, h)
        assert planner.memo.peak <= 8
