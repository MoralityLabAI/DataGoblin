from fractions import Fraction

import pytest

from datagoblin.environments import surgeon_order as so
from datagoblin.environments import surgeon_symbolic as ss


def test_order_rejects_missing_or_repeated_coordinates():
    rules = ((0, (1, -2)),)
    for order in ((1,), (1, 1), (1, 3)):
        with pytest.raises(ValueError, match='order'):
            so.compile_order(2, rules, order)


def test_exhaustive_predicate_set_audit_and_query_transport():
    rules = ((0, (1, -3)), (0, (-1, 4)), (1, (2, 3)))
    original = ss.build(4, rules)
    expected = ss.Planner().solve(original, 3)
    for order in so.candidates(4, rules, 11):
        roots = so.compile_order(4, rules, order)
        assert so.verify_semantics(4, rules, order, roots) == 16
        result = ss.Planner().solve(roots, 3)
        assert result[:2] == expected[:2]
        if result.query >= 0:
            q = order[result.query] - 1
            oracle = ss.Planner()
            lo = oracle.solve(ss.split(original, q, 0), 2)
            hi = oracle.solve(ss.split(original, q, 1), 2)
            assert ss.backup(lo, hi, q)[:2] == expected[:2]


def test_matching_order_matters_and_value_does_not():
    rules = tuple((0, (i, i + 4)) for i in range(1, 5))
    grouped = so.compile_order(8, rules, (1, 5, 2, 6, 3, 7, 4, 8))
    separated = so.compile_order(8, rules, tuple(range(1, 9)))
    assert so.node_count(grouped) < so.node_count(separated)
    assert ss.Planner().solve(grouped, 2)[:2] == (Fraction(1, 4), Fraction(-3, 2))
    assert ss.Planner().solve(grouped, 2)[:2] == ss.Planner().solve(separated, 2)[:2]


def test_campaign_public_family_holdout():
    report = so.campaign()
    assert report['train_examples'] == 360
    assert report['semantic_checks'] == 23040
    assert report['policy_checks'] == 45
    assert len(report['rows']) == 135
    totals = {m: sum(r['nodes'] for r in report['rows'] if r['mode'] == m)
              for m in ('natural', 'frontier', 'learned')}
    assert totals['frontier'] < totals['learned'] < totals['natural']
