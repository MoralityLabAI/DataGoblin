from fractions import Fraction

from datagoblin.environments import surgeon_graph as sg
from datagoblin.environments import surgeon_transfer as st


def test_quotient_exact_on_public_contracts():
    contracts = tuple(st.Contract.build(r) for r in (*st.TRAIN, *st.TEST, *sg.CHALLENGE))
    audit = sg.quotient_audit(contracts)
    assert audit['mismatches'] == 0
    assert audit['nodes'] == 333
    assert [row['classes'] for row in audit['rows']] == [2, 8, 37, 123, 158, 159, 159]


def test_query_transport_under_field_renaming():
    a = st.Contract.build(((0, (1, 2)),))
    b = st.Contract.build(((0, (5, 6)),))
    qa = st.clause_mask((1,))
    qb = st.clause_mask((5,))
    quotient = sg.Quotient()
    sig = quotient.signature(a, qa, 1)
    assert sig == quotient.signature(b, qb, 1)
    assert quotient.value(sig) == (Fraction(1, 2), Fraction(-1))
    assert quotient.choose(a, qa, 1) == 1
    assert quotient.choose(b, qb, 1) == 5


def test_correlated_support_probability():
    c = st.Contract.build(((0, (1,)),))
    support = (1 << 0) | (1 << 1) | (1 << 3)
    quotient = sg.Quotient()
    sig = quotient.signature(c, support, 1)
    assert quotient.value(sig) == (Fraction(2, 3), Fraction(-1))
    assert quotient.choose(c, support, 1) == 0


def test_full_depth_and_guard():
    for rules in sg.CHALLENGE:
        c = st.Contract.build(rules)
        exact = sg.RecurrentPlanner(c)
        for budget in (2, 4, 6):
            result = sg.rollout(c, budget, lambda s, h, exact=exact: exact.choose(s, h, 6))
            oracle = st.evaluate(c, budget, 'oracle')
            assert result == oracle
        bad_leaf = sg.RecurrentPlanner(c, lambda _: -1.0)
        result = sg.rollout(c, 6, lambda s, h, bad_leaf=bad_leaf: bad_leaf.choose(s, h, 1))
        assert result['recovered'] == result['possible']
        assert result['rejected'] == 0
