from itertools import product

import numpy as np

from datagoblin.environments import surgeon_multistep as sm
from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_reuse as su
from datagoblin.environments import surgeon_total as st


def test_delayed_reward_for_preparatory_transaction():
    p = sr.Problem(3, (0x88,), (1,) * 8)
    s, h = p.support, 2
    edges, base = p.edges(s), p.base(s, h)[1]
    outcomes, costs = {}, {}
    for i, edge in edges.items():
        for d in (1, 2):
            ledger = st.Ledger(10000)
            a, b = st.evaluate(st.Engine(p, 8, ledger, 'search'), s, h, d, edge, base)
            recipe = sr.Recipe(i, d, a, b)
            st.admit(p, 8, ledger, s, h, edge, recipe, base)
            outcomes[i, d], costs[i, d] = recipe, ledger.used + 1
    initial = sr.Recipe(0, 0, 0, base)
    immediate, delayed = sm.returns(p, s, h, {}, edges, base, outcomes, costs, 0, initial)
    shaped, shaped_delayed = sm.returns(p, s, h, {}, edges, base, outcomes, costs, 0, initial, 0.5)
    assert immediate == 0 < delayed
    assert 0 < shaped <= shaped_delayed
    # Potential changes telescope for the same two admitted transactions.
    receipts = {0: outcomes[0, 1]}
    final = {0: outcomes[0, 2]}
    a = sm.width(p, s, h, {}, edges, base, 0.5)
    b = sm.width(p, s, h, receipts, edges, base, 0.5)
    c = sm.width(p, s, h, final, edges, base, 0.5)
    assert a >= b >= c
    assert np.isclose((a - b) + (b - c), a - c)


def test_training_matches_previous_immediate_target():
    trained = sm.fit()
    previous, n, positive = su.fit_global()
    assert trained['examples'] == n == 2903
    assert trained['positive']['immediate'] == positive == 1008
    assert np.allclose(trained['coefficients']['immediate'], previous, rtol=1e-10, atol=1e-12)
    assert trained['positive']['delayed'] == 2594
    assert trained['positive']['shaped'] == 2903
    assert trained['delayed_positive_on_zero'] == 1586
    assert trained['shaped_positive_on_zero'] == 1895


def test_hard_proxy_certification_and_tiny_budget():
    p = sm.challenge(6, 8, 71, 'hard_proxy')
    s, h = p.support, 3
    assert s.bit_count() == 32
    assert p.base(s & p.axes[-1], 0)[0] == p.b * p.mass(s & p.axes[-1])
    assert p.base(s, 0)[0] == 0
    trained = sm.fit()
    opt = sr.Engine(p, 4096).solve(s, h, h)[0]
    for name, cap, budget in product(('immediate', 'delayed', 'shaped'), (0, 8), (2, 32, 256, 100000)):
        got, receipts, stats = su.search(p, s, h, cap, budget, 'global', trained['coefficients'][name])
        assert got[0] <= opt <= got[1]
        assert stats['used'] == sum(stats['phases'].values()) <= budget
        assert stats['peak_search'] <= cap and stats['peak_check_replay'] <= 2 * cap
        assert sr.check(p, s, h, receipts, 0)[0] == got
        assert sr.replay(p, s, h, receipts, 0) == got[0]
        if budget == 100000:
            assert got[0] == got[1] == opt


def test_campaign():
    report = sm.campaign()
    rows = report['rows']
    assert len(rows) == 1008
    assert sum(r['cohort'] == 'initial' for r in rows) == 864
    assert sum(r['cohort'] == 'followup' for r in rows) == 144
    assert all(0 <= r['regret'] <= r['gap'] and r['used'] <= r['budget'] for r in rows)
    assert all(r['peak_search'] <= r['cap'] and r['peak_check_replay'] <= 2 * r['cap'] for r in rows)
