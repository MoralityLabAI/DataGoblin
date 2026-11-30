from itertools import product

import numpy as np
import pytest

from datagoblin.environments import surgeon_allocation as a
from datagoblin.environments import surgeon_jump as j
from datagoblin.environments import surgeon_qualification as q
from datagoblin.environments import surgeon_teacher as t


def test_transaction_charges_and_atomic_exhaustion():
    p = t.fixture(6, 70, 'triple')
    menu = j.direct_menu(t.make_menu(p, 3, 8))
    for i, d in product(range(6), range(1, 4)):
        expected = menu[i][d]
        ledger = a.Ledger(expected.cost)
        bounds, caches = a.execute(p, 3, i, d, 8, ledger)
        assert bounds == (expected.lower, expected.upper)
        assert ledger.used == expected.cost == sum(ledger.phases.values())
        assert all(len(cache) <= 8 for cache in caches)
        incomplete = a.Ledger(expected.cost - 1)
        with pytest.raises(a.Exhausted):
            a.execute(p, 3, i, d, 8, incomplete)
        assert incomplete.used == expected.cost - 1


def test_warm_oracle_against_unmerged_trace_enumeration():
    p = a.small_problem(12, 3)
    for budget in (24, 48, 80):
        best, trace, _ = a.warm_exact(p, 2, budget, 4)
        plans = []

        def visit(history, ds, budget=budget, plans=plans):
            try:
                plan = a.replay_trace(p, 2, 4, history, budget)
            except a.Exhausted:
                return
            plans.append(plan)
            if plan.lower < plan.upper:
                for i, old in enumerate(ds):
                    for d in range(old + 1, 3):
                        visit((*history, (i, d)), (*ds[:i], d, *ds[i + 1:]))

        visit((), (0, 0, 0))
        assert best == min(plans, key=lambda v: v.key)
        assert a.replay_trace(p, 2, 4, trace, budget) == best
    with pytest.raises(RuntimeError, match='state cap'):
        a.warm_exact(p, 2, 80, 4, node_cap=1)


def test_recurrent_fit_cost_gate_and_fallback():
    cost, linear, model, margin, meta = a.fit()
    assert meta['cost_labels'] == 216 and meta['slates'] == 192
    assert meta['losses'][1] < meta['losses'][0]
    p = t.fixture(7, 70, 'xor_proxy')
    opt = t.Engine(p, 4096).solve(p.support, 3, 3)[0]
    menu = j.direct_menu(t.make_menu(p, 3, 8))

    class Invalid:
        def predict(self, x):
            return np.full(len(x), np.nan)

    for mode, budget in product(('gap', 'linear', 'rnn', 'gated', 'shortlist'), (2, 128, 1024)):
        plan, trace, ledger, _ = a.online(p, 3, budget, mode, cost, linear, Invalid(), margin)
        assert plan.lower <= opt <= plan.upper
        assert ledger.used == sum(ledger.phases.values()) <= budget
        assert j.replay(p, 3, 8, menu, plan)
        assert sum(menu[i][d].cost for i, d in trace) == plan.cost
    x = np.asarray([[.1] * 18, [.2] * 18, [.3] * 18])
    assert np.allclose(model.predict(x[::-1]), model.predict(x)[::-1])


def test_checkpoint_packets_and_fail_closed_audit(tmp_path):
    packets = q.packets()['packets']
    assert len(packets) == 16
    assert all(len(x['options']) == 18 for x in packets)
    assert all(set(x['options'][0]) == {'query', 'depth', 'features'} for x in packets)
    responses = [{'id': x['id'], 'query': 0, 'depth': 1} for x in packets]
    result = q.audit(responses)
    assert not result['real_checkpoint_qualified']
    assert all(x['status'] == 'admitted' for x in result['rows'])
    responses[0]['query'] = True
    assert q.audit(responses)['rows'][0]['status'] == 'invalid'
    assert q.audit([])['rows'][0]['status'] == 'missing'
    with pytest.raises(ValueError):
        q.audit([responses[0], responses[0]])
    assert a.checkpoint_preflight()['status'] == 'blocked_missing_inputs'
    checkpoint, wrapper = tmp_path / 'model.gguf', tmp_path / 'cap'
    checkpoint.touch()
    wrapper.touch()
    wrapper.chmod(0o700)
    assert a.checkpoint_preflight(checkpoint, wrapper)['status'] == 'operator_review_required'
