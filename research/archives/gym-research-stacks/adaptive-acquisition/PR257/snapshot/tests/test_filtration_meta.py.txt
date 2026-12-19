import numpy as np

from datagoblin.hillclimb import filtration_meta as m


def test_common_prefix_and_cost():
    g = 8
    rows = [m.run(g, 'shift', 3, a) for a in m.OPTIONS]
    assert all(r['features'] == rows[0]['features'] for r in rows)
    assert [r['filter_updates'] for r in rows] == [6*g, 6*g, 24*g, int(31.5*g)]
    assert all(r['filter_updates'] <= r['update_cap'] for r in rows)
    assert all(r['admitted'] <= r['certificates'] == 2*g for r in rows)


def test_replay_matches_full_bank_on_same_history():
    a, b = m.Session(8, 'fixed04'), m.Session(8, 'bank')
    for i in range(12):
        args = (i % 8, -1, i % 2)
        a.update(*args)
        b.update(*args)
    a.escalate('bank_replay')
    assert np.allclose(a.model.predict()[0], b.model.predict()[0])
    assert np.isclose(a.model.predict()[1], b.model.predict()[1])
    assert a.work == b.work+12


def test_policy_price_and_determinism():
    fit = {'mean': [0.]*11, 'scale': [1.]*11, 'weights': np.zeros((11, 3)).tolist()}
    fit['weights'][0] = [.01, .05, .08]
    features = np.ones(11)
    assert m.policy(fit, 0.)(features) == 'bank_replay'
    assert m.policy(fit, .01)(features) == 'fast'
    rows = [m.run(8, 'fast', 7, 'meta', m.policy(fit, .01)) for _ in range(2)]
    for row in rows:
        row.pop('cpu_seconds')
    assert rows[0] == rows[1]
