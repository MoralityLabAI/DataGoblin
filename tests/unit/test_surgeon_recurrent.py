from itertools import product

import numpy as np

from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_recurrent as rr
from datagoblin.environments import surgeon_reuse as su


def test_slate_equivariance_and_padding():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 15))
    model = rr.SlateRNN(19)
    order = np.array([2, 0, 3, 1])
    padded = np.concatenate((x, rng.normal(size=(2, 15))))
    valid = np.array([[True] * 4 + [False] * 2])
    for depth in range(1, 4):
        expected = model.predict(x, depth)
        assert np.allclose(model.predict(x[order], depth), expected[order])
        assert np.allclose(model.forward(padded[None], valid, depth)[1][-1][0, :4], expected)


def test_actual_training_and_three_trained_exits():
    x, y, mask = rr.training_data()
    assert len(x) == 2150 and int(mask.sum()) == 9252
    assert np.allclose(y.sum(axis=1), 1)
    model = rr.SlateRNN(19)
    prior = model.loss(x, y, mask)
    final = model.fit(x, y, mask, epochs=4)
    assert all(b < a for a, b in zip(prior, final, strict=True))
    assert sum(p.size for p in model.params) == 492


def test_invalid_scores_and_guard_bypass():
    class Invalid:
        def predict(self, x, rounds):
            return [float('nan')] * len(x)

    class Failed:
        def predict(self, x, rounds):
            raise RuntimeError('model unavailable')

    p = rr.fixture(6, 40, 8, 'fan')
    optimum = sr.Engine(p, 4096).solve(p.support, 3, 3)[0]
    for model, cap, budget in product((Invalid(), Failed()), (0, 8), (256, 1024)):
        output = rr.search(p, 3, cap, budget, model)
        rr.audit(p, 3, cap, budget, output, optimum)
        assert output[2]['rejected'] > 0
        assert output[2]['deviations'] == 0
        assert rr.search(p, 3, cap, budget, model, threshold=float('inf')) == su.search(
            p, p.support, 3, cap, budget, 'gap')


def test_hard_support_and_large_budget():
    p = rr.fixture(6, 40, 8, 'xor_proxy')
    assert p.support.bit_count() == 32
    assert p.base(p.support & p.axes[-1], 0)[0] == p.b * p.mass(p.support & p.axes[-1])
    optimum = sr.Engine(p, 4096).solve(p.support, 3, 3)[0]
    model = rr.SlateRNN(43)
    for cap, depth, budget in product((0, 8), (1, 3), (2, 64, 100000)):
        output = rr.search(p, 3, cap, budget, model, depth)
        rr.audit(p, 3, cap, budget, output, optimum)
        if budget == 100000:
            assert output[0][:2] == (optimum, optimum)


def test_campaign():
    report = rr.campaign()
    rows = report['rows']
    assert len(rows) == 504 and len(report['calibration']) == 15
    assert all(0 <= r['regret'] <= r['gap'] and r['used'] <= r['budget'] for r in rows)
    assert set(report['thresholds']) == set(rr.BUDGETS)
