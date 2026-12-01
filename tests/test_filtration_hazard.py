import numpy as np
import pytest

from datagoblin.hillclimb import filtration_dynamic as d
from datagoblin.hillclimb import filtration_hazard as h


def test_bank_normalization_and_no_label_access():
    for arm in h.ARMS[:-1]:
        a = h.model(arm, 4, (0., 0.), 0)
        b = h.model(arm, 4, (.18, .18), 0)
        for i in range(20):
            args = (i % 4, (i+1) % 4-1, i % 2)
            assert a.update(*args) == pytest.approx(b.update(*args))
            assert a.predict()[0] == pytest.approx(b.predict()[0])
            assert a.predict()[1] == pytest.approx(b.predict()[1])
    bank = h.Bank(4)
    for i in range(100):
        assert 0 < bank.update(i % 4, -1, i % 3 == 0) <= 1
        assert np.isclose(bank.mass.sum(), 1)
        assert (bank.mass > 0).all()


def test_budget_and_replay():
    for arm in h.ARMS:
        a, b = (d.trial(4, 'fast', 5, arm, model_factory=h.model) for _ in range(2))
        a.pop('cpu_seconds')
        b.pop('cpu_seconds')
        assert a == b
        assert 0 <= a['admitted'] <= a['certificates'] == 8
