import numpy as np
import pytest

from datagoblin.hillclimb import filtration_joint as j


def test_channel_posterior():
    s = j.Joint((1/16,)*16, ((2, 0, 2), (0, 0, 0), (0, 0, 0)), ((),)*3, 9)
    a, p = j.transition(s, 0, 0, 1, 'delayed')
    assert p == pytest.approx(.54)
    assert sum(a.mass) == pytest.approx(1)
    assert np.asarray(a.mass) @ j.MODES[:, 3] == pytest.approx(.5)
    a, _ = j.transition(a, 0, -1, 1, 'delayed')
    b, _ = j.transition(a, 0, -1, 1, 'delayed')
    assert np.asarray(b.mass) @ j.MODES[:, 3] < .5
    assert b.budget == 4
    c = j.resample(b, np.random.default_rng(1), 64)
    assert sum(c.mass) == pytest.approx(1)
    assert all(abs(x*64-round(x*64)) < 1e-9 for x in c.mass)


def test_joint_replay():
    for arm in j.ARMS:
        r = j.episode('shift', 7, 'dev', arm, 10)
        assert r == j.episode('shift', 7, 'dev', arm, 10)
        assert r['work'] <= 10
        assert 3*(r['admitted']+r['failures'])+r['probes'] == r['work']
