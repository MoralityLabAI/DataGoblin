import numpy as np
import pytest

from datagoblin.hillclimb import filtration_dynamic as d


def test_static_exact():
    a, b = d.Exact(4, (0., 0.)), d.Projected(4, (0., 0.))
    for i in range(24):
        args = (i % 4, i % 4-1, i % 2)
        assert a.update(*args) == pytest.approx(b.update(*args))
        pa, ra = a.predict()
        pb, rb = b.predict()
        assert pa == pytest.approx(pb)
        assert ra == pytest.approx(rb)


def test_exact_one_group_dynamic():
    a, b = d.Exact(1, (.1, .2)), d.Projected(1, (.1, .2))
    for i in range(40):
        args = (0, i % 4-1, i % 2)
        assert a.update(*args) == pytest.approx(b.update(*args))
        assert a.predict()[0] == pytest.approx(b.predict()[0])
        assert a.predict()[1] == pytest.approx(b.predict()[1])


def test_dynamic_projection_not_exact():
    a = d.Exact(2, (.15, .15))
    b = d.Projected(2, (.15, .15))
    for g, k, e in [(0, -1, 1), (1, -1, 0), (0, 0, 1), (1, -1, 1), (0, -1, 0)]:
        a.update(g, k, e)
        b.update(g, k, e)
    assert not np.allclose(a.predict()[0], b.predict()[0], atol=1e-7)


def test_particle_mass_and_replay():
    p = d.RBParticle(4, (.1, .2), 32, np.random.default_rng(5))
    for i in range(40):
        assert 0 < p.update(i % 4, i % 4-1, i % 2) <= 1+1e-12
        assert p.mass.sum() == pytest.approx(1)
        q, r = p.predict()
        assert ((q >= -1e-12) & (q <= 1+1e-12)).all()
        assert 0 <= r <= 1+1e-12
    for arm in (*d.ARMS, 'exact'):
        a, b = (d.trial(4, 'shift', 4, arm) for _ in range(2))
        a.pop('cpu_seconds')
        b.pop('cpu_seconds')
        assert a == b
        assert a['admitted'] <= a['certificates'] == 8
        assert a['probes'] == 16
