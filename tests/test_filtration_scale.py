import numpy as np

from datagoblin.hillclimb import filtration_scale as s


def test_factored_matches_enumeration():
    for g in (1, 4, 6, 8):
        assert s.audit(g, 40) < 1e-12


def test_particle_invariants():
    for method in ('always', 'ess', 'move'):
        p = s.Particle(4, 64, np.random.default_rng(12), method)
        for i in range(20):
            p.update(i % 4, i % 2, -1)
            assert np.isclose(p.mass.sum(), 1)
            assert ((p.predict() >= -1e-12) & (p.predict() <= 1+1e-12)).all()


def test_budget_and_replay():
    for arm in s.ARMS:
        a = s.trial(4, 'weak', 0, arm)
        b = s.trial(4, 'weak', 0, arm)
        a.pop('cpu_seconds')
        b.pop('cpu_seconds')
        assert a == b
        assert 0 <= a['admitted'] <= a['certificates'] == 8
