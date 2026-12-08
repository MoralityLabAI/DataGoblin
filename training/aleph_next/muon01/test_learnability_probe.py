"""CPU tests for orbit isolation and incumbent learnability gates."""
import itertools

import pytest
import torch

import learnability_probe as probe


def test_orbit_audit():
    probe.audit()
    for task in probe.TASKS:
        train, dev, reserved = map(set, probe.orbit_split(task))
        assert len(train | dev | reserved) == 1024
        for panel in (train, dev, reserved):
            x, y = probe.sequence(task, sorted(panel))
            full = torch.cat((x, y[:, -1:]), dim=1)
            pairs = set((32*full[:, :-1]+full[:, 1:]).flatten().tolist())
            assert pairs == panel


def test_training_replays_only_train_orbits():
    for task in probe.TASKS:
        train, dev, _ = probe.orbit_split(task)
        (x, y), (dx, dy) = probe.batches(task, probe.SEEDS[0])
        assert x.shape == y.shape == (256, 8, 12)
        assert set((32*x[..., 0]+x[..., 1]).flatten().tolist()) == set(train)
        assert set((32*dx[:, 0]+dx[:, 1]).tolist()) == set(dev)
        assert dx.shape == dy.shape
        (x2, y2), _ = probe.batches(task, probe.SEEDS[0])
        assert torch.equal(x, x2) and torch.equal(y, y2)


def synthetic_rows(winner=8., loss=1., accuracy=.9):
    return [dict(task=t, seed=s, mult=m, metrics={str(h): {
        'loss': loss if m == winner else loss+1., 'accuracy': accuracy} for h in probe.HORIZONS})
        for t, s, m in itertools.product(probe.TASKS, probe.SEEDS, probe.GRID)]


def test_gate_pass_and_inventory():
    rows = synthetic_rows()
    out = probe.summarize(rows)
    assert all(v['gate'] and v['selected'] == 8 for t in out.values() for v in t.values())
    with pytest.raises(ValueError):
        probe.summarize(rows[:-1])
    with pytest.raises(ValueError):
        probe.summarize(rows[:-1]+rows[:1])


@pytest.mark.parametrize('winner,loss,accuracy', [(24., 1., .9), (1., 1., .9), (8., 3., .9), (8., 1., .1)])
def test_gate_rejects_boundary_or_weak_learning(winner, loss, accuracy):
    out = probe.summarize(synthetic_rows(winner, loss, accuracy))
    assert all(not v['gate'] for t in out.values() for v in t.values())
