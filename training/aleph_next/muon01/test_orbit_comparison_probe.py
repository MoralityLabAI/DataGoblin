"""Checks for the frozen comparison and exact per-input RMS contract."""
import itertools

import pytest
import torch

import orbit_comparison_probe as probe
from shared_core_probe import direction


def test_rms_contract():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(4321)
    for shape in ((16, 32), (32, 16), (32, 32)):
        g = torch.randn(shape, generator=rng)
        z = probe.match_rms(g)
        target = direction(g, 'native').square().mean().sqrt()
        torch.testing.assert_close(z.square().mean().sqrt(), target, rtol=2e-6, atol=1e-10)
        assert not probe.match_rms(torch.zeros_like(g)).count_nonzero()


def dev_rows(winner=8.):
    return [dict(seed=s, arm=a, mult=m, curve={'128': {'loss': (m-winner)**2+.1}})
            for s, a, m in itertools.product(probe.DEV, probe.ARMS, probe.GRID)]


def test_selection_inventory_and_boundary():
    rows = dev_rows()
    assert probe.selection(rows)['picked'] == dict.fromkeys(probe.ARMS, 8.)
    assert probe.selection(rows)['interior']
    assert not probe.selection(dev_rows(24.))['interior']
    for bad in (rows[:-1], rows[:-1]+rows[:1]):
        with pytest.raises(ValueError):
            probe.selection(bad)


def test_paired_gate_and_inventory():
    frozen = probe.selection(dev_rows())
    configs = frozen['picked'] | {probe.MATCH: 8.}
    rows = [dict(seed=s, arm=a, mult=m, curve={str(h): {'loss': .1 if a == 'native' else .08,
                    'accuracy': .99} for h in probe.POINTS}, first_target=64,
                 restricted_labels=64*probe.LABELS, mean_update_rms=.001)
            for s in probe.CONFIRM for a, m in configs.items()]
    out = probe.compare(rows, frozen)
    assert out['gate'] and out['tuned']['wins'] == 6
    assert out['tuned']['sign_flip_p'] == 1/64
    assert not probe.compare(rows, frozen | {'interior': False})['gate']
    for bad in (rows[:-1], rows[:-1]+rows[:1]):
        with pytest.raises(ValueError):
            probe.compare(bad, frozen)
