"""Tests for DG-MUON-02E split custody and advancement gates."""
import itertools

import pytest
import torch

import lr_calibration_probe as probe


def test_root_audit_and_development_selection():
    torch.set_num_threads(1)
    probe.self_test()


def fixture_rows(selected, gains):
    configs = set(selected.items()) | {('native', 1.0), ('native', 1.1), ('default_fp16', 1.0)}
    return [dict(task=t, seed=s, arm=a, multiplier=m,
                 loss=2.0-gains[t] if a == 'default_fp16' else 2.0)
            for t, s in itertools.product(probe.TASKS, probe.CONFIRM) for a, m in sorted(configs)]


def test_gate_pass_and_exact_sign_flip():
    selected = dict.fromkeys(probe.ARMS, 1.4)
    result = probe.compare(fixture_rows(selected, dict.fromkeys(probe.TASKS, .04)), selected)
    assert result['gate'] and result['wins'] == 12
    assert result['relative_gain'] == pytest.approx(.02)
    assert result['paired_sign_flip_p_one_sided'] == 1/4096


@pytest.mark.parametrize('multiplier,gains', [(4.0, (.04, .04)), (1.4, (.01, .01)), (1.4, (.10, -.02))])
def test_gate_rejects_boundary_small_or_task_inconsistent_effect(multiplier, gains):
    selected = dict.fromkeys(probe.ARMS, multiplier)
    assert not probe.compare(fixture_rows(selected, dict(zip(probe.TASKS, gains, strict=True))), selected)['gate']


def test_confirmation_inventory_fails_closed():
    selected = dict.fromkeys(probe.ARMS, 1.4)
    rows = fixture_rows(selected, dict.fromkeys(probe.TASKS, .04))
    for bad in (rows[:-1], rows[:-1]+rows[:1]):
        with pytest.raises(ValueError):
            probe.compare(bad, selected)
