"""Checks for teacher alignment, frozen decoder, and selection custody."""
import itertools

import pytest
import torch

import sae_muon03h as p


def test_teacher_support_and_amplitude():
    y = torch.zeros(4, 8)
    y[:, 2] = .7
    y[0, 5] = 1.2
    slots = torch.tensor([2, 5])
    assert p.teacher_loss(y, y, slots, .03) == 0
    assert p.teacher_loss(y, y.roll(1, dims=0), slots, .03) > 0
    assert p.teacher_loss(y+1, y, slots, .03) > 0


def test_acquisition_only_uses_codes():
    codes = torch.zeros(2048, 8)
    codes[1024:, 2] = 1.
    picked, random = p.acquire(codes, torch.tensor([2, 5]), 17)
    assert picked.tolist() == list(range(1024, 2048))
    assert random.unique().numel() == p.TAKE
    assert torch.equal(random, p.acquire(codes, torch.tensor([2, 5]), 17)[1])


@pytest.mark.parametrize('arm', tuple(p.ARMS))
def test_frozen_decoder_student(arm):
    torch.set_num_threads(1)
    base = p.SAE(13)
    x = torch.randn(128, 24, generator=torch.Generator().manual_seed(17))
    y = p.greedy(base.dec.detach(), x)
    result = p.student(base, x, y, arm, 'teacher', .05, .03, torch.tensor([1, 4]))
    assert torch.equal(result.dec, base.dec)
    assert not torch.equal(result.enc, base.enc)
    assert (result.encode(x).count_nonzero(1) <= p.TOP).all()


def test_privileged_support_uses_fixed_slots():
    torch.set_num_threads(1)
    a = p.dictionary(9011, .9)
    d = torch.cat((a, torch.nn.functional.normalize(torch.randn(24, 36), dim=0)), dim=1)
    truth = torch.zeros(3, 36)
    truth[:, [0, 2, 34]] = torch.tensor([.5, 1., .7])
    x = truth @ a.T
    z = p.privileged_codes(d, x, a, truth, torch.tensor([34, 35]))
    torch.testing.assert_close(z @ d.T, x, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(z[:, 34], truth[:, 34], atol=2e-6, rtol=2e-6)


def test_selection_fail_closed_and_feasibility():
    configs = [('acquired_recon',0.,0.)]+[('teacher',*g) for g in p.GRID]
    rows = []
    for w,r,a in itertools.product(p.DEV,p.RHOS,p.ARMS):
        for m,v,t in configs:
            metrics = dict.fromkeys(p.KEYS,.1)
            metrics['ablation'] = .8 if m=='acquired_recon' else .3
            if m=='teacher': metrics['nmse'] = .2
            rows.append(dict(kind='fit',world=w,rho=r,arm=a,mode=m,weight=v,threshold=t,metrics=metrics))
    assert not any(v['feasible'] for v in p.select(rows).values())
    with pytest.raises(ValueError): p.select(rows[:-1])
    with pytest.raises(ValueError): p.select(rows[:-1]+rows[:1])
