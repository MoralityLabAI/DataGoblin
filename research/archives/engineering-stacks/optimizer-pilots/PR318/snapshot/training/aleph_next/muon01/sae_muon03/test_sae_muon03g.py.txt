"""Tests for retention control and actual update scaling."""
import copy
import itertools

import pytest
import torch
from torch.nn import functional as F

import sae_muon03g as p


@pytest.mark.parametrize('mode',p.MODES)
def test_projection(mode):
    torch.set_num_threads(1)
    m=p.SAE(11)
    slots=torch.tensor([2,7])
    old=p.snapshot(m,slots)
    with torch.no_grad():
        for v in (m.dec,m.enc,m.bias):
            v.add_(.03)
    raw=copy.deepcopy(m)
    p.project(m,slots,old,mode)
    mask=torch.ones(m.dec.shape[1],dtype=torch.bool)
    mask[slots]=False
    torch.testing.assert_close(m.dec[:,mask],F.normalize(raw.dec[:,mask],dim=0))
    torch.testing.assert_close(m.enc[mask],raw.enc[mask],rtol=0,atol=0)
    torch.testing.assert_close(m.bias[mask],raw.bias[mask],rtol=0,atol=0)
    ds,es=p.SCALES[mode]
    target=old[0] if ds==0 else F.normalize(old[0]+ds*(raw.dec[:,slots]-old[0]),dim=0)
    torch.testing.assert_close(m.dec[:,slots],target)
    torch.testing.assert_close(m.enc[slots],old[1]+es*(raw.enc[slots]-old[1]))
    torch.testing.assert_close(m.bias[slots],old[2]+es*(raw.bias[slots]-old[2]))


@pytest.mark.parametrize('arm',tuple(p.ARMS))
def test_frozen_slots_actual_optimizer(arm):
    m=p.SAE(9)
    slots=torch.tensor([1,5])
    before=p.snapshot(m,slots)
    b=torch.randn(8,m.dec.shape[0],generator=torch.Generator().manual_seed(7))
    opt=p.optimizer(m,arm)
    moms=[torch.zeros_like(m.enc),torch.zeros_like(m.dec)]
    for _ in range(2):
        p.step(m,opt,moms,b,arm,slots,'slot_freeze')
    assert all(torch.equal(a,b) for a,b in zip(before,p.snapshot(m,slots),strict=True))


def test_inventory_rejects_partial():
    with pytest.raises(ValueError):
        p.summarize([])
    rows=[dict(world=w,rho=r,arm=a,mode=m) for w,r,a,m in itertools.product(p.WORLDS,p.RHOS,p.ARMS,p.MODES)]
    with pytest.raises(ValueError):
        p.summarize(rows[:-1]+rows[:1])
