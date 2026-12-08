"""Tests for residual pursuit, unlabeled clustering and matched atom recycling."""
import itertools

import pytest
import torch

import sae_muon03f as p


def test_greedy_nonnegative_and_exact_fixture():
    torch.set_num_threads(1)
    d = torch.eye(8)
    x = torch.zeros(4,8)
    x[:,[0,2,5]] = torch.tensor([.3,1.2,.7])
    x[0].zero_()
    z = p.greedy(d,x)
    torch.testing.assert_close(z,x)
    assert (z>=0).all() and (z.count_nonzero(1)<=p.TOP).all()


def test_cluster_two_clean_directions():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(17)
    r = torch.eye(4)[:2].repeat_interleave(64,dim=0)+.01*torch.randn(128,4,generator=g)
    ix = p.candidates(r,.5)
    atoms,members=p.cluster_atoms(r,ix,2,11)
    again,_=p.cluster_atoms(r,ix,2,11)
    torch.testing.assert_close(atoms,again,rtol=0,atol=0)
    torch.testing.assert_close(atoms.norm(dim=0),torch.ones(2))
    assert (torch.eye(4)[:2]@atoms).max(1).values.min()>.99
    assert not set(members[0].tolist()) & set(members[1].tolist())


def test_replacement_preserves_other_coordinates():
    model=p.SAE(3)
    old=model.dec.detach().clone(),model.enc.detach().clone(),model.bias.detach().clone()
    slots=torch.tensor([2,8])
    atoms=torch.eye(model.dec.shape[0])[:,:2]
    mask=torch.ones(model.dec.shape[1],dtype=torch.bool)
    mask[slots]=False
    p.replace(model,slots,atoms)
    torch.testing.assert_close(model.dec[:,mask],old[0][:,mask],rtol=0,atol=0)
    torch.testing.assert_close(model.enc[mask],old[1][mask],rtol=0,atol=0)
    torch.testing.assert_close(model.bias[mask],old[2][mask],rtol=0,atol=0)
    torch.testing.assert_close(model.dec[:,slots],atoms)
    torch.testing.assert_close(model.enc[slots],atoms.T)


def rows(worlds, configs):
    return [dict(world=w,rho=r,arm=a,mode=m,f=f,k=k,now=dict.fromkeys(p.KEYS,.2 if m=='cluster' else .5),later=dict.fromkeys(p.KEYS,.2 if m=='cluster' else .5),pool_rare=.02,candidate_rare=.04,score_s=0.,select_s=0.,member_rare=[.04,.04],member_counts=[20,20]) for w,r,a in itertools.product(worlds,p.RHOS,p.ARMS) for m,f,k in configs[a]]


def test_selection_gate_and_inventory():
    dev=rows(p.DEV,dict.fromkeys(p.ARMS,[('original',0.,0)]+[('cluster',*c) for c in p.GRID]))
    frozen=p.select(dev)
    assert all(v['config']==[.25,16] for v in frozen.values())
    with pytest.raises(ValueError):
        p.select(dev[:-1])
    conf=rows(p.CONF,{a:[(m,*frozen[a]['config']) for m in p.MODES] for a in p.ARMS})
    assert all(p.summarize(conf,frozen)[a]['now']['gate']['pass'] for a in p.ARMS)
    with pytest.raises(ValueError):
        p.summarize(conf[:-1],frozen)
    for row in conf:
        if row['mode']=='cluster': row['now']['pair_fpr']=.6
    assert not any(p.summarize(conf,frozen)[a]['now']['gate']['pass'] for a in p.ARMS)
