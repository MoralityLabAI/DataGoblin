"""Tests for label isolation, pursuit and frozen selection."""
import itertools

import pytest
import torch

import sae_muon03d as p


def test_residual_selector_ignores_labels():
    s = torch.linspace(0,1,p.N)
    active = s>.8
    for mode in ('random','residual'):
        a = p.choose(s,active,.125,17,mode)
        b = p.choose(s,~active,.125,17,mode)
        assert torch.equal(a,b) and a.unique().numel()==p.N//8
    assert active[p.choose(s,active,.125,17,'label')].all()


def test_pursuit_nonnegative_and_reconstruction_monotone():
    torch.set_num_threads(1)
    d = torch.eye(8)
    truth = torch.zeros(3,8)
    truth[:,[0,2,5]] = torch.tensor([.3,1.2,.7])
    initial = torch.zeros_like(truth)
    initial[:,0] = .1
    z = p.pursuit(d,truth,initial)
    torch.testing.assert_close(z,truth)
    assert (z>=0).all() and (z.count_nonzero(1)<=p.TOP).all()
    assert not p.pursuit(d,torch.zeros_like(truth),initial*0).count_nonzero()


def rows(worlds,choices):
    out=[]
    for w,r,a in itertools.product(worlds,p.RHOS,p.ARMS):
        for f,m in itertools.product(choices[a],p.MODES):
            v=dict.fromkeys(p.KEYS,.1)
            v['ablation']=.5 if m=='residual' else .8
            v['conditional_recall']=.6 if m=='residual' else .3
            out.append(dict(kind='fit',world=w,rho=r,arm=a,fraction=f,mode=m,metrics={'encoder':v,'pursuit':v},selected_rare=.02,pool_rare=.02,exposure=.02,score_s=0.,select_s=0.))
    return out


def test_selection_and_gate_fail_closed():
    r=rows(p.DEV,dict.fromkeys(p.ARMS,p.FRACTIONS))
    frozen=p.select(r)
    assert all(v['fraction']==.125 and v['feasible'] for v in frozen.values())
    with pytest.raises(ValueError):
        p.select(r[:-1])
    c=rows(p.CONF,dict.fromkeys(p.ARMS,(.125,)))
    c += [dict(kind='oracle',world=w,rho=r,metrics=dict.fromkeys(p.KEYS,.1)) for w,r in itertools.product(p.CONF,p.RHOS)]
    assert all(v['residual']['gate'] for v in p.summarize(c,frozen)['gates'].values())
    with pytest.raises(ValueError):
        p.summarize(c[:-1],frozen)
    for v in c:
        if v.get('mode')=='residual':
            v['metrics']['encoder']['fpr']=.2
    assert not any(v['residual']['gate'] for v in p.summarize(c,frozen)['gates'].values())
