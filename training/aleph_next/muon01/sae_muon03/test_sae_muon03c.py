"""Tests of the oracle, panel construction and predeclared sampling gates."""
import itertools

import pytest
import torch

import sae_muon03c as p


def test_oracle_noiseless():
    torch.set_num_threads(1)
    a = p.dictionary(p.WORLDS[0], .9)
    _, z = p.draws(a, .032, torch.Generator().manual_seed(17), 32)
    z[0].zero_()
    z[1, 34] = 0
    z[1] = 0
    z[1, 34] = .7
    x = z @ a.T
    torch.testing.assert_close(p.oracle(a, x), z, rtol=1e-4, atol=1e-5)


def test_oracle_residual_and_known_support():
    torch.set_num_threads(1)
    a = p.dictionary(p.WORLDS[1], .6)
    x, z = p.draws(a, .16, torch.Generator().manual_seed(22), 64)
    o, k = p.oracle(a, x), p.known_support(a, x, z)
    assert (o >= 0).all() and (o.count_nonzero(1) <= 3).all()
    assert ((x-o@a.T).square().sum(1) <= (x-k@a.T).square().sum(1)+1e-6).all()
    assert not bool((k[~(z>0)] != 0).any())


def test_panels_and_factor_cross():
    torch.set_num_threads(1)
    a = p.dictionary(p.WORLDS[0], .6)
    b = p.dictionary(p.WORLDS[0], .9)
    torch.testing.assert_close(a[:, :34], b[:, :34], rtol=0, atol=0)
    assert float(a[:, 34]@a[:, 0]) == pytest.approx(.6)
    assert float(b[:, 35]@b[:, 1]) == pytest.approx(.9)
    train, test, rare = p.panels(a, .032, p.WORLDS[0])
    n, e = (train[m][1] for m in p.MODES)
    assert n.shape == e.shape == (p.STEPS*p.BATCH,p.K)
    assert (n == e).all(1).sum() >= len(n)*.75
    assert (e[:,list(p.RARE)].sum(1)>0).float().mean() >= .25
    assert (rare[1][:,list(p.RARE)].sum(1)>0).all()
    assert test[0].shape[0] == p.N_TEST


def test_complete_inventory_and_gate_veto():
    configs = list(itertools.product(p.ARMS,p.MODES))+[(a,'oracle') for a in ('known_support','enumerated')]
    rows = [dict(world=w,rho=r,weight=f,arm=a,mode=m,nmse=.1,conditional_recall=.8 if m=='enriched' else .4,ablation=.4 if m=='enriched' else .8,readout=.5,effect_ratio=.5,amplitude_error=.5,fpr=.01,precision=.5,recall=.5) for w,r,f in itertools.product(p.WORLDS,p.RHOS,p.WEIGHTS) for a,m in configs]
    assert all(g['gate'] for g in p.summarize(rows)['gates'].values())
    with pytest.raises(ValueError):
        p.summarize(rows[:-1])
    for row in rows:
        if row['mode']=='enriched': row['fpr']=.1
    assert not any(g['gate'] for g in p.summarize(rows)['gates'].values())
