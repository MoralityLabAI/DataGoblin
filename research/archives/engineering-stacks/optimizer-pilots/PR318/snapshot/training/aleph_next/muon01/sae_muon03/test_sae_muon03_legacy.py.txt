import itertools

import pytest
import torch

import sae_muon03_probe as p


def test_zero_and_matched_rms():
    torch.set_num_threads(1)
    for shape in ((32, 48), (48, 32)):
        g = torch.randn(shape, generator=torch.Generator().manual_seed(7))
        for arm in p.ARMS[1:]:
            assert not p.direction(torch.zeros_like(g), arm).count_nonzero()
        z = p.rms_match(g)
        torch.testing.assert_close(z.square().mean().sqrt(), p.direction(g, 'native').square().mean().sqrt())


def test_oracle_counterfactual():
    a = p.dictionary(100)
    x, true = p.sample(a, 101, 256)
    assert (true.count_nonzero(dim=1)==p.TOP).all()
    assert torch.linalg.matrix_rank(a)==p.K
    w = torch.linalg.pinv(a.T)@torch.tensor([1.,1.]+[0.]*(p.K-2))
    delta = true[:, :2]@a[:, :2].T
    torch.testing.assert_close(delta@w, true[:, :2].sum(1), atol=3e-6, rtol=3e-6)
    torch.testing.assert_close((x-delta)@w, x@w-true[:, :2].sum(1), atol=3e-6, rtol=3e-6)
    assert torch.equal(p.assignment(a, a), torch.arange(p.K))


def test_inventory_and_selection():
    rows = [dict(world=w,seed=s,arm=a,lr=lr,final={'nmse':(lr-.003)**2})
            for w,s,a,lr in itertools.product(p.DEV,(p.FITS[0],),p.ARMS,p.GRID)]
    assert p.select(rows)[0]==dict.fromkeys(p.ARMS,.003)
    with pytest.raises(ValueError):
        p.select(rows[:-1])
    with pytest.raises(ValueError):
        p.select(rows[:-1]+rows[:1])


def test_matched_sparsity_and_finite_fit():
    torch.set_num_threads(1)
    metrics, d = p.fit(p.DEV[0],p.FITS[0],p.MATCH,.03)
    assert metrics['final']['l0']<=p.TOP
    assert metrics['final']['target_count']>0
    torch.testing.assert_close(d.norm(dim=0),torch.ones(p.H))
