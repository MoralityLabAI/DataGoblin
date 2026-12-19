import numpy as np
import pytest

torch = pytest.importorskip('torch')
from Agonist import pkm_confirm as p  # noqa: E402
from Agonist.pkm_sequence import Sequence  # noqa: E402


def test_certificate_valid_and_corrupt():
    clean, bad = p.certificate(401), p.certificate(401, True)
    assert clean['certified'] and not clean['violation']
    assert not bad['certified']
    assert clean['error'] <= clean['bound']


def test_path_split():
    r,y = p.paths(401)
    train=r.sum(1)%2==0
    assert len(r)==4096 and len(y)==4096
    assert set(map(tuple,r[train].tolist())).isdisjoint(map(tuple,r[~train].tolist()))
    assert all(len(torch.unique(y[r[:,0]==j,1]))==16 for j in range(4))


def test_equal_adapter_parameters():
    x=torch.randint(32,(2,8))
    base=Sequence('dense',32,4,1)
    for arm in ('dense','pkm'):
        m=p.MatchedAdapter(base,arm)
        assert sum(z.numel() for z in m.parameters() if z.requires_grad)==3361
        assert torch.equal(m(x),base(x))


@pytest.mark.parametrize('arm',['decay','hysteresis'])
def test_migration_charge(arm):
    a=p.migration(401,arm,20)
    assert a['cost']==(20*a['misses']+20*a['loads'])/6144
    assert a['misses']<=6144


def test_gradient_measured_budget():
    a=p.budget_grad(401,'sample',.01)
    assert a['cpu']>=.01 and a['steps']>0 and np.isfinite(a['mse'])
