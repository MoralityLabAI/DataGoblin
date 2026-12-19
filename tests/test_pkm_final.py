import numpy as np
import pytest

torch = pytest.importorskip('torch')

from Agonist import pkm_final as f  # noqa: E402
from Agonist import pkm_fused as k  # noqa: E402
from Agonist import pkm_sequence as s  # noqa: E402


def test_abstention_calibration_disjoint():
    out=f.abstention()
    assert {r['seed'] for r in out['calibration_rows']}.isdisjoint(r['seed'] for r in out['test_rows'])
    assert out['test']['accepted']<=out['test']['total']
    assert out['test']['errors']<=out['test']['accepted']


def test_refinement_equivalence():
    out=f.incremental(307)
    assert len(out['rows'])==2
    assert out['deletion_classes']<=out['rows'][-1]['classes']


def test_policy_removal_can_merge():
    trans=np.array([[0,0],[1,2],[2,2]])
    labels=np.array([0,0,1])
    full,_=f.refine(trans,labels,[0,1])
    reduced,_=f.refine(trans,labels,[0])
    assert len(np.unique(full))==3 and len(np.unique(reduced))==2


@pytest.mark.parametrize('arm',['static','cumulative','decay'])
def test_cost_accounting(arm):
    out=f.online(307,arm)
    assert out['net']<=out['saved']<=1
    assert sum(f.hierarchy(307,'decay')['hits'])==6144


@pytest.mark.parametrize('arm',['random','sample','full'])
def test_gradient_budget(arm):
    out=f.gradients(307,arm,2000)
    assert 0<out['spent']<=2000 and np.isfinite(out['mse'])


def test_sequence_causal_and_rule():
    model=s.Sequence('pkm',16,4,2).eval()
    x=s.sequences(307,4)
    assert torch.equal(x[:,4],(x[:,0]+x[:,0]%4)%32)
    with torch.no_grad():
        a=model(x[:,:-1])
        altered=x[:,:-1].clone()
        altered[:,8:]=(altered[:,8:]+1)%32
        b=model(altered)
    assert torch.allclose(a[:,:8],b[:,:8],atol=1e-6)


def test_frozen_adapter_gate():
    base=s.Sequence('dense',16,4,1)
    model=s.Adapter(base,'pkm')
    x=s.sequences(307,4)[:,:-1]
    assert torch.equal(base(x),model(x))
    assert not any(p.requires_grad for p in base.parameters())
    model(x).sum().backward()
    assert model.gate.grad is not None


@pytest.mark.skipif(not k.supported(),reason='AVX2 unavailable')
def test_fused_odd_width(tmp_path):
    lib=k.build(tmp_path)
    r=k.measure(lib,307,67,4,'uniform')
    assert r['pair_error']==0 and r['oracle_error']<3e-6
