"""Tests for exhaustive sparse recovery, coverage, and insertion controls."""
import itertools

import pytest
import torch

import sae_muon03e as p


def test_cone_exact_and_ladder():
    torch.set_num_threads(1)
    d = torch.eye(6)
    x = torch.tensor([[1., 2., 3., 0., 0., 0.], [0., 0., 0., 0., 0., 0.], [-1., 1., 0., 0., 0., 0.]])
    solver = p.Cone(d)
    ladder = solver.solve(x, ladder=True)
    assert solver.total == 6+15+20 and solver.skipped == 0
    assert all((z >= 0).all() and (z.count_nonzero(1) <= k).all() for k,z in enumerate(ladder, 1))
    errors = [(x.double()-z@d.double().T).square().sum(1) for z in ladder]
    assert all((a>=b).all() for a,b in zip(errors, errors[1:]))
    torch.testing.assert_close(solver.solve(x), x.clamp_min(0))


def test_dependent_support_handled():
    torch.set_num_threads(1)
    d = torch.cat((torch.eye(3), torch.eye(3)[:, :1]), dim=1)
    x = torch.tensor([[1., 2., 3.]])
    s = p.Cone(d)
    assert s.skipped > 0
    torch.testing.assert_close(s.solve(x)@d.T, x)


def test_matched_replacement():
    a = p.dictionary(8713, .9)
    d = p.SAE(9).dec.detach()
    slots = torch.tensor([8, 12])
    mask = torch.ones(d.shape[1], dtype=torch.bool)
    mask[slots] = False
    for mode in ('random', 'planted'):
        out = p.insertion(d, slots, a, 8713, mode)
        torch.testing.assert_close(out[:, mask], d[:, mask], rtol=0, atol=0)
        torch.testing.assert_close(out.norm(dim=0), torch.ones(d.shape[1]))
    torch.testing.assert_close(p.insertion(d, slots, a, 8713, 'planted')[:, slots], a[:, list(p.RARE)])


def test_inventory():
    rows = []
    for w,r,a,m in itertools.product(p.WORLDS,p.RHOS,p.ARMS,(*p.MODES,'oracle')):
        v = dict.fromkeys(p.KEYS,.1)
        v['ablation'] = .1 if m=='planted' else .5
        rows.append(dict(world=w,rho=r,arm=a,mode=m,metrics={'exact':v},cone_errors=[[.1,.2]]*3,paired_cf_error=.2,skipped=0))
    assert all(p.summarize(rows)[arm]['gate']['pass_gate'] for arm in p.ARMS)
    with pytest.raises(ValueError):
        p.summarize(rows[:-1])
    for row in rows:
        if row['mode']=='planted':
            row['metrics']['exact']['pair_fpr']=.2
    assert not any(p.summarize(rows)[arm]['gate']['pass_gate'] for arm in p.ARMS)
