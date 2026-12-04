"""Independent checks for the campaign's synthetic oracle and routing contracts."""
import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')

from Agonist import pkm_campaign as c  # noqa: E402
from Agonist import pkm_route  # noqa: E402


def test_route_parity_and_dense_gradient():
    torch.manual_seed(41)
    m = pkm_route.Hop('cold')
    x, r = torch.arange(64), torch.arange(64) % 8
    expected, _, ids, _ = m(x, r)
    actual, _, _, new, weight = c.route(m, x, r)
    assert torch.equal(ids, new)
    assert torch.allclose(actual, expected)
    assert torch.allclose(weight.sum(-1), torch.ones(64))
    dense, _, _, _, _ = c.route(m, x, r, dense=True)
    dense.square().mean().backward()
    assert m.left.grad is not None and torch.isfinite(m.left.grad).all()


@pytest.mark.parametrize('seed', c.SEEDS)
def test_world_and_curriculum_receipt(seed):
    table, facts, test = c.facts(seed)
    assert len(facts) == 512
    assert len({(int(x), int(r)) for x,r,_ in facts}) == 512
    for x,a,b,y,mid in test.tolist():
        assert int(table[a,x]) == mid
        assert int(table[b,mid]) == y
    rows = c.curriculum(seed)['rows']
    assert len({r['root'] for r in rows}) == len(rows)
    for row in rows:
        v = row['spec']
        a,b,d = v['a'],v['b'],v['c']
        kind = row['kind']
        if kind == 0:
            answer = (a+b*d)%17
        elif kind == 1:
            answer = v['q'][v['p'][a]]
        elif kind == 2:
            answer = a+b
        else:
            answer = int(a>=b and d%2==0)
        assert row['gold'] == row['oracle'] == answer
        assert row['training_ready'] is False


def test_quantization_error_bound():
    t = torch.randn(16, 64, generator=torch.Generator().manual_seed(17))
    t[0].zero_()
    q, scale = c.quantize(t)
    assert q.dtype == torch.int8
    assert ((q.float()*scale-t).abs() <= scale/2+1e-6).all()


def test_runtime_oracle():
    rows = {r['mode']:r for r in c.runtime(41)['rows']}
    assert rows['fp32']['max_abs'] == 0
    assert rows['int8']['bytes'] < rows['fp16']['bytes'] < rows['fp32']['bytes']
    assert rows['int8']['argmax_agreement'] >= .95


def test_quant_restores_model():
    m = pkm_route.Hop('cold')
    before = {k:v.clone() for k,v in m.state_dict().items()}
    out = c.quant(m,41)
    assert len(out['rows']) == 3
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
