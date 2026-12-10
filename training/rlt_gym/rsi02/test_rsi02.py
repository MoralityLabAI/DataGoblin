import importlib.util
from pathlib import Path

import pytest
import torch


def _load_sibling(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(filename))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PILOT = _load_sibling("rsi02_pilot", "pilot.py")
_KL = _load_sibling("rsi02_response_kl", "response_kl.py")
N, Policy, dataset, evaluate, teacher, train = (
    _PILOT.N,
    _PILOT.Policy,
    _PILOT.dataset,
    _PILOT.evaluate,
    _PILOT.teacher,
    _PILOT.train,
)
response_kl = _KL.response_kl


def test_split_custody_and_positive_headroom():
    data = dataset()
    boards = [tuple(b.tolist()) for x in data.values() for b in x[0]]
    assert len(boards) == len(set(boards)) == 1664
    for name, (b, q, g) in data.items():
        assert ((b[:, 0] > b[:, 1]) & (b[:, 1] > b[:, 2])).all().item() == (name == 'ood')
        assert torch.equal(b.gather(1, g[:, None]).flatten(), q)
    g = data['calibration'][2]
    p = teacher(g)
    for m in range(1, 9):
        assert torch.all(p[m] >= 0)
        assert torch.allclose(p[m].sum(-1), torch.ones_like(p[m][..., 0]), atol=1e-5)
        if m > 1:
            assert torch.allclose(p[m], p[m - 1] @ p[1][:, :N])
    assert (p[4][:, N].gather(1, g[:, None]).mean() - 1 / N) > 0.10


def test_matched_reference_work_and_fit():
    torch.set_num_threads(1)
    data = tuple(t[:16] for t in dataset()['train'])
    for arm in ('fixed_reference', 'moving_reference'):
        torch.manual_seed(19)
        model = Policy()
        before = model.embed.weight.detach().clone()
        r = train(model, data, arm, 42, 1)
        assert r['training_rows'] == r['reference_forward_rows'] == 160
        assert r['optimizer_steps'] == 1
        assert not torch.equal(before, model.embed.weight)
        assert 0 <= evaluate(model, data)['expected_accuracy'][0] <= 1


def test_response_kl_alignment_and_gradients():
    torch.manual_seed(7)
    s = torch.randn(1, 5, 8, requires_grad=True)
    t = torch.randn(1, 7, 8, requires_grad=True)
    sl = torch.tensor([[-100, -100, 3, 5, -100]])
    tl = torch.tensor([[-100, -100, -100, -100, 3, 5, -100]])
    for direction in ('forward', 'reverse'):
        loss = response_kl(s, t, sl, tl, direction=direction)
        assert loss.item() >= 0
        loss.backward()
        assert t.grad is None
        assert s.grad[:, [0, 3, 4]].abs().sum() == 0
        assert s.grad[:, [1, 2]].abs().sum() > 0
        s.grad.zero_()
    bad = tl.clone()
    bad[0, 5] = 6
    with pytest.raises(ValueError, match='alignment'):
        response_kl(s, t, sl, bad)
    # Different absolute positions, identical response logits => zero KL.
    tt = t.detach().clone()
    tt[:, 3:5] = s.detach()[:, 1:3]
    assert abs(response_kl(s, tt, sl, tl).item()) < 1e-6
