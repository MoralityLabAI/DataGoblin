"""Independent checks for P2RL-02."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
spec = importlib.util.spec_from_file_location('p2rl02', Path(__file__).parents[1] / 'training/p2rl02/gym.py')
gym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gym)


def test_partitions():
    groups = []
    for x, y in gym.pools().values():
        assert len(x) == len(y)
        groups.append({min(tuple(r), tuple(1-b for b in r)) for r in x[:, :5].tolist()})
        for r, labels in zip(x.tolist(), y.tolist(), strict=True):
            v = r[0]
            for b, op, label in zip(r[1:5], r[5:], labels, strict=True):
                v = [v & b, v | b, v ^ b][op]
                assert v == label
    assert sum(map(len, groups)) == len(set.union(*groups)) == 16


def test_reward_trace():
    y = torch.tensor([[0, 1, 0, 1]])
    a = torch.tensor([[1, 1, 0, 1]])
    assert a[0, -1] == y[0, -1]
    assert not a.eq(y).all().item()


def test_cell_budget():
    model = gym.Policy()
    x, y = gym.pools()['dev']
    calls = []
    hook = model.cell.register_forward_hook(lambda _m, args, _out: calls.append(len(args[0])))
    for depth in (2, 'adaptive'):
        calls.clear()
        gym.rollout(model, x[:16], y[:16], depth, greedy=True)
        assert sum(calls) == 16 * 4 * 2
    hook.remove()


def test_smoke():
    torch.set_num_threads(1)
    rows = gym.run(0, True)
    assert len(rows) == 54
    assert all(r['split'] == 'dev' and r['n'] == 324 for r in rows)
    for pre in (0, 2, 4):
        zero = [r['pass1'] for r in rows if r['pre'] == pre and r['step'] == 0]
        assert len(set(zero)) == 1
