"""Qualification invariants for the synthetic P2RL pilot."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("p2rl", Path(__file__).parents[1] / "training/p2rl01/p2rl.py")
p2rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2rl)


def test_roots_disjoint():
    groups = [{tuple(x) for x in v[:, :3].tolist()} for v in p2rl.pools().values()]
    assert sum(map(len, groups)) == 1331
    assert len(set.union(*groups)) == 1331


def test_oracle():
    assert p2rl.oracle(torch.tensor([[2, 3, 4, 0, 1], [2, 3, 4, 1, 0]])).tolist() == [9, 10]


def test_compute_budget():
    model = p2rl.Policy()
    x = p2rl.pools()["dev"][:32]
    calls = []
    hook = model.cell.register_forward_hook(lambda _m, args, _out: calls.append(len(args[0])))
    model(x)
    assert sum(calls) == 64
    calls.clear()
    model(x, adaptive=True)
    assert sum(calls) == 64
    hook.remove()


def test_smoke():
    torch.set_num_threads(1)
    rows = p2rl.run(0, True)
    assert len(rows) == 171
    assert all(r["split"] == "dev" and r["n"] == 512 for r in rows)
    for pre in (0, 4, 16):
        zero = [r["pass1"] for r in rows if r["pre_updates"] == pre and r["step"] == 0 and r["depth"] == 2]
        assert len(set(zero)) == 1
        frozen = [r["pass1"] for r in rows
                  if r["pre_updates"] == pre and r["arm"] == "frozen" and r["depth"] == 2]
        assert len(set(frozen)) == 1
