import importlib.util
from pathlib import Path

import torch
from torch.nn import functional as F

_PILOT_SPEC = importlib.util.spec_from_file_location(
    "rsi01_pilot", Path(__file__).resolve().with_name("pilot.py")
)
_PILOT = importlib.util.module_from_spec(_PILOT_SPEC)
assert _PILOT_SPEC and _PILOT_SPEC.loader
_PILOT_SPEC.loader.exec_module(_PILOT)
N, Policy, dataset, evaluate, fit, targets = (
    _PILOT.N,
    _PILOT.Policy,
    _PILOT.dataset,
    _PILOT.evaluate,
    _PILOT.fit,
    _PILOT.targets,
)


def test_split_custody():
    _, _, splits = dataset()
    roots = torch.cat(list(splits.values()))
    assert len(roots) == len(torch.unique(roots)) == 2304


def test_unlabeled_targets_and_exact_backup():
    torch.manual_seed(13)
    model = Policy()
    x, y, _ = dataset()
    x, y = x[:5], y[:5]
    xx, prior, ts, accepted = targets(model, x, y, 42)
    _, _, changed, _ = targets(model, x, (y + 1) % N, 42)
    with torch.no_grad():
        p = model(xx, prior).softmax(-1).reshape(-1, N + 1, N)
        k = p[:, :N]
    assert torch.allclose(ts["C_adjacent"], (p @ k).reshape(-1, N))
    assert torch.allclose(ts["D_power3"], (p @ k @ k).reshape(-1, N))
    for arm in ("B_vote", "C_adjacent", "D_power3", "G_adjacent_loop"):
        assert torch.equal(ts[arm], changed[arm])
    for t in ts.values():
        assert torch.all(t >= 0)
        assert torch.allclose(t.sum(-1), torch.ones(len(t)))
    assert 0 <= accepted <= len(xx)
    assert torch.equal(ts["E_checked"], ts["F_checked_loop"])


def test_fit_and_transition_counts():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    x, y, _ = dataset()
    model = Policy()
    before = model.enc.weight.detach().clone()
    p = torch.full_like(y[:256], N)
    assert fit(model, x[:256], p, F.one_hot(y[:256], N).float(), 1, 1, 21) == 2
    assert not torch.equal(before, model.enc.weight)
    r = evaluate(model, x[256:320], y[256:320], 2, 37)
    assert r["repair"][1] + r["break"][1] == 4 * 64
    assert abs((r["curve"][-1] - r["curve"][0]) * 64 - (r["repair"][0] - r["break"][0])) < 1e-5
    assert r["logical_passes_per_root"] == 10
