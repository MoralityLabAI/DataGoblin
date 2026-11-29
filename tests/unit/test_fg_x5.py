"""FG-X5 independent policy and fitting checks."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.bpd_infer.fg_x5 import (  # noqa: E402
    H,
    accepted,
    choose,
    fit_controller,
    fit_geometry,
    fit_head,
    predict,
)


def test_first_rejection():
    assert accepted([2, 3, 4, 5], [2, 9, 4, 5]) == 1
    assert accepted([2, 3], [2, 3]) == 2
    assert accepted([], [2]) == 0


def test_parallel_head_and_policy():
    g = torch.Generator().manual_seed(17)
    traces = [(torch.randn(18, 16, generator=g), [(i+j) % 5 for i in range(18)]) for j in range(8)]
    head = fit_head(traces[:4], 4)
    basis = fit_geometry(traces[:4], 4)
    x = traces[-1][0][0]
    a, am = predict(head, x, fused=True)
    b, bm = predict(head, x, fused=False)
    assert a == b and torch.allclose(am, bm, atol=1e-5)
    assert len(a) == H
    costs = {i: 1.0+i/4 for i in range(H+1)}
    for bellman in (False, True):
        ctl = fit_controller(traces[4:6], head, basis, costs, bellman=bellman)
        assert choose(ctl, x, am, basis, 0) == 0
        assert 0 <= choose(ctl, x, am, basis, 2) <= 2
