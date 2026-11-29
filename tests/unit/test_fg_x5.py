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
    token_draft,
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


def test_known_token_conditioning_beats_uninformative_frontier():
    # Eight independent cyclic contexts; each phase occurs in every split.
    # Teacher tokens are causal: current known token predicts the next offset.
    traces = []
    for i in range(8):
        ids = [(j+i) % 8 for j in range(24)]
        traces.append((torch.zeros(24, 16), ids))
    known = fit_head(traces[:4], 4, conditioning="known")
    blind = fit_head(traces[:4], 4)
    count = 0
    blind_count = 0
    for x, ids in traces[4:]:
        for i in range(len(ids)-H):
            p, _ = predict(known, x[i], known_token=ids[i])
            q, _ = predict(blind, x[i], known_token=ids[i])
            count += accepted(p, ids[i+1:i+H+1])
            blind_count += accepted(q, ids[i+1:i+H+1])
    assert count == 4*20*H
    assert blind_count < count/2
    with pytest.raises(ValueError, match="known token"):
        predict(known, traces[0][0][0])


def test_token_lookup_matches_tensor_predictions():
    traces = [(torch.zeros(20, 16), [(i+j) % 8 for i in range(20)]) for j in range(8)]
    h = fit_head(traces, 4, conditioning="token_only")
    for token in range(10):
        want, _ = predict(h, traces[0][0][0], known_token=token)
        assert token_draft(h, [token], H) == want
    assert token_draft({"condition": "repeat"}, [17], 2) == [17, 17]
