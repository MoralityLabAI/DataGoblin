"""CPU gates for DG-MUON-LOOP; no accelerator or real checkpoint."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from optimizer_placement import ARMS, aleph_shapes, placement_summary, uses_muon, validate_native_placement
from streamed_cuda import StreamedHostOptimizer


@pytest.mark.parametrize("arm,muon_params,muon_tensors,optimizer_bytes", [
    ("adamw", 0, 0, 7994818560),
    ("muon", 898629632, 98, 4400300032),
    ("muon_core", 655360000, 70, 5373378560),
    ("muon_shell", 243269632, 28, 7021740032),
])
def test_full_geometry(arm, muon_params, muon_tensors, optimizer_bytes):
    shapes = list(aleph_shapes(2048))
    s = validate_native_placement(shapes, 2048, arm)
    assert s["parameters"] == 999352320
    assert s["muon_parameters"] == muon_params
    assert s["muon_tensors"] == muon_tensors
    assert s["adamw_tensors"] + muon_tensors == 128
    assert s["optimizer_bytes"] == optimizer_bytes
    assert s["host_payload_bytes"] == 3997409280 + optimizer_bytes
    assert s == placement_summary(reversed(shapes), arm)
    assert s["groups"]["core"]["tensors"] == 70
    assert s["groups"]["answer"]["tensors"] == 14
    assert s["groups"]["embedding_norm"]["tensors"] == 30
    assert placement_summary(aleph_shapes(1024), arm)["parameters"] == 275018752


def test_invalid_placement():
    shapes = list(aleph_shapes(2048))
    with pytest.raises(ValueError):
        validate_native_placement(shapes[:-1], 2048, "muon_core")
    with pytest.raises(ValueError):
        placement_summary(shapes + [shapes[0]], "muon_shell")
    with pytest.raises(ValueError):
        uses_muon("muon_core", "blocks.14.q.weight", (4, 4))
    with pytest.raises(ValueError):
        uses_muon("muon_shell", "blocks.11.n1.weight", (4, 4))
    with pytest.raises(ValueError):
        uses_muon("unknown", "embed.weight", (4, 4))
    assert len({placement_summary(shapes, arm)["assignment_sha256"] for arm in ARMS}) == 4


@pytest.mark.parametrize("arm", ARMS)
def test_matched_updates(arm):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(137)
    names = ["embed.weight", "blocks.0.q.weight", "blocks.1.q.weight", "blocks.10.up.weight",
             "blocks.11.q.weight", "blocks.12.down.weight", "blocks.13.o.weight", "norm.weight"]
    dims = [(17, 8), (8, 8), (8, 8), (19, 8), (8, 8), (8, 19), (8, 8), (8,)]
    initial = [torch.randn(shape, generator=gen) for shape in dims]
    masters = [(n, w.clone()) for n, w in zip(names, initial, strict=True)]
    working = [(n, torch.nn.Parameter(w.clone())) for n, w in masters]
    opt = StreamedHostOptimizer(masters, working, arm=arm, chunk_elements=11)
    expected = {
        "adamw": set(),
        "muon": set(names[1:-1]),
        "muon_core": {names[2], names[3]},
        "muon_shell": {names[1], names[4], names[5], names[6]},
    }[arm]
    assert {n for n, yes in opt.muon.items() if yes} == expected
    assert {n for n, (_, v) in opt.moments.items() if v is None} == expected
    assert sum(x.numel() * x.element_size() for pair in opt.moments.values()
               for x in pair if x is not None) == opt.placement["optimizer_bytes"]
    ref = [torch.nn.Parameter(w.clone()) for w in initial]
    refs = []
    for name, p in zip(names, ref, strict=True):
        if name in expected:
            refs.append(torch.optim.Muon([p], lr=2.5e-4, momentum=0.95,
                                         weight_decay=0.1, adjust_lr_fn="match_rms_adamw"))
        else:
            refs.append(torch.optim.AdamW([p], lr=2.5e-4, betas=(0.9, 0.95),
                                          weight_decay=0.1 if p.ndim == 2 else 0.0, foreach=False))
    for step in range(1, 4):
        opt.zero()
        for _ in range(2):
            for _, p in working:
                p.grad = torch.randn(p.shape, generator=gen)
            opt.accumulate()
        grads = [opt.grad_acc[n].clone() for n in names]
        norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
        for p, g, r in zip(ref, grads, refs, strict=True):
            p.grad = g * min(1.0, 1.0 / (norm + 1e-6))
            r.step()
        result = opt.update(2.5e-4)
        assert opt.step == step
        assert abs(result["grad_norm"] - norm) <= 1e-5 * norm
        for (n, w), p, r in zip(masters, ref, refs, strict=True):
            torch.testing.assert_close(w, p, rtol=1e-6, atol=2e-7)
            m, v = opt.moments[n]
            state = r.state[p]
            torch.testing.assert_close(m, state["momentum_buffer" if n in expected else "exp_avg"],
                                       rtol=1e-6, atol=1e-7)
            if v is not None:
                torch.testing.assert_close(v, state["exp_avg_sq"], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("arm", ARMS)
def test_reused_core_parameter(arm):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(731)
    name = "blocks.1.q.weight"
    w = torch.randn((8, 8), generator=gen) * 0.1
    p = torch.nn.Parameter(w.clone())
    master = w.clone()
    opt = StreamedHostOptimizer([(name, master)], [(name, p)], arm=arm, chunk_elements=11)
    ref = torch.nn.Parameter(w.clone())
    x = torch.randn((3, 8), generator=gen)
    opt.zero()
    F.linear(F.linear(x, p), p).square().mean().backward()
    F.linear(F.linear(x, ref), ref).square().mean().backward()
    torch.testing.assert_close(p.grad, ref.grad, atol=0, rtol=0)
    norm = float(ref.grad.norm())
    ref.grad.mul_(min(1.0, 1.0 / (norm + 1e-6)))
    if arm in ("muon", "muon_core"):
        ref_opt = torch.optim.Muon([ref], lr=2.5e-4, momentum=0.95,
                                   weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    else:
        ref_opt = torch.optim.AdamW([ref], lr=2.5e-4, betas=(0.9, 0.95), weight_decay=0.1, foreach=False)
    ref_opt.step()
    opt.accumulate()
    opt.update(2.5e-4)
    assert len(opt.moments) == 1 and opt.step == 1
    torch.testing.assert_close(master, ref, atol=2e-7, rtol=1e-6)
