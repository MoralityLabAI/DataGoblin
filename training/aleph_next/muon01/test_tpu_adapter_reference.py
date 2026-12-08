"""Independent PyTorch reference check for the CPU-executed TPU adapter."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from optimizer_placement import ARMS, uses_muon
from tpu_hybrid import TPUHybridOptimizer


@pytest.mark.parametrize("arm", ARMS)
def test_reference_updates_and_nonfinite_guard(arm):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(137)
    names = ["embed.weight", "blocks.0.q.weight", "blocks.1.q.weight", "blocks.10.up.weight",
             "blocks.11.q.weight", "blocks.12.down.weight", "blocks.13.o.weight", "norm.weight"]
    shapes = [(17, 8), (8, 8), (8, 8), (19, 8), (8, 8), (8, 19), (8, 8), (8,)]
    masters = [(n, torch.randn(s, generator=gen)) for n, s in zip(names, shapes, strict=True)]
    working = [(n, torch.nn.Parameter(w.clone())) for n, w in masters]
    backend = SimpleNamespace(device=torch.device("cpu"), sync=lambda: None)
    opt = TPUHybridOptimizer(masters, working, backend, arm=arm)
    opt.global_step = opt.adamw_step = opt.step = 1528
    opt.absolute_positions = 400_000_000
    refs = []
    for n, w in masters:
        r = torch.nn.Parameter(w.clone())
        m, v = opt.moments[n]
        if uses_muon(arm, n, w.shape):
            o = torch.optim.Muon([r], lr=2.5e-4, momentum=0.95, weight_decay=0.1,
                                 adjust_lr_fn="match_rms_adamw")
        else:
            o = torch.optim.AdamW([r], lr=2.5e-4, betas=(0.9, 0.95),
                                  weight_decay=0.1 if r.ndim >= 2 else 0, foreach=False)
            m.copy_(torch.randn(w.shape, generator=gen) * 0.01)
            v.copy_(torch.rand(w.shape, generator=gen) * 0.001 + 0.000001)
            o.state[r].update(step=torch.tensor(1528.0), exp_avg=m.clone(), exp_avg_sq=v.clone())
        refs.append((r, o))
    for step in range(3):
        opt.zero()
        for _ in range(2):
            for _, p in working:
                p.grad = torch.randn(p.shape, generator=gen) * (0.001 if step == 0 else 0.1)
            opt.accumulate()
        grads = [opt.grad_acc[n].clone() for n in names]
        norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
        clip = min(1, 1 / (norm + 1e-6))
        for (r, o), g in zip(refs, grads, strict=True):
            r.grad = g * clip
            o.step()
        receipt = opt.update(2.5e-4, positions_delta=16, valid_labels=13)
        assert abs(receipt["grad_norm"] - norm) < 1e-6 * max(norm, 1)
        for (n, w), (r, o) in zip(masters, refs, strict=True):
            torch.testing.assert_close(w, r, rtol=1e-6, atol=2e-7)
            m, v = opt.moments[n]
            state = o.state[r]
            torch.testing.assert_close(m, state["momentum_buffer" if v is None else "exp_avg"], rtol=1e-6, atol=1e-7)
            if v is not None:
                torch.testing.assert_close(v, state["exp_avg_sq"], rtol=1e-6, atol=1e-7)
        assert opt.adamw_step == 1529 + step and opt.absolute_positions == 400_000_000 + 16 * (step + 1)
    assert opt.muon_step == (0 if arm == "adamw" else 3)
    before = [w.clone() for _, w in masters]
    clocks = opt.clocks()
    for _, p in working:
        p.grad = torch.ones_like(p)
    opt.accumulate()
    opt.grad_acc[names[0]].view(-1)[0] = float("nan")
    with pytest.raises(FloatingPointError):
        opt.update(2.5e-4, positions_delta=16, valid_labels=13)
    assert opt.failed and opt.clocks() == clocks
    for (_, w), x in zip(masters, before, strict=True):
        torch.testing.assert_close(w, x, rtol=0, atol=0)
