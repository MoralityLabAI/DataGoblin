"""Validate the new frontier ABI against existing Rust suffix execution."""
import pytest
import torch

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule
from Agonist.cpu_runner.fg_x5_native import FrontierSession
from Agonist.cpu_runner.speculation import TemporalSession


@pytest.mark.parametrize("dtype", ["fp32", "q4"])
def test_frontier_and_rollback(dtype):
    torch.set_num_threads(1)
    torch.manual_seed(137)
    cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype=dtype, pack_mode="prepacked16")
    pool = nb.NativePool(2, "os_default")
    try:
        word = schedule(2, 1)
        with (FrontierSession(model, pool, 128, word) as a,
              FrontierSession(model, pool, 128, word) as b,
              TemporalSession(model, pool, 128, word) as c):
            prompt = [1, 2, 3, 4]
            z, x = a.frontier(prompt)
            torch.testing.assert_close(z, c.suffix_logits(prompt), rtol=0, atol=0)
            b.frontier(prompt)
            za, xa = a.frontier([5, 6, 7])
            zb, xb = b.frontier([5])
            torch.testing.assert_close(za[0], zb[0], rtol=2e-4, atol=2e-4)
            torch.testing.assert_close(xa[0], xb[0], rtol=2e-4, atol=2e-4)
            assert x.shape == (4, 128)
            assert torch.isfinite(x).all()
            a.rewind(5)
            za, xa = a.frontier([9])
            zb, xb = b.frontier([9])
            torch.testing.assert_close(za, zb, rtol=2e-4, atol=2e-4)
            torch.testing.assert_close(xa, xb, rtol=2e-4, atol=2e-4)
    finally:
        model.close()
        pool.close()
