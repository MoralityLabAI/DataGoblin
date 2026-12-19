"""CIM-20 actual tensor payload and failure qualification (optional torch)."""
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
if ROOT.is_dir():
    sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")
import device_transfer as dt  # noqa: E402
import native_transfer as nt  # noqa: E402


def backend(cap=5, scratch=2, limit=1000, verify="all"):
    sizes = {0: 3, 1: 5, 2: 7}
    backing = {k: bytes((k + i) % 251 for i in range(n)) for k, n in sizes.items()}
    return dt.TensorBackend(backing, sizes, cap, scratch, dt.Target.cpu(), dt.Allowance(limit), verify)


def plan(b, requests, cap=None):
    return nt.make_plan(b.order, b.cap, b.cap if cap is None else cap, requests, b.sizes, b.generation, "lru")


def test_copies_and_hit_readback():
    for verify in dt.MODES:
        b = backend(verify=verify)
        try:
            p = plan(b, (0, 0, 2, 1, 1))
            b.execute(p)
            assert b.transferred == p.cost == 15
            assert b.readback == (23 if verify == "all" else 15)
            assert b.order == (1,) and b.used == 5 and b.peak == 5
            assert b.stats["demand_attempted"] == b.stats["demand_completed"] == 15
            assert b.stats["readback_attempted"] == b.stats["readback_completed"] == b.readback
            assert b.allowance.submitted == b.transferred + b.readback
            assert bytes(b._resident[1].tolist()) == b._backing[1]
        finally:
            b.close()


def test_stale_capacity_and_allowance_rejection():
    b = backend(limit=10)
    try:
        p = plan(b, (0,))
        b.cancel()
        with pytest.raises(ValueError, match="stale plan"):
            b.execute(p)
        p = plan(b, (1,))
        with pytest.raises(ValueError, match="capacity exceeds admitted"):
            b.execute(replace(p, cap=6))
        with pytest.raises(ValueError, match="invalid plan receipt"):
            b.execute(replace(p, cost=0))
        with pytest.raises(ValueError, match="allowance exceeded"):
            b.execute(plan(b, (2,)))
        assert not b.poisoned and b.order == () and b.allowance.submitted == 0
        b.execute(plan(b, (1,)))
        assert b.transferred == b.readback == 5
        with pytest.raises(ValueError, match="allowance exceeded"):
            b.execute(plan(b, (1,)))
        assert not b.poisoned and b.order == (1,) and b.generation == 2
    finally:
        b.close()


def test_demand_uncertain_completion():
    b = backend()
    try:
        p = plan(b, (1,))
        with pytest.raises(OSError, match="uncertain completion"):
            b.execute(p, fault=("demand", 2))
        assert b.poisoned and b.transferred == 2 and b.readback == 2
        assert b.stats["demand_attempted"] == 4 and b.stats["demand_completed"] == 2
        assert b.allowance.submitted == 6 and b.generation == 0
        with pytest.raises(RuntimeError, match="quarantined"):
            b.execute(p)
        assert b.allowance.submitted == 6
    finally:
        b.close()


def test_readback_uncertainty_and_corruption():
    b = backend()
    try:
        with pytest.raises(OSError, match="uncertain completion"):
            b.execute(plan(b, (1,)), fault=("readback", 1))
        assert b.poisoned and b.transferred == 2 and b.readback == 0
        assert b.stats["readback_attempted"] == 2 and b.stats["readback_completed"] == 0
    finally:
        b.close()
    b = backend()
    try:
        b.execute(plan(b, (0,)))
        b._resident[0][0] ^= 1
        with pytest.raises(RuntimeError, match="payload mismatch"):
            b.execute(plan(b, (0,)))
        assert b.poisoned and b.generation == 1 and b.transferred == 3
    finally:
        b.close()


def test_exhaustive_cpu_parity():
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    cases = 0
    for word in product(sizes, repeat=3):
        for caps in product((0, 2, 4), repeat=3):
            events = [((k,), 4 - cap) for k, cap in zip(word, caps, strict=True)]
            args = (events, backing, sizes, 5, 1, "zero_debt", dt.Target.cpu())
            a = dt.replay(*args, dt.Allowance(1000), "all", audit=True)
            b = dt.replay(*args, dt.Allowance(1000), "loads", audit=True)
            assert dt.ledger(a) == dt.ledger(b)
            assert a["demand_bytes"] <= a["reference_bytes"]
            assert a["readback_bytes"] == sum(sizes[k] for k in word)
            assert b["readback_bytes"] == b["demand_bytes"]
            cases += 1
    assert cases == 729


def test_cuda_requires_explicit_device_and_authorization():
    with pytest.raises(ValueError, match="explicit cuda:index"):
        dt.Target.authorized_cuda("cuda", 32)
    with pytest.raises(ValueError, match="allocator authorization"):
        dt.TensorBackend({0: b"x"}, {0: 1}, 1, 1, dt.Target(dt.torch.device("cuda:0")), dt.Allowance(10))
    if not dt.torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA device unavailable"):
            dt.Target.authorized_cuda("cuda:0", 32)
