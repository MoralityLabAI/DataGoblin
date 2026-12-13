"""Offline CPU tests for DG-TPU-MUON-04 optimizers, transfer coalescing, K/V residency, and HBM guard."""

from __future__ import annotations

import copy

import pytest
import torch
from tpu_gram03.tpu_muon04_optimizers import (
    CanonicalWideBucketTPUOptimizer,
    CoalescedBucketTPUOptimizer,
    FailClosedHBMGuard,
    KVResidentCoalescedTPUOptimizer,
    StreamedSlabBucketTPUOptimizer,
    TransientSlabBucketTPUOptimizer,
    build_transfer_plan,
)
from tpu_hybrid import TPUHybridOptimizer


class _FakeCPUBackend:
    def __init__(self, mem_stats: dict[str, int] | None = None, limit: int = 16 * 2**30) -> None:
        self.device = torch.device("cpu")
        self.identity = {"backend": "cpu", "hardware": "fake", "memory_limit": limit}
        self._mem = mem_stats if mem_stats is not None else {
            "allocated_bytes.all.current": 4 * 2**30,
            "allocated_bytes.all.peak": 5 * 2**30,
        }

    def sync(self) -> None:
        pass

    def memory(self) -> dict[str, int]:
        return dict(self._mem)


def _make_toy_model_and_grads(
    seed: int = 137,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]], dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    # Include shapes matching every regime: embed, 1D norm, square, K/V (512x2048), tall, wide
    specs = [
        ("embed.weight", (128, 32), torch.float32),
        ("blocks.0.n1.weight", (32,), torch.float32),
        ("blocks.0.q.weight", (32, 32), torch.bfloat16),
        ("blocks.0.o.weight", (32, 32), torch.bfloat16),
        ("blocks.0.kp.weight", (16, 64), torch.bfloat16),
        ("blocks.0.v.weight", (16, 64), torch.bfloat16),
        ("blocks.0.gate.weight", (96, 32), torch.bfloat16),
        ("blocks.0.up.weight", (96, 32), torch.bfloat16),
        ("blocks.0.down.weight", (32, 96), torch.bfloat16),
        ("norm.weight", (32,), torch.float32),
    ]
    masters: list[tuple[str, torch.Tensor]] = []
    working: list[tuple[str, torch.Tensor]] = []
    grads: dict[str, torch.Tensor] = {}
    for name, shape, dev_dt in specs:
        w = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02
        p = w.to(dtype=dev_dt).clone()
        masters.append((name, w))
        working.append((name, p))
        grads[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.01
    return masters, working, grads


def _clone_pair(masters: list[tuple[str, torch.Tensor]], working: list[tuple[str, torch.Tensor]]):
    return [(n, w.clone()) for n, w in masters], [(n, p.clone()) for n, p in working]


def test_fail_closed_hbm_guard_rejects_missing_telemetry_and_over_cap() -> None:
    # Missing allocator keys (only bytes_limit fallback) must fail closed
    bad = _FakeCPUBackend(mem_stats={"bytes_limit": 16 * 2**30})
    guard = FailClosedHBMGuard(bad)
    with pytest.raises(RuntimeError, match="Missing TPU HBM allocator telemetry"):
        guard.check()

    # Over 85% cap must raise MemoryError
    over = _FakeCPUBackend(mem_stats={"allocated_bytes.all.peak": int(14.5 * 2**30)}, limit=16 * 2**30)
    guard_over = FailClosedHBMGuard(over, hbm_frac=0.85)
    with pytest.raises(MemoryError, match="exceeded 85% guard"):
        guard_over.check()


def test_transfer_plan_bounds_every_coalesced_segment() -> None:
    specs = [
        (0, "n1", (2048,), torch.float32),
        (1, "k0", (512, 2048), torch.float32),
        (2, "q0", (2048, 2048), torch.float32),
        (3, "mlp", (8960, 2048), torch.float32),  # 70 MiB -> oversized at 32 MiB
    ]
    plan = build_transfer_plan(specs, buffer_bytes=32 * 2**20)
    for seg in plan:
        if not seg.oversized:
            assert seg.total_elems * 4 <= 32 * 2**20
    assert sum(len(s.entries) for s in plan) == len(specs)
    assert any(s.oversized and s.entries[0][1] == "mlp" for s in plan)


def test_all_muon04_arms_match_scalar_tpu_hybrid_bitwise_on_cpu() -> None:
    backend = _FakeCPUBackend()
    m0, w0, grads = _make_toy_model_and_grads(seed=20261213)

    # 1. Scalar baseline
    ms, ws = _clone_pair(m0, w0)
    opt_s = TPUHybridOptimizer(ms, ws, backend, arm="muon", variant="prime_v012")
    for n, p in ws:
        p.grad = grads[n].to(dtype=p.dtype).clone()
    opt_s.accumulate()
    met_s = opt_s.update(2.5e-4, positions_delta=262144, valid_labels=261900)

    # 2. Canonical-wide bucket
    mb, wb = _clone_pair(m0, w0)
    opt_b = CanonicalWideBucketTPUOptimizer(mb, wb, backend)
    for n, p in wb:
        p.grad = grads[n].to(dtype=p.dtype).clone()
    opt_b.accumulate()
    met_b = opt_b.update(2.5e-4, positions_delta=262144, valid_labels=261900)

    # 3. Coalesced 16 MiB
    mc, wc = _clone_pair(m0, w0)
    opt_c = CoalescedBucketTPUOptimizer(mc, wc, backend, buffer_mib=16)
    for n, p in wc:
        p.grad = grads[n].to(dtype=p.dtype).clone()
    opt_c.accumulate()
    met_c = opt_c.update(2.5e-4, positions_delta=262144, valid_labels=261900)

    # 4. Partial K/V FP32 resident + Coalesced 16 MiB
    mk, wk = _clone_pair(m0, w0)
    opt_k = KVResidentCoalescedTPUOptimizer(mk, wk, backend, buffer_mib=16, kv_shape=(16, 64))
    for n, p in wk:
        p.grad = grads[n].to(dtype=p.dtype).clone()
    opt_k.accumulate()
    met_k = opt_k.update(2.5e-4, positions_delta=262144, valid_labels=261900)
    opt_k.sync_device_moments_to_host()

    # 5. Transient full-slab coalesced
    mt, wt = _clone_pair(m0, w0)
    opt_t = TransientSlabBucketTPUOptimizer(mt, wt, backend, host_workers=4)
    for n, p in wt:
        p.grad = grads[n].to(dtype=p.dtype).clone()
    opt_t.accumulate()
    met_t = opt_t.update(2.5e-4, positions_delta=262144, valid_labels=261900)

    # 6. Streamed LPT-scheduled pipeline + chunk-parallel AdamW + fused foreach_zero_
    ms2, ws2 = _clone_pair(m0, w0)
    opt_st = StreamedSlabBucketTPUOptimizer(ms2, ws2, backend, host_workers=4, adamw_workers=2)
    for n, p in ws2:
        p.grad = grads[n].to(dtype=p.dtype).clone()
    opt_st.accumulate()
    met_st = opt_st.update(2.5e-4, positions_delta=262144, valid_labels=261900)

    assert opt_k.kv_names == ["blocks.0.kp.weight", "blocks.0.v.weight"]
    for label, opt_x, met_x in (
        ("bucket", opt_b, met_b),
        ("coalesced16", opt_c, met_c),
        ("kv_res16", opt_k, met_k),
        ("transient_slab", opt_t, met_t),
        ("streamed_slab", opt_st, met_st),
    ):
        assert opt_x.clocks() == opt_s.clocks(), label
        assert abs(met_x["grad_norm"] - met_s["grad_norm"]) <= 1e-6, label
        for (ns, ws_t), (nx, wx_t) in zip(opt_s.named, opt_x.named, strict=True):
            assert ns == nx
            torch.testing.assert_close(wx_t, ws_t, rtol=0, atol=0)
            ms_t, vs_t = opt_s.moments[ns]
            mx_t, vx_t = opt_x.moments[nx]
            torch.testing.assert_close(mx_t, ms_t, rtol=0, atol=0)
            if vs_t is not None:
                torch.testing.assert_close(vx_t, vs_t, rtol=0, atol=0)


def test_injected_nonfinite_fails_closed_without_advancing_clocks() -> None:
    backend = _FakeCPUBackend()
    m0, w0, grads = _make_toy_model_and_grads(seed=7)
    grads["blocks.0.q.weight"][0, 0] = float("nan")
    for cls, kwargs in (
        (CoalescedBucketTPUOptimizer, {"buffer_mib": 16}),
        (TransientSlabBucketTPUOptimizer, {"host_workers": 4}),
        (StreamedSlabBucketTPUOptimizer, {"host_workers": 4, "adamw_workers": 2}),
    ):
        m_c, w_c = _clone_pair(m0, w0)
        opt = cls(m_c, w_c, backend, **kwargs)
        before_clocks = copy.deepcopy(opt.clocks())
        for n, p in w_c:
            p.grad = grads[n].to(dtype=p.dtype).clone()
        opt.accumulate()
        with pytest.raises(FloatingPointError):
            opt.update(2.5e-4, positions_delta=262144, valid_labels=261900)
        assert opt.failed is True
        assert opt.clocks() == before_clocks
    # Subsequent update call must also refuse
    with pytest.raises(RuntimeError, match="invalidated"):
        opt.update(2.5e-4, positions_delta=262144, valid_labels=261900)
