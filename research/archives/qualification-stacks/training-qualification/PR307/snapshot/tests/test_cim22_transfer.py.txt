"""CIM-22 bounded synchronization, failure-quarantine, parity, and verifier tests."""
from __future__ import annotations

import copy
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
if ROOT.is_dir():
    sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")

import cim22_transfer as c22  # noqa: E402
import device_transfer as dt  # noqa: E402
import native_transfer as nt  # noqa: E402
import verify_cim22_receipt as v22  # noqa: E402


def make_backend(arm="C", cap=5, scratch=2, limit=1000, verify="all"):
    sizes = {0: 3, 1: 5, 2: 7}
    backing = {k: bytes((k + i) % 251 for i in range(n)) for k, n in sizes.items()}
    return c22.CIM22Backend(backing, sizes, cap, scratch, c22.Target.cpu(), c22.Allowance(limit), verify, arm=arm)


def make_plan(b, requests, cap=None):
    return nt.make_plan(b.order, b.cap, b.cap if cap is None else cap, requests, b.sizes, b.generation, "lru")


@pytest.mark.parametrize("arm", c22.ARMS)
def test_copies_hit_readback_and_wait_counts(arm):
    for verify in c22.MODES:
        b = make_backend(arm=arm, verify=verify)
        try:
            p = make_plan(b, (0, 0, 2, 1, 1))
            b.execute(p)
            assert b.transferred == p.cost == 15
            assert b.readback == (23 if verify == "all" else 15)
            assert b.order == (1,) and b.used == 5 and b.peak == 5
            assert b.stats["demand_attempted"] == b.stats["demand_completed"] == 15
            assert b.stats["readback_attempted"] == b.stats["readback_completed"] == b.readback
            assert b.unconfirmed_demand_bytes == 0 and b.unconfirmed_readback_bytes == 0
            assert b.allowance.submitted == b.transferred + b.readback
            assert bytes(b._resident[1].tolist()) == b._backing[1]

            dsub = b.stats["demand_submissions"]
            rsub = b.stats["readback_submissions"]
            assert b.stats["group_member_submissions"] == dsub + rsub
            assert b.stats["completed_groups"] == b.stats["physical_waits"] == b.stats["fence_groups"]
            if arm == "C":
                assert b.stats["paired_fence_groups"] == dsub
                if verify == "loads":
                    assert b.stats["single_fence_groups"] == 0
                    assert b.stats["physical_waits"] == dsub
                else:
                    assert b.stats["single_fence_groups"] == rsub - dsub
                    assert b.stats["physical_waits"] == rsub
                # Reduced allocator checks: only allocations + 1 plan boundary
                assert b.stats["allocator_check_calls"] == b.stats["allocation_count"] + 1
            else:
                assert b.stats["paired_fence_groups"] == 0
                assert b.stats["single_fence_groups"] == dsub + rsub
                assert b.stats["physical_waits"] == dsub + rsub
                if arm == "B":
                    assert b.stats["allocator_check_calls"] == b.stats["allocation_count"] + 1
                else:
                    assert b.stats["allocator_check_calls"] == b.stats["allocation_count"] + dsub + rsub
        finally:
            b.close()


@pytest.mark.parametrize("arm", c22.ARMS)
def test_stale_capacity_malformed_and_allowance_rejection(arm):
    b = make_backend(arm=arm, limit=10)
    try:
        p = make_plan(b, (0,))
        b.cancel()
        with pytest.raises(ValueError, match="stale plan"):
            b.execute(p)
        p = make_plan(b, (1,))
        with pytest.raises(ValueError, match="capacity exceeds admitted"):
            b.execute(replace(p, cap=6))
        with pytest.raises(ValueError, match="invalid plan receipt"):
            b.execute(replace(p, cost=0))
        with pytest.raises(ValueError, match="allowance exceeded"):
            b.execute(make_plan(b, (2,)))
        assert not b.poisoned and b.order == () and b.allowance.submitted == 0
        b.execute(make_plan(b, (1,)))
        assert b.transferred == b.readback == 5
        with pytest.raises(ValueError, match="allowance exceeded"):
            b.execute(make_plan(b, (1,)))
        assert not b.poisoned and b.order == (1,) and b.generation == 2
    finally:
        b.close()


def test_arm_c_failure_before_submission_quarantines():
    b = make_backend(arm="C")
    try:
        p = make_plan(b, (1,))
        with pytest.raises(OSError, match="before demand submission"):
            b.execute(p, fault=("before_demand", 2))
        assert b.poisoned and b.generation == 0
        # Chunk 1 (2 bytes) succeeded; chunk 2 failed before submission.
        assert b.transferred == 2 and b.readback == 2
        assert b.stats["demand_attempted"] == 2 and b.stats["demand_completed"] == 2
        assert b.stats["readback_attempted"] == 2 and b.stats["readback_completed"] == 2
        assert b.stats["completed_groups"] == 1 and b.stats["physical_waits"] == 1
        assert b.allowance.submitted == 4
        with pytest.raises(RuntimeError, match="quarantined"):
            b.execute(p)
        assert b.allowance.submitted == 4
    finally:
        b.close()


def test_arm_c_failure_between_paired_submissions_unconfirmed():
    b = make_backend(arm="C")
    try:
        p = make_plan(b, (1,))
        with pytest.raises(OSError, match="between paired submissions"):
            b.execute(p, fault=("between_pair", 2))
        assert b.poisoned and b.generation == 0
        # Chunk 1 completed (2B H2D + 2B D2H). Chunk 2 submitted 2B H2D only; left unconfirmed.
        assert b.transferred == 2 and b.readback == 2
        assert b.stats["demand_attempted"] == 4 and b.stats["demand_completed"] == 2
        assert b.stats["readback_attempted"] == 2 and b.stats["readback_completed"] == 2
        assert b.unconfirmed_demand_bytes == 2 and b.unconfirmed_readback_bytes == 0
        assert b.stats["completed_groups"] == 1 and b.stats["physical_waits"] == 1
        assert b.allowance.submitted == 6
        with pytest.raises(RuntimeError, match="quarantined"):
            b.execute(p)
        assert b.allowance.submitted == 6
    finally:
        b.close()


def test_arm_c_failed_wait_marks_entire_group_unconfirmed():
    b = make_backend(arm="C")
    try:
        p = make_plan(b, (1,))
        with pytest.raises(OSError, match="uncertain completion"):
            b.execute(p, fault=("wait", 2))
        assert b.poisoned and b.generation == 0
        # Chunk 2 submitted both H2D (2B) and D2H (2B); failed wait leaves BOTH unconfirmed.
        assert b.transferred == 2 and b.readback == 2
        assert b.stats["demand_attempted"] == 4 and b.stats["demand_completed"] == 2
        assert b.stats["readback_attempted"] == 4 and b.stats["readback_completed"] == 2
        assert b.unconfirmed_demand_bytes == 2 and b.unconfirmed_readback_bytes == 2
        assert b.stats["fence_groups"] == 2 and b.stats["completed_groups"] == 1
        assert b.stats["physical_waits"] == 1
        assert b.allowance.submitted == 8
        with pytest.raises(RuntimeError, match="quarantined"):
            b.execute(p)
    finally:
        b.close()


@pytest.mark.parametrize("arm", c22.ARMS)
def test_hit_readback_failure_and_payload_corruption(arm):
    b = make_backend(arm=arm, verify="all")
    try:
        b.execute(make_plan(b, (0,)))
        with pytest.raises(OSError, match="before readback submission"):
            b.execute(make_plan(b, (0,)), fault=("before_readback", b.stats["readback_submissions"] + 1))
        assert b.poisoned and b.generation == 1
    finally:
        b.close()

    b = make_backend(arm=arm, verify="all")
    try:
        b.execute(make_plan(b, (0,)))
        b._resident[0][0] ^= 1
        with pytest.raises(RuntimeError, match="payload mismatch"):
            b.execute(make_plan(b, (0,)))
        assert b.poisoned and b.generation == 1 and b.transferred == 3
        with pytest.raises(RuntimeError, match="quarantined"):
            b.execute(make_plan(b, (0,)))
    finally:
        b.close()


@pytest.mark.parametrize("arm", c22.ARMS)
def test_exhaustive_729_cpu_semantic_parity_all_arms(arm):
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    cases = 0
    for word in product(sizes, repeat=3):
        for caps in product((0, 2, 4), repeat=3):
            events = [((k,), 4 - cap) for k, cap in zip(word, caps, strict=True)]
            ref_a = dt.replay(events, backing, sizes, 5, 1, "zero_debt", dt.Target.cpu(), dt.Allowance(1000), "all")
            ref_l = dt.replay(events, backing, sizes, 5, 1, "zero_debt", dt.Target.cpu(), dt.Allowance(1000), "loads")
            rec_a, tel_a = c22.replay(
                events, backing, sizes, 5, 1, "zero_debt", c22.Target.cpu(), c22.Allowance(1000), "all", arm=arm,
                audit=True,
            )
            rec_l, tel_l = c22.replay(
                events, backing, sizes, 5, 1, "zero_debt", c22.Target.cpu(), c22.Allowance(1000), "loads", arm=arm,
                audit=True,
            )
            for k in c22.SEMANTIC_ARM_KEYS:
                assert rec_a[k] == ref_a.get(k, 0)
                assert rec_l[k] == ref_l.get(k, 0)
            assert tel_a["unconfirmed_demand_bytes"] == 0 and tel_a["unconfirmed_readback_bytes"] == 0
            assert tel_l["unconfirmed_demand_bytes"] == 0 and tel_l["unconfirmed_readback_bytes"] == 0
            assert tel_a["completed_groups"] == tel_a["physical_waits"] == tel_a["fence_groups"]
            assert tel_l["completed_groups"] == tel_l["physical_waits"] == tel_l["fence_groups"]
            assert tel_a["group_member_submissions"] == rec_a["demand_submissions"] + rec_a["readback_submissions"]
            assert tel_l["group_member_submissions"] == rec_l["demand_submissions"] + rec_l["readback_submissions"]
            if arm == "C":
                assert tel_l["physical_waits"] == rec_l["demand_submissions"]
                assert tel_a["physical_waits"] == rec_a["readback_submissions"]
            cases += 1
    assert cases == 729


def test_cuda_requires_explicit_device_and_authorization():
    with pytest.raises(ValueError, match="explicit cuda:index"):
        c22.Target.authorized_cuda("cuda", 32)
    with pytest.raises(ValueError, match="allocator authorization"):
        c22.CIM22Backend({0: b"x"}, {0: 1}, 1, 1, c22.Target(c22.torch.device("cuda:0")), c22.Allowance(10))
    if not c22.torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA device unavailable"):
            c22.Target.authorized_cuda("cuda:0", 32)


def test_verifier_micro_and_negative_gates():
    micro_c = c22.microbenchmark(c22.Target.cpu(), c22.Allowance(256 * c22.MIB), arm="C")
    micro_c["torch_version"] = str(c22.torch.__version__)
    gate = v22.verify(micro_c, "micro", "C", "cpu", max_io_mib=256)
    assert gate["verdict"] == "CIM22_MICRO_GATE_PASS"

    micro_b = c22.microbenchmark(c22.Target.cpu(), c22.Allowance(256 * c22.MIB), arm="B")
    micro_b["torch_version"] = str(c22.torch.__version__)
    gate_b = v22.verify(micro_b, "micro", "B", "cpu", max_io_mib=256)
    assert gate_b["verdict"] == "CIM22_MICRO_GATE_PASS"

    # Negative: hidden allocation detected
    bad = copy.deepcopy(micro_c)
    bad["hidden_allocation_detected"] = True
    with pytest.raises(ValueError, match="hidden allocation"):
        v22.verify(bad, "micro", "C", "cpu", max_io_mib=256)

    # Negative: forged physical_waits in arm C micro
    bad = copy.deepcopy(micro_c)
    bad["rows"][0]["physical_waits"] = 2
    with pytest.raises(ValueError, match="wait counts"):
        v22.verify(bad, "micro", "C", "cpu", max_io_mib=256)

    # Negative: simulated CUDA allocator cap overflow & wrong GPU
    cuda_sim = copy.deepcopy(micro_c)
    cuda_sim["device"] = "cuda:0"
    cuda_sim["device_name"] = "NVIDIA GeForce RTX 5080 Laptop GPU"
    cuda_sim["allocator_allocated_peak"] = 16 * c22.MIB
    cuda_sim["allocator_reserved_peak"] = 129 * c22.MIB
    with pytest.raises(ValueError, match="allocator cap exceeded"):
        v22.verify(cuda_sim, "micro", "C", "cuda:0", allocator_mib=128, max_io_mib=256)

    cuda_sim["allocator_reserved_peak"] = 24 * c22.MIB
    cuda_sim["device_name"] = "Other GPU"
    with pytest.raises(ValueError, match="unexpected GPU"):
        v22.verify(cuda_sim, "micro", "C", "cuda:0", allocator_mib=128, max_io_mib=256)


def test_verifier_diagnostic_and_corruption_rejections():
    diag_c = c22.benchmark(c22.Target.cpu(), c22.Allowance(256 * c22.MIB), "diagnostic", arm="C")
    diag_c["torch_version"] = str(c22.torch.__version__)
    gate = v22.verify(diag_c, "diagnostic", "C", "cpu", max_io_mib=256)
    assert gate["verdict"] == "CIM22_DIAGNOSTIC_PASS"

    # Negative: disguising physical waits as old demand_fences on arm C
    bad = copy.deepcopy(diag_c)
    bad["rows"][0]["arms"]["lru_loads"]["demand_fences"] = 1
    with pytest.raises(ValueError, match="disguise physical waits"):
        v22.verify(bad, "diagnostic", "C", "cpu", max_io_mib=256)

    # Negative: unconfirmed demand bytes > 0
    bad = copy.deepcopy(diag_c)
    bad["rows"][0]["arms"]["lru_loads"]["unconfirmed_demand_bytes"] = 4096
    with pytest.raises(ValueError, match="unconfirmed demand"):
        v22.verify(bad, "diagnostic", "C", "cpu", max_io_mib=256)

    # Negative: physical_waits != completed_groups
    bad = copy.deepcopy(diag_c)
    bad["rows"][0]["arms"]["lru_loads"]["physical_waits"] -= 1
    with pytest.raises(ValueError, match="completed groups / physical waits"):
        v22.verify(bad, "diagnostic", "C", "cpu", max_io_mib=256)

    # Negative: group_member_submissions != demand + readback submissions
    bad = copy.deepcopy(diag_c)
    bad["rows"][0]["arms"]["lru_loads"]["group_member_submissions"] -= 1
    with pytest.raises(ValueError, match="group membership"):
        v22.verify(bad, "diagnostic", "C", "cpu", max_io_mib=256)

    # Negative: semantic_sha256 tamper rejected
    bad = copy.deepcopy(diag_c)
    bad["semantic_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="semantic receipt digest mismatch"):
        v22.verify(bad, "diagnostic", "C", "cpu", max_io_mib=256)

    # Negative: I/O allowance exceeded
    with pytest.raises(ValueError, match="I/O allowance exceeded"):
        v22.verify(diag_c, "diagnostic", "C", "cpu", max_io_mib=1)
