"""CIM-23 persistent planner, certified dispatch, stream lifecycle, and verifier tests."""
from __future__ import annotations

import copy
import shutil
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
if ROOT.is_dir():
    sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")

import cim23_runtime as c23  # noqa: E402
import device_transfer as dt  # noqa: E402
import native_transfer as nt  # noqa: E402
import persistent_planner as pp  # noqa: E402
import verify_cim23_receipt as v23  # noqa: E402


@pytest.fixture(scope="module")
def native_lib(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("C compiler (cc) unavailable")
    out = tmp_path_factory.mktemp("cim23_lib") / "libpersistent_placement.so"
    pp.build(out, cc="cc", sanitize=False)
    return out


def _tiny_fixture():
    sizes = {0: 3, 1: 5, 2: 7}
    backing = {k: bytes((k + i) % 251 for i in range(n)) for k, n in sizes.items()}
    return sizes, backing


def test_stream_owner_reuse_vs_per_backend_and_single_owner_enforcement():
    sizes, backing = _tiny_fixture()
    for factor, exp_streams in (("S0", 3), ("S1", 1)):
        fac = c23.FakeStreamFactory()
        owner = c23.make_stream_owner(c23.Target.cpu(), factor, fake_factory=fac)
        for _ in range(3):
            b = c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner, verify="all")
            try:
                p = nt.make_plan(b.order, b.cap, b.cap, (0, 1), sizes, b.generation, "lru")
                b.execute(p)
                assert owner.active_holder is b
                assert owner.outstanding_work is False
            finally:
                b.close()
            # No resident/scratch references or outstanding work remain after clean close.
            assert b._resident == {} and b.scratch is None
            assert owner.active_holder is None and owner.outstanding_work is False
        snap = owner.snapshot()
        assert snap["poisoned"] is False
        assert snap["streams_created"] == exp_streams
        assert snap["events_created"] == exp_streams
        assert snap["acquires"] == 3 and snap["releases"] == 3 and snap["close_drains"] == 3

    # Concurrent ownership on the same process-owned stream must fail closed.
    fac = c23.FakeStreamFactory()
    owner = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=fac)
    b1 = c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(100), owner)
    try:
        with pytest.raises(RuntimeError, match="concurrent stream ownership forbidden"):
            c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(100), owner)
    finally:
        b1.close()


def test_stream_owner_poisoned_on_failure_and_blocks_reuse():
    sizes, backing = _tiny_fixture()
    # 1. Partial transfer wait failure poisons stream owner permanently.
    fac = c23.FakeStreamFactory()
    owner = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=fac)
    b = c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner)
    try:
        p = nt.make_plan(b.order, b.cap, b.cap, (1,), sizes, b.generation, "lru")
        with pytest.raises(OSError, match="uncertain completion"):
            b.execute(p, fault=("demand", 2))
        assert b.poisoned and owner.poisoned
        assert b.stats["demand_attempted"] == 4 and b.stats["demand_completed"] == 2
        with pytest.raises(RuntimeError, match="stream owner poisoned"):
            b.execute(p)
    finally:
        b.close()
    assert owner.poisoned and owner.releases == 0 and owner.close_drains == 0
    with pytest.raises(RuntimeError, match="stream owner poisoned"):
        c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner)

    # 2. Payload corruption poisons stream owner permanently.
    fac2 = c23.FakeStreamFactory()
    owner2 = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=fac2)
    b2 = c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner2, verify="all")
    try:
        b2.execute(nt.make_plan(b2.order, b2.cap, b2.cap, (0,), sizes, b2.generation, "lru"))
        b2._resident[0][0] ^= 1
        with pytest.raises(RuntimeError, match="payload mismatch"):
            b2.execute(nt.make_plan(b2.order, b2.cap, b2.cap, (0,), sizes, b2.generation, "lru"))
        assert owner2.poisoned
    finally:
        b2.close()
    with pytest.raises(RuntimeError, match="stream owner poisoned"):
        c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner2)

    # 3. Incomplete stream query at close poisons stream owner permanently.
    fac3 = c23.FakeStreamFactory(fail_on=("query_incomplete", 1))
    owner3 = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=fac3)
    b3 = c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner3)
    with pytest.raises(RuntimeError, match="outstanding stream work at close"):
        b3.close()
    assert owner3.poisoned
    with pytest.raises(RuntimeError, match="stream owner poisoned"):
        c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(200), owner3)


def test_stale_capacity_malformed_and_allowance_rejection():
    sizes, backing = _tiny_fixture()
    owner = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=c23.FakeStreamFactory())
    b = c23.CIM23Backend(backing, sizes, 5, 2, c23.Target.cpu(), c23.Allowance(10), owner)
    try:
        p = nt.make_plan(b.order, b.cap, b.cap, (0,), sizes, b.generation, "lru")
        b.cancel()
        with pytest.raises(ValueError, match="stale plan"):
            b.execute(p)
        p = nt.make_plan(b.order, b.cap, b.cap, (1,), sizes, b.generation, "lru")
        with pytest.raises(ValueError, match="capacity exceeds admitted"):
            b.execute(replace(p, cap=6))
        with pytest.raises(ValueError, match="invalid plan receipt"):
            b.execute(replace(p, cost=0))
        with pytest.raises(ValueError, match="allowance exceeded"):
            b.execute(nt.make_plan(b.order, b.cap, b.cap, (2,), sizes, b.generation, "lru"))
        assert not b.poisoned and not owner.poisoned and b.order == () and b.allowance.submitted == 0
        b.execute(nt.make_plan(b.order, b.cap, b.cap, (1,), sizes, b.generation, "lru"))
        assert b.transferred == b.readback == 5 and b.generation == 2
    finally:
        b.close()
    assert not owner.poisoned


def test_full_fit_certified_direct_path_cold_empty_repeated(native_lib):
    sizes, backing = _tiny_fixture()  # inventory = 15 bytes
    legal = ((), (0,), (1,), (0, 2, 0))
    owner = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=c23.FakeStreamFactory())
    # budget=30, scratch=2, max_kv=5 => floor=23 >= 15 => certified direct path!
    with c23.CIM23Session(
        backing, sizes, 30, 2, "zero_debt", c23.Target.cpu(), c23.Allowance(500), owner,
        verify="all", planner_factor="P1", library=native_lib, legal=legal, max_kv=5,
    ) as sess:
        assert sess.direct is True and sess.planner is None
        for req, kv in (((), 0), ((0,), 2), ((0, 2, 0), 5), ((1,), 1), ((), 5)):
            plan = sess.step(req, kv, audit=True)
            assert plan.name == "actual_lru"
            assert all(op in ("cap", "hit", "load") for op, _ in plan.ops)
        assert sess.backend.transferred == sess.reference == 15
    assert owner.snapshot()["poisoned"] is False and owner.snapshot()["close_drains"] == 1


def test_declaration_rejection_and_native_ticket_abort_on_fault(native_lib):
    sizes, backing = _tiny_fixture()
    legal = ((0,), (1,))
    owner = c23.make_stream_owner(c23.Target.cpu(), "S1", fake_factory=c23.FakeStreamFactory())
    # budget=8, scratch=2, max_kv=2 => floor=4 < 8 (inventory 0+1=8) => non-certified native planner
    with c23.CIM23Session(
        backing, sizes, 8, 2, "zero_debt", c23.Target.cpu(), c23.Allowance(500), owner,
        verify="all", planner_factor="P1", library=native_lib, legal=legal, max_kv=2,
    ) as sess:
        assert sess.direct is False and sess.planner is not None
        # Declaration rejections before mutation
        with pytest.raises(ValueError, match="undeclared schedule"):
            sess.step((2,), 0)
        with pytest.raises(ValueError, match="KV envelope exceeded"):
            sess.step((0,), 3)
        assert sess.history == [] and not sess.failed and not owner.poisoned

        # Commit step 1 cleanly
        sess.step((0,), 0, audit=True)
        state1, _ = sess.planner.snapshot()
        assert state1[0] == 1 and state1[2] == 0

        # Fault mid-transfer on step 2 -> aborts native ticket, poisons session & stream owner
        with pytest.raises(OSError, match="uncertain completion"):
            sess.step((1,), 0, fault=("demand", 3))
        state2, _ = sess.planner.snapshot()
        assert state2[0] == 1 and state2[2] == 0  # ticket aborted, history count unchanged
        assert sess.failed and owner.poisoned
        with pytest.raises(RuntimeError, match="session unavailable"):
            sess.step((0,), 0)

    # Stream owner remains poisoned after session exit
    assert owner.poisoned
    with pytest.raises(RuntimeError, match="stream owner poisoned"):
        c23.CIM23Session(
            backing, sizes, 8, 2, "zero_debt", c23.Target.cpu(), c23.Allowance(500), owner,
            verify="all", planner_factor="P1", library=native_lib, legal=legal, max_kv=2,
        )


@pytest.mark.parametrize("arm", c23.ARMS)
def test_exhaustive_729_variable_capacity_parity_all_arms(arm, native_lib):
    planner_factor, stream_factor = c23.arm_factors(arm)
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    legal = tuple((k,) for k in sizes)
    max_kv = 4
    cases = 0
    for word in product(sizes, repeat=3):
        for caps in product((0, 2, 4), repeat=3):
            events = [((k,), 4 - cap) for k, cap in zip(word, caps, strict=True)]
            ref_a = dt.replay(events, backing, sizes, 5, 1, "zero_debt", dt.Target.cpu(), dt.Allowance(1000), "all")
            ref_l = dt.replay(events, backing, sizes, 5, 1, "zero_debt", dt.Target.cpu(), dt.Allowance(1000), "loads")
            owner = c23.make_stream_owner(c23.Target.cpu(), stream_factor, fake_factory=c23.FakeStreamFactory())
            rec_a, tel_a = c23.replay(
                events, backing, sizes, 5, 1, "zero_debt", c23.Target.cpu(), c23.Allowance(1000), owner,
                verify="all", planner_factor=planner_factor, library=native_lib, legal=legal, max_kv=max_kv,
                audit=True,
            )
            rec_l, tel_l = c23.replay(
                events, backing, sizes, 5, 1, "zero_debt", c23.Target.cpu(), c23.Allowance(1000), owner,
                verify="loads", planner_factor=planner_factor, library=native_lib, legal=legal, max_kv=max_kv,
                audit=True,
            )
            for k in c23.SEMANTIC_ARM_KEYS:
                assert rec_a[k] == ref_a.get(k, 0)
                assert rec_l[k] == ref_l.get(k, 0)
            snap = owner.snapshot()
            assert snap["poisoned"] is False and snap["acquires"] == 2 and snap["releases"] == 2
            assert snap["streams_created"] == (1 if stream_factor == "S1" else 2)
            assert tel_a["physical_waits"] == rec_a["demand_submissions"] + rec_a["readback_submissions"]
            assert tel_l["physical_waits"] == rec_l["demand_submissions"] + rec_l["readback_submissions"]
            cases += 1
    assert cases == 729


def test_verifier_micro_diag_and_negative_gates(native_lib):
    # Micro positive + negative
    micro_p1s1 = c23.microbenchmark(
        c23.Target.cpu(), c23.Allowance(256 * c23.MIB), "P1S1", fake_factory=c23.FakeStreamFactory()
    )
    micro_p1s1["torch_version"] = str(c23.torch.__version__)
    gate = v23.verify(micro_p1s1, "micro", "P1S1", "cpu", max_io_mib=256)
    assert gate["verdict"] == "CIM23_MICRO_GATE_PASS" and gate["streams_created"] == 1

    bad = copy.deepcopy(micro_p1s1)
    bad["stream_lifecycle"]["streams_created"] = 24
    with pytest.raises(ValueError, match="streams_created mismatch"):
        v23.verify(bad, "micro", "P1S1", "cpu", max_io_mib=256)

    bad = copy.deepcopy(micro_p1s1)
    bad["stream_lifecycle"]["poisoned"] = True
    with pytest.raises(ValueError, match="stream lifecycle poisoned"):
        v23.verify(bad, "micro", "P1S1", "cpu", max_io_mib=256)

    bad = copy.deepcopy(micro_p1s1)
    bad["hidden_allocation_detected"] = True
    with pytest.raises(ValueError, match="hidden allocation"):
        v23.verify(bad, "micro", "P1S1", "cpu", max_io_mib=256)

    # Diagnostic gate threshold evaluator (simulated CUDA peaks + timings on real CPU single/mixed ref)
    ref_single = dt.benchmark(dt.Target.cpu(), dt.Allowance(512 * c23.MIB), "single")
    ref_single["torch_version"] = str(c23.torch.__version__)
    ref_mixed = dt.benchmark(dt.Target.cpu(), dt.Allowance(1536 * c23.MIB), "mixed")
    ref_mixed["torch_version"] = str(c23.torch.__version__)
    cpu_refs = {"single": ref_single, "mixed": ref_mixed}

    # Test single diag_cell verification for P1S1 on full-fit cell (single, 20001, 256)
    rec = c23.benchmark(
        c23.Target.cpu(), c23.Allowance(512 * c23.MIB), "diag_cell", "P1S1", library=native_lib,
        diag_regime="single", diag_seed=20001, diag_budget_kib=256, fake_factory=c23.FakeStreamFactory(),
    )
    rec["torch_version"] = str(c23.torch.__version__)
    dgate = v23.verify(rec, "diag_cell", "P1S1", "cpu", cpu_ref=ref_single, max_io_mib=512)
    assert dgate["verdict"] == "CIM23_DIAG_CELL_PASS" and dgate["streams_created"] == 1
    assert rec["cim23_telemetry"][0]["arms"]["zero_debt_all"]["direct"] is True

    # Negative: corrupted submitted_total rejected
    bad_rec = copy.deepcopy(rec)
    bad_rec["submitted_total"] += 1
    with pytest.raises(ValueError, match="diag submitted mismatch"):
        v23.verify(bad_rec, "diag_cell", "P1S1", "cpu", cpu_ref=ref_single, max_io_mib=512)

    # Negative: simulated CUDA allocator cap overflow rejected
    sim = copy.deepcopy(rec)
    sim["device"] = "cuda:0"
    sim["device_name"] = "NVIDIA GeForce RTX 5080 Laptop GPU"
    sim["allocator_allocated_peak"] = 182784
    sim["allocator_reserved_peak"] = 129 * c23.MIB
    with pytest.raises(ValueError, match="allocator cap exceeded"):
        v23.verify(sim, "diag_cell", "P1S1", "cuda:0", cpu_ref=ref_single, allocator_mib=128, max_io_mib=512)

    # Verify evaluate_diagnostic_gates fails when planning reduction < 30%
    fake_all = {}
    for cell in c23.DIAGNOSTIC_CELLS:
        wl_reg, seed, kib = cell
        base_rec = c23.benchmark(
            c23.Target.cpu(), c23.Allowance(512 * c23.MIB), "diag_cell", "P0S0",
            diag_regime=wl_reg, diag_seed=seed, diag_budget_kib=kib, fake_factory=c23.FakeStreamFactory(),
        )
        base_rec["torch_version"] = str(c23.torch.__version__)
        for arm in c23.ARMS:
            r = copy.deepcopy(base_rec)
            pf, sf = c23.arm_factors(arm)
            r["cim23_arm"], r["planner_factor"], r["stream_factor"] = arm, pf, sf
            r["stream_lifecycle"]["reusable"] = sf == "S1"
            r["stream_lifecycle"]["streams_created"] = 1 if sf == "S1" else 10
            r["stream_lifecycle"]["events_created"] = 1 if sf == "S1" else 10
            for a_name, tel in r["cim23_telemetry"][0]["arms"].items():
                tel["direct"] = pf == "P1" and a_name.startswith("zero_debt") and (wl_reg, kib) == ("single", 256)
            for a_name in ("zero_debt_all", "zero_debt_loads"):
                r["rows"][0]["arms"][a_name]["plan_ns"] = 1_000_000 if pf == "P0" else 900_000  # only 10% -> FAIL
            fake_all[cell, arm] = r
    ev_fail = v23.evaluate_diagnostic_gates(fake_all, cpu_refs, device="cpu")
    assert ev_fail["verdict"] == "CIM23_DIAGNOSTIC_GATES_FAIL" and ev_fail["plan_gate_pass"] is False

    # Now give P1 50% planning reduction -> PASS
    for (_cell, arm), r in fake_all.items():
        if arm.startswith("P1"):
            for a_name in ("zero_debt_all", "zero_debt_loads"):
                r["rows"][0]["arms"][a_name]["plan_ns"] = 500_000
    ev_pass = v23.evaluate_diagnostic_gates(fake_all, cpu_refs, device="cpu")
    assert ev_pass["verdict"] == "CIM23_DIAGNOSTIC_GATES_PASS" and ev_pass["plan_gate_pass"] is True
