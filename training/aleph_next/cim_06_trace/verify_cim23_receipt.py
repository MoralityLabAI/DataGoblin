"""CIM-23: fail-closed receipt and factorial diagnostic gate verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import verify_cuda_receipt as vcr

MIB = 1 << 20
ARMS = ("P0S0", "P1S0", "P0S1", "P1S1")
WORKLOAD_ARMS = {"lru_all", "lru_loads", "zero_debt_all", "zero_debt_loads"}
DIAGNOSTIC_CELLS = (
    ("single", 20001, 64),
    ("single", 20001, 256),
    ("mixed", 20001, 128),
    ("mixed", 20001, 256),
)
SEMANTIC_ROW_KEYS = ("regime", "seed", "budget_kib", "steps")
SEMANTIC_ARM_KEYS = (
    "demand_bytes",
    "reference_bytes",
    "readback_bytes",
    "decisions",
    "boundaries",
    "peak_weight",
    "demand_attempted",
    "demand_completed",
    "demand_submissions",
    "readback_attempted",
    "readback_completed",
    "readback_submissions",
    "copy_chunks",
    "allocation_count",
)
TEL_NS_KEYS = ("gate_ns", "ref_ns", "choose_ns", "commit_ns", "planner_init_ns",
               "stream_create_ns", "wait_ns", "close_drain_ns")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite_nonneg(val):
    return type(val) in (int, float) and math.isfinite(val) and val >= 0


def _nonneg_int(val):
    return type(val) is int and val >= 0


def project_semantic_rows(rows):
    return [
        {
            **{k: r[k] for k in SEMANTIC_ROW_KEYS},
            "arms": {a: {k: z[k] for k in SEMANTIC_ARM_KEYS} for a, z in r["arms"].items()},
        }
        for r in rows
    ]


def semantic_digest(rows):
    raw = project_semantic_rows(rows)
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def deterministic_digest(rows):
    raw = [
        {
            **{k: v for k, v in r.items() if k != "arms"},
            "arms": {a: {k: v for k, v in z.items() if not k.endswith("_ns")} for a, z in r["arms"].items()},
        }
        for r in rows
    ]
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _check_stream_lifecycle(receipt, stream_factor, device, expected_backends):
    lc = receipt.get("stream_lifecycle")
    require(isinstance(lc, dict), "missing stream_lifecycle")
    require(lc.get("reusable") is (stream_factor == "S1"), "stream reusable flag mismatch")
    require(lc.get("poisoned") is False, "stream lifecycle poisoned")
    require(lc.get("outstanding_work") is False, "stream lifecycle outstanding_work")
    require(lc.get("active_holder") is False, "stream lifecycle still held")
    require(lc.get("acquires") == expected_backends and lc.get("releases") == expected_backends,
            "stream acquire/release count mismatch")
    if device.startswith("cuda:"):
        require(lc.get("has_factory") is True, "CUDA must use real stream factory")
    if lc.get("has_factory"):
        expected_streams = 1 if stream_factor == "S1" else expected_backends
        require(lc.get("streams_created") == expected_streams, "streams_created mismatch")
        require(lc.get("events_created") == expected_streams, "events_created mismatch")
        require(lc.get("close_drains") == expected_backends, "close_drains mismatch")
        require(_finite_nonneg(lc.get("stream_create_ns")), "invalid stream_create_ns")
        require(_finite_nonneg(lc.get("close_drain_ns")), "invalid close_drain_ns")
    return lc


def _check_common(receipt, arm, device, allocator_mib, max_io_mib, gpu_name):
    require(arm in ARMS, "unknown CIM-23 arm")
    planner_factor, stream_factor = arm[:2], arm[2:]
    require(receipt.get("cim23_arm") == arm, "cim23_arm mismatch")
    require(receipt.get("planner_factor") == planner_factor, "planner_factor mismatch")
    require(receipt.get("stream_factor") == stream_factor, "stream_factor mismatch")
    require(receipt.get("device") == device, "device mismatch")
    require(isinstance(receipt.get("torch_version"), str) and receipt["torch_version"], "missing torch version")
    require(receipt.get("hidden_allocation_detected") is False, "hidden allocation detected or missing flag")
    submitted = receipt.get("submitted_total")
    require(_nonneg_int(submitted), "invalid submitted_total")
    if max_io_mib is not None:
        require(submitted <= max_io_mib * MIB, "I/O allowance exceeded")
    if device.startswith("cuda:"):
        require(gpu_name in receipt.get("device_name", ""), "unexpected GPU")
        allocated = receipt.get("allocator_allocated_peak")
        reserved = receipt.get("allocator_reserved_peak")
        require(
            type(allocated) is int and type(reserved) is int and 0 < allocated <= reserved,
            "invalid allocator peaks",
        )
        require(reserved <= allocator_mib * MIB, "allocator cap exceeded")
    return planner_factor, stream_factor, submitted


def _check_arm_telemetry(r, a, z, tel, planner_factor):
    for k in TEL_NS_KEYS:
        require(_finite_nonneg(tel.get(k)), f"invalid telemetry timing {k}")
    require(_nonneg_int(tel.get("physical_waits")), "invalid physical_waits")
    require(_nonneg_int(tel.get("allocator_check_calls")), "invalid allocator_check_calls")
    require(tel.get("hidden_allocation_events") == 0, "hidden allocation event")
    require(tel["physical_waits"] == z["demand_submissions"] + z["readback_submissions"],
            "physical_waits must equal demand + readback submissions in arm B")
    require(tel["allocator_check_calls"] == z["allocation_count"] + r["steps"],
            "arm B allocator checks must equal allocations + plan boundaries")
    expected_direct = (
        planner_factor == "P1"
        and a.startswith("zero_debt")
        and r["regime"] == "single"
        and r["budget_kib"] == 256
    )
    require(
        tel.get("direct") is expected_direct,
        f"unexpected direct route flag for {r['regime']} {r['budget_kib']} {a}",
    )


def expected_diag_submitted(ref_row, repeats=2):
    arms = ref_row["arms"]
    audit = (
        arms["lru_all"]["demand_bytes"]
        + arms["lru_all"]["readback_bytes"]
        + arms["zero_debt_all"]["demand_bytes"]
        + arms["zero_debt_all"]["readback_bytes"]
    )
    one_rep = sum(z["demand_bytes"] + z["readback_bytes"] for z in arms.values())
    return audit + repeats * one_rep


def verify(
    receipt,
    regime,
    arm,
    device,
    cpu_ref=None,
    allocator_mib=128,
    max_io_mib=None,
    gpu_name="RTX 5080",
    diag_cell=None,
):
    require(regime in ("micro", "diag_cell", "single", "mixed"), "unknown regime")
    planner_factor, stream_factor, submitted = _check_common(
        receipt, arm, device, allocator_mib, max_io_mib, gpu_name
    )

    if regime == "micro":
        vcr.verify(receipt, "micro", device, allocator_mib, max_io_mib, gpu_name)
        if cpu_ref is not None:
            vcr.verify(cpu_ref, "micro", "cpu", max_io_mib=max_io_mib)
            require(submitted == cpu_ref["submitted_total"], "micro submitted mismatch vs cpu_ref")
        lc = _check_stream_lifecycle(receipt, stream_factor, device, expected_backends=24)
        tels = receipt.get("cim23_telemetry")
        require(isinstance(tels, list) and len(tels) == 4, "missing micro cim23_telemetry")
        for t in tels:
            require(
                t.get("physical_waits") == 2
                and t.get("allocator_check_calls") == 2
                and t.get("hidden_allocation_events") == 0
                and _finite_nonneg(t.get("wait_ns"))
                and _finite_nonneg(t.get("close_drain_ns")),
                "invalid micro cim23_telemetry",
            )
        return {
            "regime": "micro",
            "arm": arm,
            "device": device,
            "submitted_bytes": submitted,
            "streams_created": lc["streams_created"],
            "close_drains": lc["close_drains"],
            "verdict": "CIM23_MICRO_GATE_PASS",
        }

    rows = receipt["rows"]
    tels = receipt.get("cim23_telemetry")
    require(isinstance(tels, list) and len(tels) == len(rows), "missing cim23_telemetry rows")

    if regime == "diag_cell":
        require(receipt.get("schema") == "CIM23-diag-v1", "diag_cell schema mismatch")
        require(receipt.get("regime") == "diag_cell", "diag_cell regime mismatch")
        require(receipt.get("repeats") == 2, "diag_cell repeats mismatch")
        require(len(rows) == 1, "diag_cell must have exactly 1 row")
        r0 = rows[0]
        cell = (r0["regime"], r0["seed"], r0["budget_kib"])
        require(cell in DIAGNOSTIC_CELLS, "diagnostic cell not in predeclared roster")
        if diag_cell is not None:
            require(cell == tuple(diag_cell), "diagnostic cell mismatch")
        require(cpu_ref is not None, "verified full CIM-20 CPU reference receipt required for diag_cell")
        cpu_gate = vcr.verify(cpu_ref, r0["regime"], "cpu")
        ref_matches = [r for r in cpu_ref["rows"] if (r["regime"], r["seed"], r["budget_kib"]) == cell]
        require(len(ref_matches) == 1, "matching cell missing in CPU ref")
        ref_rows = ref_matches
        exp_sub = expected_diag_submitted(ref_matches[0], repeats=2)
        require(submitted == exp_sub, f"diag submitted mismatch: got {submitted}, expected {exp_sub}")
        require(receipt.get("preflight_expected_submitted") == exp_sub, "preflight_expected_submitted mismatch")
        lc = _check_stream_lifecycle(receipt, stream_factor, device, expected_backends=10)
    else:
        require(cpu_ref is not None, f"verified CIM-20 CPU reference receipt required for {regime}")
        cpu_gate = vcr.verify(cpu_ref, regime, "cpu", max_io_mib=max_io_mib)
        vcr.verify(receipt, regime, device, allocator_mib, max_io_mib, gpu_name)
        require(submitted == cpu_ref["submitted_total"], "submitted workload byte count mismatch vs CPU ref")
        ref_rows = cpu_ref["rows"]
        lc = _check_stream_lifecycle(receipt, stream_factor, device, expected_backends=84)

    for idx, r in enumerate(rows):
        arms = r["arms"]
        require(set(arms) == WORKLOAD_ARMS, "arm roster mismatch")
        for a, z in arms.items():
            require(len(z["boundaries"]) == r["steps"], "boundary count")
            require(z["demand_bytes"] <= z["reference_bytes"], "cumulative demand bound")
            require(
                all(0 <= actual <= ref and 0 <= used <= cap for actual, ref, used, cap, _, _ in z["boundaries"]),
                "boundary bound",
            )
            for kind, field in (("demand", "demand_bytes"), ("readback", "readback_bytes")):
                require(z[kind + "_attempted"] == z[kind + "_completed"] == z[field], "completion ledger")
                require(z[kind + "_submissions"] == z[kind + "_fences"], "completion fence count")
            if a.endswith("_loads"):
                require(z["readback_bytes"] == z["demand_bytes"], "loads-only verification ledger")
            _check_arm_telemetry(r, a, z, tels[idx]["arms"][a], planner_factor)
        require(
            arms["lru_all"]["readback_bytes"] == arms["zero_debt_all"]["readback_bytes"],
            "full verification must cover matched requests",
        )

    det_sha = deterministic_digest(rows)
    ref_det_sha = deterministic_digest(ref_rows)
    require(det_sha == receipt.get("deterministic_sha256") == ref_det_sha,
            "deterministic row parity mismatch vs verified CPU ref")
    sem_sha = semantic_digest(rows)
    ref_sem_sha = semantic_digest(ref_rows)
    require(
        project_semantic_rows(rows) == project_semantic_rows(ref_rows)
        and sem_sha == receipt.get("semantic_sha256") == ref_sem_sha,
        "semantic projection parity mismatch vs verified CPU ref",
    )

    return {
        "regime": regime,
        "arm": arm,
        "device": device,
        "cells": len(rows),
        "submitted_bytes": submitted,
        "deterministic_sha256": det_sha,
        "semantic_sha256": sem_sha,
        "cpu_ref_deterministic_sha256": cpu_gate["deterministic_sha256"],
        "streams_created": lc["streams_created"],
        "close_drains": lc["close_drains"],
        "verdict": "CIM23_DIAG_CELL_PASS" if regime == "diag_cell" else "CIM23_FULL_PARITY_PASS",
    }


def evaluate_diagnostic_gates(
    receipts_by_cell_arm,
    cpu_refs,
    device="cuda:0",
    allocator_mib=128,
    max_io_mib=512,
    gpu_name="RTX 5080",
    min_plan_reduction=0.30,
    min_alloc_reduction=0.25,
):
    """Verify all 16 factorial diagnostic receipts and evaluate primary planning/allocator gates."""
    gates = {}
    for cell in DIAGNOSTIC_CELLS:
        wl_regime = cell[0]
        for arm in ARMS:
            require((cell, arm) in receipts_by_cell_arm, f"missing diagnostic receipt for {cell} {arm}")
            rec = receipts_by_cell_arm[cell, arm]
            gates[cell, arm] = verify(
                rec,
                "diag_cell",
                arm,
                device,
                cpu_ref=cpu_refs[wl_regime],
                allocator_mib=allocator_mib,
                max_io_mib=max_io_mib,
                gpu_name=gpu_name,
                diag_cell=cell,
            )

    plan_reductions = {"S0": {}, "S1": {}}
    for s_fac, p0_arm, p1_arm in (("S0", "P0S0", "P1S0"), ("S1", "P0S1", "P1S1")):
        all_reds, loads_reds = [], []
        for cell in DIAGNOSTIC_CELLS:
            r0 = receipts_by_cell_arm[cell, p0_arm]["rows"][0]["arms"]
            r1 = receipts_by_cell_arm[cell, p1_arm]["rows"][0]["arms"]
            red_all = 1.0 - (r1["zero_debt_all"]["plan_ns"] / r0["zero_debt_all"]["plan_ns"])
            red_loads = 1.0 - (r1["zero_debt_loads"]["plan_ns"] / r0["zero_debt_loads"]["plan_ns"])
            all_reds.append(red_all)
            loads_reds.append(red_loads)
        combined = all_reds + loads_reds
        plan_reductions[s_fac] = {
            "all_mode_by_cell": all_reds,
            "loads_mode_by_cell": loads_reds,
            "median_all": statistics.median(all_reds),
            "median_loads": statistics.median(loads_reds),
            "median_combined": statistics.median(combined),
            "pass": (
                statistics.median(all_reds) >= min_plan_reduction
                and statistics.median(loads_reds) >= min_plan_reduction
                and statistics.median(combined) >= min_plan_reduction
            ),
        }

    alloc_reductions = {"P0": {}, "P1": {}}
    if device.startswith("cuda:"):
        for p_fac, s0_arm, s1_arm in (("P0", "P0S0", "P0S1"), ("P1", "P1S0", "P1S1")):
            reds = []
            for cell in DIAGNOSTIC_CELLS:
                res0 = receipts_by_cell_arm[cell, s0_arm]["allocator_reserved_peak"]
                res1 = receipts_by_cell_arm[cell, s1_arm]["allocator_reserved_peak"]
                reds.append(1.0 - (res1 / res0))
            alloc_reductions[p_fac] = {
                "by_cell": reds,
                "median": statistics.median(reds),
                "pass": statistics.median(reds) >= min_alloc_reduction,
            }
        alloc_pass = alloc_reductions["P0"]["pass"] and alloc_reductions["P1"]["pass"]
    else:
        alloc_pass = True

    plan_pass = plan_reductions["S0"]["pass"] and plan_reductions["S1"]["pass"]
    overall = plan_pass and alloc_pass
    return {
        "device": device,
        "cells": [list(c) for c in DIAGNOSTIC_CELLS],
        "plan_reduction_gate_min": min_plan_reduction,
        "alloc_reduction_gate_min": min_alloc_reduction,
        "plan_reductions": plan_reductions,
        "alloc_reductions": alloc_reductions,
        "plan_gate_pass": plan_pass,
        "alloc_gate_pass": alloc_pass,
        "verdict": "CIM23_DIAGNOSTIC_GATES_PASS" if overall else "CIM23_DIAGNOSTIC_GATES_FAIL",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path)
    parser.add_argument("--regime", choices=("micro", "diag_cell", "single", "mixed"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--cpu-ref", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-name", default="RTX 5080")
    parser.add_argument("--allocator-mib", type=int, default=128)
    parser.add_argument("--max-io-mib", type=int)
    parser.add_argument("--check-diagnostic-dir", type=Path)
    parser.add_argument("--cpu-ref-single", type=Path)
    parser.add_argument("--cpu-ref-mixed", type=Path)
    args = parser.parse_args()

    if args.check_diagnostic_dir is not None:
        if args.cpu_ref_single is None or args.cpu_ref_mixed is None:
            parser.error("--check-diagnostic-dir requires --cpu-ref-single and --cpu-ref-mixed")
        cpu_refs = {
            "single": json.loads(args.cpu_ref_single.read_text(encoding="utf-8")),
            "mixed": json.loads(args.cpu_ref_mixed.read_text(encoding="utf-8")),
        }
        receipts = {}
        for cell in DIAGNOSTIC_CELLS:
            wl_reg, seed, kib = cell
            for arm in ARMS:
                p = args.check_diagnostic_dir / f"diag_{wl_reg}_{seed}_{kib}_{arm}.json"
                receipts[cell, arm] = json.loads(p.read_text(encoding="utf-8"))
        summary = evaluate_diagnostic_gates(
            receipts,
            cpu_refs,
            device=args.device,
            allocator_mib=args.allocator_mib,
            max_io_mib=args.max_io_mib or 512,
            gpu_name=args.gpu_name,
        )
        print(json.dumps(summary, sort_keys=True))
        if summary["verdict"] != "CIM23_DIAGNOSTIC_GATES_PASS":
            raise SystemExit(2)
        return

    if args.receipt is None or args.regime is None or args.arm is None or args.max_io_mib is None:
        parser.error("receipt, --regime, --arm, and --max-io-mib required")
    if args.allocator_mib <= 0 or args.max_io_mib <= 0:
        parser.error("positive limits required")
    data = json.loads(args.receipt.read_text(encoding="utf-8"))
    cpu_ref = json.loads(args.cpu_ref.read_text(encoding="utf-8")) if args.cpu_ref is not None else None
    result = verify(
        data,
        args.regime,
        args.arm,
        args.device,
        cpu_ref=cpu_ref,
        allocator_mib=args.allocator_mib,
        max_io_mib=args.max_io_mib,
        gpu_name=args.gpu_name,
    )
    result["receipt_sha256"] = hashlib.sha256(args.receipt.read_bytes()).hexdigest()
    if args.cpu_ref is not None:
        result["cpu_ref_receipt_sha256"] = hashlib.sha256(args.cpu_ref.read_bytes()).hexdigest()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
