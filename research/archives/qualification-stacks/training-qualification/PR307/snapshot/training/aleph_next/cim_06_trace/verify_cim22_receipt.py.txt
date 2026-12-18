"""CIM-22: fail-closed receipt verifier against verified CIM-20 CPU receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import verify_cuda_receipt as vcr

MIB = 1 << 20
ARMS = ("sync", "A", "B", "C")
WORKLOAD_ARMS = {"lru_all", "lru_loads", "zero_debt_all", "zero_debt_loads"}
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
C_TIMING_KEYS = (
    "setup_ns",
    "plan_ns",
    "preflight_ns",
    "allocate_ns",
    "demand_copy_ns",
    "readback_copy_ns",
    "wait_ns",
    "verify_ns",
    "execute_ns",
    "wall_ns",
)
C_MICRO_TIMING_KEYS = (
    "allocate_ns",
    "demand_copy_ns",
    "readback_copy_ns",
    "wait_ns",
    "verify_ns",
    "execute_ns",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite_nonneg(val):
    return type(val) in (int, float) and math.isfinite(val) and val >= 0


def _is_nonneg_int(val):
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


def _check_device_and_caps(receipt, device, allocator_mib, max_io_mib, gpu_name):
    require(receipt.get("device") == device, "device mismatch")
    require(isinstance(receipt.get("torch_version"), str) and receipt["torch_version"], "missing torch version")
    submitted = receipt.get("submitted_total")
    require(_is_nonneg_int(submitted), "invalid submitted bytes")
    if max_io_mib is not None:
        require(submitted <= max_io_mib * MIB, "I/O allowance exceeded")
    require(receipt.get("hidden_allocation_detected") is False, "hidden allocation detected or missing flag")
    if device.startswith("cuda:"):
        require(gpu_name in receipt.get("device_name", ""), "unexpected GPU")
        allocated = receipt.get("allocator_allocated_peak")
        reserved = receipt.get("allocator_reserved_peak")
        require(
            type(allocated) is int and type(reserved) is int and 0 < allocated <= reserved,
            "invalid allocator peaks",
        )
        require(reserved <= allocator_mib * MIB, "allocator cap exceeded")
    return submitted


def _check_group_telemetry(tel, arm, arm_name, z):
    for key in (
        "fence_groups",
        "paired_fence_groups",
        "single_fence_groups",
        "group_member_submissions",
        "physical_waits",
        "completed_groups",
        "unconfirmed_demand_bytes",
        "unconfirmed_readback_bytes",
        "allocator_check_calls",
        "hidden_allocation_events",
    ):
        require(_is_nonneg_int(tel.get(key)), f"invalid telemetry field {key}")
    require(_finite_nonneg(tel.get("wait_ns")), "invalid wait_ns")
    require(tel["unconfirmed_demand_bytes"] == 0, "unconfirmed demand bytes")
    require(tel["unconfirmed_readback_bytes"] == 0, "unconfirmed readback bytes")
    require(tel["hidden_allocation_events"] == 0, "hidden allocation event")
    require(tel["allocator_check_calls"] >= z["allocation_count"] and tel["allocator_check_calls"] > 0,
            "invalid allocator check count")
    fg = tel["fence_groups"]
    pfg = tel["paired_fence_groups"]
    sfg = tel["single_fence_groups"]
    gms = tel["group_member_submissions"]
    pw = tel["physical_waits"]
    cg = tel["completed_groups"]
    dsub = z["demand_submissions"]
    rsub = z["readback_submissions"]
    require(fg == pfg + sfg, "fence group sum mismatch")
    require(gms == 2 * pfg + sfg, "group membership formula mismatch")
    require(gms == dsub + rsub, "group membership != total submissions")
    require(cg == pw == fg, "completed groups / physical waits / fence groups mismatch")
    if arm == "C":
        require(pfg == dsub, "paired fence groups must equal demand submissions")
        if arm_name.endswith("_loads"):
            require(sfg == 0 and pw == dsub, "loads-only paired wait count mismatch")
        else:
            require(sfg == rsub - dsub and pw == rsub, "all-mode paired wait count mismatch")
    else:
        require(pfg == 0 and sfg == dsub + rsub and pw == dsub + rsub, "unpaired wait count mismatch")


def _check_arm_semantics(r, a, z, arm):
    require(len(z["boundaries"]) == r["steps"], "boundary count")
    require(z["demand_bytes"] <= z["reference_bytes"], "cumulative demand bound")
    require(
        all(0 <= actual <= ref and 0 <= used <= cap for actual, ref, used, cap, _, _ in z["boundaries"]),
        "boundary bound",
    )
    for kind, field in (("demand", "demand_bytes"), ("readback", "readback_bytes")):
        require(z[kind + "_attempted"] == z[kind + "_completed"] == z[field], "completion ledger")
    if a.endswith("_loads"):
        require(z["readback_bytes"] == z["demand_bytes"], "loads-only verification byte ledger")
        require(z["readback_submissions"] == z["demand_submissions"], "loads-only verification submission ledger")
    if arm == "C":
        require("demand_fences" not in z and "readback_fences" not in z,
                "arm C must not disguise physical waits as old fence fields")
        require(all(_finite_nonneg(z.get(k)) for k in C_TIMING_KEYS), "invalid arm C timings")
        _check_group_telemetry(z, arm, a, z)


def verify(
    receipt,
    regime,
    arm,
    device,
    cpu_ref=None,
    allocator_mib=128,
    max_io_mib=None,
    gpu_name="RTX 5080",
):
    """Fail-closed verifier for CIM-22 sync/A/B/C receipts."""
    require(regime in ("micro", "diagnostic", "single", "mixed"), "unknown regime")
    require(arm in ARMS, "unknown CIM-22 arm")
    require(receipt.get("cim22_arm") == arm, "arm mismatch")
    submitted = _check_device_and_caps(receipt, device, allocator_mib, max_io_mib, gpu_name)

    if regime == "micro":
        if cpu_ref is not None:
            vcr.verify(cpu_ref, "micro", "cpu", max_io_mib=max_io_mib)
            require(submitted == cpu_ref["submitted_total"], "micro submitted mismatch vs cpu_ref")
        require(submitted == 114081792, "micro submitted bytes")
        rows = receipt["rows"]
        require([r["bytes"] for r in rows] == [4096, 65536, MIB, 8 * MIB], "micro size roster")
        require(all(r["repeats"] == 5 for r in rows), "micro repeats")
        if arm == "C":
            require(receipt.get("schema") == "CIM22-micro-v1", "arm C micro schema")
            for r in rows:
                require(all(_finite_nonneg(r.get(k)) for k in C_MICRO_TIMING_KEYS), "invalid arm C micro timings")
                require(
                    r["fence_groups"] == 1
                    and r["paired_fence_groups"] == 1
                    and r["single_fence_groups"] == 0
                    and r["group_member_submissions"] == 2
                    and r["physical_waits"] == 1
                    and r["completed_groups"] == 1,
                    "invalid arm C micro wait counts",
                )
                require(r["allocator_check_calls"] >= 2 and r["hidden_allocation_events"] == 0,
                        "invalid arm C micro allocator telemetry")
        else:
            vcr.verify(receipt, "micro", device, allocator_mib, max_io_mib, gpu_name)
            tels = receipt.get("cim22_telemetry")
            require(isinstance(tels, list) and len(tels) == 4, "missing micro cim22_telemetry")
            for t in tels:
                require(
                    t["fence_groups"] == 2
                    and t["paired_fence_groups"] == 0
                    and t["single_fence_groups"] == 2
                    and t["group_member_submissions"] == 2
                    and t["physical_waits"] == 2
                    and t["completed_groups"] == 2
                    and t["hidden_allocation_events"] == 0,
                    "invalid unpaired micro telemetry",
                )
        return {
            "regime": regime,
            "arm": arm,
            "device": device,
            "submitted_bytes": submitted,
            "verdict": "CIM22_MICRO_GATE_PASS",
        }

    # Workload regimes: diagnostic, single, mixed
    expected_schema = "CIM22-v1" if (arm == "C" or regime == "diagnostic") else "CIM20-v1"
    require(receipt.get("schema") == expected_schema, "workload schema mismatch")
    require(receipt.get("regime") == regime, "workload regime mismatch")
    rows = receipt["rows"]

    if regime in ("single", "mixed"):
        require(cpu_ref is not None, f"verified CIM-20 CPU reference receipt required for {regime}")
        cpu_gate = vcr.verify(cpu_ref, regime, "cpu", max_io_mib=max_io_mib)
        require(submitted == cpu_ref["submitted_total"], "submitted workload byte count mismatch vs CPU ref")
        if arm != "C":
            vcr.verify(receipt, regime, device, allocator_mib, max_io_mib, gpu_name)
        require(receipt.get("repeats") == 3, "workload repeats")
        require(
            [(r["seed"], r["budget_kib"]) for r in rows] == [(s, k) for s in (20001, 20002) for k in (64, 128, 256)],
            "cell roster",
        )
        ref_rows = cpu_ref["rows"]
    else:
        require(receipt.get("repeats") == 2, "diagnostic repeats")
        require([(r["seed"], r["budget_kib"]) for r in rows] == [(20001, 64)], "diagnostic cell roster")
        cpu_gate = None
        ref_rows = None
        if cpu_ref is not None:
            cpu_gate = vcr.verify(cpu_ref, "single", "cpu")
            ref_rows = [r for r in cpu_ref["rows"] if (r["seed"], r["budget_kib"]) == (20001, 64)]
            require(len(ref_rows) == 1, "diagnostic row missing in CPU ref")

    tels = None if arm == "C" else receipt.get("cim22_telemetry")
    if arm != "C":
        require(isinstance(tels, list) and len(tels) == len(rows), "missing cim22_telemetry rows")

    total_waits = 0
    total_submissions = 0
    total_alloc_checks = 0
    for idx, r in enumerate(rows):
        arms = r["arms"]
        expected_wl = "single" if regime == "diagnostic" else regime
        require(r["regime"] == expected_wl and set(arms) == WORKLOAD_ARMS, "arm roster")
        for a, z in arms.items():
            _check_arm_semantics(r, a, z, arm)
            if arm != "C":
                tel = tels[idx]["arms"][a]
                _check_group_telemetry(tel, arm, a, z)
                total_waits += tel["physical_waits"]
                total_alloc_checks += tel["allocator_check_calls"]
            else:
                total_waits += z["physical_waits"]
                total_alloc_checks += z["allocator_check_calls"]
            total_submissions += z["demand_submissions"] + z["readback_submissions"]
        require(
            arms["lru_all"]["readback_bytes"] == arms["zero_debt_all"]["readback_bytes"],
            "full verification must cover matched requests",
        )

    det_sha = deterministic_digest(rows)
    require(det_sha == receipt.get("deterministic_sha256"), "deterministic receipt digest mismatch")
    sem_sha = semantic_digest(rows)
    require(sem_sha == receipt.get("semantic_sha256"), "semantic receipt digest mismatch")

    out = {
        "regime": regime,
        "arm": arm,
        "device": device,
        "cells": len(rows),
        "submitted_bytes": submitted,
        "total_arm_submissions": total_submissions,
        "total_arm_physical_waits": total_waits,
        "total_arm_allocator_checks": total_alloc_checks,
        "deterministic_sha256": det_sha,
        "semantic_sha256": sem_sha,
    }
    if ref_rows is not None:
        proj_got = project_semantic_rows(rows)
        proj_ref = project_semantic_rows(ref_rows)
        ref_sem_sha = semantic_digest(ref_rows)
        require(proj_got == proj_ref and sem_sha == ref_sem_sha, "CPU semantic projection parity mismatch")
        out["cpu_ref_deterministic_sha256"] = cpu_gate["deterministic_sha256"]
        out["cpu_ref_semantic_sha256"] = ref_sem_sha
    out["verdict"] = "CIM22_DIAGNOSTIC_PASS" if regime == "diagnostic" else "CIM22_SEMANTIC_PARITY_PASS"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--regime", required=True, choices=("micro", "diagnostic", "single", "mixed"))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--cpu-ref", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-name", default="RTX 5080")
    parser.add_argument("--allocator-mib", type=int, default=128)
    parser.add_argument("--max-io-mib", type=int, required=True)
    args = parser.parse_args()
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
