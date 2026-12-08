"""CIM-21: fail-closed receipt gate against the pinned CIM-20 CPU experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MIB = 1 << 20
EXPECTED = {
    "single": ("eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db", 458791364),
    "mixed": ("c97400a443307795df9a2ef6c0d146c7f509b9273b19843d70c7b21d4c26fad6", 1360716400),
}
ARMS = {"lru_all", "lru_loads", "zero_debt_all", "zero_debt_loads"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(receipt, regime, device, allocator_mib=128, max_io_mib=None, gpu_name="RTX 5080"):
    """Validate successful receipts, not raw hardware measurements or fault journals."""
    require(regime in (*EXPECTED, "micro"), "unknown regime")
    require(receipt["device"] == device, "device mismatch")
    require(isinstance(receipt["torch_version"], str) and receipt["torch_version"], "missing torch version")
    submitted = receipt["submitted_total"]
    require(type(submitted) is int and submitted >= 0, "invalid submitted bytes")
    if max_io_mib is not None:
        require(submitted <= max_io_mib * MIB, "I/O allowance exceeded")
    if device.startswith("cuda:"):
        require(gpu_name in receipt["device_name"], "unexpected GPU")
        allocated, reserved = receipt["allocator_allocated_peak"], receipt["allocator_reserved_peak"]
        require(type(allocated) is int and type(reserved) is int and 0 < allocated <= reserved,
                "invalid allocator peaks")
        require(reserved <= allocator_mib * MIB, "allocator cap exceeded")
    rows = receipt["rows"]
    if regime == "micro":
        require(receipt["schema"] == "CIM20-micro-v1", "micro schema")
        require([r["bytes"] for r in rows] == [4096, 65536, MIB, 8 * MIB], "micro size roster")
        require(all(r["repeats"] == 5 for r in rows), "micro repeats")
        require(submitted == 114081792, "micro submitted bytes")
        require(all(all(type(r.get(k)) in (int, float) and 0 <= r[k] < float("inf") for k in (
            "allocate_ns", "demand_copy_ns", "demand_fence_ns", "readback_copy_ns", "readback_fence_ns",
            "verify_ns", "execute_ns")) for r in rows), "invalid micro timings")
        return {"regime": regime, "device": device, "submitted_bytes": submitted, "verdict": "MICRO_GATE_PASS"}
    require(receipt["schema"] == "CIM20-v1" and receipt["regime"] == regime, "workload schema")
    require(receipt["repeats"] == 3, "workload repeats")
    require([(r["seed"], r["budget_kib"]) for r in rows] == [
        (s, k) for s in (20001, 20002) for k in (64, 128, 256)], "cell roster")
    for r in rows:
        arms = r["arms"]
        require(r["regime"] == regime and set(arms) == ARMS, "arm roster")
        for a, z in arms.items():
            require(len(z["boundaries"]) == r["steps"], "boundary count")
            require(z["demand_bytes"] <= z["reference_bytes"], "cumulative demand bound")
            require(all(0 <= actual <= ref and 0 <= used <= cap for actual, ref, used, cap, _, _ in z["boundaries"]),
                    "boundary bound")
            for kind, field in (("demand", "demand_bytes"), ("readback", "readback_bytes")):
                require(z[kind + "_attempted"] == z[kind + "_completed"] == z[field], "completion ledger")
                require(z[kind + "_submissions"] == z[kind + "_fences"], "completion fence count")
            if a.endswith("_loads"):
                require(z["readback_bytes"] == z["demand_bytes"], "loads-only verification ledger")
        require(arms["lru_all"]["readback_bytes"] == arms["zero_debt_all"]["readback_bytes"],
                "full verification must cover matched requests")
    # Recompute from the full deterministic rows; do not trust the receipt's self-reported digest.
    raw = [{**{k: v for k, v in r.items() if k != "arms"},
            "arms": {a: {k: v for k, v in z.items() if not k.endswith("_ns")} for a, z in r["arms"].items()}}
           for r in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    expected_digest, expected_bytes = EXPECTED[regime]
    require(digest == receipt["deterministic_sha256"] == expected_digest, "CPU deterministic ledger mismatch")
    require(submitted == expected_bytes, "submitted workload byte count mismatch")
    return {"regime": regime, "device": device, "cells": len(rows), "submitted_bytes": submitted,
            "deterministic_sha256": digest, "verdict": "CPU_LEDGER_PARITY_PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--regime", required=True, choices=(*EXPECTED, "micro"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-name", default="RTX 5080")
    parser.add_argument("--allocator-mib", type=int, default=128)
    parser.add_argument("--max-io-mib", type=int, required=True)
    args = parser.parse_args()
    if args.allocator_mib <= 0 or args.max_io_mib <= 0:
        parser.error("positive limits required")
    data = json.loads(args.receipt.read_text(encoding="utf-8"))
    result = verify(data, args.regime, args.device, args.allocator_mib, args.max_io_mib, args.gpu_name)
    result["receipt_sha256"] = hashlib.sha256(args.receipt.read_bytes()).hexdigest()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
