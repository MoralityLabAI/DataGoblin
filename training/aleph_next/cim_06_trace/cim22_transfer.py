"""CIM-22: bounded CUDA synchronization-cost executor (arms sync, A, B, C)."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import native_transfer as nt
import torch

MIB = 1 << 20
MODES = ("all", "loads")
POLICIES = ("lru", "zero_debt")
SEEDS = (20001, 20002)
ARMS = ("sync", "A", "B", "C")
DIAGNOSTIC_SEED = 20001
DIAGNOSTIC_BUDGET_KIB = 64
DIAGNOSTIC_REPEATS = 2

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
TELEMETRY_KEYS = (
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
    "wait_ns",
)


def project_semantic_rows(rows):
    """Project rows to timing- and fence-topology-independent semantic fields."""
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


@dataclass
class Allowance:
    """Shared single-owner hard bound on submitted logical copy bytes."""

    limit: int
    submitted: int = 0

    def __post_init__(self):
        if type(self.limit) is not int or self.limit < 0 or self.submitted != 0:
            raise ValueError("invalid I/O allowance")

    def check(self, n):
        if type(n) is not int or n < 0 or self.submitted + n > self.limit:
            raise ValueError("copy allowance exceeded")

    def spend(self, n):
        self.check(n)
        self.submitted += n


@dataclass(frozen=True)
class Target:
    device: torch.device
    allocator_limit: int = 0

    @classmethod
    def cpu(cls):
        return cls(torch.device("cpu"))

    @classmethod
    def authorized_cuda(cls, device, allocator_mib):
        dev = torch.device(device)
        if dev.type != "cuda" or dev.index is None:
            raise ValueError("explicit cuda:index required")
        if not torch.cuda.is_available() or dev.index >= torch.cuda.device_count():
            raise RuntimeError("CUDA device unavailable")
        if type(allocator_mib) is not int or allocator_mib < 32:
            raise ValueError("explicit CUDA allocator cap >=32 MiB required")
        if torch.cuda.memory_reserved(dev) or torch.cuda.memory_allocated(dev):
            raise RuntimeError("use a fresh CUDA process")
        free, total = torch.cuda.mem_get_info(dev)
        limit = allocator_mib * MIB
        if limit > free or limit > total:
            raise ValueError("CUDA allocator cap exceeds available memory")
        torch.cuda.set_per_process_memory_fraction(limit / total, dev)
        return cls(dev, limit)

    def check_allocator(self):
        if self.device.type == "cuda" and torch.cuda.memory_reserved(self.device) > self.allocator_limit:
            raise RuntimeError("CUDA caching allocator reservation exceeds cap")


class CIM22Backend(nt.CPUBackend):
    """Single-owner uint8 transfer backend supporting sync, A, B, and C arms."""

    def __init__(self, backing, sizes, cap, scratch, target, allowance, verify="all", arm="C"):
        if verify not in MODES:
            raise ValueError("invalid verification mode")
        if arm not in ARMS:
            raise ValueError("invalid CIM-22 arm")
        if type(cap) is not int or type(scratch) is not int or cap < 0 or scratch <= 0:
            raise ValueError("invalid payload envelope")
        if target.device.type not in ("cpu", "cuda"):
            raise ValueError("unsupported device")
        if target.device.type == "cuda" and not target.allocator_limit:
            raise ValueError("CUDA allocator authorization required")
        if target.allocator_limit and cap + scratch > target.allocator_limit:
            raise ValueError("payload exceeds allocator cap")
        super().__init__(backing, sizes, cap, scratch)
        self.target, self.allowance, self.verify, self.arm = target, allowance, verify, arm
        self.max_cap, self.chunk = cap, scratch
        self.readback = 0
        self._closed = False
        self._host = {}
        self._is_cuda = target.device.type == "cuda"
        self._use_blocking_event = self._is_cuda and arm in ("A", "B", "C")
        self._per_copy_alloc_check = arm in ("sync", "A")
        self._paired_fence = arm == "C"
        self._stream = torch.cuda.Stream(device=target.device) if self._use_blocking_event else None
        self._event = torch.cuda.Event(enable_timing=False, blocking=True) if self._use_blocking_event else None
        for k, value in self._backing.items():
            data = torch.frombuffer(bytearray(value), dtype=torch.uint8)
            self._host[k] = data.pin_memory() if self._is_cuda else data
        self._read = torch.empty(scratch, dtype=torch.uint8, device="cpu", pin_memory=self._is_cuda)
        self.scratch = self._allocate(scratch)
        self.stats.clear()  # Setup is outside replay timing; scratch allocation is fixed.

    def close(self):
        self._resident.clear()
        self._host.clear()
        self._backing.clear()
        self.scratch = None
        self._read = None
        self._stream = None
        self._event = None
        self.used = 0
        self.poisoned = True
        self._closed = True

    def _check_allocator(self):
        self.stats["allocator_check_calls"] += 1
        self.target.check_allocator()

    def _allocate(self, n):
        t = perf_counter_ns()
        if self._stream is not None:
            with torch.cuda.stream(self._stream):
                result = torch.empty(n, dtype=torch.uint8, device=self.target.device)
        else:
            result = torch.empty(n, dtype=torch.uint8, device=self.target.device)
        self.stats["allocate_ns"] += perf_counter_ns() - t
        self.stats["allocation_count"] += 1
        self._check_allocator()
        return result

    def _submit_copy(self, source, dest):
        if source.dtype != torch.uint8 or dest.dtype != torch.uint8:
            raise RuntimeError("uint8 tensor required")
        if not (source.is_contiguous() and dest.is_contiguous()):
            raise RuntimeError("contiguous tensor required")
        if self._stream is not None:
            with torch.cuda.stream(self._stream):
                dest.copy_(source, non_blocking=True)
        else:
            dest.copy_(source, non_blocking=self._is_cuda)

    def _wait_once(self):
        if self._use_blocking_event:
            self._event.record(self._stream)
            self._event.synchronize()
        elif self._is_cuda:
            torch.cuda.synchronize(self.target.device)

    def _copy_single_fenced(self, source, dest, direction, fault):
        n = source.numel()
        if dest.numel() != n:
            raise RuntimeError("copy shape mismatch")
        next_sub = self.stats[direction + "_submissions"] + 1
        if fault is not None and fault == ("before_" + direction, next_sub):
            raise OSError(f"injected failure before {direction} submission")
        self.allowance.spend(n)
        self.stats[direction + "_attempted"] += n
        self.stats[direction + "_submissions"] += 1
        t = perf_counter_ns()
        self._submit_copy(source, dest)
        self.stats[direction + "_copy_ns"] += perf_counter_ns() - t
        self.stats["fence_groups"] += 1
        self.stats["single_fence_groups"] += 1
        self.stats["group_member_submissions"] += 1
        t = perf_counter_ns()
        if fault is not None and fault in (
            (direction, next_sub),
            ("wait", self.stats["fence_groups"]),
        ):
            raise OSError("injected uncertain completion")
        self._wait_once()
        dt_wait = perf_counter_ns() - t
        self.stats[direction + "_fence_ns"] += dt_wait
        self.stats["wait_ns"] += dt_wait
        self.stats["physical_waits"] += 1
        self.stats["completed_groups"] += 1
        self.stats[direction + "_completed"] += n
        self.stats[direction + "_fences"] += 1
        if direction == "demand":
            self.transferred += n
            self.stats["copy_chunks"] += 1
        else:
            self.readback += n
        if self._per_copy_alloc_check:
            self._check_allocator()

    def _verify_equal(self, view, source):
        t = perf_counter_ns()
        equal = torch.equal(view, source)
        self.stats["verify_ns"] += perf_counter_ns() - t
        if not equal:
            raise RuntimeError("payload mismatch")

    def _chunk_unpaired(self, source, dest, hit, fault):
        if not hit:
            self._copy_single_fenced(source, dest, "demand", fault)
        if not hit or self.verify == "all":
            view = self._read[: source.numel()]
            self._copy_single_fenced(dest, view, "readback", fault)
            self._verify_equal(view, source)

    def _chunk_paired(self, source, dest, hit, fault):
        n = source.numel()
        if dest.numel() != n:
            raise RuntimeError("copy shape mismatch")
        if hit:
            if self.verify != "all":
                return
            view = self._read[:n]
            next_rsub = self.stats["readback_submissions"] + 1
            if fault is not None and fault == ("before_readback", next_rsub):
                raise OSError("injected failure before readback submission")
            self.allowance.spend(n)
            self.stats["readback_attempted"] += n
            self.stats["readback_submissions"] += 1
            t = perf_counter_ns()
            self._submit_copy(dest, view)
            self.stats["readback_copy_ns"] += perf_counter_ns() - t
            self.stats["fence_groups"] += 1
            self.stats["single_fence_groups"] += 1
            self.stats["group_member_submissions"] += 1
            t = perf_counter_ns()
            if fault is not None and fault in (
                ("readback", next_rsub),
                ("wait", self.stats["fence_groups"]),
            ):
                raise OSError("injected uncertain completion")
            self._wait_once()
            self.stats["wait_ns"] += perf_counter_ns() - t
            self.stats["physical_waits"] += 1
            self.stats["completed_groups"] += 1
            self.stats["readback_completed"] += n
            self.readback += n
            self._verify_equal(view, source)
            return

        # Load or bypass chunk: submit H2D + D2H on the same stream, then wait once.
        view = self._read[:n]
        next_dsub = self.stats["demand_submissions"] + 1
        if fault is not None and fault == ("before_demand", next_dsub):
            raise OSError("injected failure before demand submission")
        self.allowance.spend(n)
        self.stats["demand_attempted"] += n
        self.stats["demand_submissions"] += 1
        t = perf_counter_ns()
        self._submit_copy(source, dest)
        self.stats["demand_copy_ns"] += perf_counter_ns() - t

        next_rsub = self.stats["readback_submissions"] + 1
        if fault is not None and fault in (
            ("between_pair", next_dsub),
            ("before_readback", next_rsub),
        ):
            raise OSError("injected failure between paired submissions")
        self.allowance.spend(n)
        self.stats["readback_attempted"] += n
        self.stats["readback_submissions"] += 1
        t = perf_counter_ns()
        self._submit_copy(dest, view)
        self.stats["readback_copy_ns"] += perf_counter_ns() - t

        self.stats["fence_groups"] += 1
        self.stats["paired_fence_groups"] += 1
        self.stats["group_member_submissions"] += 2
        t = perf_counter_ns()
        if fault is not None and fault in (
            ("wait", self.stats["fence_groups"]),
            ("demand", next_dsub),
            ("readback", next_rsub),
        ):
            raise OSError("injected uncertain completion")
        self._wait_once()
        self.stats["wait_ns"] += perf_counter_ns() - t

        self.stats["physical_waits"] += 1
        self.stats["completed_groups"] += 1
        self.stats["demand_completed"] += n
        self.stats["readback_completed"] += n
        self.transferred += n
        self.readback += n
        self.stats["copy_chunks"] += 1
        self._verify_equal(view, source)

    def _demand(self, key, value, bypass, hit, fault):
        data = self._host[key]
        for start in range(0, data.numel(), self.chunk):
            source = data[start : start + self.chunk]
            dest = value[: source.numel()] if bypass else value[start : start + source.numel()]
            if self._paired_fence:
                self._chunk_paired(source, dest, hit, fault)
            else:
                self._chunk_unpaired(source, dest, hit, fault)

    @property
    def unconfirmed_demand_bytes(self):
        return self.stats["demand_attempted"] - self.stats["demand_completed"]

    @property
    def unconfirmed_readback_bytes(self):
        return self.stats["readback_attempted"] - self.stats["readback_completed"]

    def execute(self, plan, fault=None):
        t = perf_counter_ns()
        if self._closed:
            raise RuntimeError("backend closed")
        if type(plan.cap) is not int or not 0 <= plan.cap <= self.max_cap:
            raise ValueError("capacity exceeds admitted envelope")
        self.preflight(plan)
        read = sum(self.sizes[k] for k in plan.requests) if self.verify == "all" else plan.cost
        self.allowance.check(plan.cost + read)
        self.stats["preflight_ns"] += perf_counter_ns() - t
        before, before_read = self.transferred, self.readback
        has_load = any(kind == "load" for kind, _ in plan.ops)
        pre_alloc = torch.cuda.memory_allocated(self.target.device) if (self._is_cuda and not has_load) else None
        t_exec = perf_counter_ns()
        try:
            for kind, k in plan.ops:
                if kind == "drop":
                    self.used -= self.sizes[k]
                    del self._resident[k]
                elif kind == "order":
                    self._resident = {j: self._resident[j] for j in k}
                elif kind == "cap":
                    self.cap = k
                elif kind == "hit":
                    self._demand(k, self._resident[k], False, True, fault)
                    self._resident[k] = self._resident.pop(k)
                elif kind == "load":
                    n = self.sizes[k]
                    if self.used + n > self.cap:
                        raise RuntimeError("resident allocation cap")
                    value = self._allocate(n)
                    self.peak = max(self.peak, self.used + n)
                    self._demand(k, value, False, False, fault)
                    self._resident[k] = value
                    self.used += n
                    del value
                elif kind == "bypass":
                    self._demand(k, self.scratch, True, False, fault)
                if self.used > self.cap:
                    raise RuntimeError("capacity violation")
            if (
                self.order != plan.end
                or self.transferred - before != plan.cost
                or self.readback - before_read != read
            ):
                raise RuntimeError("execution receipt mismatch")
            if not self._per_copy_alloc_check:
                self._check_allocator()
            if pre_alloc is not None and torch.cuda.memory_allocated(self.target.device) > pre_alloc:
                self.stats["hidden_allocation_events"] += 1
                raise RuntimeError("hidden CUDA allocation detected on load-free boundary")
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.stats["execute_ns"] += perf_counter_ns() - t_exec
        self.generation += 1


def _build_arm_record(b, ref_cost, decisions, boundaries, setup_ns, plan_ns, wall_ns, arm):
    stats = b.stats
    unconf_d = stats["demand_attempted"] - stats["demand_completed"]
    unconf_r = stats["readback_attempted"] - stats["readback_completed"]
    telemetry = {
        "fence_groups": stats["fence_groups"],
        "paired_fence_groups": stats["paired_fence_groups"],
        "single_fence_groups": stats["single_fence_groups"],
        "group_member_submissions": stats["group_member_submissions"],
        "physical_waits": stats["physical_waits"],
        "completed_groups": stats["completed_groups"],
        "unconfirmed_demand_bytes": unconf_d,
        "unconfirmed_readback_bytes": unconf_r,
        "allocator_check_calls": stats["allocator_check_calls"],
        "hidden_allocation_events": stats["hidden_allocation_events"],
        "wait_ns": stats["wait_ns"],
    }
    base = {
        "demand_bytes": b.transferred,
        "readback_bytes": b.readback,
        "reference_bytes": ref_cost,
        "decisions": dict(decisions),
        "boundaries": boundaries,
        "peak_weight": b.peak,
        "demand_attempted": stats["demand_attempted"],
        "demand_completed": stats["demand_completed"],
        "demand_submissions": stats["demand_submissions"],
        "readback_attempted": stats["readback_attempted"],
        "readback_completed": stats["readback_completed"],
        "readback_submissions": stats["readback_submissions"],
        "copy_chunks": stats["copy_chunks"],
        "allocation_count": stats["allocation_count"],
        "setup_ns": setup_ns,
        "plan_ns": plan_ns,
        "preflight_ns": stats["preflight_ns"],
        "allocate_ns": stats["allocate_ns"],
        "demand_copy_ns": stats["demand_copy_ns"],
        "readback_copy_ns": stats["readback_copy_ns"],
        "verify_ns": stats["verify_ns"],
        "execute_ns": stats["execute_ns"],
        "wall_ns": wall_ns,
    }
    if arm == "C":
        record = {**base, **telemetry}
    else:
        # Preserve exact CIM-20 arm keys for sync/A/B (one wait per copy).
        record = {
            **base,
            "demand_fences": stats["demand_fences"],
            "readback_fences": stats["readback_fences"],
            "demand_fence_ns": stats["demand_fence_ns"],
            "readback_fence_ns": stats["readback_fence_ns"],
        }
    return record, telemetry


def replay(events, backing, sizes, budget, scratch, policy, target, allowance, verify, arm="C", audit=False):
    if policy not in POLICIES or any(type(kv) is not int or not 0 <= kv <= budget - scratch for _, kv in events):
        raise ValueError("invalid replay envelope")
    t = perf_counter_ns()
    b = CIM22Backend(backing, sizes, budget - scratch, scratch, target, allowance, verify, arm=arm)
    oracle = nt.CPUBackend(backing, sizes, budget - scratch, scratch) if audit else None
    setup = perf_counter_ns() - t
    ref, ref_cost, history, decisions, boundaries = (), 0, [], Counter(), []
    plan_ns = 0
    start = perf_counter_ns()
    try:
        for req, kv in events:
            cap = budget - scratch - kv
            t = perf_counter_ns()
            end, increment = nt.lru_reference(ref, req, sizes, cap)
            ref_cost += increment
            args = (b.order, b.cap, cap, req, sizes, b.generation)
            if policy == "lru":
                p = nt.make_plan(*args, "lru")
            else:
                p = nt.choose_plan(*args, ref, end, ref_cost - b.transferred, history)
            plan_ns += perf_counter_ns() - t
            b.execute(p)
            if not set(end) <= set(b.order) or b.transferred > ref_cost or b.used + scratch + kv > budget:
                raise RuntimeError("zero-debt or capacity boundary")
            if policy == "lru" and (b.order != end or b.transferred != ref_cost):
                raise RuntimeError("independent LRU mismatch")
            if oracle is not None:
                oracle.execute(p)
                if (oracle.order, oracle.transferred, oracle.used) != (b.order, b.transferred, b.used):
                    raise RuntimeError("bytearray parity failure")
            decisions[p.name] += 1
            boundaries.append([b.transferred, ref_cost, b.used, cap, p.name, list(b.order)])
            ref = end
            history.append(req)
        wall = perf_counter_ns() - start
        return _build_arm_record(b, ref_cost, decisions, boundaries, setup, plan_ns, wall, arm)
    finally:
        b.close()


def ledger(row):
    return {k: row[k] for k in ("demand_bytes", "reference_bytes", "decisions", "boundaries", "peak_weight")}


def _merge_repeats(records):
    first_det = {k: v for k, v in records[0].items() if not k.endswith("_ns")}
    if any({k: v for k, v in r.items() if not k.endswith("_ns")} != first_det for r in records[1:]):
        raise RuntimeError("repeat receipt mismatch")
    return {
        k: statistics.median(r[k] for r in records) if k.endswith("_ns") else records[0][k]
        for k in records[0]
    }


def benchmark(target, allowance, regime, arm="C", repeats=3):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    if regime == "diagnostic":
        wl_regime = "single"
        cells = [(DIAGNOSTIC_SEED, DIAGNOSTIC_BUDGET_KIB)]
        repeats = DIAGNOSTIC_REPEATS
    else:
        wl_regime = regime
        cells = [(seed, kib) for seed in SEEDS for kib in (64, 128, 256)]
    rows = []
    telemetry_rows = []
    hidden_detected = False
    events_cache = {}
    for seed, kib in cells:
        if seed not in events_cache:
            events_cache[seed] = nt.workload(wl_regime, seed, seq)
        events = events_cache[seed]
        args = (events, backing, sizes, kib * 1024, 4096)
        audit = {}
        for p in POLICIES:
            rec, tel = replay(*args, p, target, allowance, "all", arm=arm, audit=True)
            if tel["hidden_allocation_events"] > 0:
                hidden_detected = True
            audit[p] = rec
        measures = {(p, v): [] for p in POLICIES for v in MODES}
        tel_measures = {(p, v): [] for p in POLICIES for v in MODES}
        for repeat in range(repeats):
            order = tuple(measures)
            offset = (seed + repeat) % len(order)
            order = (*order[offset:], *order[:offset])
            if repeat % 2:
                order = tuple(reversed(order))
            for p, v in order:
                rec, tel = replay(*args, p, target, allowance, v, arm=arm)
                if ledger(rec) != ledger(audit[p]):
                    raise RuntimeError("timed ledger mismatch")
                if tel["hidden_allocation_events"] > 0:
                    hidden_detected = True
                measures[p, v].append(rec)
                tel_measures[p, v].append(tel)
        arms = {p + "_" + v: _merge_repeats(rs) for (p, v), rs in measures.items()}
        tel_arms = {p + "_" + v: _merge_repeats(ts) for (p, v), ts in tel_measures.items()}
        rows.append({"seed": seed, "regime": wl_regime, "budget_kib": kib, "steps": len(events), "arms": arms})
        telemetry_rows.append({"seed": seed, "regime": wl_regime, "budget_kib": kib, "arms": tel_arms})

    schema = "CIM22-v1" if (arm == "C" or regime == "diagnostic") else "CIM20-v1"
    result = {
        "schema": schema,
        "cim22_arm": arm,
        "regime": regime,
        "device": str(target.device),
        "rows": rows,
        "deterministic_sha256": deterministic_digest(rows),
        "semantic_sha256": semantic_digest(rows),
        "submitted_total": allowance.submitted,
        "repeats": repeats,
        "hidden_allocation_detected": hidden_detected,
    }
    if arm != "C":
        result["cim22_telemetry"] = telemetry_rows
    return result


def microbenchmark(target, allowance, arm="C"):
    rows = []
    telemetry_rows = []
    hidden_detected = False
    for n in (4096, 65536, MIB, 8 * MIB):
        records = []
        for i in range(6):
            b = CIM22Backend({0: bytes([91]) * n}, {0: n}, n, n, target, allowance, "loads", arm=arm)
            try:
                p = nt.make_plan((), n, n, (0,), {0: n}, 0, "lru")
                b.execute(p)
                if b.transferred != n or b.readback != n:
                    raise RuntimeError("microbenchmark parity")
                if b.stats["hidden_allocation_events"] > 0:
                    hidden_detected = True
                if i:
                    records.append(Counter(b.stats))
            finally:
                b.close()
        if arm == "C":
            row = {
                "bytes": n,
                "repeats": 5,
                "fence_groups": records[0]["fence_groups"],
                "paired_fence_groups": records[0]["paired_fence_groups"],
                "single_fence_groups": records[0]["single_fence_groups"],
                "group_member_submissions": records[0]["group_member_submissions"],
                "physical_waits": records[0]["physical_waits"],
                "completed_groups": records[0]["completed_groups"],
                "allocator_check_calls": records[0]["allocator_check_calls"],
                "hidden_allocation_events": records[0]["hidden_allocation_events"],
                **{
                    k: statistics.median(r[k] for r in records)
                    for k in ("allocate_ns", "demand_copy_ns", "readback_copy_ns", "wait_ns", "verify_ns", "execute_ns")
                },
            }
        else:
            row = {
                "bytes": n,
                "repeats": 5,
                **{
                    k: statistics.median(r[k] for r in records)
                    for k in (
                        "allocate_ns",
                        "demand_copy_ns",
                        "demand_fence_ns",
                        "readback_copy_ns",
                        "readback_fence_ns",
                        "verify_ns",
                        "execute_ns",
                    )
                },
            }
            telemetry_rows.append(
                {
                    "bytes": n,
                    "fence_groups": records[0]["fence_groups"],
                    "paired_fence_groups": records[0]["paired_fence_groups"],
                    "single_fence_groups": records[0]["single_fence_groups"],
                    "group_member_submissions": records[0]["group_member_submissions"],
                    "physical_waits": records[0]["physical_waits"],
                    "completed_groups": records[0]["completed_groups"],
                    "allocator_check_calls": records[0]["allocator_check_calls"],
                    "hidden_allocation_events": records[0]["hidden_allocation_events"],
                    "wait_ns": statistics.median(r["wait_ns"] for r in records),
                }
            )
        rows.append(row)
    result = {
        "schema": "CIM22-micro-v1" if arm == "C" else "CIM20-micro-v1",
        "cim22_arm": arm,
        "device": str(target.device),
        "rows": rows,
        "submitted_total": allowance.submitted,
        "hidden_allocation_detected": hidden_detected,
    }
    if arm != "C":
        result["cim22_telemetry"] = telemetry_rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-cuda", action="store_true")
    parser.add_argument("--cuda-allocator-mib", type=int)
    parser.add_argument("--max-io-mib", type=int, required=True)
    parser.add_argument("--cpu-seconds", type=int)
    parser.add_argument("--wall-seconds", type=int)
    parser.add_argument("--regime", choices=("micro", "diagnostic", "single", "mixed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_io_mib <= 0:
        parser.error("positive copy allowance required")
    rusage_mod = None
    if args.device != "cpu":
        if not (
            args.allow_cuda
            and args.cuda_allocator_mib
            and args.cpu_seconds
            and args.wall_seconds
            and args.cpu_seconds > 0
            and args.wall_seconds > 0
        ):
            parser.error("CUDA requires explicit authorization, allocator, CPU and wall limits")
        import resource
        import signal

        rusage_mod = resource
        resource.setrlimit(resource.RLIMIT_CPU, (args.cpu_seconds, args.cpu_seconds + 1))
        signal.alarm(args.wall_seconds)
        target = Target.authorized_cuda(args.device, args.cuda_allocator_mib)
    else:
        target = Target.cpu()
        try:
            import resource

            rusage_mod = resource
        except ImportError:
            rusage_mod = None
    torch.set_num_threads(1)
    allowance = Allowance(args.max_io_mib * MIB)
    with args.out.open("x", encoding="utf-8") as f:
        if args.regime == "micro":
            result = microbenchmark(target, allowance, arm=args.arm)
        else:
            result = benchmark(target, allowance, args.regime, arm=args.arm)
        if target.device.type == "cuda":
            result["allocator_reserved_peak"] = torch.cuda.max_memory_reserved(target.device)
            result["allocator_allocated_peak"] = torch.cuda.max_memory_allocated(target.device)
            result["device_name"] = torch.cuda.get_device_name(target.device)
        if rusage_mod is not None:
            ru = rusage_mod.getrusage(rusage_mod.RUSAGE_SELF)
            result["process_cpu_user_s"] = round(ru.ru_utime, 6)
            result["process_cpu_sys_s"] = round(ru.ru_stime, 6)
            result["process_cpu_total_s"] = round(ru.ru_utime + ru.ru_stime, 6)
        result["torch_version"] = str(torch.__version__)
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
