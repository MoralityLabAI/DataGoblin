"""CIM-20: fenced uint8 payload copies, with separate verification traffic."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import torch

import native_transfer as nt

MIB = 1 << 20
MODES = ("all", "loads")
POLICIES = ("lru", "zero_debt")
SEEDS = (20001, 20002)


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
        if self.device.type == "cuda":
            if torch.cuda.memory_reserved(self.device) > self.allocator_limit:
                raise RuntimeError("CUDA caching allocator reservation exceeds cap")


class TensorBackend(nt.CPUBackend):
    """Synchronous owner. Inherit the independent CIM-14 operation preflight."""

    def __init__(self, backing, sizes, cap, scratch, target, allowance, verify="all"):
        if verify not in MODES:
            raise ValueError("invalid verification mode")
        if type(cap) is not int or type(scratch) is not int or cap < 0 or scratch <= 0:
            raise ValueError("invalid payload envelope")
        if target.device.type not in ("cpu", "cuda"):
            raise ValueError("unsupported device")
        if target.device.type == "cuda" and not target.allocator_limit:
            raise ValueError("CUDA allocator authorization required")
        if target.allocator_limit and cap + scratch > target.allocator_limit:
            raise ValueError("payload exceeds allocator cap")
        super().__init__(backing, sizes, cap, scratch)
        self.target, self.allowance, self.verify = target, allowance, verify
        self.max_cap, self.chunk = cap, scratch
        self.readback = 0
        self._closed = False
        self._host = {}
        pinned = target.device.type == "cuda"
        for k, value in self._backing.items():
            data = torch.frombuffer(bytearray(value), dtype=torch.uint8)
            self._host[k] = data.pin_memory() if pinned else data
        self._read = torch.empty(scratch, dtype=torch.uint8, device="cpu", pin_memory=pinned)
        self.scratch = self._allocate(scratch)
        self.stats.clear()  # Setup is outside replay timing; scratch allocation is fixed.

    def close(self):
        self._resident.clear()
        self._host.clear()
        self._backing.clear()
        self.scratch = None
        self._read = None
        self.used = 0
        self.poisoned = True
        self._closed = True

    def _allocate(self, n):
        t = perf_counter_ns()
        result = torch.empty(n, dtype=torch.uint8, device=self.target.device)
        self.stats["allocate_ns"] += perf_counter_ns() - t
        self.stats["allocation_count"] += 1
        self.target.check_allocator()
        return result

    def _fence(self):
        if self.target.device.type == "cuda":
            torch.cuda.synchronize(self.target.device)

    def _copy_fenced(self, source, target, direction, fault):
        n = source.numel()
        if target.numel() != n:
            raise RuntimeError("copy shape mismatch")
        self.allowance.spend(n)
        self.stats[direction + "_attempted"] += n
        self.stats[direction + "_submissions"] += 1
        t = perf_counter_ns()
        target.copy_(source, non_blocking=self.target.device.type == "cuda")
        self.stats[direction + "_copy_ns"] += perf_counter_ns() - t
        t = perf_counter_ns()
        if fault is not None and fault == (direction, self.stats[direction + "_submissions"]):
            raise OSError("injected uncertain completion")
        self._fence()
        self.stats[direction + "_fence_ns"] += perf_counter_ns() - t
        self.stats[direction + "_completed"] += n
        self.stats[direction + "_fences"] += 1
        if direction == "demand":
            self.transferred += n
            self.stats["copy_chunks"] += 1
        else:
            self.readback += n
        self.target.check_allocator()

    def _verify_chunk(self, value, source, fault):
        view = self._read[:source.numel()]
        self._copy_fenced(value, view, "readback", fault)
        t = perf_counter_ns()
        equal = torch.equal(view, source)
        self.stats["verify_ns"] += perf_counter_ns() - t
        if not equal:
            raise RuntimeError("payload mismatch")

    def _demand(self, key, value, bypass, hit, fault):
        data = self._host[key]
        for start in range(0, data.numel(), self.chunk):
            source = data[start:start + self.chunk]
            dest = value[:source.numel()] if bypass else value[start:start + source.numel()]
            if not hit:
                self._copy_fenced(source, dest, "demand", fault)
            if not hit or self.verify == "all":
                self._verify_chunk(dest, source, fault)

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
            if (self.order != plan.end or self.transferred - before != plan.cost
                    or self.readback - before_read != read):
                raise RuntimeError("execution receipt mismatch")
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.stats["execute_ns"] += perf_counter_ns() - t_exec
        self.generation += 1


def replay(events, backing, sizes, budget, scratch, policy, target, allowance, verify, audit=False):
    if policy not in POLICIES or any(type(kv) is not int or not 0 <= kv <= budget - scratch for _, kv in events):
        raise ValueError("invalid replay envelope")
    t = perf_counter_ns()
    b = TensorBackend(backing, sizes, budget - scratch, scratch, target, allowance, verify)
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
        return {"demand_bytes": b.transferred, "readback_bytes": b.readback, "reference_bytes": ref_cost,
                "decisions": dict(decisions), "boundaries": boundaries, "peak_weight": b.peak,
                "setup_ns": setup, "plan_ns": plan_ns, "wall_ns": wall, **b.stats}
    finally:
        b.close()


def ledger(row):
    return {k: row[k] for k in ("demand_bytes", "reference_bytes", "decisions", "boundaries", "peak_weight")}


def benchmark(target, allowance, regime, repeats=3):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    rows = []
    for seed in SEEDS:
        events = nt.workload(regime, seed, seq)
        for kib in (64, 128, 256):
            args = (events, backing, sizes, kib * 1024, 4096)
            audit = {p: replay(*args, p, target, allowance, "all", audit=True) for p in POLICIES}
            measures = {(p, v): [] for p in POLICIES for v in MODES}
            for repeat in range(repeats):
                order = tuple(measures)
                offset = (seed + repeat) % len(order)
                order = (*order[offset:], *order[:offset])
                if repeat % 2:
                    order = tuple(reversed(order))
                for p, v in order:
                    r = replay(*args, p, target, allowance, v)
                    if ledger(r) != ledger(audit[p]):
                        raise RuntimeError("timed ledger mismatch")
                    measures[p, v].append(r)
            arms = {}
            for (p, v), rs in measures.items():
                if any({k: x for k, x in r.items() if not k.endswith("_ns")} !=
                       {k: x for k, x in rs[0].items() if not k.endswith("_ns")} for r in rs):
                    raise RuntimeError("repeat receipt mismatch")
                arms[p + "_" + v] = {k: statistics.median(r[k] for r in rs) if k.endswith("_ns") else rs[0][k]
                                     for k in rs[0]}
            rows.append({"seed": seed, "regime": regime, "budget_kib": kib, "steps": len(events), "arms": arms})
    raw = [{**{k: v for k, v in r.items() if k != "arms"},
            "arms": {a: {k: v for k, v in z.items() if not k.endswith("_ns")} for a, z in r["arms"].items()}}
           for r in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "CIM20-v1", "regime": regime, "device": str(target.device), "rows": rows,
            "deterministic_sha256": digest, "submitted_total": allowance.submitted, "repeats": repeats}


def microbenchmark(target, allowance):
    rows = []
    for n in (4096, 65536, MIB, 8 * MIB):
        records = []
        for i in range(6):
            b = TensorBackend({0: bytes([91]) * n}, {0: n}, n, n, target, allowance, "loads")
            try:
                p = nt.make_plan((), n, n, (0,), {0: n}, 0, "lru")
                b.execute(p)
                if b.transferred != n or b.readback != n:
                    raise RuntimeError("microbenchmark parity")
                if i:
                    records.append(dict(b.stats))
            finally:
                b.close()
        rows.append({"bytes": n, "repeats": 5,
                     **{k: statistics.median(r[k] for r in records) for k in records[0] if k.endswith("_ns")}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-cuda", action="store_true")
    parser.add_argument("--cuda-allocator-mib", type=int)
    parser.add_argument("--max-io-mib", type=int, required=True)
    parser.add_argument("--cpu-seconds", type=int)
    parser.add_argument("--wall-seconds", type=int)
    parser.add_argument("--regime", choices=("single", "mixed", "micro"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_io_mib <= 0:
        parser.error("positive copy allowance required")
    if args.device != "cpu":
        if not (args.allow_cuda and args.cuda_allocator_mib and args.cpu_seconds and args.wall_seconds
                and args.cpu_seconds > 0 and args.wall_seconds > 0):
            parser.error("CUDA requires explicit authorization, allocator, CPU and wall limits")
        import resource
        import signal

        resource.setrlimit(resource.RLIMIT_CPU, (args.cpu_seconds, args.cpu_seconds + 1))
        signal.alarm(args.wall_seconds)
        target = Target.authorized_cuda(args.device, args.cuda_allocator_mib)
    else:
        target = Target.cpu()
    torch.set_num_threads(1)
    allowance = Allowance(args.max_io_mib * MIB)
    with args.out.open("x", encoding="utf-8") as f:
        if args.regime == "micro":
            result = {"schema": "CIM20-micro-v1", "device": str(target.device),
                      "rows": microbenchmark(target, allowance), "submitted_total": allowance.submitted}
        else:
            result = benchmark(target, allowance, args.regime)
        if target.device.type == "cuda":
            result["allocator_reserved_peak"] = torch.cuda.max_memory_reserved(target.device)
            result["allocator_allocated_peak"] = torch.cuda.max_memory_allocated(target.device)
            result["device_name"] = torch.cuda.get_device_name(target.device)
        result["torch_version"] = str(torch.__version__)
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
