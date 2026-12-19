"""CIM-15 native placement planner with exact CIM-14 CPU executor parity."""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import native_transfer as nt

MAX_KEYS, MAX_REQUESTS, MAX_SIZE = 1024, 8192, 1 << 40
U32, U64 = ct.c_uint32, ct.c_uint64
OP_NAMES = ("drop", "order", "cap", "hit", "load", "bypass")
ARM_NAMES = ("actual_lru", "fallback", "protected")


def build(path, cc="cc", sanitize=False):
    """Explicit local build, no network or implicit dependency installation."""
    source = Path(__file__).with_name("compiled_placement.c")
    flags = ["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared"]
    if sanitize:
        flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
    subprocess.run([cc, *flags, str(source), "-o", str(path)], check=True)


class CompiledPlanner:
    def __init__(self, library, sizes):
        self.n = len(sizes)
        if not 1 <= self.n <= MAX_KEYS or set(sizes) != set(range(self.n)):
            raise ValueError("dense tensor IDs required")
        if any(type(n) is not int or not 1 <= n <= MAX_SIZE for n in sizes.values()):
            raise ValueError("unsupported size")
        self.sizes = (U64 * self.n)(*(sizes[k] for k in range(self.n)))
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.fn = self.lib.cim15_choose
        p32, p64 = ct.POINTER(U32), ct.POINTER(U64)
        self.fn.argtypes = [U32, p64, p32, p32, U32, U64, U64, p32, U32, p32, U32,
                            p32, U32, U64, p32, p64, U32, p32, U32, p64]
        self.fn.restype = ct.c_int
        self._scores = (U32 * self.n)()
        self._end = (U32 * self.n)()
        self._limit = self.n + 2 * MAX_REQUESTS + 2
        self._kinds = (U32 * self._limit)()
        self._args = (U64 * self._limit)()
        self._result = (U64 * 4)()
        self._requests = {}

    def _ids(self, values, maximum):
        values = tuple(values)
        if len(values) > maximum or any(type(k) is not int or not 0 <= k < self.n for k in values):
            raise ValueError("invalid request or cache order")
        return (U32 * len(values))(*values)

    def _request(self, values):
        values = tuple(values)
        if values not in self._requests:
            # Bounded memoization of complete schedule metadata; never caches a decision.
            if len(self._requests) >= 64:
                self._requests.clear()
            self._requests[values] = (self._ids(values, MAX_REQUESTS), Counter(values))
        return self._requests[values]

    def choose(self, start, old_cap, cap, requests, sizes, generation, ref_old, ref_end, remaining, history):
        if any(type(v) is not int or not 0 <= v <= MAX_SIZE for v in (old_cap, cap)):
            raise ValueError("invalid capacity")
        if type(remaining) is not int or not 0 <= remaining < 1 << 64:
            raise ValueError("invalid budget")
        if len(sizes) != self.n or any(sizes.get(k) != self.sizes[k] for k in range(self.n)):
            raise ValueError("geometry changed")
        req, current = self._request(requests)
        scores = current.copy()
        for past in history[-8:]:
            _, counts = self._request(past)
            scores.update(counts)
        for k in range(self.n):
            self._scores[k] = scores.get(k, 0)
        start_a, old_a, end_a = (self._ids(v, self.n) for v in (start, ref_old, ref_end))
        status = self.fn(self.n, self.sizes, self._scores, start_a, len(start_a), old_cap, cap,
                         req, len(req), old_a, len(old_a), end_a, len(end_a), remaining,
                         self._kinds, self._args, self._limit, self._end, self.n, self._result)
        if status:
            raise ValueError(f"compiled planner rejected transition: {status}")
        arm, cost, count, end_n = self._result
        if arm >= len(ARM_NAMES) or count > self._limit or end_n > self.n:
            raise ValueError("invalid compiled output dimensions")
        ops = tuple((OP_NAMES[self._kinds[i]], tuple(ref_old) if self._kinds[i] == 1 else self._args[i])
                    for i in range(count))
        return nt.Plan(generation, tuple(start), old_cap, cap, tuple(requests), ops,
                       tuple(self._end[:end_n]), cost, ARM_NAMES[arm])


def replay(events, backing, sizes, budget, scratch, choose, audit=False):
    """Same executor, reference, and timing boundary as CIM-14."""
    backend = nt.CPUBackend(backing, sizes, budget - scratch, scratch)
    ref, ref_cost, history, decisions = (), 0, [], Counter()
    start = perf_counter_ns()
    plan_ns = 0
    boundaries = []
    for requests, kv in events:
        cap = budget - scratch - kv
        t = perf_counter_ns()
        end, increment = nt.lru_reference(ref, requests, sizes, cap)
        ref_cost += increment
        args = (backend.order, backend.cap, cap, requests, sizes, backend.generation,
                ref, end, ref_cost - backend.transferred, history)
        plan = choose(*args)
        plan_ns += perf_counter_ns() - t
        if audit and plan != nt.choose_plan(*args):
            raise AssertionError("compiled plan differs from Python")
        backend.execute(plan)
        if not set(end) <= set(backend.order) or backend.transferred > ref_cost:
            raise AssertionError("zero-debt boundary")
        if backend.used + scratch + kv > budget:
            raise AssertionError("boundary capacity")
        decisions[plan.name] += 1
        boundaries.append((backend.transferred, ref_cost, backend.used, cap, plan.name))
        ref = end
        history.append(requests)
    wall = perf_counter_ns() - start
    return {"bytes": backend.transferred, "reference": ref_cost, "decisions": dict(decisions),
            "boundaries": boundaries, "plan_ns": plan_ns, "wall_ns": wall, **backend.stats}


def deterministic(row):
    return {k: v for k, v in row.items() if not k.endswith("_ns")}


def benchmark(library, repeats=3, regimes=("single", "mixed"), seeds=(14001, 14002, 14003, 15001, 15002, 15003)):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    rows, audit_steps = [], 0
    for regime in regimes:
        for seed in seeds:
            events = nt.workload(regime, seed, seq)
            for kib in (64, 128, 256, 384):
                budget = kib * 1024
                # Untimed exact plan audit before measuring either arm.
                check = replay(events, backing, sizes, budget, 4096, CompiledPlanner(library, sizes).choose, True)
                expected = deterministic(check)
                audit_steps += len(events)
                measures = {"lru": [], "python": [], "compiled": []}
                for repeat in range(repeats):
                    # Rotate the starting arm, alternating Python/compiled relative order.
                    order = ("lru", "python", "compiled") if (seed + repeat) % 2 else ("compiled", "python", "lru")
                    for arm in order:
                        if arm == "lru":
                            result = nt.replay(events, backing, sizes, budget, 4096, "lru")
                        else:
                            chooser = nt.choose_plan if arm == "python" else CompiledPlanner(library, sizes).choose
                            result = replay(events, backing, sizes, budget, 4096, chooser)
                            if deterministic(result) != expected:
                                raise AssertionError("execution ledger mismatch")
                        measures[arm].append(result)
                times = {a: {k: statistics.median(v[k] for v in xs) for k in xs[0] if k.endswith("_ns")}
                         for a, xs in measures.items()}
                rows.append({"regime": regime, "seed": seed, "budget_kib": kib, "steps": len(events),
                             "lru": deterministic(measures["lru"][0]), "guard": expected, "timings": times,
                             "timing_repeats": {a: [{k: v for k, v in r.items() if k.endswith("_ns")}
                                                    for r in xs] for a, xs in measures.items()}})
    raw = [{k: v for k, v in row.items() if k not in ("timings", "timing_repeats")} for row in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "CIM15-v1", "repeats": repeats, "audit_steps": audit_steps, "rows": rows,
            "deterministic_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--regime", choices=("single", "mixed"))
    parser.add_argument("--cohort", choices=("prior", "fresh"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.build:
        build(args.library, args.cc)
    with args.out.open("x", encoding="utf-8") as f:
        regimes = (args.regime,) if args.regime else ("single", "mixed")
        cohorts = {"prior": (14001, 14002, 14003), "fresh": (15001, 15002, 15003)}
        seeds = cohorts[args.cohort] if args.cohort else (*cohorts["prior"], *cohorts["fresh"])
        json.dump(benchmark(args.library, regimes=regimes, seeds=seeds), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
