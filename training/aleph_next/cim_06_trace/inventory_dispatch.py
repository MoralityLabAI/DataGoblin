"""CIM-19: whole-session dispatch under a declared immutable inventory envelope."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import compiled_planner as cp
import fast_reference as fr
import native_transfer as nt
import persistent_planner as pp

ARMS = ("lru", "persistent", "dispatch")
SEEDS = (19001, 19002, 19003)
BUDGETS = (64, 128, 256, 384, 512)


class Envelope:
    """Immutable-by-contract declaration; retain the legal tuple identities."""

    def __init__(self, sizes, schedules, budget, scratch, max_kv):
        if not 1 <= len(sizes) <= cp.MAX_KEYS or set(sizes) != set(range(len(sizes))):
            raise ValueError("dense geometry required")
        if any(type(k) is not int or type(n) is not int or not 1 <= n <= cp.MAX_SIZE
               for k, n in sizes.items()):
            raise ValueError("invalid geometry")
        if any(type(x) is not int for x in (budget, scratch, max_kv)):
            raise ValueError("invalid reservation types")
        if not 0 < scratch <= budget <= cp.MAX_SIZE or max_kv < 0:
            raise ValueError("invalid reservations")
        legal = tuple(schedules)
        if not 1 <= len(legal) <= 64:
            raise ValueError("descriptor count")
        for req in legal:
            if (type(req) is not tuple or len(req) > cp.MAX_REQUESTS
                    or any(type(k) is not int or k not in sizes for k in req)):
                raise ValueError("invalid declared schedule")
        self.legal = frozenset(legal)
        self._identity = {id(req): req for req in legal}
        self.inventory = frozenset(k for req in legal for k in req)
        self.inventory_bytes = sum(sizes[k] for k in self.inventory)
        self.budget, self.scratch, self.max_kv = budget, scratch, max_kv
        self.floor = budget - scratch - max_kv
        self.certified = self.inventory_bytes <= self.floor

    def check(self, requests, kv):
        if type(kv) is not int or not 0 <= kv <= min(self.max_kv, self.budget - self.scratch):
            raise ValueError("KV envelope exceeded")
        if type(requests) is not tuple:
            raise ValueError("undeclared schedule")
        # All declared tuple contents were validated and identity references retained.
        if self._identity.get(id(requests)) is requests:
            return
        if (len(requests) > cp.MAX_REQUESTS or any(type(k) is not int for k in requests)
                or requests not in self.legal):
            raise ValueError("undeclared schedule")


def declaration(regime, seq):
    """Static generator limits, independent of realized seeds or trace lengths."""
    if regime not in ("single", "mixed"):
        raise ValueError("unknown regime")
    banks = 1 if regime == "single" else 3
    legal = tuple(seq[b, d] for b in range(banks) for d in (1, 2, 4))
    return legal, banks * 44 * (512 + 8 - 1)


class Runtime:
    """A cold, synchronous session; no mid-session switch or shadow adoption."""

    def __init__(self, backing, sizes, budget, scratch, arm, library, legal, max_kv):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm = arm
        self.sizes = dict(sizes)
        self.budget, self.scratch = budget, scratch
        self.envelope = Envelope(self.sizes, legal, budget, scratch, max_kv) if arm == "dispatch" else None
        self.direct = self.envelope is not None and self.envelope.certified
        self.backend = nt.CPUBackend(backing, self.sizes, budget - scratch, scratch)
        self.shadow = fr.RunningLRU(self.sizes)
        self.planner = pp.PersistentPlanner(library, self.sizes) if arm != "lru" and not self.direct else None
        self.registered = {}
        self.reference = 0
        self.history = []
        self.decisions = Counter()
        self.boundaries = []
        self.timers = Counter()
        self.failed = False
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.planner:
            self.planner.close()
        self.closed = True

    def step(self, requests, kv, audit=False, fail_after=None):
        if self.closed or self.failed or self.backend.poisoned:
            raise RuntimeError("session unavailable")
        t = perf_counter_ns()
        if self.envelope is not None:
            self.envelope.check(requests, kv)
        if type(kv) is not int or not 0 <= kv <= self.budget - self.scratch:
            raise ValueError("invalid live KV")
        cap = self.budget - self.scratch - kv
        gate = perf_counter_ns() - t
        ticket = None
        b = self.backend
        try:
            t = perf_counter_ns()
            old = self.shadow.order
            end, increment = self.shadow.step(requests, cap)
            self.reference += increment
            ref_time = perf_counter_ns() - t
            t = perf_counter_ns()
            args = (b.order, b.cap, cap, requests, self.sizes, b.generation,
                    old, end, self.reference - b.transferred, self.history)
            if self.planner:
                key = id(requests)
                if key not in self.registered:
                    if len(self.registered) >= 64:
                        self.registered.clear()
                    self.registered[key] = (requests, self.planner.register(requests))
                ticket, plan = self.planner.prepare(self.registered[key][1], args[0], args[1], cap,
                                                    b.generation, old, end, args[8])
            else:
                plan = nt.make_plan(*args[:6], "actual_lru" if self.direct else "lru")
            chooser = perf_counter_ns() - t + gate
            if audit:
                assert (end, increment) == nt.lru_reference(old, requests, self.sizes, cap)
                assert self.shadow.used == sum(self.sizes[k] for k in end)
                if self.arm != "lru":
                    assert plan == nt.choose_plan(*args), "full original plan parity"
                if self.direct:
                    assert all(op in ("cap", "hit", "load") for op, _ in plan.ops)
            b.execute(plan, fail_after=fail_after)
            assert set(end) <= set(b.order) and b.transferred <= self.reference
            assert b.used + self.scratch + kv <= self.budget
            if self.direct or self.arm == "lru":
                assert b.order == end and b.transferred == self.reference
            if self.planner:
                t = perf_counter_ns()
                self.planner.finish(ticket, True)
                commit = perf_counter_ns() - t
                chooser += commit
                self.timers["commit_ns"] += commit
            self.history.append(requests)
            if audit and self.planner:
                state, counts = self.planner.snapshot()
                want = Counter(k for req in self.history[-8:] for k in req)
                assert counts == tuple(want.get(k, 0) for k in range(len(self.sizes)))
                assert state[0] == len(self.history) and state[2] == 0
            self.timers["gate_ns"] += gate
            self.timers["ref_ns"] += ref_time
            self.timers["choose_ns"] += chooser
            self.timers["plan_ns"] += ref_time + chooser
            self.decisions[plan.name] += 1
            self.boundaries.append((b.transferred, self.reference, b.used, cap, plan.name))
            return plan
        except BaseException:
            self.failed = True
            if self.planner and self.planner.pending is not None:
                self.planner.finish(ticket, False)
            raise


def replay(events, backing, sizes, budget, scratch, arm, library, legal, max_kv, audit=False):
    t = perf_counter_ns()
    with Runtime(backing, sizes, budget, scratch, arm, library, legal, max_kv) as runtime:
        setup = perf_counter_ns() - t
        t = perf_counter_ns()
        for requests, kv in events:
            runtime.step(requests, kv, audit)
        wall = perf_counter_ns() - t
        b = runtime.backend
        row = {"bytes": b.transferred, "reference": runtime.reference, "decisions": dict(runtime.decisions),
               "boundaries": runtime.boundaries, "setup_ns": setup, "wall_ns": wall, "total_ns": setup + wall,
               **runtime.timers, **b.stats}
        return row, runtime.direct


def benchmark(library, regime, repeats=3):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    legal, max_kv = declaration(regime, seq)
    rows = []
    for seed in SEEDS:
        events = nt.workload(regime, seed, seq)
        for kib in BUDGETS:
            args = (events, backing, sizes, kib * 1024, 4096)
            audited = {a: replay(*args, a, library, legal, max_kv, True) for a in ARMS}
            lru = cp.deterministic(audited["lru"][0])
            guard = cp.deterministic(audited["persistent"][0])
            direct = audited["dispatch"][1]
            assert cp.deterministic(audited["dispatch"][0]) == guard
            if direct:
                assert guard["bytes"] == lru["bytes"]
            measures = {a: [] for a in ARMS}
            for repeat in range(repeats):
                offset = (seed + repeat) % len(ARMS)
                order = (*ARMS[offset:], *ARMS[:offset])
                if repeat % 2:
                    order = tuple(reversed(order))
                for arm in order:
                    r, route = replay(*args, arm, library, legal, max_kv)
                    assert cp.deterministic(r) == (lru if arm == "lru" else guard)
                    assert route == (arm == "dispatch" and direct)
                    measures[arm].append({k: v for k, v in r.items() if k.endswith("_ns")})
            rows.append({"regime": regime, "seed": seed, "budget_kib": kib, "steps": len(events), "direct": direct,
                         "lru": lru, "guard": guard, "timings": {
                             a: {k: statistics.median(r[k] for r in rs) for k in rs[0]} for a, rs in measures.items()},
                         "timing_repeats": measures})
    raw = [{k: v for k, v in row.items() if k not in ("timings", "timing_repeats")} for row in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    envelope = Envelope(sizes, legal, 512 * 1024, 4096, max_kv)
    return {"schema": "CIM19-v1", "regime": regime, "repeats": repeats, "rows": rows,
            "inventory_bytes": envelope.inventory_bytes, "max_kv": max_kv, "deterministic_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--regime", choices=("single", "mixed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(benchmark(args.library, args.regime), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
