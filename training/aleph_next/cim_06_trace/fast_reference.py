"""CIM-16: running-occupancy LRU shadow with exact slow-reference audits."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, OrderedDict
from pathlib import Path
from time import perf_counter_ns

import compiled_planner as cp
import native_transfer as nt

ARMS = ("slow_lru", "fast_lru", "slow_compiled", "fast_python", "fast_compiled")
COHORTS = {"prior": (15001, 15002, 15003), "fresh": (16001, 16002, 16003)}


class RunningLRU:
    """Own immutable sizes, persistent LRU order and incremental occupied bytes."""

    def __init__(self, sizes):
        if any(type(n) is not int or n <= 0 for n in sizes.values()):
            raise ValueError("invalid tensor sizes")
        self.sizes = dict(sizes)
        self._resident = OrderedDict()
        self.used = 0

    @property
    def order(self):
        return tuple(self._resident)

    def step(self, requests, cap):
        if type(cap) is not int or cap < 0:
            raise ValueError("invalid capacity")
        # Validate the full request before mutating the reference.
        requests = tuple(requests)
        if any(k not in self.sizes for k in requests):
            raise ValueError("unknown tensor")
        while self.used > cap:
            _, n = self._resident.popitem(last=False)
            self.used -= n
        cost = 0
        for k in requests:
            if k in self._resident:
                self._resident.move_to_end(k)
                continue
            n = self.sizes[k]
            cost += n
            if n > cap:
                continue
            while self.used > cap - n:
                _, old = self._resident.popitem(last=False)
                self.used -= old
            self._resident[k] = n
            self.used += n
        return self.order, cost


class SlowLRU:
    """Adapter for the unchanged independent CIM-14 list oracle."""

    def __init__(self, sizes):
        self.sizes = dict(sizes)
        self.order = ()

    def step(self, requests, cap):
        self.order, cost = nt.lru_reference(self.order, requests, self.sizes, cap)
        return self.order, cost


def replay(events, backing, sizes, budget, scratch, arm, library=None, audit=False):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    backend = nt.CPUBackend(backing, sizes, budget - scratch, scratch)
    shadow = SlowLRU(sizes) if arm.startswith("slow_") else RunningLRU(sizes)
    chooser = cp.CompiledPlanner(library, sizes).choose if arm.endswith("compiled") else nt.choose_plan
    baseline = arm.endswith("lru")
    ref_cost, history, decisions, boundaries = 0, [], Counter(), []
    ref_ns = choose_ns = plan_ns = 0
    start = perf_counter_ns()
    for requests, kv in events:
        cap = budget - scratch - kv
        t = perf_counter_ns()
        old = shadow.order
        end, increment = shadow.step(requests, cap)
        ref_cost += increment
        t_ref = perf_counter_ns()
        ref_ns += t_ref - t
        args = (backend.order, backend.cap, cap, requests, sizes, backend.generation,
                old, end, ref_cost - backend.transferred, history)
        if baseline:
            p = nt.make_plan(*args[:6], "lru")
        else:
            p = chooser(*args)
        t_plan = perf_counter_ns()
        choose_ns += t_plan - t_ref
        plan_ns += t_plan - t
        if audit:
            assert (end, increment) == nt.lru_reference(old, requests, sizes, cap), "slow shadow parity"
            if isinstance(shadow, RunningLRU):
                assert shadow.used == sum(sizes[k] for k in end), "running occupancy parity"
            if not baseline:
                assert p == nt.choose_plan(*args), "original full plan parity"
        backend.execute(p)
        if not set(end) <= set(backend.order) or backend.transferred > ref_cost:
            raise AssertionError("zero-debt boundary")
        if baseline and (backend.order != end or backend.transferred != ref_cost):
            raise AssertionError("independent LRU parity")
        if backend.used + scratch + kv > budget:
            raise AssertionError("capacity boundary")
        decisions[p.name] += 1
        boundaries.append((backend.transferred, ref_cost, backend.used, cap, p.name))
        history.append(requests)
    wall = perf_counter_ns() - start
    return {"bytes": backend.transferred, "reference": ref_cost, "decisions": dict(decisions),
            "boundaries": boundaries, "ref_ns": ref_ns, "choose_ns": choose_ns, "plan_ns": plan_ns,
            "wall_ns": wall, **backend.stats}


def benchmark(library, regime, cohort, repeats=3):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    rows, audit_steps = [], 0
    for seed in COHORTS[cohort]:
        events = nt.workload(regime, seed, seq)
        for kib in (64, 128, 256, 384):
            budget = kib * 1024
            # Audit both paths outside the timed runs; reference and full plan checked at every step.
            guard = cp.deterministic(replay(events, backing, sizes, budget, 4096, "fast_compiled", library, True))
            lru = cp.deterministic(replay(events, backing, sizes, budget, 4096, "fast_lru", library, True))
            assert guard["reference"] == lru["bytes"] and guard["bytes"] <= lru["bytes"]
            audit_steps += len(events)
            row = {"regime": regime, "seed": seed, "budget_kib": kib, "steps": len(events),
                   "lru": lru, "guard": guard}
            if cohort == "fresh":
                measures = {a: [] for a in ARMS}
                for repeat in range(repeats):
                    # Rotate five arms; reverse alternate repetitions.
                    offset = (seed + repeat) % len(ARMS)
                    order = (*ARMS[offset:], *ARMS[:offset])
                    if repeat % 2:
                        order = tuple(reversed(order))
                    for arm in order:
                        r = replay(events, backing, sizes, budget, 4096, arm, library)
                        expected = lru if arm.endswith("lru") else guard
                        assert cp.deterministic(r) == expected, "timed deterministic parity"
                        measures[arm].append({k: v for k, v in r.items() if k.endswith("_ns")})
                row["timings"] = {a: {k: statistics.median(r[k] for r in rs) for k in rs[0]}
                                  for a, rs in measures.items()}
                row["timing_repeats"] = measures
            rows.append(row)
    raw = [{k: v for k, v in r.items() if k not in ("timings", "timing_repeats")} for r in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "CIM16-v1", "cohort": cohort, "regime": regime,
            "repeats": repeats if cohort == "fresh" else 0, "audit_steps_per_policy": audit_steps,
            "deterministic_sha256": digest, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--regime", choices=("single", "mixed"), required=True)
    parser.add_argument("--cohort", choices=tuple(COHORTS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(benchmark(args.library, args.regime, args.cohort), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
