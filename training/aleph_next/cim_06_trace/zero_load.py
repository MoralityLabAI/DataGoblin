"""CIM-17: exact all-hit specialization of the original placement chooser."""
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

ARMS = ("lru", "compiled", "specialized")
COHORTS = {"prior": (16001, 16002, 16003), "fresh": (17001, 17002, 17003)}


class ZeroLoadChooser:
    """Single-owner valid-boundary interface, with unchanged C fallback."""

    def __init__(self, library, sizes):
        self.fallback = cp.CompiledPlanner(library, sizes).choose
        self.sizes = dict(sizes)
        self.meta = {}
        self.hits = 0
        self.misses = 0
        self.shortcut_ns = 0
        self.fallback_ns = 0

    def _metadata(self, requests):
        # Identity and type validation precede hashing; bool/float aliases are invalid.
        if (type(requests) is not tuple or len(requests) > cp.MAX_REQUESTS
                or any(type(k) is not int or k not in self.sizes for k in requests)):
            return None
        result = self.meta.get(requests)
        if result is None:
            if len(self.meta) >= 64:
                self.meta.clear()
            tail = tuple(reversed(tuple(dict.fromkeys(reversed(requests)))))
            result = (frozenset(tail), tail, tuple(("hit", k) for k in requests))
            self.meta[requests] = result
        return result

    def choose(self, start, old_cap, cap, requests, sizes, generation, ref_old, ref_end, remaining, history):
        t = perf_counter_ns()
        metadata = self._metadata(requests)
        valid = (metadata is not None and sizes == self.sizes
                 and type(old_cap) is int and 0 <= old_cap <= cp.MAX_SIZE
                 and type(cap) is int and 0 <= cap <= cp.MAX_SIZE
                 and type(remaining) is int and 0 <= remaining < 1 << 64
                 and all(type(k) is int and k in self.sizes for k in start)
                 and all(type(k) is int and k in self.sizes for k in ref_old)
                 and all(type(k) is int and k in self.sizes for k in ref_end))
        if valid:
            resident = set(start)
            used = sum(self.sizes[k] for k in resident)
            keys, tail, hits = metadata
            if (len(resident) == len(start) and len(set(ref_old)) == len(ref_old)
                    and len(set(ref_end)) == len(ref_end) and used <= min(old_cap, cap)
                    and keys <= resident and set(ref_old) <= resident and set(ref_end) <= resident):
                end = (*(k for k in start if k not in keys), *tail)
                plan = nt.Plan(generation, tuple(start), old_cap, cap, requests,
                               (("cap", cap), *hits), end, 0, "actual_lru")
                self.hits += 1
                self.shortcut_ns += perf_counter_ns() - t
                return plan
        self.misses += 1
        plan = self.fallback(start, old_cap, cap, requests, sizes, generation, ref_old, ref_end, remaining, history)
        self.fallback_ns += perf_counter_ns() - t
        return plan


class ProfiledCompiled(cp.CompiledPlanner):
    """Diagnostic only: instrument the actual inherited FFI call and wrapper phases."""

    def __init__(self, library, sizes):
        super().__init__(library, sizes)
        self.profile = Counter()
        native = self.fn

        def timed(*args):
            start = perf_counter_ns()
            status = native(*args)
            end = perf_counter_ns()
            self.profile["metadata_ns"] += start - self.entered
            self.profile["ffi_ns"] += end - start
            self.returned = end
            return status

        self.fn = timed

    def choose(self, *args):
        self.entered = perf_counter_ns()
        plan = super().choose(*args)
        self.profile["output_ns"] += perf_counter_ns() - self.returned
        self.profile["calls"] += 1
        return plan


def replay(events, backing, sizes, budget, scratch, arm, library, audit=False):
    backend = nt.CPUBackend(backing, sizes, budget - scratch, scratch)
    shadow = fr.RunningLRU(sizes)
    special = ZeroLoadChooser(library, sizes) if arm == "specialized" else None
    compiled = cp.CompiledPlanner(library, sizes) if arm == "compiled" else None
    # Instrument an independent full chooser on fallback audit steps only.
    diagnostic = ProfiledCompiled(library, sizes) if audit and special else None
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
        misses = special.misses if special else 0
        if special:
            p = special.choose(*args)
        elif compiled:
            p = compiled.choose(*args)
        else:
            p = nt.make_plan(*args[:6], "lru")
        t_plan = perf_counter_ns()
        choose_ns += t_plan - t_ref
        plan_ns += t_plan - t
        if audit:
            assert (end, increment) == nt.lru_reference(old, requests, sizes, cap)
            assert shadow.used == sum(sizes[k] for k in end)
            if arm != "lru":
                assert p == nt.choose_plan(*args), "full plan parity"
            if diagnostic and special.misses > misses:
                assert diagnostic.choose(*args) == p, "instrumented fallback parity"
        backend.execute(p)
        assert set(end) <= set(backend.order) and backend.transferred <= ref_cost
        assert backend.used + scratch + kv <= budget
        if arm == "lru":
            assert backend.order == end and backend.transferred == ref_cost
        decisions[p.name] += 1
        boundaries.append((backend.transferred, ref_cost, backend.used, cap, p.name))
        history.append(requests)
    wall = perf_counter_ns() - start
    row = {"bytes": backend.transferred, "reference": ref_cost, "decisions": dict(decisions),
           "boundaries": boundaries, "ref_ns": ref_ns, "choose_ns": choose_ns, "plan_ns": plan_ns,
           "wall_ns": wall, **backend.stats}
    metadata = {"hits": special.hits, "misses": special.misses, "shortcut_ns": special.shortcut_ns,
                "fallback_ns": special.fallback_ns} if special else {}
    if diagnostic:
        metadata["diagnostic"] = dict(diagnostic.profile)
    return row, metadata


def benchmark(library, regime, cohort, repeats=3):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    rows, audit_steps = [], 0
    for seed in COHORTS[cohort]:
        events = nt.workload(regime, seed, seq)
        for kib in (64, 128, 256, 384):
            args = (events, backing, sizes, kib * 1024, 4096)
            guard, coverage = replay(*args, "specialized", library, True)
            guard = cp.deterministic(guard)
            original, _ = replay(*args, "compiled", library, True)
            baseline, _ = replay(*args, "lru", library, True)
            assert guard == cp.deterministic(original)
            lru = cp.deterministic(baseline)
            audit_steps += len(events)
            row = {"regime": regime, "seed": seed, "budget_kib": kib, "steps": len(events),
                   "lru": lru, "guard": guard, "coverage": coverage}
            if cohort == "fresh":
                measures = {a: [] for a in ARMS}
                for repeat in range(repeats):
                    offset = (seed + repeat) % len(ARMS)
                    order = (*ARMS[offset:], *ARMS[:offset])
                    if repeat % 2:
                        order = tuple(reversed(order))
                    for arm in order:
                        r, extra = replay(*args, arm, library)
                        assert cp.deterministic(r) == (lru if arm == "lru" else guard)
                        if arm == "specialized":
                            assert extra["hits"] == coverage["hits"] and extra["misses"] == coverage["misses"]
                        measures[arm].append({**{k: v for k, v in r.items() if k.endswith("_ns")}, **extra})
                row["timings"] = {a: {k: statistics.median(r[k] for r in rs) for k in rs[0] if k.endswith("_ns")}
                                  for a, rs in measures.items()}
                row["timing_repeats"] = measures
            rows.append(row)
    raw = [{k: v for k, v in r.items() if k not in ("timings", "timing_repeats", "coverage")} for r in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "CIM17-v1", "regime": regime, "cohort": cohort,
            "audit_steps_per_policy": audit_steps, "repeats": repeats if cohort == "fresh" else 0,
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
