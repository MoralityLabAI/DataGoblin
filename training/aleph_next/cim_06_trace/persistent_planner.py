"""CIM-18: persistent native schedule descriptors, transactional history, exact plans."""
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

import compiled_planner as cp
import fast_reference as fr
import native_transfer as nt
import zero_load as zl

U32, U64 = cp.U32, cp.U64
ARMS = ("lru", "compiled", "specialized", "persistent")
COHORTS = {"prior": (17001, 17002, 17003), "fresh": (18001, 18002, 18003)}


def build(path, cc="cc", sanitize=False):
    flags = ["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared"]
    if sanitize:
        flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
    source = Path(__file__).with_name("persistent_placement.c")
    subprocess.run([cc, *flags, str(source), "-o", str(path)], check=True)


class PersistentPlanner:
    """One synchronous owner; explicit lifetime and prepare/finish tickets."""

    def __init__(self, library, sizes):
        self.n = len(sizes)
        if not 1 <= self.n <= cp.MAX_KEYS or set(sizes) != set(range(self.n)):
            raise ValueError("dense tensor IDs required")
        if any(type(n) is not int or not 1 <= n <= cp.MAX_SIZE for n in sizes.values()):
            raise ValueError("unsupported size")
        self.lib = ct.CDLL(str(Path(library).resolve()))
        p32, p64, ctx = ct.POINTER(U32), ct.POINTER(U64), ct.c_void_p
        for name, argtypes, restype in (
            ("create", [U32, p64], ctx), ("free", [ctx], None),
            ("register", [ctx, p32, U32, p32], ct.c_int),
            ("prepare", [ctx, U32, p32, U32, U64, U64, p32, U32, p32, U32, U64,
                         p32, p64, U32, p32, U32, p64], ct.c_int),
            ("finish", [ctx, U64, U32], ct.c_int), ("snapshot", [ctx, p32, U32, p64], ct.c_int),
        ):
            fn = getattr(self.lib, "cim18_" + name)
            fn.argtypes, fn.restype = argtypes, restype
            setattr(self, "_" + name, fn)
        self._context = self._create(self.n, (U64 * self.n)(*(sizes[k] for k in range(self.n))))
        if not self._context:
            raise MemoryError("native context creation failed")
        self._descriptors = []
        self._ids_by_value = {}
        self._limit = self.n + 2 * cp.MAX_REQUESTS + 2
        self._kinds = (U32 * self._limit)()
        self._args = (U64 * self._limit)()
        self._end = (U32 * self.n)()
        self._result = (U64 * 6)()
        self._ops = tuple(tuple((name, k) for k in range(self.n)) for name in cp.OP_NAMES)
        self.pending = None
        self.shortcut = 0
        self.fallback = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._context:
            self._free(self._context)
            self._context = None
            self.pending = None

    def _check_open(self):
        if not self._context:
            raise RuntimeError("closed native context")

    def _ids(self, values, maximum):
        values = tuple(values)
        if len(values) > maximum or any(type(k) is not int or not 0 <= k < self.n for k in values):
            raise ValueError("invalid tensor IDs")
        return (U32 * len(values))(*values)

    def register(self, requests):
        self._check_open()
        if self.pending is not None:
            raise ValueError("pending ticket")
        requests = tuple(requests)
        # Validate even equal-valued descriptors before dictionary lookup (bool aliases).
        arr = self._ids(requests, cp.MAX_REQUESTS)
        if requests in self._ids_by_value:
            return self._ids_by_value[requests]
        sid = U32()
        status = self._register(self._context, arr, len(arr), ct.byref(sid))
        if status:
            raise ValueError(f"native registration rejected: {status}")
        assert sid.value == len(self._descriptors)
        self._ids_by_value[requests] = sid.value
        self._descriptors.append(requests)
        return sid.value

    def prepare(self, sid, start, old_cap, cap, generation, ref_old, ref_end, remaining):
        self._check_open()
        if self.pending is not None:
            raise ValueError("pending ticket")
        if type(sid) is not int or not 0 <= sid < len(self._descriptors):
            raise ValueError("unknown descriptor")
        if any(type(v) is not int or not 0 <= v <= cp.MAX_SIZE for v in (old_cap, cap)):
            raise ValueError("invalid capacity")
        if type(remaining) is not int or not 0 <= remaining < 1 << 64:
            raise ValueError("invalid budget")
        start_a, old_a, end_a = (self._ids(v, self.n) for v in (start, ref_old, ref_end))
        status = self._prepare(self._context, sid, start_a, len(start_a), old_cap, cap, old_a, len(old_a),
                               end_a, len(end_a), remaining, self._kinds, self._args, self._limit,
                               self._end, self.n, self._result)
        if status:
            raise ValueError(f"native prepare rejected: {status}")
        arm, cost, count, end_n, shortcut, ticket = self._result
        self.pending = ticket
        try:
            assert arm < len(cp.ARM_NAMES) and count <= self._limit and end_n <= self.n
            ops = tuple(("order", tuple(ref_old)) if kind == 1 else ("cap", arg) if kind == 2 else self._ops[kind][arg]
                        for kind, arg in zip(self._kinds[:count], self._args[:count], strict=True))
            plan = nt.Plan(generation, tuple(start), old_cap, cap, self._descriptors[sid], ops,
                           tuple(self._end[:end_n]), cost, cp.ARM_NAMES[arm])
        except BaseException:
            self.finish(ticket, False)
            raise
        self.shortcut += shortcut
        self.fallback += 1 - shortcut
        return ticket, plan

    def finish(self, ticket, commit):
        self._check_open()
        if type(ticket) is not int or ticket != self.pending or type(commit) is not bool:
            raise ValueError("stale ticket")
        status = self._finish(self._context, ticket, int(commit))
        if status:
            raise ValueError(f"native finish rejected: {status}")
        self.pending = None

    def snapshot(self):
        self._check_open()
        counts, out = (U32 * self.n)(), (U64 * 4)()
        assert self._snapshot(self._context, counts, self.n, out) == 0
        return tuple(out), tuple(counts)


def replay(events, backing, sizes, budget, scratch, arm, library, audit=False):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    backend = nt.CPUBackend(backing, sizes, budget - scratch, scratch)
    shadow = fr.RunningLRU(sizes)
    planner = PersistentPlanner(library, sizes) if arm == "persistent" else None
    chooser = (cp.CompiledPlanner(library, sizes).choose if arm == "compiled" else
               zl.ZeroLoadChooser(library, sizes).choose if arm == "specialized" else None)
    registered = {}
    ref_cost, history, decisions, boundaries = 0, [], Counter(), []
    ref_ns = choose_ns = commit_ns = plan_ns = 0
    start = perf_counter_ns()
    try:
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
            ticket = None
            if planner:
                # Retain identity references, with a bounded cache even for new equal tuples.
                key = id(requests)
                if key not in registered:
                    if len(registered) >= 64:
                        registered.clear()
                    registered[key] = (requests, planner.register(requests))
                ticket, p = planner.prepare(registered[key][1], args[0], args[1], cap, backend.generation,
                                            old, end, args[8])
            else:
                p = nt.make_plan(*args[:6], "lru") if chooser is None else chooser(*args)
            t_plan = perf_counter_ns()
            choose_ns += t_plan - t_ref
            plan_ns += t_plan - t
            try:
                if audit:
                    assert (end, increment) == nt.lru_reference(old, requests, sizes, cap)
                    assert shadow.used == sum(sizes[k] for k in end)
                    if arm != "lru":
                        assert p == nt.choose_plan(*args), "full original plan parity"
                backend.execute(p)
                assert set(end) <= set(backend.order) and backend.transferred <= ref_cost
                assert backend.used + scratch + kv <= budget
                if arm == "lru":
                    assert backend.order == end and backend.transferred == ref_cost
                if planner:
                    t_commit = perf_counter_ns()
                    planner.finish(ticket, True)
                    spent = perf_counter_ns() - t_commit
                    commit_ns += spent
                    choose_ns += spent
                    plan_ns += spent
            except BaseException:
                if planner and planner.pending is not None:
                    planner.finish(ticket, False)
                raise
            history.append(requests)
            if audit and planner:
                state, counts = planner.snapshot()
                want = Counter(k for req in history[-8:] for k in req)
                assert counts == tuple(want.get(k, 0) for k in range(len(sizes)))
                assert state[0] == len(history) and state[2] == 0 and state[3] == min(8, len(history))
            decisions[p.name] += 1
            boundaries.append((backend.transferred, ref_cost, backend.used, cap, p.name))
        wall = perf_counter_ns() - start
        extra = {"shortcut": planner.shortcut, "fallback": planner.fallback,
                 "descriptors": len(planner._descriptors)} if planner else {}
        row = {"bytes": backend.transferred, "reference": ref_cost, "decisions": dict(decisions),
               "boundaries": boundaries, "ref_ns": ref_ns, "choose_ns": choose_ns, "commit_ns": commit_ns,
               "plan_ns": plan_ns, "wall_ns": wall, **backend.stats}
        return row, extra
    finally:
        if planner:
            planner.close()


def benchmark(library, regime, cohort, repeats=3):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    rows, audit_steps = [], 0
    for seed in COHORTS[cohort]:
        events = nt.workload(regime, seed, seq)
        for kib in (64, 128, 256, 384):
            args = (events, backing, sizes, kib * 1024, 4096)
            audited = {a: replay(*args, a, library, True) for a in ARMS}
            lru = cp.deterministic(audited["lru"][0])
            guard = cp.deterministic(audited["persistent"][0])
            assert all(cp.deterministic(audited[a][0]) == guard for a in ARMS[1:])
            audit_steps += len(events)
            coverage = audited["persistent"][1]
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
                        if arm == "persistent":
                            assert extra == coverage
                        measures[arm].append({k: v for k, v in r.items() if k.endswith("_ns")})
                row["timings"] = {a: {k: statistics.median(r[k] for r in rs) for k in rs[0]}
                                  for a, rs in measures.items()}
                row["timing_repeats"] = measures
            rows.append(row)
    raw = [{k: v for k, v in r.items() if k not in ("timings", "timing_repeats", "coverage")} for r in rows]
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "CIM18-v1", "regime": regime, "cohort": cohort, "audit_steps_per_policy": audit_steps,
            "repeats": repeats if cohort == "fresh" else 0, "deterministic_sha256": digest, "rows": rows}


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
