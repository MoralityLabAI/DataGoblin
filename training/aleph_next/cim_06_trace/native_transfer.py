"""CIM-14: synchronous CPU transfer backend and zero-debt cache admission."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns


@dataclass(frozen=True)
class Plan:
    generation: int
    start: tuple
    old_cap: int
    cap: int
    requests: tuple
    ops: tuple
    end: tuple
    cost: int
    name: str


def lru_reference(order, requests, sizes, cap):
    """Independent list-based shadow; no physical buffer access."""
    order = list(order)
    total = 0
    while sum(sizes[k] for k in order) > cap:
        order.pop(0)
    for k in requests:
        if k in order:
            order.remove(k)
        else:
            total += sizes[k]
            if sizes[k] > cap:
                continue
            while sum(sizes[j] for j in order) + sizes[k] > cap:
                order.pop(0)
        order.append(k)
    return tuple(order), total


def make_plan(start, old_cap, cap, requests, sizes, generation, name, pins=None, ref_old=None):
    if min(old_cap, cap) < 0:
        raise ValueError("negative capacity")
    order = dict.fromkeys(start)
    used = sum(sizes[k] for k in order)
    ops = []
    cost = 0

    def drop(k):
        nonlocal used
        del order[k]
        used -= sizes[k]
        ops.append(("drop", k))

    if ref_old is not None:
        if not set(ref_old) <= order.keys():
            raise ValueError("positive debt in zero-debt fallback")
        for k in tuple(order):
            if k not in ref_old:
                drop(k)
        order = dict.fromkeys(ref_old)
        ops.append(("order", tuple(ref_old)))
    if pins is not None:
        if sum(sizes[k] for k in pins) > cap:
            raise ValueError("pin capacity")
        for k in tuple(order):
            if k not in pins:
                drop(k)
    while used > cap:
        drop(next(iter(order)))
    ops.append(("cap", cap))
    for k in requests:
        n = sizes[k]
        if k in order:
            del order[k]
            order[k] = None
            ops.append(("hit", k))
            continue
        cost += n
        if n > cap or (pins is not None and k not in pins):
            ops.append(("bypass", k))
            continue
        while used + n > cap:
            drop(next(iter(order)))
        order[k] = None
        used += n
        ops.append(("load", k))
    return Plan(generation, tuple(start), old_cap, cap, tuple(requests), tuple(ops), tuple(order), cost, name)


def choose_plan(start, old_cap, cap, requests, sizes, generation, ref_old, ref_end, remaining, history):
    """Candidates start from actual state; every accepted end covers shadow LRU."""
    scores = Counter(requests)
    for past in history[-8:]:
        scores.update(past)
    pins = set(ref_end)
    spare = cap - sum(sizes[k] for k in pins)
    for k in sorted(scores, key=lambda k: (-scores[k], -sizes[k], k)):
        if k not in pins and sizes[k] <= spare:
            pins.add(k)
            spare -= sizes[k]
    options = (
        make_plan(start, old_cap, cap, requests, sizes, generation, "protected", pins=pins),
        make_plan(start, old_cap, cap, requests, sizes, generation, "actual_lru"),
        make_plan(start, old_cap, cap, requests, sizes, generation, "fallback", ref_old=ref_old),
    )
    good = [p for p in options if p.cost <= remaining and set(ref_end) <= set(p.end)]
    if not good:
        raise AssertionError("constructive zero-debt fallback missing")
    return min(good, key=lambda p: (p.cost, -sum(sizes[k] for k in p.end), p.name))


class CPUBackend:
    """Logical byte cap, separate scratch, synchronous transfers, fail-stop on execution error."""

    def __init__(self, backing, sizes, cap, scratch):
        if cap < 0 or scratch <= 0 or any(type(n) is not int or n <= 0 for n in sizes.values()):
            raise ValueError("invalid geometry")
        if set(backing) != set(sizes) or any(type(v) is not bytes or len(v) != sizes[k] for k, v in backing.items()):
            raise ValueError("invalid immutable backing")
        self._backing = dict(backing)
        self.sizes = dict(sizes)
        self._resident = {}
        self.cap = cap
        self.scratch = bytearray(scratch)
        self.generation = 0
        self.poisoned = False
        self.transferred = 0
        self.peak = 0
        self.used = 0
        self.stats = Counter()

    @property
    def order(self):
        return tuple(self._resident)

    def cancel(self):
        self.generation += 1

    def preflight(self, plan):
        if self.poisoned:
            raise RuntimeError("backend quarantined")
        if (plan.generation, plan.start, plan.old_cap) != (self.generation, self.order, self.cap):
            raise ValueError("stale plan")
        order = dict.fromkeys(self.order)
        used, cap = self.used, self.cap
        cost, caps, demands = 0, 0, []
        for kind, key in plan.ops:
            if kind == "drop":
                if key not in order:
                    raise ValueError("invalid drop")
                del order[key]
                used -= self.sizes[key]
            elif kind == "order":
                if caps or len(key) != len(order) or set(key) != order.keys():
                    raise ValueError("invalid restore order")
                order = dict.fromkeys(key)
            elif kind == "cap":
                if caps or key != plan.cap or key < 0 or used > key:
                    raise ValueError("invalid capacity transition")
                cap = key
                caps += 1
            elif kind in ("hit", "load", "bypass"):
                if caps != 1 or key not in self.sizes or len(self._backing[key]) != self.sizes[key]:
                    raise ValueError("invalid demand")
                demands.append(key)
                if kind == "hit":
                    if key not in order:
                        raise ValueError("invalid hit")
                    del order[key]
                    order[key] = None
                else:
                    if key in order:
                        raise ValueError("duplicate load")
                    cost += self.sizes[key]
                    if kind == "load":
                        used += self.sizes[key]
                        order[key] = None
            else:
                raise ValueError("unknown operation")
            if used > cap or used < 0:
                raise ValueError("payload capacity violation")
        if caps != 1 or tuple(demands) != plan.requests or tuple(order) != plan.end or cost != plan.cost:
            raise ValueError("invalid plan receipt")

    def _copy(self, src, dst, fail_after):
        for start in range(0, len(src), len(self.scratch)):
            part = src[start:start + len(self.scratch)]
            target = dst[start:start + len(part)] if len(dst) == len(src) else dst[:len(part)]
            if fail_after is not None and self.transferred >= fail_after:
                raise OSError("injected partial transfer failure")
            t = perf_counter_ns()
            target[:] = part
            self.stats["copy_ns"] += perf_counter_ns() - t
            self.transferred += len(part)
            self.stats["copy_chunks"] += 1
            t = perf_counter_ns()
            if target != part:
                raise RuntimeError("payload mismatch")
            self.stats["verify_ns"] += perf_counter_ns() - t

    def execute(self, plan, fail_after=None):
        t = perf_counter_ns()
        self.preflight(plan)
        self.stats["preflight_ns"] += perf_counter_ns() - t
        before = self.transferred
        start_exec = perf_counter_ns()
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
                    value = self._resident.pop(k)
                    self._resident[k] = value
                    t = perf_counter_ns()
                    if value != self._backing[k]:
                        raise RuntimeError("hit payload mismatch")
                    self.stats["verify_ns"] += perf_counter_ns() - t
                elif kind == "load":
                    n = self.sizes[k]
                    self.peak = max(self.peak, self.used + n)
                    t = perf_counter_ns()
                    value = bytearray(n)
                    self.stats["allocate_ns"] += perf_counter_ns() - t
                    self._copy(memoryview(self._backing[k]), memoryview(value), fail_after)
                    self._resident[k] = value
                    self.used += n
                elif kind == "bypass":
                    self._copy(memoryview(self._backing[k]), memoryview(self.scratch), fail_after)
                if self.used > self.cap:
                    raise RuntimeError("capacity")
            if self.order != plan.end or self.transferred - before != plan.cost:
                raise RuntimeError("execution receipt mismatch")
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.stats["execute_ns"] += perf_counter_ns() - start_exec
        self.generation += 1


def replay(events, backing, sizes, budget, scratch, policy):
    backend = CPUBackend(backing, sizes, budget - scratch, scratch)
    ref, ref_cost, history, decisions = (), 0, [], Counter()
    start = perf_counter_ns()
    plan_ns = 0
    boundaries = []
    for requests, kv in events:
        cap = budget - scratch - kv
        t = perf_counter_ns()
        end, increment = lru_reference(ref, requests, sizes, cap)
        ref_cost += increment
        if policy == "lru":
            p = make_plan(backend.order, backend.cap, cap, requests, sizes, backend.generation, "lru")
        elif policy == "zero_debt":
            p = choose_plan(backend.order, backend.cap, cap, requests, sizes, backend.generation,
                            ref, end, ref_cost - backend.transferred, history)
        else:
            raise ValueError("unknown policy")
        plan_ns += perf_counter_ns() - t
        backend.execute(p)
        if not set(end) <= set(backend.order) or backend.transferred > ref_cost:
            raise AssertionError("zero-debt boundary")
        if policy == "lru" and (backend.order != end or backend.transferred != ref_cost):
            raise AssertionError("independent LRU mismatch")
        if backend.used + scratch + kv > budget:
            raise AssertionError("boundary capacity")
        decisions[p.name] += 1
        boundaries.append((backend.transferred, ref_cost, backend.used, cap, p.name))
        ref = end
        history.append(requests)
    wall = perf_counter_ns() - start
    return {"bytes": backend.transferred, "reference": ref_cost, "decisions": dict(decisions),
            "boundaries": boundaries, "plan_ns": plan_ns, "wall_ns": wall, **backend.stats}


def geometry():
    """CIM-13 integer layout scaled down by 4096, rounding each tensor up."""
    sizes, seq = {}, {}
    scale = 4096

    def mat(n):
        return (n + 1) // 2 + 2 * ((n + 63) // 64)

    for bank in range(3):
        def add(n):
            key = len(sizes)
            sizes[key] = (n + scale - 1) // scale
            return key

        embed = add(mat(2048 * 49152))
        blocks = []
        for b in range(14):
            ff = 8960 if 1 <= b <= 10 else 8192
            blocks.append(tuple(add(n) for n in (8192, mat(2048**2), mat(2048 * 512), mat(2048 * 512),
                                                mat(2048**2), 8192, mat(2048 * ff), mat(2048 * ff), mat(2048 * ff))))
        norm = add(8192)
        for d in (1, 2, 4):
            word = [0, *([*range(1, 11)] * d), 11, 12, 13]
            seq[bank, d] = (embed, *(k for b in word for k in blocks[b]), norm, embed)
    return sizes, seq


def workload(regime, seed, seq):
    rng = random.Random(seed)
    events = []
    for wave in range(3):
        banks = [0] if regime == "single" else [[0, 1], [1, 2], [0, 2, 1]][wave]
        specs = [(b, rng.choice((1, 2, 4)), rng.choice((128, 256, 512)), rng.choice((4, 6, 8))) for b in banks]
        live = {}
        for tick in range(max(s[3] for s in specs)):
            for i, (bank, depth, prompt, steps) in enumerate(specs):
                if tick >= steps:
                    continue
                # ceil(2048/4096) bytes per logical visit and position.
                live[i] = (4 + 10 * depth) * (prompt + tick)
                events.append((seq[bank, depth], sum(live.values())))
                if tick + 1 == steps:
                    del live[i]
        assert not live
    return events


def benchmark():
    sizes, seq = geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    rows = []
    for regime in ("single", "mixed"):
        for seed in (14001, 14002, 14003):
            events = workload(regime, seed, seq)
            for kib in (64, 128, 256, 384):
                arms = {}
                policies = ("lru", "zero_debt") if (seed + kib) % 2 else ("zero_debt", "lru")
                for policy in policies:
                    arms[policy] = replay(events, backing, sizes, kib * 1024, 4096, policy)
                rows.append({"regime": regime, "seed": seed, "budget_kib": kib, "steps": len(events), "arms": arms})
    micro = []
    for n in (4096, 65536, 1048576, 8388608):
        source = bytes([93]) * n
        times = []
        for i in range(11):
            t = perf_counter_ns()
            dest = bytearray(n)
            allocation = perf_counter_ns() - t
            t = perf_counter_ns()
            memoryview(dest)[:] = source
            copy = perf_counter_ns() - t
            t = perf_counter_ns()
            assert dest == source
            verify = perf_counter_ns() - t
            if i:
                times.append((allocation, copy, verify))
        micro.append({"bytes": n, "repeats": 10, "median_allocate_ns": statistics.median(x[0] for x in times),
                      "median_copy_ns": statistics.median(x[1] for x in times),
                      "median_verify_ns": statistics.median(x[2] for x in times)})
    deterministic = [{**{k: v for k, v in row.items() if k != "arms"},
                      "arms": {a: {k: v for k, v in r.items() if not k.endswith("_ns")}
                               for a, r in row["arms"].items()}} for row in rows]
    digest = hashlib.sha256(json.dumps(deterministic, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "CIM14-v1", "geometry_bytes": sum(sizes.values()), "rows": rows, "micro": micro,
            "deterministic_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(benchmark(), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
