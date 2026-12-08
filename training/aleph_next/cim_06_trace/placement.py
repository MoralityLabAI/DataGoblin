"""CIM-09: frozen-schedule placement and frequency-aware weight admission."""
from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from functools import cache
from itertools import product
from math import gcd
from pathlib import Path

from residency import MIB, replay, schedule

POLICIES = ("lru", "frequency_admit", "frequency_pin", "exact_static")


def inventory(seq):
    sizes = dict(seq)
    counts = Counter(k for k, _ in seq)
    if not sizes or any(n <= 0 or sizes[k] != n for k, n in seq):
        raise ValueError("invalid immutable weight inventory")
    if set(counts.values()) - {1, 2}:
        raise ValueError("static solver requires one or two visits per period")
    return sizes, counts


def subset_prefix(items, sizes, unit):
    prefixes = [1]
    for key in items:
        b = prefixes[-1]
        prefixes.append(b | (b << (sizes[key] // unit)))
    return prefixes


def unpack(items, sizes, unit, prefixes, target):
    selected = set()
    for i in range(len(items) - 1, -1, -1):
        if (prefixes[i] >> target) & 1:
            continue
        key = items[i]
        target -= sizes[key] // unit
        assert target >= 0 and (prefixes[i] >> target) & 1
        selected.add(key)
    assert target == 0
    return selected


class StaticPlanner:
    """Exact knapsack for two visit-frequency classes with integer byte granules."""

    def __init__(self, seq, steps):
        self.sizes, self.counts = inventory(seq)
        if steps <= 0:
            raise ValueError("positive horizon required")
        self.steps = steps
        self.unit = gcd(*self.sizes.values())
        self.groups = [sorted(k for k in self.sizes if self.counts[k] == f) for f in (1, 2)]
        self.prefix = [subset_prefix(g, self.sizes, self.unit) for g in self.groups]
        bits = self.prefix[0][-1]
        self.low_sums = []
        while bits:
            bit = bits & -bits
            self.low_sums.append(bit.bit_length() - 1)
            bits ^= bit
        self.high_bits = self.prefix[1][-1]

    def solve(self, capacity):
        if capacity < 0:
            raise ValueError("negative capacity")
        limit = min(capacity, sum(self.sizes.values())) // self.unit
        best = (-1, 0, 0)
        for lo in self.low_sums:
            if lo > limit:
                break
            room = limit - lo
            hi = (self.high_bits & ((1 << (room + 1)) - 1)).bit_length() - 1
            gain = (self.steps - 1) * lo + (2 * self.steps - 1) * hi
            best = max(best, (gain, hi, lo))
        gain, hi, lo = best
        selected = unpack(self.groups[0], self.sizes, self.unit, self.prefix[0], lo)
        selected.update(unpack(self.groups[1], self.sizes, self.unit, self.prefix[1], hi))
        assert sum(self.sizes[k] for k in selected) <= capacity
        actual = sum((self.steps * self.counts[k] - 1) * self.sizes[k] for k in selected)
        assert actual == gain * self.unit
        return selected


def greedy_pins(sizes, counts, capacity):
    selected = set()
    for key in sorted(sizes, key=lambda k: (-counts[k], -sizes[k], k)):
        if sizes[key] <= capacity:
            selected.add(key)
            capacity -= sizes[key]
    return selected


def weight_replay(seq, steps, capacity, policy, pins=None):
    """Cold immutable requests; bypass has the same miss cost as admission."""
    sizes, counts = inventory(seq)
    if steps <= 0 or capacity < 0 or policy not in POLICIES:
        raise ValueError("invalid replay")
    if policy in ("frequency_pin", "exact_static") and (
        pins is None or not pins <= sizes.keys() or sum(sizes[k] for k in pins) > capacity
    ):
        raise ValueError("invalid pins")
    resident = OrderedDict()
    occupied = traffic = peak = 0
    cold = 0
    for t in range(steps):
        before = tuple(resident)
        old_traffic = traffic
        for key, n in seq:
            if key in resident:
                resident.move_to_end(key)
                continue
            traffic += n
            if n > capacity or (pins is not None and key not in pins):
                continue
            if policy == "frequency_admit" and occupied + n > capacity:
                # First plan evictions without mutating resident state. Lower frequency first,
                # LRU among equal priorities. Bypass if the eligible victims cannot free enough.
                victims = []
                freed = 0
                for k in sorted(resident, key=lambda k: counts[k]):
                    if counts[k] > counts[key]:
                        break
                    victims.append(k)
                    freed += sizes[k]
                    if occupied - freed + n <= capacity:
                        break
                if occupied - freed + n > capacity:
                    continue
                for k in victims:
                    occupied -= resident.pop(k)
            else:
                while occupied + n > capacity:
                    _, removed = resident.popitem(last=False)
                    occupied -= removed
            resident[key] = n
            occupied += n
            peak = max(peak, occupied)
        if t == 0:
            cold = traffic
        # Identical end-of-period state implies identical future cost for this fixed schedule.
        if tuple(resident) == before:
            traffic += (steps - t - 1) * (traffic - old_traffic)
            break
    assert peak <= capacity and sum(sizes.values()) <= traffic <= steps * sum(n for _, n in seq)
    return {"weight_external": traffic, "cold_weight": cold, "later_weight": traffic - cold,
            "peak_weight": peak}


def offline_oracle(seq, steps, capacity):
    """Exact tiny dynamic-placement optimum, with bypass and no prefetch."""
    sizes, _ = inventory(seq)
    if len(sizes) > 8 or steps * len(seq) > 32:
        raise ValueError("oracle restricted to tiny fixtures")
    keys = list(sizes)
    amounts = [sizes[k] for k in keys]
    ids = [keys.index(k) for k, _ in seq] * steps
    feasible = [m for m in range(1 << len(keys))
                if sum(n for j, n in enumerate(amounts) if (m >> j) & 1) <= capacity]

    @cache
    def solve(i, mask):
        if i == len(ids):
            return 0
        j = ids[i]
        bit = 1 << j
        if mask & bit:
            return solve(i + 1, mask)
        best = solve(i + 1, mask)  # bypass
        for nxt in feasible:
            if nxt & bit and not (nxt & ~(mask | bit)):
                best = min(best, solve(i + 1, nxt))
        return amounts[j] + best

    return solve(0, 0)


def self_test():
    cases = 0
    # Exhaustively enumerate short periodic words; brute-force static subset scores.
    for word in product("abc", repeat=4):
        if max(Counter(word).values()) > 2:
            continue
        seq = [(k, {"a": 1, "b": 2, "c": 3}[k]) for k in word]
        sizes, counts = inventory(seq)
        planner = StaticPlanner(seq, 2)
        for cap in range(7):
            best = max(sum((2 * counts[k] - 1) * sizes[k] for k in subset)
                       for flags in product((False, True), repeat=len(sizes))
                       if sum(sizes[k] for k, f in zip(sizes, flags, strict=True) if f) <= cap
                       for subset in [{k for k, f in zip(sizes, flags, strict=True) if f}])
            pins = planner.solve(cap)
            exact = weight_replay(seq, 2, cap, "exact_static", pins)
            assert exact["weight_external"] == 2 * sum(n for _, n in seq) - best
            lower = offline_oracle(seq, 2, cap)
            for policy in POLICIES:
                selected = (pins if policy == "exact_static" else
                            greedy_pins(sizes, counts, cap) if policy == "frequency_pin" else None)
                result = weight_replay(seq, 2, cap, policy, selected)
                assert lower <= result["weight_external"]
                if policy == "lru":
                    assert result["weight_external"] == replay(seq, 1, 2, cap, 1, 0, "static")["weight_external"]
                if policy == "frequency_pin":
                    assert exact["weight_external"] <= result["weight_external"]
            cases += 1
    return cases


def cached_replayer(seq, steps):
    sizes, counts = inventory(seq)
    planner = StaticPlanner(seq, steps)

    @cache
    def run_weight(capacity, policy):
        pins = (planner.solve(capacity) if policy == "exact_static" else
                greedy_pins(sizes, counts, capacity) if policy == "frequency_pin" else None)
        return weight_replay(seq, steps, capacity, policy, pins)

    return run_weight


def sweep():
    rows = []
    for bits, kv_bits in [(4, 16), (4, 32), (8, 16), (32, 32)]:
        seq = schedule(bits=bits)
        sizes, _ = inventory(seq)
        total = sum(sizes.values())
        base = (total + MIB - 1) // MIB
        per_visit = 2 * 4 * 128 * kv_bits // 8

        run_weight = cached_replayer(seq, 32)

        for end in (128, 512, 2048):
            caps = {base * n // 100 for n in (25, 50, 75, 87, 95)}
            caps.update({base, base + 16, base + 32, base + 64,
                         (total + 24 * end * per_visit + MIB - 1) // MIB})
            prompt = end - 31
            for cap_mib in sorted(caps):
                budget = cap_mib * MIB
                best = {}
                for policy in POLICIES:
                    candidates = []
                    for pins in range(25):
                        capacity = budget - pins * end * per_visit
                        if capacity < 0:
                            continue
                        w = run_weight(capacity, policy)
                        read = (24 - pins) * per_visit * sum(range(prompt, prompt + 32))
                        write = (24 - pins) * per_visit * end
                        candidates.append({"pins": pins, **w, "kv_read_external": read,
                                           "kv_write_external": write,
                                           "total_external": w["weight_external"] + read + write})
                    best[policy] = min(candidates, key=lambda r: (r["total_external"], -r["pins"]))
                assert best["exact_static"]["total_external"] <= best["frequency_pin"]["total_external"]
                if budget >= total + 24 * end * per_visit:
                    assert all(r["total_external"] == total for r in best.values())
                rows.append({"bits": bits, "kv_bits": kv_bits, "context": end, "budget_mib": cap_mib,
                             "weight_unique": total, "best": best})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    receipt = {"schema": "CIM-09-v1", "tiny_cases": self_test(), "rows": sweep()}
    with a.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(receipt, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
