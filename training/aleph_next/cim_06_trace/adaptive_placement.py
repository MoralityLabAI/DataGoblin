"""CIM-10: causal weight placement with changing sessions and KV reservations."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, OrderedDict, deque
from functools import cache
from itertools import product
from pathlib import Path

from residency import MIB, WORD, schedule

POLICIES = ("lru", "frozen", "current", "rolling", "sticky", "hindsight")
REGIMES = ("stationary", "interleaved", "mixed")
WINDOW = 8


def requests(bank, depth, bits=4):
    seq = schedule(bits=bits)
    blocks = {physical: seq[1 + 9 * i:1 + 9 * (i + 1)] for i, physical in enumerate(WORD)}
    if type(depth) is not int or depth < 1:
        raise ValueError("positive session depth required")
    word = [0, *([*range(1, 11)] * depth), 11, 12, 13]
    return [(f"{bank}:{key}", size) for key, size in
            [seq[0], *(v for p in word for v in blocks[p]), *seq[-2:]]]


def workload(regime, seed):
    """Depth is fixed inside each session; no retroactive KV backfill assumed."""
    if regime not in REGIMES:
        raise ValueError("unknown regime")
    rng = random.Random(seed)
    events = []
    active = {}
    waves = 1 if regime == "stationary" else 3
    for wave in range(waves):
        specs = []
        count = 1 if regime == "stationary" else 2
        for i in range(count):
            bank = "A" if regime != "mixed" or wave == 0 else "B"
            if regime == "mixed" and wave == 2:
                bank = ("A", "B")[i]
            depth = 2 if regime == "stationary" else rng.choice((1, 2, 4))
            prompt = 256 if regime == "stationary" else rng.choice((128, 512, 1024))
            steps = 32 if regime == "stationary" else rng.choice((8, 12, 16))
            specs.append((f"{wave}:{i}", bank, depth, prompt, steps))
        for tick in range(max(s[-1] for s in specs)):
            for session, bank, depth, prompt, steps in specs:
                if tick >= steps:
                    continue
                # Compact BF16 K/V for each logical visit, 2048 B per context position.
                per_pos = (4 + 10 * depth) * 2048
                length = prompt + tick
                active[session] = length * per_pos
                events.append({"session": session, "bank": bank, "depth": depth,
                               "prefix": length, "append": prompt if tick == 0 else 1,
                               "kv_live": sum(active.values()), "kv_read": length * per_pos,
                               "kv_write": (prompt if tick == 0 else 1) * per_pos})
                if tick + 1 == steps:
                    del active[session]
    assert not active
    return events


def counts_for(events):
    counts = Counter()
    for e in events:
        counts.update(k for k, _ in requests(e["bank"], e["depth"]))
    return counts


def choose_pins(sizes, scores, capacity, resident=(), bonus=0):
    """Density equals predicted avoided requests per byte; deterministic greedy packing."""
    selected = set()
    for key in sorted(scores, key=lambda k: (-scores[k] - bonus * (k in resident), -sizes[k], k)):
        if scores[key] <= 0 and key not in resident:
            continue
        if sizes[key] <= capacity:
            selected.add(key)
            capacity -= sizes[key]
    return selected


def replay_trace(steps, budget, policy, calibration, sizes, kv_mode="resident"):
    """Only demand loads; discarded immutable weights need no writeback.

    A step discloses current schedule/capacity, not future requests. Hindsight is
    an explicitly noncausal diagnostic. KV is either fully resident or streamed.
    """
    if policy not in POLICIES or kv_mode not in ("resident", "stream") or budget < 0:
        raise ValueError("invalid policy/budget")
    resident = OrderedDict()
    history = deque(maxlen=WINDOW)
    seen = set()
    occupied = 0
    rows = []
    future = Counter(k for s in steps for k, _ in s["requests"]) if policy == "hindsight" else None
    for s in steps:
        kv = s["kv_live"] if kv_mode == "resident" else 0
        cap = budget - kv
        if cap < 0:
            raise ValueError("KV exceeds resident pool")
        evicted = 0
        current = Counter(k for k, _ in s["requests"])
        pins = None
        if policy != "lru":
            if policy == "frozen":
                score = calibration
            elif policy == "hindsight":
                score = future
            elif policy == "current":
                score = current
            else:
                score = current.copy()
                for old in history:
                    score.update(old)
            pins = choose_pins(sizes, score, cap, resident, 2 if policy == "sticky" else 0)
            for key in list(resident):
                if key not in pins:
                    n = resident.pop(key)
                    occupied -= n
                    evicted += n
        while occupied > cap:
            _, n = resident.popitem(last=False)
            evicted += n
            occupied -= n
        misses = reloads = cold = 0
        peak = occupied
        for key, size in s["requests"]:
            if sizes[key] != size:
                raise ValueError("weight identity changed")
            if key in resident:
                resident.move_to_end(key)
                continue
            misses += size
            if key in seen:
                reloads += size
            else:
                seen.add(key)
                cold += size
            if size > cap or (pins is not None and key not in pins):
                continue
            while occupied + size > cap:
                _, n = resident.popitem(last=False)
                occupied -= n
                evicted += n
            resident[key] = size
            occupied += size
            peak = max(peak, occupied)
        assert occupied <= cap and misses == cold + reloads
        kv_external = s["kv_read"] + s["kv_write"] if kv_mode == "stream" else 0
        rows.append([misses, cold, reloads, evicted, kv_external, max(peak, occupied) + kv])
        history.append(current)
    assert sum(r[1] for r in rows) == sum(sizes[k] for k in seen)
    return rows


def compile_events(events):
    return [dict(e, requests=requests(e["bank"], e["depth"])) for e in events]


def summarise(rows):
    total = [sum(r[i] for r in rows) for i in range(5)]
    return {"weight": total[0], "cold": total[1], "reload": total[2], "discard": total[3],
            "kv": total[4], "external": total[0] + total[4], "peak": max(r[5] for r in rows)}


def tiny_oracle(seq, sizes, capacity):
    """Independent exhaustive immutable subset oracle; no speculative loads."""
    keys = tuple(sizes)
    masks = [m for m in range(1 << len(keys))
             if sum(sizes[k] for i, k in enumerate(keys) if m & (1 << i)) <= capacity]

    @cache
    def best(t, mask):
        if t == len(seq):
            return 0
        key = seq[t]
        bit = 1 << keys.index(key)
        allowed = mask | bit
        miss = 0 if mask & bit else sizes[key]
        return miss + min(best(t + 1, m) for m in masks if not m & ~allowed)

    return best(0, 0)


def self_test():
    sizes = {"a": 1, "b": 2, "c": 3}
    checks = 0
    for word in product(sizes, repeat=4):
        for cap in range(7):
            steps = [{"requests": [(k, sizes[k])], "kv_live": 0, "kv_read": 0, "kv_write": 0}
                     for k in word]
            lower = tiny_oracle(word, sizes, cap)
            for policy in POLICIES:
                rows = replay_trace(steps, cap, policy, Counter(a=1, b=2, c=3), sizes)
                assert sum(r[0] for r in rows) >= lower
                assert all(r[5] <= cap for r in rows)
                if policy != "hindsight":
                    prefix = replay_trace(steps[:2], cap, policy, Counter(a=1, b=2, c=3), sizes)
                    assert rows[:2] == prefix
            checks += 1
    assert requests("A", 2) == [(f"A:{k}", n) for k, n in schedule(bits=4)]
    for regime in REGIMES:
        events = workload(regime, 101)
        assert events == workload(regime, 101)
        for session in {e["session"] for e in events}:
            active = [e for e in events if e["session"] == session]
            assert len({e["depth"] for e in active}) == 1
            assert len({e["bank"] for e in active}) == 1
    return checks + 4


def sweep():
    rows = []
    sizes = dict([*requests("A", 2), *requests("B", 2)])
    for regime in REGIMES:
        calibration = counts_for([*workload(regime, 7), *workload(regime, 19)])
        for seed in (101, 202, 303):
            events = compile_events(workload(regime, seed))
            for cap_mib in (256, 384, 512, 768, 1024):
                for kv_mode in ("resident", "stream"):
                    out = {}
                    for policy in POLICIES:
                        ledger = replay_trace(events, cap_mib * MIB, policy, calibration, sizes, kv_mode)
                        out[policy] = summarise(ledger)
                    rows.append({"regime": regime, "seed": seed, "budget_mib": cap_mib,
                                 "kv_mode": kv_mode, "events": len(events),
                                 "peak_kv": max(e["kv_live"] for e in events), "policies": out})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    receipt = {"schema": "CIM-10-v1", "checks": self_test(), "rows": sweep()}
    with a.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(receipt, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
