"""Verified residual-contract transport with an exact planner fallback (CPU only)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from time import perf_counter

N = 6
FULL = (1 << (1 << N)) - 1
MASKS = tuple(sum(1 << w for w in range(1 << N) if w & (1 << i)) for i in range(N))
TRAIN = (
    ((0, (1, 2)), (1, (3, 4))),
    ((0, (1, -2)), (1, (1, 3)), (2, (1, -4))),
    ((0, (1, 2)), (1, (-3, 4)), (2, (5, -6))),
    ((0, (-1, 2, 3)), (1, (4, -5, 6))),
)
TEST = (
    ((0, (1, 2, -3)), (1, (-1, 4)), (2, (2, -4, 5))),
    ((0, (1, 2)), (0, (-1, 3)), (1, (-2, -3, 4))),
    ((0, (1, 2, 3)), (0, (-1, 2, 3)), (1, (-4, 5, 6))),
    ((0, (1, -2, 3)), (1, (-1, 2, 4)), (2, (-3, -4, 5)), (3, (2, -5, 6))),
    ((0, (1, 2, 3)), (1, (-1, 4, 5)), (2, (-2, -4, 6))),
    ((0, (1, 2)), (0, (-1, -2)), (1, (3, 4, -5)), (2, (-3, 6))),
    ((0, (1, -2, 3)), (0, (-1, 2, -3)), (1, (4, 5)), (1, (-4, -5))),
    ((0, (1, 2, 3, 4)), (1, (-1, 2, -3, 5)), (2, (-2, 4, 6)), (3, (-4, -5, -6))),
)


def contract(rules):
    masks = [0] * (1 + max(a for a, _ in rules))
    for a, literals in rules:
        clause = FULL
        for lit in literals:
            m = MASKS[abs(lit) - 1]
            clause &= m if lit > 0 else FULL ^ m
        masks[a] |= clause
    return tuple(masks)


def supports():
    for obs in product((-1, 0, 1), repeat=N):
        s = FULL
        for i, v in enumerate(obs):
            if v != -1:
                s &= MASKS[i] if v else FULL ^ MASKS[i]
        yield s


@cache
def edges(s):
    return tuple((i, s & (FULL ^ m), s & m) for i, m in enumerate(MASKS) if s & m and s & (FULL ^ m))


def terminal(masks, s, h):
    if any(s & m == s for m in masks):
        return s.bit_count(), 0, -1
    if not h or not any(s & m for m in masks):
        return 0, 0, -1
    return None


@cache
def residual(masks, s):
    """Exact residual truth tables in a cheaply ordered coordinate frame.

    Side histograms orient fields and sort axes; equal histograms use local order.
    This can miss isomorphisms. Equality of full tables remains a sufficient witness.
    """
    active = []
    for i, a, b in edges(s):
        sa = tuple(sorted((a & m).bit_count() for m in masks))
        sb = tuple(sorted((b & m).bit_count() for m in masks))
        active.append((min(sa, sb), max(sa, sb), i, int(sa > sb)))
    if not s or s.bit_count() != 1 << len(active):
        raise ValueError("transport requires a nonempty cube support")
    active.sort()
    frame = tuple((i, flip) for _, _, i, flip in active)
    reduced = [0] * len(masks)
    for world in range(1 << N):
        if not s & (1 << world):
            continue
        local = sum((((world >> i) & 1) ^ flip) << j for j, (i, flip) in enumerate(frame))
        for a, mask in enumerate(masks):
            if mask & (1 << world):
                reduced[a] |= 1 << local
    key = (len(frame), tuple(sorted(set(reduced))))
    coarse = (len(frame), tuple(sorted({m.bit_count() for m in reduced})),
              tuple((a, b) for a, b, _, _ in active))
    return key, frame, coarse


class Exact:
    def __init__(self, masks, library=None, mode="cold"):
        self.masks = masks
        self.library = library
        self.mode = mode
        self.stats = Counter()
        self.memo = {}

    def solve(self, s, h):
        if not 0 < s <= FULL or not 0 <= h <= N:
            raise ValueError("invalid support or horizon")
        k = (s, h)
        if k in self.memo:
            return self.memo[k]
        self.stats["states"] += 1
        result = terminal(self.masks, s, h)
        if result is None and self.library is not None and s.bit_count() == 1 << len(edges(s)):
            self.stats["lookups"] += 1
            key, frame, coarse = residual(self.masks, s)
            if self.mode == "hash":
                candidates = (key,) if (key, h) in self.library.values else ()
            else:
                candidates = self.library.rank.get((coarse, h), ())[:int(self.mode)]
            for candidate in candidates:
                self.stats["checks"] += 1
                if candidate != key:
                    self.stats["rejects"] += 1
                    continue
                a, b, j = self.library.values[candidate, h]
                result = (a, b, frame[j][0] if j >= 0 else -1)
                self.stats["hits"] += 1
                break
        if result is None:
            self.stats["expanded"] += 1
            n = s.bit_count()
            result = (0, 0, -1)
            for i, left, right in edges(s):
                a, b, _ = self.solve(left, h - 1)
                c, d, _ = self.solve(right, h - 1)
                self.stats["edge_backups"] += 1
                v = (a + c, b + d - n, i)
                if v[:2] > result[:2]:
                    result = v
        self.memo[k] = result
        return result


class Library:
    def __init__(self, rules):
        self.values = {}
        counts = defaultdict(Counter)
        self.offline = Counter()
        for rule in rules:
            masks = contract(rule)
            planner = Exact(masks)
            for s in supports():
                key, frame, coarse = residual(masks, s)
                for h in range(1, N + 1):
                    if terminal(masks, s, h) is not None:
                        continue
                    a, b, i = planner.solve(s, h)
                    j = next((j for j, (field, _) in enumerate(frame) if i == field), -1)
                    k = (key, h)
                    if k in self.values:
                        assert self.values[k][:2] == (a, b)
                    else:
                        self.values[k] = (a, b, j)
                    counts[coarse, h][key] += 1
            self.offline.update(planner.stats)
        self.rank = {key: tuple(c for c, _ in v.most_common()) for key, v in counts.items()}


def rename(rules):
    # Unseen coordinate/polarity variants, not independent structural holdout.
    perm = (6, 4, 2, 5, 1, 3)
    return tuple((a, tuple((1 if lit > 0 else -1) * perm[abs(lit) - 1] * (-1 if abs(lit) % 2 else 1)
                          for lit in ls)) for a, ls in rules)


def campaign():
    start = perf_counter()
    lib = Library(TRAIN)
    offline_s = perf_counter() - start
    result = []
    roots = tuple((s, h) for s in supports() if s.bit_count() >= 32 for h in range(1, N + 1))
    for cohort, rules in (("structural", TEST), ("renamed", tuple(rename(r) for r in TRAIN))):
        totals = {}
        oracles = {}
        for mode in ("cold", "1", "4", "hash"):
            # Each policy begins with a fresh residual cache and exact-planning memo.
            residual.cache_clear()
            edges.cache_clear()
            totals[mode] = Counter()
            receipts = []
            start_mode = perf_counter()
            for rule in rules:
                masks = contract(rule)
                planner = Exact(masks, None if mode == "cold" else lib, mode)
                answers = tuple(planner.solve(s, h) for s, h in roots)
                totals[mode].update(planner.stats)
                receipts.append((masks, planner, answers))
                if mode == "cold":
                    oracles[masks] = (planner, answers)
            wall_s = perf_counter() - start_mode
            # Compare values and verify the local query witness independently of timed counters.
            for masks, _, answers in receipts:
                oracle, expected = oracles[masks]
                for (s, h), (a, b, i), target in zip(roots, answers, expected, strict=True):
                    assert (a, b) == target[:2], (cohort, mode, s, h)
                    if i >= 0:
                        edge = next(e for e in edges(s) if e[0] == i)
                        x, y, _ = oracle.solve(edge[1], h - 1)
                        u, v, _ = oracle.solve(edge[2], h - 1)
                        assert (x + u, y + v - s.bit_count()) == (a, b)
                    elif terminal(masks, s, h) is None:
                        assert (a, b) == (0, 0)
            totals[mode]["wall_s"] = wall_s
        result.append({"cohort": cohort, "roots": len(roots) * len(rules),
                       "modes": {m: dict(v) for m, v in totals.items()}})
    return {"templates": len(lib.values), "feature_buckets": len(lib.rank), "offline": dict(lib.offline),
            "offline_s": offline_s, "results": result}


if __name__ == "__main__":
    print(json.dumps(campaign(), indent=2))
