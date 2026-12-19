"""DG-SURGEON-09/10/11: bit-parallel exact planning with irrelevant-axis elimination."""
from __future__ import annotations

import json
from collections import Counter
from functools import cache
from random import Random
from time import perf_counter


@cache
def full(n):
    return (1 << (1 << n)) - 1


@cache
def low(n, i):
    return full(n) // ((1 << (1 << i)) + 1)


@cache
def cofactor(n, m, i, value):
    """Select a coordinate and pack the surviving rows using block shifts."""
    stride = 1 << i
    x = (m >> (stride if value else 0)) & low(n, i)
    for j in range(i + 1, n):
        x = (x | (x >> (1 << (j - 1)))) & low(n, j)
    return x


def scalar_cofactor(n, m, i, value):
    """Independent slow reference for differential tests."""
    out = 0
    for w in range(1 << (n - 1)):
        original = (w & ((1 << i) - 1)) | (value << i) | ((w >> i) << (i + 1))
        out |= ((m >> original) & 1) << w
    return out


def normalize(masks):
    return tuple(sorted(set(masks) - {0}))


def build(n, rules):
    masks = {}
    for action, literals in rules:
        mask = full(n)
        for lit in literals:
            i = abs(lit) - 1
            mask &= (full(n) ^ low(n, i)) if lit > 0 else low(n, i)
        masks[action] = masks.get(action, 0) | mask
    return normalize(masks.values())


def split(n, masks, i, value):
    return normalize(cofactor(n, m, i, value) for m in masks)


def irrelevant(n, masks, i):
    return all(not ((m ^ (m >> (1 << i))) & low(n, i)) for m in masks)


def reduce_axes(n, masks):
    """Return residual cube and local coordinates, preserving action existence."""
    live = list(range(n))
    for i in range(n - 1, -1, -1):
        if irrelevant(len(live), masks, i):
            masks = split(len(live), masks, i, 0)
            live.pop(i)
    return tuple(live), masks


class Planner:
    def __init__(self, prune):
        self.prune = prune
        self.memo = {}
        self.stats = Counter()

    def solve(self, n, masks, h):
        """Return recovered-world count, negative summed queries, local query index."""
        h = min(h, n)
        key = n, masks, h
        if key in self.memo:
            return self.memo[key]
        self.stats['states'] += 1
        count = 1 << n
        if full(n) in masks:
            result = count, 0, -1
        elif not masks or not h:
            result = 0, 0, -1
        else:
            live, reduced = reduce_axes(n, masks) if self.prune else (tuple(range(n)), masks)
            if len(live) < n:
                self.stats['removed_axes'] += n - len(live)
                self.stats['reduced_states'] += 1
                a, b, i = self.solve(len(live), reduced, h)
                scale = 1 << (n - len(live))
                result = a * scale, b * scale, live[i] if i >= 0 else -1
            else:
                self.stats['expanded'] += 1
                result = 0, 0, -1
                for i in range(n):
                    a, b, _ = self.solve(n - 1, split(n, masks, i, 0), h - 1)
                    c, d, _ = self.solve(n - 1, split(n, masks, i, 1), h - 1)
                    self.stats['backups'] += 1
                    candidate = a + c, b + d - count, i
                    if candidate[:2] > result[:2]:
                        result = candidate
        self.memo[key] = result
        return result


CORE = (
    ((0, (1, 2)), (1, (3, -4))),
    ((0, (1, -2, 3)), (0, (-1, 2, -3)), (1, (4, 5)), (2, (-4, 6))),
    ((0, (1, 2, 3)), (1, (-1, 4, 5)), (2, (-2, -4, 6))),
)


def embed(n, rules):
    # Fixed dispersed coordinates; the remaining fields have no effect on any action.
    coords = (*range(1, n + 1, 2), *range(2, n + 1, 2))
    return tuple((a, tuple((1 if lit > 0 else -1) * coords[abs(lit) - 1] for lit in ls))
                 for a, ls in rules)


def dense(n):
    # Every coordinate matters. Overlapping triples make this a separate control.
    return tuple((i // 2, (i + 1, -((i + 1) % n + 1), (i + 2) % n + 1)) for i in range(0, n, 2))


def benchmark():
    rows = []
    for n, h, cohort in ((8, 4, 'sparse'), (10, 4, 'sparse'), (12, 4, 'sparse'),
                         (16, 6, 'sparse'), (8, 4, 'dense'), (10, 3, 'dense')):
        rulesets = tuple(embed(n, r) for r in CORE) if cohort == 'sparse' else (dense(n),)
        answers = {}
        for prune in (False, True):
            if n == 16 and not prune:
                continue  # Bound the costly baseline; verify through the embedded core instead.
            cofactor.cache_clear()
            low.cache_clear()
            planner = Planner(prune)
            start = perf_counter()
            results = []
            for rules in rulesets:
                masks = build(n, rules)
                for budget in range(1, h + 1):
                    results.append(planner.solve(n, masks, budget))
            elapsed = perf_counter() - start
            answers[prune] = results
            rows.append({'width': n, 'budget': h, 'cohort': cohort, 'pruned': prune,
                         'roots': len(results), **planner.stats, 'cofactor_misses': cofactor.cache_info().misses,
                         'seconds': elapsed})
        if False in answers:
            assert [r[:2] for r in answers[False]] == [r[:2] for r in answers[True]]
            witness = Planner(False)
            index = 0
            for rules in rulesets:
                masks = build(n, rules)
                for budget in range(1, h + 1):
                    a, b, i = answers[True][index]
                    if i >= 0:
                        x, y, _ = witness.solve(n - 1, split(n, masks, i, 0), budget - 1)
                        u, v, _ = witness.solve(n - 1, split(n, masks, i, 1), budget - 1)
                        assert (a, b) == (x + u, y + v - (1 << n))
                    index += 1
        if cohort == 'sparse':
            oracle = Planner(False)
            index = 0
            for rules in CORE:
                k = max(abs(lit) for _, ls in rules for lit in ls)
                for budget in range(1, h + 1):
                    a, b, _ = oracle.solve(k, build(k, rules), budget)
                    recovered, cost, field = answers[True][index]
                    assert (recovered, cost) == (a << (n - k), b << (n - k))
                    if field >= 0:
                        live, reduced = reduce_axes(n, build(n, embed(n, rules)))
                        j = live.index(field)
                        q = len(live)
                        x, y, _ = oracle.solve(q - 1, split(q, reduced, j, 0), budget - 1)
                        u, v, _ = oracle.solve(q - 1, split(q, reduced, j, 1), budget - 1)
                        scale = 1 << (n - q)
                        assert (recovered, cost) == ((x + u) * scale, (y + v - (1 << q)) * scale)
                    index += 1
    return rows


def differential():
    rng = Random(83)
    count = 0
    for n in range(1, 9):
        for _ in range(64):
            m = rng.getrandbits(1 << n)
            for i in range(n):
                for value in (0, 1):
                    assert cofactor(n, m, i, value) == scalar_cofactor(n, m, i, value)
                    count += 1
    return count


def extraction_benchmark():
    rng = Random(107)
    rows = []
    for n in (8, 12, 16):
        inputs = [(n, rng.getrandbits(1 << n), i, i % 2) for i in range(n)]
        cofactor.cache_clear()
        low.cache_clear()
        start = perf_counter()
        actual = [cofactor(*args) for args in inputs]
        fast = perf_counter() - start
        start = perf_counter()
        expected = [scalar_cofactor(*args) for args in inputs]
        slow = perf_counter() - start
        assert actual == expected
        rows.append({'width': n, 'checks': len(inputs), 'parallel_s': fast, 'scalar_s': slow})
    return rows


if __name__ == '__main__':
    print(json.dumps({'cofactor_checks': differential(), 'extraction': extraction_benchmark(),
                      'rows': benchmark()}, indent=2))
