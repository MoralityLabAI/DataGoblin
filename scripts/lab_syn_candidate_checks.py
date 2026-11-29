"""Independent finite checks for the LAB-SYN-01 research shortlist."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import chain, combinations, product


def dot(row, x):
    return (row & x).bit_count() % 2


def rank(rows):
    pivots = {}
    for row in rows:
        while row:
            pivot = row.bit_length()
            if pivot not in pivots:
                pivots[pivot] = row
                break
            row ^= pivots[pivot]
    return len(pivots)


def subsets(items):
    return chain.from_iterable(combinations(items, n) for n in range(len(items) + 1))


def fiber_capacities():
    states = range(8)

    def sufficient(encoder, obs, targets):
        seen = {}
        for x in states:
            y = dot(obs, x)
            key = y, tuple(dot(row, x) for row in encoder)
            target = dot(targets[y], x)
            if seen.setdefault(key, target) != target:
                return False
        return True

    cases = 0
    strict_savings = 0
    for obs, t0, t1 in product(range(8), repeat=3):
        targets = (t0, t1)
        fibers = defaultdict(set)
        for x in states:
            y = dot(obs, x)
            fibers[y].add(dot(targets[y], x))
        observation_aware = (max(map(len, fibers.values())) - 1).bit_length()
        predicted_aware = max(rank((obs, targets[y])) - rank((obs,)) for y in fibers)
        predicted_fixed = rank([obs, *(targets[y] for y in fibers)]) - rank((obs,))

        fixed = next(len(rows) for rows in subsets(tuple(range(1, 8))) if sufficient(rows, obs, targets))
        assert (observation_aware, fixed) == (predicted_aware, predicted_fixed)
        if (obs, t0, t1) == (1, 2, 4):
            assert (observation_aware, fixed) == (1, 2)
        cases += 1
        strict_savings += observation_aware < fixed
    return cases, strict_savings


def selector_example():
    worlds = tuple(product(range(2), repeat=3))
    costs = (F(1, 10), F(1, 5), F(1, 5))
    outcomes = tuple(w[1 + w[0]] for w in worlds)

    def split(indices, query):
        parts = defaultdict(list)
        for i in indices:
            parts[worlds[i][query]].append(i)
        return tuple(tuple(part) for part in parts.values())

    def stop(indices):
        return F(max(Counter(outcomes[i] for i in indices).values()), len(indices))

    @lru_cache(None)
    def optimal(indices, available):
        return max([stop(indices), *(probe(indices, available, q) for q in available)])

    def probe(indices, available, q):
        return -costs[q] + sum(F(len(part), len(indices)) * optimal(part, tuple(k for k in available if k != q))
                               for part in split(indices, q))

    initial = tuple(range(len(worlds)))
    queries = tuple(range(len(costs)))
    success = {}
    fixed = {}
    for selected in subsets(queries):
        cells = [initial]
        for query in selected:
            cells = [part for cell in cells for part in split(cell, query)]
        success[selected] = sum(F(len(cell), len(initial)) * stop(cell) for cell in cells)
        fixed[selected] = success[selected] - sum(costs[q] for q in selected)

    first_probe = [probe(initial, queries, q) for q in queries]
    assert first_probe == [F(7, 10), F(3, 5), F(3, 5)]
    assert optimal(initial, queries) == F(7, 10)
    assert max(fixed.values()) == F(11, 20)
    assert success[(0,)] - success[()] == 0
    assert success[(0, 1, 2)] - success[(1, 2)] == F(1, 4)
    return first_probe, max(fixed.values())


if __name__ == "__main__":
    print("conditional memory and fixed linear encoder cases, strict savings:", fiber_capacities())
    probes, fixed = selector_example()
    print("adaptive first Z/first X0/first X1:", [str(v) for v in probes])
    print("best fixed query subset:", fixed)
