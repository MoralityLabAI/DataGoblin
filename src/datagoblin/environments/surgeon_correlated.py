"""Exact weighted observation planning with correlation-aware pruning and bounded memoization."""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from itertools import product
from random import Random
from time import perf_counter
from typing import NamedTuple


class Claim(NamedTuple):
    recovered: int
    negcost: int
    query: int


HALT = Claim(0, 0, -1)


class Model:
    def __init__(self, n, rules, weights):
        if not 1 <= n <= 10 or len(weights) != 1 << n:
            raise ValueError('invalid width or weights')
        if any(type(w) is not int or w < 0 for w in weights) or not any(weights):
            raise ValueError('weights must be nonnegative integers with positive total')
        self.n = n
        self.weights = tuple(weights)
        self.support = sum(1 << w for w, mass in enumerate(weights) if mass)
        self.axes = tuple(sum(1 << w for w in range(1 << n) if w & (1 << i)) for i in range(n))
        masks = {}
        for action, literals in rules:
            if any(not 1 <= abs(lit) <= n for lit in literals):
                raise ValueError('invalid literal')
            mask = (1 << (1 << n)) - 1
            for lit in literals:
                axis = self.axes[abs(lit) - 1]
                mask &= axis if lit > 0 else ~axis
            masks[action] = masks.get(action, 0) | mask
        self.masks = tuple(sorted(set(masks.values()) - {0}))
        self.relevant = tuple(any((m ^ (m >> (1 << i))) & ~axis for m in self.masks)
                              for i, axis in enumerate(self.axes))
        self.planes = tuple(sum(1 << w for w, mass in enumerate(weights) if mass & (1 << b))
                            for b in range(max(weights).bit_length()))

    def mass(self, s):
        return sum((s & plane).bit_count() << b for b, plane in enumerate(self.planes))

    def branches(self, s):
        for i, axis in enumerate(self.axes):
            lo, hi = s & ~axis, s & axis
            if lo and hi:
                yield i, lo, hi

    def independent(self, s, i, lo, hi):
        """Exact conditional factorization of a bit and the entire remaining assignment."""
        ml, mh = self.mass(lo), self.mass(hi)
        base = (s & ~self.axes[i]) | ((s & self.axes[i]) >> (1 << i))
        while base:
            bit = base & -base
            w = bit.bit_length() - 1
            other = w | (1 << i)
            a = self.weights[w] if lo & bit else 0
            b = self.weights[other] if hi & (1 << other) else 0
            if a * mh != b * ml:
                return False
            base ^= bit
        return True

    def terminal(self, s, h):
        if any(s & m == s for m in self.masks):
            return Claim(self.mass(s), 0, -1)
        if not h or not any(s & m for m in self.masks):
            return HALT
        return None


class Memo:
    def __init__(self, capacity, policy):
        if capacity is not None and capacity < 0:
            raise ValueError('negative capacity')
        if policy not in ('lru', 'depth'):
            raise ValueError('unknown eviction policy')
        self.capacity = capacity
        self.policy = policy
        self.data = OrderedDict()
        self.peak = self.evictions = 0

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if self.capacity == 0:
            return
        self.data[key] = value
        self.data.move_to_end(key)
        if self.capacity is not None and len(self.data) > self.capacity:
            victim = next(iter(self.data)) if self.policy == 'lru' else min(self.data, key=lambda k: k[1])
            del self.data[victim]
            self.evictions += 1
        self.peak = max(self.peak, len(self.data))


class Planner:
    def __init__(self, model, pruning='none', capacity=None, policy='lru'):
        if pruning not in ('none', 'syntactic', 'independent'):
            raise ValueError('unknown pruning rule')
        self.model = model
        self.pruning = pruning
        self.memo = Memo(capacity, policy)
        self.stats = Counter()

    def solve(self, s, h):
        if not s or s & ~self.model.support or h < 0:
            raise ValueError('invalid support or horizon')
        key = s, h
        hit = self.memo.get(key)
        if hit is not None:
            self.stats['hits'] += 1
            return hit
        self.stats['states'] += 1
        best = self.model.terminal(s, h)
        if best is None:
            self.stats['expanded'] += 1
            best = HALT
            mass = self.model.mass(s)
            for i, lo, hi in self.model.branches(s):
                if not self.model.relevant[i] and self.pruning != 'none':
                    if self.pruning == 'syntactic' or self.model.independent(s, i, lo, hi):
                        self.stats['pruned_queries'] += 1
                        continue
                    self.stats['retained_proxies'] += 1
                a, b = self.solve(lo, h - 1), self.solve(hi, h - 1)
                self.stats['backups'] += 1
                candidate = Claim(a.recovered + b.recovered, a.negcost + b.negcost - mass, i)
                if candidate[:2] > best[:2]:
                    best = candidate
        self.memo.put(key, best)
        return best


RULES = (
    ((0, (1, 2)), (1, (3, 4))),
    ((0, (1, -2, 3)), (1, (-1, 4))),
    ((0, (1, 2)), (0, (-1, 3)), (1, (-2, 4))),
)


def fixture(rules, prior):
    n = 8
    weights = []
    for w in range(1 << n):
        bits = tuple((w >> i) & 1 for i in range(n))
        target = tuple(int(any(a == j and all(bits[abs(x) - 1] == int(x > 0) for x in ls)
                               for a, ls in rules)) for j in (0, 1))
        matches = (bits[4] == target[0], bits[5] == target[1])
        if prior == 'uniform':
            weight = 1
        elif prior == 'deterministic':
            weight = int(all(matches)) * (1 + bits[6])
        elif prior == 'noisy':
            weight = (9 if matches[0] else 1) * (7 if matches[1] else 1) * (1 + bits[6])
        else:
            raise ValueError('unknown prior')
        weights.append(weight)
    return Model(n, rules, weights)


def audit(model, roots, answers, oracle):
    losses = cost_losses = witness_errors = 0
    for (s, h), got in zip(roots, answers, strict=True):
        expected = oracle.solve(s, h)
        losses += int(got.recovered != expected.recovered)
        cost_losses += int(got.recovered == expected.recovered and got.negcost != expected.negcost)
        if got.query >= 0:
            edge = next((edge for edge in model.branches(s) if edge[0] == got.query), None)
            if edge is None:
                witness_errors += 1
                continue
            a, b = oracle.solve(edge[1], h - 1), oracle.solve(edge[2], h - 1)
            witness_errors += int(got[:2] != (a.recovered + b.recovered, a.negcost + b.negcost - model.mass(s)))
        elif model.terminal(s, h) is None:
            witness_errors += int(got != HALT)
    return losses, cost_losses, witness_errors


def campaign():
    rows = []
    modes = (('exact', 'none', None, 'lru'), ('syntactic', 'syntactic', None, 'lru'),
             ('independent', 'independent', None, 'lru'), ('lru64', 'independent', 64, 'lru'),
             ('depth64', 'independent', 64, 'depth'), ('lru256', 'independent', 256, 'lru'),
             ('depth256', 'independent', 256, 'depth'))
    for prior in ('uniform', 'deterministic', 'noisy'):
        for family, rules in enumerate(RULES):
            model = fixture(rules, prior)
            supports = (model.support, *(s for _, lo, hi in model.branches(model.support) for s in (lo, hi)))
            roots = list(product(supports, range(1, 4)))
            Random(81 + family).shuffle(roots)
            roots *= 2
            oracle = Planner(model)
            for name, prune, capacity, eviction in modes:
                planner = Planner(model, prune, capacity, eviction)
                start = perf_counter()
                answers = [planner.solve(s, h) for s, h in roots]
                seconds = perf_counter() - start
                losses, cost_losses, witness_errors = audit(model, roots, answers, oracle)
                if name != 'syntactic':
                    assert not (losses or cost_losses or witness_errors)
                rows.append({'prior': prior, 'family': family, 'mode': name, 'roots': len(roots),
                             'recovery_losses': losses, 'cost_losses': cost_losses, 'witness_errors': witness_errors,
                             'peak_entries': planner.memo.peak, 'evictions': planner.memo.evictions,
                             'seconds': seconds, **planner.stats})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
