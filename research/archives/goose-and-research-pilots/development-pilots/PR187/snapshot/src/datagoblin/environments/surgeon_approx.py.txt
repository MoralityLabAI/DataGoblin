"""Finite weighted recovery: bucket eviction and support-preserving TV bounds."""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from fractions import Fraction
from random import Random
from time import perf_counter


class Memo:
    """Bound completed entries; bucket mode is depth priority with LRU ties."""

    def __init__(self, capacity, mode, max_h):
        if capacity < 0 or mode not in ('scan', 'bucket', 'lru') or max_h < 0:
            raise ValueError('invalid memo configuration')
        self.capacity = capacity
        self.mode = mode
        self.data = OrderedDict()
        self.buckets = [OrderedDict() for _ in range(max_h + 1)]
        self.occupied = self.size = self.peak = self.evictions = 0

    def get(self, key):
        table = self.buckets[key[1]] if self.mode == 'bucket' else self.data
        if key not in table:
            return None
        table.move_to_end(key)
        return table[key]

    def put(self, key, value):
        if not self.capacity:
            return
        h = key[1]
        table = self.buckets[h] if self.mode == 'bucket' else self.data
        self.size += int(key not in table)
        table[key] = value
        table.move_to_end(key)
        if self.mode == 'bucket':
            self.occupied |= 1 << h
        if self.size > self.capacity:
            if self.mode == 'bucket':
                i = (self.occupied & -self.occupied).bit_length() - 1
                self.buckets[i].popitem(last=False)
                if not self.buckets[i]:
                    self.occupied ^= 1 << i
            elif self.mode == 'scan':
                del self.data[min(self.data, key=lambda k: k[1])]
            else:
                self.data.popitem(last=False)
            self.size -= 1
            self.evictions += 1
        self.peak = max(self.peak, self.size)


class Problem:
    def __init__(self, n, masks, weights):
        if not 0 <= n <= 10 or len(weights) != 1 << n:
            raise ValueError('invalid width')
        if any(type(w) is not int or w < 0 for w in weights) or not any(weights):
            raise ValueError('invalid masses')
        self.n = n
        self.weights = tuple(weights)
        self.support = sum(1 << i for i, w in enumerate(weights) if w)
        self.full = (1 << (1 << n)) - 1
        self.masks = tuple(sorted(set(masks) - {0}))
        if any(m < 0 or m > self.full for m in self.masks):
            raise ValueError('invalid predicate mask')
        self.axes = tuple(sum(1 << w for w in range(1 << n) if w & (1 << i)) for i in range(n))
        self.planes = tuple(sum(1 << w for w, m in enumerate(weights) if m & (1 << b))
                            for b in range(max(weights).bit_length()))

    def mass(self, s):
        return sum((s & plane).bit_count() << b for b, plane in enumerate(self.planes))

    def terminal(self, s, h):
        if any(s & m == s for m in self.masks):
            return self.mass(s), 0, -1
        if not h or not any(s & m for m in self.masks):
            return 0, 0, -1
        return None

    def irrelevant(self, drop):
        return all(not ((m ^ (m >> (1 << i))) & ~self.axes[i])
                   for m in self.masks for i in drop)


class Planner:
    def __init__(self, problem, drop=(), capacity=100000, mode='bucket', penalty=Fraction(0)):
        if penalty < 0 or any(type(i) is not int or not 0 <= i < problem.n for i in drop):
            raise ValueError('invalid penalty or dropped axes')
        self.p = problem
        self.drop = frozenset(drop)
        self.memo = Memo(capacity, mode, problem.n)
        self.penalty = penalty
        self.stats = Counter()

    def score(self, v):
        return v[0] + self.penalty * v[1], v[0], v[1]

    def solve(self, s, h):
        if not s or s & ~self.p.support or not 0 <= h <= self.p.n:
            raise ValueError('invalid support or budget')
        key = s, h
        hit = self.memo.get(key)
        if hit is not None:
            self.stats['hits'] += 1
            return hit
        self.stats['states'] += 1
        best = self.p.terminal(s, h)
        if best is None:
            best = (0, 0, -1)
            mass = self.p.mass(s)
            for i, axis in enumerate(self.p.axes):
                lo, hi = s & ~axis, s & axis
                if i in self.drop or not lo or not hi:
                    continue
                a, b = self.solve(lo, h - 1), self.solve(hi, h - 1)
                candidate = a[0] + b[0], a[1] + b[1] - mass, i
                self.stats['backups'] += 1
                if self.score(candidate) > self.score(best):
                    best = candidate
        self.memo.put(key, best)
        return best


def marginalize(p, drop):
    """Exact smaller problem for policies restricted to querying retained fields."""
    if any(type(i) is not int or not 0 <= i < p.n for i in drop) or not p.irrelevant(drop):
        raise ValueError('invalid or predicate-relevant dropped axes')
    live = tuple(i for i in range(p.n) if i not in drop)
    weights = [0] * (1 << len(live))
    masks = [0] * len(p.masks)
    for w, mass in enumerate(p.weights):
        j = sum(((w >> i) & 1) << k for k, i in enumerate(live))
        weights[j] += mass
        for k, mask in enumerate(p.masks):
            if mask & (1 << w):
                masks[k] |= 1 << j
    return Problem(len(live), masks, tuple(weights)), live


def product_prior(p, drop):
    """Return P(X)P(Y) as integer weights, only if support is unchanged."""
    if any(type(i) is not int or not 0 <= i < p.n for i in drop) or not p.irrelevant(drop):
        raise ValueError('invalid or predicate-relevant dropped axes')
    xmask = sum(1 << i for i in set(drop))
    xs, ys = Counter(), Counter()
    for w, mass in enumerate(p.weights):
        xs[w & xmask] += mass
        ys[w & ~xmask] += mass
    q = Problem(p.n, p.masks, tuple(xs[w & xmask] * ys[w & ~xmask] for w in range(1 << p.n)))
    if q.support != p.support:
        raise ValueError('product changes certification support')
    pm, qm = p.mass(p.support), q.mass(q.support)
    difference = sum(abs(a * qm - b * pm) for a, b in zip(p.weights, q.weights, strict=True))
    tv = Fraction(difference, 2 * pm * qm)
    return q, tv


def normalized(p, claim, penalty):
    return (claim[0] + penalty * claim[1]) / Fraction(p.mass(p.support))


def bound_audit(p, drop, h, penalty):
    q, tv = product_prior(p, drop)
    opt = Planner(p, penalty=penalty).solve(p.support, h)
    reduced = Planner(p, drop, penalty=penalty).solve(p.support, h)
    marginal, live = marginalize(p, drop)
    projected = Planner(marginal, penalty=penalty).solve(marginal.support, min(h, marginal.n))
    assert projected[:2] == reduced[:2]
    assert projected[2] == -1 or live[projected[2]] == reduced[2]
    qo = Planner(q, penalty=penalty).solve(q.support, h)
    qr = Planner(q, drop, penalty=penalty).solve(q.support, h)
    assert normalized(q, qo, penalty) == normalized(q, qr, penalty)
    regret = normalized(p, opt, penalty) - normalized(p, reduced, penalty)
    assert normalized(p, reduced, penalty) == normalized(q, qr, penalty)
    bound = tv * (1 + penalty * h)
    assert 0 <= regret <= bound
    return tv, regret, bound


def fixture(n, strength, seed=0):
    rng = Random(seed)
    masks = tuple(sum(1 << w for w in range(1 << n) if w & pair == pair)
                  for pair in (3, 12))
    # A noisy proxy for each predicate; remaining axes are independent.
    weights = []
    for w in range(1 << n):
        a = bool(masks[0] & (1 << w)) == bool(w & 16)
        b = bool(masks[1] & (1 << w)) == bool(w & 32)
        weights.append((strength if a else 1) * (strength if b else 1) * (1 + (w >> 6 & 1)))
    # Flip the first proxy polarity deterministically by seed.
    if rng.randrange(2):
        weights = [weights[w ^ 16] for w in range(1 << n)]
    return Problem(n, masks, weights)


def campaign():
    rows = []
    for strength in (1, 2, 4, 8):
        p = fixture(7, strength)
        for h in (1, 2, 3):
            for penalty in (Fraction(0), Fraction(1, 20)):
                tv, regret, bound = bound_audit(p, (4, 5, 6), h, penalty)
                rows.append({'strength': strength, 'budget': h, 'penalty': str(penalty),
                             'tv': float(tv), 'regret': float(regret), 'bound': float(bound)})
    p = fixture(8, 4)
    roots = [p.support, *(p.support & a for a in p.axes), *(p.support & ~a for a in p.axes)]
    work = [(s, h) for s in roots for h in (1, 2, 3)]
    Random(81).shuffle(work)
    work *= 2
    cache_rows = []
    for cap in (64, 256):
        reference = None
        for mode in ('scan', 'bucket', 'lru'):
            planner = Planner(p, (7,), cap, mode)
            start = perf_counter()
            answers = [planner.solve(s, h) for s, h in work]
            elapsed = perf_counter() - start
            if reference is None:
                reference = answers
            assert answers == reference
            cache_rows.append({'capacity': cap, 'mode': mode, 'seconds': elapsed,
                               'roots': len(work), 'peak': planner.memo.peak,
                               'evictions': planner.memo.evictions, **planner.stats})
    start = perf_counter()
    marginal, live = marginalize(p, (4, 5, 6, 7))
    projection_s = perf_counter() - start
    comparison = []
    for problem, dropped in ((p, (4, 5, 6, 7)), (marginal, ())):
        planner = Planner(problem, dropped)
        start = perf_counter()
        answers = [planner.solve(problem.support, h) for h in (1, 2, 3, 4)]
        seconds = perf_counter() - start
        comparison.append({'width': problem.n, 'seconds': seconds, 'answers': answers, **planner.stats})
    assert [v[:2] for v in comparison[0]['answers']] == [v[:2] for v in comparison[1]['answers']]
    return {'bounds': rows, 'cache': cache_rows, 'projection_s': projection_s,
            'retained_fields': live, 'projection': comparison}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
