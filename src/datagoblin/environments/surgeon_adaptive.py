"""Support-preserving adaptive regret certificates and indexed learned eviction."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from random import Random
from time import perf_counter

from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_connected as sc


@dataclass(frozen=True)
class Policy:
    query: int = -1
    recover: bool = False
    children: tuple[Policy, ...] = ()


@dataclass(frozen=True)
class Interval:
    claim: tuple[int, int, int]
    upper: Fraction
    policy: Policy


def tv_certificate(p, s, drop):
    """Conditional product certificate; None means a changed support."""
    if (not s or s & ~p.support or any(type(i) is not int or not 0 <= i < p.n for i in drop)
            or not p.irrelevant(drop)):
        raise ValueError('invalid support or predicate-relevant drop')
    mask = sum(1 << i for i in set(drop))
    xs, ys = Counter(), Counter()
    weights = tuple(w if s & (1 << i) else 0 for i, w in enumerate(p.weights))
    total = sum(weights)
    for i, w in enumerate(weights):
        xs[i & mask] += w
        ys[i & ~mask] += w
    delta = 0
    for i, w in enumerate(weights):
        q = xs[i & mask] * ys[i & ~mask]
        if bool(q) != bool(w):
            return None
        delta += abs(w * total - q)
    return Fraction(delta, 2 * total * total)


class Adaptive:
    def __init__(self, p, epsilon, penalty=Fraction(1, 20)):
        if not 0 <= epsilon <= 1 or penalty < 0:
            raise ValueError('invalid tolerance or penalty')
        self.p, self.epsilon, self.penalty = p, Fraction(epsilon), Fraction(penalty)
        self.irrelevant = tuple(i for i in range(p.n) if p.irrelevant((i,)))
        self.memo, self.certificates = {}, {}
        self.stats = Counter()

    def score(self, claim):
        return claim[0] + self.penalty * claim[1]

    def project(self, s, h):
        p = self.p
        eligible = tuple(i for i in self.irrelevant if s & p.axes[i] and s & ~p.axes[i])
        for size in range(len(eligible), 0, -1):
            for drop in combinations(eligible, size):
                key = s, drop
                if key not in self.certificates:
                    self.certificates[key] = tv_certificate(p, s, drop)
                    self.stats['tv_checks'] += 1
                tv = self.certificates[key]
                if tv is None or tv * (1 + self.penalty * h) > self.epsilon:
                    continue
                conditional = sa.Problem(p.n, p.masks, tuple(w if s & (1 << i) else 0
                                                             for i, w in enumerate(p.weights)))
                marginal, live = sa.marginalize(conditional, drop)
                planner = sa.Planner(marginal, penalty=self.penalty)
                budget = min(h, marginal.n)

                def lift(t, k, planner=planner, live=live, marginal=marginal):
                    a, _, i = planner.solve(t, k)
                    if i < 0:
                        return Policy(recover=bool(a))
                    axis = marginal.axes[i]
                    return Policy(live[i], children=(lift(t & ~axis, k - 1), lift(t & axis, k - 1)))

                a, b, i = planner.solve(marginal.support, budget)
                policy = lift(marginal.support, budget)
                claim = a, b, live[i] if i >= 0 else -1
                upper = min(Fraction(p.mass(s)), self.score(claim) + p.mass(s) * tv * (1 + self.penalty * h))
                self.stats['projected'] += 1
                self.stats['dropped_axes'] += size
                self.stats['projected_backups'] += planner.stats['backups']
                return Interval(claim, upper, policy)
        return None

    def solve(self, s, h):
        if not s or s & ~self.p.support or not 0 <= h <= self.p.n:
            raise ValueError('invalid support or horizon')
        key = s, h
        if key in self.memo:
            return self.memo[key]
        self.stats['states'] += 1
        p = self.p
        terminal = p.terminal(s, h)
        if terminal is not None:
            result = Interval(terminal, self.score(terminal), Policy(recover=bool(terminal[0])))
        else:
            result = self.project(s, h)
            if result is None:
                mass = p.mass(s)
                best = (0, 0, -1)
                policy, upper = Policy(), Fraction(0)
                for i, axis in enumerate(p.axes):
                    lo, hi = s & ~axis, s & axis
                    if not lo or not hi:
                        continue
                    a, b = self.solve(lo, h - 1), self.solve(hi, h - 1)
                    claim = a.claim[0] + b.claim[0], a.claim[1] + b.claim[1] - mass, i
                    upper = max(upper, a.upper + b.upper - self.penalty * mass)
                    if (self.score(claim), *claim[:2]) > (self.score(best), *best[:2]):
                        best, policy = claim, Policy(i, children=(a.policy, b.policy))
                    self.stats['backups'] += 1
                result = Interval(best, min(Fraction(mass), upper), policy)
        assert 0 <= result.upper - self.score(result.claim) <= self.epsilon * p.mass(s)
        self.memo[key] = result
        return result


def replay(p, s, h, policy):
    """Replay all reachable branches using original support; never trust projected authorization."""
    if not s or s & ~p.support or not 0 <= h <= p.n:
        raise ValueError('invalid replay support or horizon')
    if policy.query == -1:
        if policy.children or (policy.recover and not any(s & m == s for m in p.masks)):
            raise ValueError('uncertified recovery')
        return (p.mass(s) if policy.recover else 0), 0, -1
    if not h or policy.recover or len(policy.children) != 2 or not 0 <= policy.query < p.n:
        raise ValueError('invalid query policy')
    axis = p.axes[policy.query]
    lo, hi = s & ~axis, s & axis
    if not lo or not hi:
        raise ValueError('redundant query')
    a, b = (replay(p, t, h - 1, child) for t, child in zip((lo, hi), policy.children, strict=True))
    return a[0] + b[0], a[1] + b[1] - p.mass(s), policy.query


class IndexedMemo(sa.Memo):
    """Same priority as LearnedMemo, with a bounded direct index and insertion-only ranking."""
    def __init__(self, p, cap, coeff):
        super().__init__(cap, 'bucket', 63)
        self.p, self.coeff = p, coeff
        self.index = {}
        self.scores = 0

    def get(self, key):
        bucket = self.index.get(key)
        if bucket is None:
            return None
        table = self.buckets[bucket]
        table.move_to_end(key)
        return table[key]

    def put(self, key, value):
        if not self.capacity:
            return
        bucket = self.index.get(key)
        if bucket is None:
            score = sum(a * b for a, b in zip(self.coeff, sc.work_features(self.p, *key), strict=True))
            bucket = max(0, min(63, int(4 * score)))
            self.scores += 1
            self.index[key] = bucket
        table = self.buckets[bucket]
        self.size += int(key not in table)
        table[key] = value
        table.move_to_end(key)
        self.occupied |= 1 << bucket
        if self.size > self.capacity:
            i = (self.occupied & -self.occupied).bit_length() - 1
            victim, _ = self.buckets[i].popitem(last=False)
            del self.index[victim]
            if not self.buckets[i]:
                self.occupied ^= 1 << i
            self.size -= 1
            self.evictions += 1
        self.peak = max(self.peak, self.size)


def approximation_campaign():
    rows = []
    penalty = Fraction(1, 20)
    for width, strength, eps in product((6, 7), (1, 2, 4, 16, 64),
                                        (Fraction(0), Fraction(1, 20), Fraction(1, 5), Fraction(4, 5))):
        p = sa.fixture(width, strength)
        roots = [(s, h) for s in (p.support, p.support & p.axes[0], p.support & ~p.axes[4]) for h in (2, 3)]
        planner = Adaptive(p, eps, penalty)
        start = perf_counter()
        plans = [planner.solve(s, h) for s, h in roots]
        seconds = perf_counter() - start
        oracle = sa.Planner(p, penalty=penalty)
        start = perf_counter()
        exact = [oracle.solve(s, h) for s, h in roots]
        exact_s = perf_counter() - start
        regrets, gaps = [], []
        for (s, h), plan, expected in zip(roots, plans, exact, strict=True):
            assert replay(p, s, h, plan.policy) == plan.claim
            opt = planner.score(expected)
            low = planner.score(plan.claim)
            assert low <= opt <= plan.upper
            regrets.append((opt - low) / p.mass(s))
            gaps.append((plan.upper - low) / p.mass(s))
        rows.append({'width': width, 'strength': strength, 'epsilon': float(eps), 'roots': len(roots),
                     'seconds': seconds, 'exact_s': exact_s, 'exact_backups': oracle.stats['backups'],
                     'max_regret': float(max(regrets)),
                     'max_gap': float(max(gaps)), **planner.stats})
    return rows


def eviction_campaign():
    coeff, examples = sc.fit_eviction()
    rows = []
    for strength in (4, 8):
        base = sa.fixture(7, strength, seed=11)
        mask = sum(1 << w for w in range(128) if w & 7 == 7)
        p = sa.Problem(7, (mask, base.masks[1]), base.weights)
        supports = [p.support, *(p.support & a for a in p.axes), *(p.support & ~a for a in p.axes)]
        roots = list(product(supports, (1, 2, 3)))
        Random(37).shuffle(roots)
        roots *= 2
        oracle = sa.Planner(p)
        expected = [oracle.solve(s, h) for s, h in roots]
        for cap, mode in product((64, 256), ('horizon', 'old', 'indexed')):
            planner = sa.Planner(p, capacity=cap)
            if mode == 'old':
                planner.memo = sc.LearnedMemo(p, cap, coeff)
            elif mode == 'indexed':
                planner.memo = IndexedMemo(p, cap, coeff)
            start = perf_counter()
            actual = [planner.solve(s, h) for s, h in roots]
            seconds = perf_counter() - start
            assert actual == expected
            rows.append({'strength': strength, 'capacity': cap, 'mode': mode, 'roots': len(roots),
                         'seconds': seconds, 'peak': planner.memo.peak, 'evictions': planner.memo.evictions,
                         'scores': getattr(planner.memo, 'scores', None), **planner.stats})
    return {'examples': examples, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps({'approximation': approximation_campaign(), 'eviction': eviction_campaign()}, indent=2))
