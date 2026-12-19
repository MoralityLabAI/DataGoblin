"""Public synthetic stress panel; mpmath used for independent numerical audit."""

import json
import math
import time
from fractions import Fraction as F
from random import Random

import mpmath as mp

from policy_cert import curvature, kl, search, verify
from test_policy_cert import m, oracle


def naive_kl(state, alpha):
    z, d = [list(map(float, v)) for v in state]
    z = [x - max(z) for x in z]
    d = [x - d[0] for x in d]
    p = [math.exp(x) for x in z]
    total = sum(p)
    return math.log(sum(w * math.exp(alpha * v) for w, v in zip(p, d, strict=True)) / total) - alpha * sum(w * v for w, v in zip(p, d, strict=True)) / total


def naive(states, constraints, cap):
    def feasible(a):
        values = [naive_kl(s, a) for s in states]
        return all(sum(float(w) * v for w, v in zip(ws, values, strict=True)) <= float(b) for ws, b in constraints)
    lo, hi = 0., float(cap)
    if feasible(hi):
        return hi
    for _ in range(64):
        mid = (lo + hi) / 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def oracle_feasible(states, constraints, step):
    values = [oracle(s, step) for s in states]
    return all(sum(m(w) * v for w, v in zip(ws, values, strict=True)) <= m(b) for ws, b in constraints)


def experiment():
    rows = []
    for regime in ('normal', 'tiny', 'saturated', 'large_offset'):
        for root in range(6):
            rng = Random(2100 + root)
            states = []
            for j in range(3):
                z = tuple(F(rng.randrange(-12, 13), 4) for _ in range(4))
                d = tuple(F(rng.randrange(-12, 13), 4) for _ in range(4))
                if regime == 'saturated':
                    z = (F(0), F(-30), F(-40), F(-50))
                if regime == 'large_offset':
                    z = tuple(x + 10**20 for x in z)
                    d = tuple(x + 10**20 for x in d)
                states.append((z, d))
            states = tuple(states)
            budget = {'normal': F(1, 100), 'tiny': F(1, 10**24), 'saturated': F(1, 10**14), 'large_offset': F(1, 100)}[regime]
            width = F(1, 1 << (55 if regime == 'tiny' else 20))
            constraints = (((F(1, 3),) * 3, budget), ((F(0), F(1), F(0)), 2 * budget))
            cap = F(1)
            t = time.perf_counter()
            out = search(states, constraints, cap, width=width, precisions=(32, 64, 96, 128, 192))
            elapsed = time.perf_counter() - t
            lo, hi, lb, hb, status = out
            assert verify(states, constraints, cap, out, width)
            assert oracle_feasible(states, constraints, lo)
            if hb and status != 'cap':
                assert not oracle_feasible(states, constraints, hi)
            floating = F(naive(states, constraints, cap))
            rows.append({'regime': regime, 'root': root, 'status': status, 'lo': float(lo), 'hi': float(hi),
                         'lb': lb, 'hb': hb, 'ms': 1000 * elapsed, 'naive': float(floating),
                         'naive_feasible': oracle_feasible(states, constraints, floating),
                         'naive_over_upper': floating > hi})
    return rows


if __name__ == '__main__':
    print(json.dumps(experiment(), indent=2))
