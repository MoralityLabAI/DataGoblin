"""Paired counterfactual acquisition and budgeted certificate search."""
import heapq
import json
import time
from collections import OrderedDict

import numpy as np

from research.spectral_algebra_03.gauge import REPS
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, incumbent, mini_bucket, order_for, problem, score

ACTIONS = ((7, False), (5, True), (7, True))
CASES = (('grid', 7), ('grid', 8), ('grid', 9), ('grid', 10), ('dense', 9), ('dense', 12), ('sparse', 14))


class Cache:
    def __init__(self, limit=128):
        self.limit = limit
        self.data = OrderedDict()
        self.hits = 0

    def get(self, factors, order, cap):
        key = (cap, tuple(order), tuple((s, a.dtype.str, a.shape, a.tobytes()) for s, a in factors))
        if key in self.data:
            self.hits += 1
            self.data.move_to_end(key)
            return self.data[key]
        row = mini_bucket(factors, order, cap)
        if self.limit > 0:
            self.data[key] = row
            if len(self.data) > self.limit:
                self.data.popitem(last=False)
        return row


class OrderCache:
    """The planner is structural: sibling assignments share a symbolic order."""

    def __init__(self):
        self.data = {}
        self.hits = 0

    def get(self, factors, variables):
        key = (variables, tuple(s for s, _ in factors))
        if key in self.data:
            self.hits += 1
        else:
            self.data[key] = order_for(factors, variables)
        return self.data[key]


def probe(p, factors, fixed, upper, cache, orders=None):
    residual = conditioned(factors, dict(fixed))
    variables = tuple(v for v in range(p.n) if v not in dict(fixed))
    peak, work, order = order_for(residual, variables) if orders is None else orders.get(residual, variables)
    cheap = cache.get(residual, order, 5)
    lower, _, splits, entries = cheap
    gap = max(0, upper - lower)
    feat = np.array([1, p.n, len(fixed), peak, np.log1p(work), len(splits),
                     np.log1p(entries), gap, p.weight, gap / max(1, len(splits))], dtype=float)
    return residual, order, cheap, feat


def action_probe(cache, residual, order, action):
    cap, reverse = action
    selected = order[::-1] if reverse else order
    start = time.process_time_ns()
    row = cache.get(residual, selected, cap)
    return row, selected, max(1, time.process_time_ns() - start)


def gain(cheap, row, upper):
    before = max(0, upper - cheap[0])
    after = 0 if row[1] is not None else max(0, upper - max(cheap[0], row[0]))
    return before - after


def training():
    rows = []
    for root in range(21):
        family, size = CASES[root % len(CASES)]
        p = problem(family, size, 96000 + root)
        factors = Relaxation(p).factors
        upper, path = incumbent(factors, p.n)
        fixed = ()
        for depth in range(5):
            residual, order, cheap, feat = probe(p, factors, fixed, upper, Cache())
            if not cheap[2] or cheap[0] >= upper:
                break
            for i, action in enumerate(ACTIONS):
                row, _, ns = action_probe(Cache(), residual, order, action)
                rows.append(dict(root=root, depth=depth, fixed=fixed, features=feat.tolist(),
                                 action=i, gain=gain(cheap, row, upper), cpu_ns=ns, entries=row[3]))
            v = cheap[2][0]
            fixed = tuple(sorted((*fixed, (v, path[v]))))
    x = np.array([r['features'] for r in rows])
    scale = np.maximum(1, np.sqrt((x*x).mean(axis=0)))
    weights = []
    for i in range(len(ACTIONS)):
        sel = [r for r in rows if r['action'] == i]
        z = np.array([r['features'] for r in sel]) / scale
        y = np.array([[r['gain'], np.log1p(r['cpu_ns']/1e6)] for r in sel])
        weights.append(np.linalg.solve(z.T @ z + 2*np.eye(z.shape[1]), z.T @ y))
    return rows, (scale, np.array(weights))


def select(policy, feat, model):
    if policy == 'cheap':
        return None
    if policy == 'strong':
        return 0
    if policy == 'threshold':
        return 0 if 0 < feat[7] <= 8 else None
    if policy != 'learned':
        raise ValueError(policy)
    scale, weights = model
    pred = np.maximum(0, (feat / scale) @ weights)
    rates = pred[:, 0] / np.maximum(0.05, np.expm1(pred[:, 1]))
    i = int(rates.argmax())
    return i if pred[i, 0] >= 0.5 else None


def solve(p, policy, model=None, cpu_budget=0.15, max_nodes=32, cache_orders=False):
    """Complete ternary transactions; check the soft deadline between them."""
    start = time.process_time()
    factors = Relaxation(p).factors
    upper, path = incumbent(factors, p.n)
    heap, proof = [], {}
    cache = Cache()
    orders = OrderCache() if cache_orders else None
    calls = entries = expanded = 0
    counts = [0] * len(ACTIONS)

    def acquire(fixed, inherited):
        nonlocal upper, path, calls, entries
        residual, order, cheap, feat = probe(p, factors, fixed, upper, cache, orders)
        lb, exact, splits, work = cheap
        evidence = [(5, order, lb)]
        calls += 1
        entries += work
        if splits and lb < upper:
            i = select(policy, feat, model)
            if i is not None:
                row, chosen, _ = action_probe(cache, residual, order, ACTIONS[i])
                calls += 1
                entries += row[3]
                counts[i] += 1
                evidence.append((ACTIONS[i][0], chosen, row[0]))
                if row[0] >= lb or row[1] is not None:
                    lb, exact, splits, _ = row
        lb = max(lb, inherited, *(e[2] for e in evidence))
        proof[fixed] = dict(fixed=fixed, evidence=evidence, lower=lb, branch=None)
        if exact is not None:
            full = {**dict(fixed), **exact}
            candidate = tuple(full[v] for v in range(p.n))
            value = score(factors, candidate)
            assert value == lb
            upper, path = min((upper, path), (value, candidate))
        elif lb < upper:
            heapq.heappush(heap, (lb, fixed, splits[0]))

    acquire((), 0)
    while heap and heap[0][0] < upper and expanded < max_nodes:
        if time.process_time() - start >= cpu_budget:
            break
        lb, fixed, v = heapq.heappop(heap)
        proof[fixed]['branch'] = v
        for x in range(3):
            acquire(tuple(sorted((*fixed, (v, x)))), lb)
        expanded += 1
    lower = min(upper, heap[0][0]) if heap else upper
    native = tuple(REPS[x] for x in path)
    assert p.verify(upper, native)
    return dict(lower=lower, upper=upper, gap=upper-lower, path=native, proof=list(proof.values()),
                expanded=expanded, calls=calls, entries=entries, action_counts=counts,
                cache_hits=cache.hits, order_hits=orders.hits if orders else 0,
                cpu=time.process_time()-start, cpu_budget=cpu_budget)


def audit(p, result):
    if not p.verify(result['upper'], tuple(result['path'])):
        return False
    factors = Relaxation(p).factors
    records = {tuple(map(tuple, r['fixed'])): r for r in result['proof']}
    if len(records) != len(result['proof']):
        return False
    seen, leaves = set(), []

    def visit(key, inherited):
        if key not in records or key in seen:
            return False
        seen.add(key)
        row = records[key]
        fixed = dict(key)
        remaining = [v for v in range(p.n) if v not in fixed]
        residual = conditioned(factors, fixed)
        bounds = [inherited]
        if not row['evidence']:
            return False
        for cap, order, reported in row['evidence']:
            if cap not in (5, 7) or sorted(order) != remaining:
                return False
            value = mini_bucket(residual, order, cap)[0]
            if value != reported:
                return False
            bounds.append(value)
        lower = max(bounds)
        if lower != row['lower']:
            return False
        v = row['branch']
        if v is None:
            leaves.append(lower)
            return True
        return v in remaining and all(visit(tuple(sorted((*key, (v, x)))), lower) for x in range(3))

    return (visit((), 0) and len(seen) == len(records) and bool(leaves)
            and result['lower'] == min(result['upper'], min(leaves))
            and result['gap'] == result['upper'] - result['lower'])


def run():
    train, model = training()
    rows = []
    for root in range(14):
        family, size = CASES[root % len(CASES)]
        p = problem(family, size, 97000 + root)
        for policy in ('cheap', 'strong', 'threshold', 'learned'):
            result = solve(p, policy, model)
            start = time.process_time()
            assert audit(p, result)
            rows.append(dict(root=root, family=family, size=size, policy=policy,
                             audit_cpu=time.process_time()-start, **result))
    return dict(training=train, scale=model[0].tolist(), weights=model[1].tolist(), rows=rows)


if __name__ == '__main__':
    with open('sa06-receipt.json', 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
