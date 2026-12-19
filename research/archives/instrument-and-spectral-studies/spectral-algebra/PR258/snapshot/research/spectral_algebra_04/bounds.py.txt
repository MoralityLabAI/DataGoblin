"""Nested factor-cluster relaxations and certified frontier search, CPU only."""
import argparse
import itertools
import json
import time

import numpy as np

from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_03.gauge import REPS, GaugeProblem
from research.spectral_algebra_03.learn import instance

LEVELS = (1, 2, 4)


class Relaxation:
    def __init__(self, p):
        self.p = p
        self.cache = {}
        self.entries = 0
        self.lookups = 0
        self.calls = 0
        self.factors = []
        for i, parents in enumerate(p.graph):
            scope = tuple(sorted({v for v in (*parents, i) if v >= 0}))
            grid = np.indices((3,) * len(scope))
            a, b, c = (s.CANON if v < 0 else np.asarray(REPS)[grid[scope.index(v)]]
                       for v in (*parents, i))
            self.factors.append((scope, p.local(i)[a, b, c]))

    def partition(self, t, level):
        # Nested deterministic merging: disjoint factors, shared future variables first.
        groups = [(i,) for i in range(t, self.p.n)]
        scopes = {i: set(self.factors[i][0]) for i in range(t, self.p.n)}
        for cap in LEVELS[1:LEVELS.index(level) + 1]:
            while True:
                candidates = []
                for a, b in itertools.combinations(groups, 2):
                    if len(a) + len(b) > cap:
                        continue
                    sa = set().union(*(scopes[i] for i in a))
                    sb = set().union(*(scopes[i] for i in b))
                    shared = {v for v in sa & sb if v >= t}
                    if shared and len(sa | sb) <= 9:
                        candidates.append((-len(shared), len(sa | sb), a, b))
                if not candidates:
                    break
                _, _, a, b = min(candidates)
                groups = sorted([g for g in groups if g not in (a, b)] + [tuple(sorted(a + b))])
        return groups

    def tables(self, t, level):
        key = (t, level)
        if key in self.cache:
            return self.cache[key]
        tables = []
        for group in self.partition(t, level):
            scope = tuple(sorted({v for i in group for v in self.factors[i][0]}))
            total = np.zeros((3,) * len(scope), dtype=np.int32)
            for i in group:
                fs, arr = self.factors[i]
                total += arr.reshape(tuple(3 if v in fs else 1 for v in scope))
                self.entries += total.size
            unknown = tuple(j for j, v in enumerate(scope) if v >= t)
            values = total.min(axis=unknown) if unknown else total
            slots = tuple(self.p.front[t].index(v) for v in scope if v < t)
            tables.append((slots, values))
        self.cache[key] = tables
        return tables

    def bound(self, t, ids, level):
        ids = np.asarray(ids, dtype=np.int64)
        result = np.zeros(len(ids), dtype=np.int32)
        if not len(ids):
            return result
        digits = (ids[:, None] // 3 ** np.arange(len(self.p.front[t]))) % 3
        self.calls += len(ids)
        for slots, values in self.tables(t, level):
            result += values[tuple(digits[:, j] for j in slots)]
            self.lookups += len(ids)
        return result


def greedy(p, relax):
    state, score, path = 0, 0, []
    for t in range(p.n):
        c, nxt = p.transitions(t, np.array([state]))
        a = int((c[0] + relax.bound(t + 1, nxt[0], 1)).argmin())
        score += int(c[0, a])
        state = int(nxt[0, a])
        path.append(REPS[a])
    return score, tuple(path)


def search(p, policy, thresholds=(512, 4096)):
    """Exact branch-and-bound; ties may be discarded because incumbent is feasible."""
    relax = Relaxation(p)
    incumbent = greedy(p, relax)
    states = {0: (0, ())}
    expanded = 0
    removed = {k: 0 for k in LEVELS}
    for t in range(p.n):
        if not states:
            break
        ids = np.array(list(states))
        cost, nxt = p.transitions(t, ids)
        expanded += cost.size
        children = {}
        for j, (g, path) in enumerate(states.values()):
            for a in range(3):
                target = int(nxt[j, a])
                value = (g + int(cost[j, a]), (*path, REPS[a]))
                if target not in children or value < children[target]:
                    children[target] = value
        if t + 1 == p.n:
            incumbent = min(incumbent, *children.values())
            break
        levels = {"single": (1,), "pair": (2,), "quad": (4,), "cascade": LEVELS, "adaptive": LEVELS}[policy]
        for level in levels:
            if not children:
                break
            if policy == "adaptive" and level > 1 and len(children) < thresholds[LEVELS.index(level) - 1]:
                break
            keys = np.array(list(children))
            h = relax.bound(t + 1, keys, level)
            keep = {int(k): children[int(k)] for k, lb in zip(keys, h)
                    if children[int(k)][0] + int(lb) < incumbent[0]}
            removed[level] += len(children) - len(keep)
            children = keep
        states = children
    assert p.verify(*incumbent)
    return dict(score=incumbent[0], path=incumbent[1], expanded=expanded,
                bound_calls=relax.calls, lookups=relax.lookups, build_entries=relax.entries,
                pruned=removed)


def run():
    rows = []
    audit_states = strict_pair = strict_quad = 0
    for w in (3, 5, 7, 9):
        for root in range(6):
            graph, mod = instance(w, 84000 + 100 * w + root, 16)
            p = GaugeProblem(graph, mod, (1, 4, 16)[root % 3])
            start = time.process_time()
            values, count = p.oracle()
            cpu = time.process_time() - start
            opt = int(values[0][0])
            assert p.verify(opt, p.recover(values))
            rng = np.random.default_rng(55000 + 100 * w + root)
            relax = Relaxation(p)
            for t, value in enumerate(values):
                ids = rng.choice(len(value), min(64, len(value)), replace=False)
                lo, mid, hi = (relax.bound(t, ids, level) for level in LEVELS)
                assert np.all(lo <= mid) and np.all(mid <= hi) and np.all(hi <= value[ids])
                audit_states += len(ids)
                strict_pair += int(np.count_nonzero(mid > lo))
                strict_quad += int(np.count_nonzero(hi > mid))
            for policy in ('single', 'pair', 'quad', 'cascade', 'adaptive'):
                start = time.process_time()
                row = search(p, policy)
                elapsed = time.process_time() - start
                assert row['score'] == opt
                rows.append(dict(width=w, root=root, policy=policy, optimum=opt,
                                 oracle_expanded=count, oracle_cpu=cpu, cpu=elapsed, **row))
    return dict(audit_states=audit_states, strict_pair=strict_pair, strict_quad=strict_quad, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
