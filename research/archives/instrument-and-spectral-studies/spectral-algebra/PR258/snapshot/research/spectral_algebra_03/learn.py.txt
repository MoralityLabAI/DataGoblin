"""Offline frontier-value distillation on public synthetic arithmetic DAGs."""
import argparse
import json
import time
from functools import lru_cache

import numpy as np

from research.spectral_algebra_02 import schedule as s


def instance(w, root, steps):
    rng = np.random.default_rng(root)
    graph = [(-1, -2 - i % 2) for i in range(w)]
    live = list(range(w))
    for _ in range(steps):
        a = live.pop(int(rng.integers(len(live))))
        b = live[int(rng.integers(len(live)))]
        live.append(len(graph))
        graph.append((a, b))
    while len(live) > 1:
        a, b = live.pop(0), live.pop(0)
        live.append(len(graph))
        graph.append((a, b))
    return tuple(graph), tuple(int(x) for x in rng.integers(4, 8, len(graph)))


@lru_cache(maxsize=None)
def digits(w):
    return (np.arange(6**w)[:, None] // 6 ** np.arange(w)) % 6


@lru_cache(maxsize=None)
def table(weight):
    arr = np.zeros((8, 6, 6, 6), dtype=np.int32)
    for m in range(4, 8):
        for a in range(6):
            for b in range(6):
                for c in range(6):
                    arr[m, a, b, c] = s.choices(m, a, b, c, weight, True)[0]
    return arr


class Problem:
    def __init__(self, graph, mod, weight):
        self.graph, self.mod, self.weight = graph, mod, weight
        self.n = len(graph)
        self.ends = set(s.sinks(graph))
        self.tab = table(weight)
        self.front = [tuple(sorted({p for pair in graph[t:] for p in pair if 0 <= p < t}))
                      for t in range(self.n + 1)]

    def parents(self, t, i, states):
        f = self.front[t]
        return tuple(s.CANON if p < 0 else states[:, f.index(p)] if p in f else None for p in self.graph[i])

    def local(self, i):
        cost = self.tab[self.mod[i]]
        return cost + np.array(s.CONV)[:, s.CANON] if i in self.ends else cost

    def transitions(self, t, ids):
        f, nxt = self.front[t:t + 2]
        states = digits(len(f))[ids]
        a, b = self.parents(t, t, states)
        a, b = (np.broadcast_to(p, (len(ids),)) for p in (a, b))
        c = np.arange(6)
        cost = self.local(t)[a[:, None], b[:, None], c]
        target = np.zeros((len(ids), 6), dtype=np.int64)
        for j, p in enumerate(nxt):
            target += 6**j * (c if p == t else states[:, f.index(p), None])
        return cost, target

    def features(self, t, ids):
        # Sum independent local minima, relaxing equality of future basis choices.
        n = len(ids)
        states = digits(len(self.front[t]))[ids]
        lb = np.zeros(n)
        feat = np.zeros((n, 38))
        feat[:, -2] = self.n - t
        feat[:, -1] = len(self.front[t])
        for i in range(t, self.n):
            a, b = self.parents(t, i, states)
            mat = self.local(i).min(axis=2)
            known = int(a is not None) + int(b is not None)
            if a is None and b is None:
                v, spread = mat.min(), mat.max() - mat.min()
            elif a is None:
                v, spread = mat.min(axis=0)[b], (mat.max(axis=0) - mat.min(axis=0))[b]
            elif b is None:
                v, spread = mat.min(axis=1)[a], (mat.max(axis=1) - mat.min(axis=1))[a]
            else:
                v, spread = mat[a, b], (self.local(i).max(axis=2) - mat)[a, b]
            lb += v
            k = ((self.mod[i] - 4) * 3 + known) * 3
            feat[:, k] += 1
            feat[:, k + 1] += v - mat.min()
            feat[:, k + 2] += spread
        return lb, feat

    def oracle(self):
        values = [None] * self.n + [np.zeros(1, dtype=np.int32)]
        expanded = 0
        for t in reversed(range(self.n)):
            cost, nxt = self.transitions(t, np.arange(6 ** len(self.front[t])))
            values[t] = (cost + values[t + 1][nxt]).min(axis=1)
            expanded += cost.size
        return values, expanded

    def beam(self, width, mode, model=None):
        states = {0: (0, ())}
        expanded = 0
        for t in range(self.n):
            cost, nxt = self.transitions(t, np.array(list(states)))
            candidates = {}
            for j, (g, path) in enumerate(states.values()):
                for c in range(6):
                    key = int(nxt[j, c])
                    val = (g + int(cost[j, c]), (*path, c))
                    if key not in candidates or val < candidates[key]:
                        candidates[key] = val
            expanded += cost.size
            keys = list(candidates)
            h = np.zeros(len(keys))
            if mode != 'cost':
                h, feat = self.features(t + 1, np.array(keys))
                if mode == 'learned':
                    h += np.maximum(0, feat @ model)
            order = sorted(range(len(keys)), key=lambda j: (candidates[keys[j]][0] + h[j], candidates[keys[j]]))
            states = {keys[j]: candidates[keys[j]] for j in order[:width]}
        return min(states.values()), expanded

    def verify(self, score, path):
        r = x = 0
        for i, (p, q) in enumerate(self.graph):
            a, b = s.basis_at(path, p), s.basis_at(path, q)
            _, rank, xor, _ = s.choices(self.mod[i], a, b, path[i], self.weight, True)
            r += rank
            x += xor + (s.CONV[path[i]][s.CANON] if i in self.ends else 0)
        return s.verify(self.graph, self.mod, self.weight, True, (score, r, x, path))


def run():
    rng = np.random.default_rng(1201)
    features, labels = [], []
    for root in range(24):
        graph, mod = instance(2 + root % 3, 1000 + root, 8)
        p = Problem(graph, mod, (1, 4, 16)[(root // 3) % 3])
        val, _ = p.oracle()
        for t in range(p.n):
            ids = rng.choice(len(val[t]), min(128, len(val[t])), replace=False)
            lb, feat = p.features(t, ids)
            assert np.all(lb <= val[t][ids])
            features.append(feat)
            labels.append(val[t][ids] - lb)
    X, y = np.concatenate(features), np.concatenate(labels)
    scale = np.maximum(1, np.sqrt((X * X).mean(axis=0)))
    Z = X / scale
    model = np.linalg.solve(Z.T @ Z + 10 * np.eye(Z.shape[1]), Z.T @ y) / scale
    rows, traces = [], []
    for w in (2, 3, 4, 5):
        for root in range(8):
            graph, mod = instance(w, 2000 + 100 * w + root, 12)
            p = Problem(graph, mod, (1, 4, 16)[root % 3])
            start = time.process_time()
            values, expansions = p.oracle()
            opt = int(values[0][0])
            oracle_time = time.process_time() - start
            state, trace = 0, []
            for t in range(p.n):
                cost, nxt = p.transitions(t, np.array([state]))
                q = cost[0] + values[t + 1][nxt[0]]
                regret = q - values[t][state]
                assert regret.min() == 0 and np.all(regret >= 0)
                action = int(regret.argmin())
                trace.append(dict(t=t, state=state, regret=regret.tolist(), action=action))
                state = int(nxt[0, action])
            assert p.verify(opt, tuple(z['action'] for z in trace))
            traces.append(dict(width=w, root=root, graph=graph, mod=mod, weight=p.weight, trace=trace))
            for beam in (1, 4, 16):
                for mode in ('cost', 'bound', 'learned'):
                    start = time.process_time()
                    (score, path), used = p.beam(beam, mode, model)
                    elapsed = time.process_time() - start
                    assert score >= opt and p.verify(score, path)
                    rows.append(dict(width=w, root=root, weight=p.weight, beam=beam, mode=mode,
                                     optimum=opt, score=score, regret=score-opt, expansions=used,
                                     cpu_seconds=elapsed, oracle_expansions=expansions, oracle_seconds=oracle_time,
                                     schedule=path))
    return dict(training_roots=24, training_states=len(y), feature_count=X.shape[1],
                train_mae=float(np.abs(X @ model - y).mean()), coefficients=model.tolist(), rows=rows, traces=traces)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
