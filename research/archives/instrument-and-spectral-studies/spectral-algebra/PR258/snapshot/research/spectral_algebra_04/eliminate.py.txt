"""Min-sum variable elimination for the gauge-quotiented cost factor graph."""
import argparse
import itertools
import json
import time

import numpy as np

from research.spectral_algebra_03.gauge import REPS, GaugeProblem
from research.spectral_algebra_03.learn import instance
from research.spectral_algebra_04.bounds import Relaxation


class ScopeLimit(RuntimeError):
    """A proposed exact elimination would exceed the declared memory cap."""


def plan(factors, n, mode, reverse=False):
    neighbors = {v: set() for v in range(n)}
    for scope, _ in factors:
        for v in scope:
            neighbors[v].update(set(scope) - {v})
    order, peak, work = [], 0, 0
    while neighbors:
        def key(v):
            ns = neighbors[v]
            fill = sum(b not in neighbors[a] for a, b in itertools.combinations(sorted(ns), 2))
            a, b = (fill, len(ns)) if mode == 'fill' else (len(ns), fill)
            return a, b, -v if reverse else v
        v = min(neighbors, key=key)
        ns = neighbors.pop(v)
        for a in ns:
            neighbors[a].remove(v)
            neighbors[a].update(ns - {a})
        order.append(v)
        peak = max(peak, len(ns) + 1)
        work += 3 ** (len(ns) + 1)
    return peak, work, tuple(order)


def eliminate(p, max_scope=12):
    """Exact optimum, with independent arithmetic replay of the recovered schedule."""
    factors = list(Relaxation(p).factors)
    predicted, _, order = min(plan(factors, p.n, mode, rev)
                               for mode in ('fill', 'degree') for rev in (False, True))
    if predicted > max_scope:
        raise ScopeLimit(f'{predicted} variables exceed {max_scope}')
    trace = []
    entries = peak = 0
    for v in order:
        selected = [(scope, arr) for scope, arr in factors if v in scope]
        scope = tuple(sorted({j for fs, _ in selected for j in fs}))
        if len(scope) > max_scope:
            raise ScopeLimit(f'{len(scope)} variables exceed {max_scope}')
        peak = max(peak, len(scope))
        total = np.zeros((3,) * len(scope), dtype=np.int64)
        for fs, arr in selected:
            total += arr.reshape(tuple(3 if j in fs else 1 for j in scope))
            entries += total.size
        axis = scope.index(v)
        remainder = tuple(j for j in scope if j != v)
        trace.append((v, remainder, total.argmin(axis=axis)))
        factors = [(fs, arr) for fs, arr in factors if v not in fs]
        factors.append((remainder, total.min(axis=axis)))
    assert peak == predicted
    score = sum(int(arr) for _, arr in factors)
    assignment = {}
    for v, scope, argmin in reversed(trace):
        assignment[v] = int(argmin[tuple(assignment[j] for j in scope)])
    path = tuple(REPS[assignment[j]] for j in range(p.n))
    if not p.verify(score, path):
        raise ValueError('invalid recovered circuit')
    return dict(score=score, path=path, max_scope=peak, factor_add_entries=entries,
                order=[v for v, _, _ in trace])


def run():
    rows = []
    for w in (3, 5, 7, 9, 12, 16, 24, 32):
        for root in range(6):
            graph, mod = instance(w, 84000 + 100 * w + root, 16)
            p = GaugeProblem(graph, mod, (1, 4, 16)[root % 3])
            start = time.process_time()
            try:
                result = eliminate(p)
            except ScopeLimit as exc:
                rows.append(dict(width=w, root=root, blocked=str(exc)))
                continue
            cpu = time.process_time() - start
            if w <= 9:
                values, _ = p.oracle()
                assert result['score'] == int(values[0][0])
            # Full topological frontier DP transition count (not executed above width 9).
            full = sum(3 ** (len(f) + 1) for f in p.front[:-1])
            rows.append(dict(width=w, root=root, nodes=p.n, cpu=cpu, compared_oracle=w <= 9,
                             oracle_transitions=full, **result))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
