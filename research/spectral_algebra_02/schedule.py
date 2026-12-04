"""Exact mixed-basis scheduling on small GF(2) arithmetic DAGs."""
import itertools
import json
import random
import time
from functools import lru_cache

from research.spectral_algebra_01 import gym

BASES = tuple(gym.bases(2))
CANON = BASES.index((1, 2))
INV = tuple({gym.linear(b, x): x for x in range(4)} for b in BASES)
GRAPHS = {
    "chain": ((-1, -2), (0, -3), (1, -1), (2, -2)),
    "diamond": ((-1, -2), (0, -3), (0, -1), (1, 2)),
    "fanout": ((-1, -2), (0, -3), (0, -1), (0, -2), (1, 2), (3, 4)),
    "braid": ((-1, -2), (-2, -3), (0, 1), (0, -3), (1, -1), (3, 4)),
}
# Every node has two distinct operands. Multiple sinks are returned in the canonical basis.


def convert(i, j, value):
    return INV[j][gym.linear(BASES[i], value)]


CONV = tuple(tuple(gym.map_cost(tuple(convert(i, j, 1 << k) for k in range(2)))
                   for j in range(6)) for i in range(6))


def target(modulus, a, b, c):
    return gym.tensor(tuple((1 << i, 1 << j, w) for i, j in itertools.product(range(2), repeat=2)
                            if (w := INV[c][gym.mul(BASES[a][i], BASES[b][j], modulus, 2)])), 2)


@lru_cache(maxsize=None)
def choices(modulus, a, b, c, weight, fused):
    x, y = (a, b) if fused else (c, c)
    extra = 0 if fused else CONV[a][c] + CONV[b][c]
    row = gym.index2()[target(modulus, x, y, c)]
    rank, (xor, terms) = min(row.items(), key=lambda p: (weight * p[0] + p[1][0], p[0], p[1]))
    return weight * rank + xor + extra, rank, xor + extra, terms


def sinks(graph):
    used = {p for parents in graph for p in parents}
    return tuple(i for i in range(len(graph)) if i not in used)


def basis_at(schedule, p):
    return CANON if p < 0 else schedule[p]


def mod_at(modulus, i):
    return modulus if isinstance(modulus, int) else modulus[i]


def solve(graph, modulus, weight, fused, width, compact=False):
    """Width=None enumerates all schedules; width=1 is causal greedy."""
    ends = set(sinks(graph))
    # Precompute the 216 local transitions. Each factor has an exact indexed optimum.
    tables = {m: {(a, b, c): choices(m, a, b, c, weight, fused)[:3]
                  for a, b, c in itertools.product(range(6), repeat=3)}
              for m in {mod_at(modulus, i) for i in range(len(graph))}}
    states = [(0, 0, 0, ())]
    expanded = 0
    for i, (p, q) in enumerate(graph):
        table = tables[mod_at(modulus, i)]
        new = []
        for score, rank, xor, schedule in states:
            a, b = basis_at(schedule, p), basis_at(schedule, q)
            for c in range(6):
                s, r, x = table[a, b, c]
                boundary = CONV[c][CANON] if i in ends else 0
                new.append((score + s + boundary, rank + r, xor + x + boundary, (*schedule, c)))
        expanded += len(new)
        if compact:
            # Only bases of earlier nodes with a future consumer can affect a continuation.
            live = sorted({k for ps in graph[i + 1:] for k in ps if 0 <= k <= i})
            representatives = {}
            for state in new:
                key = tuple(state[3][k] for k in live)
                if key not in representatives or state < representatives[key]:
                    representatives[key] = state
            new = list(representatives.values())
        states = sorted(new)[:width] if width is not None else new
    return min(states), expanded


def fixed(graph, modulus, weight, fused):
    n = len(graph)
    costs = [choices(mod_at(modulus, i), CANON, CANON, CANON, weight, fused)[:3] for i in range(n)]
    score, rank, xor = (sum(v) for v in zip(*costs))
    return (score, rank, xor, (CANON,) * n), n


def verify(graph, modulus, weight, fused, result):
    """Replay every external input assignment using independent polynomial multiplication."""
    score, rank, xor, schedule = result
    terms = []
    actual_rank = actual_xor = 0
    for i, (p, q) in enumerate(graph):
        a, b, c = basis_at(schedule, p), basis_at(schedule, q), schedule[i]
        m = mod_at(modulus, i)
        _, r, x, ts = choices(m, a, b, c, weight, fused)
        actual_rank += r
        actual_xor += x
        terms.append(ts)
        # Independently validate each local arithmetic identity on every input pair.
        for u, v in itertools.product(range(4), repeat=2):
            x, y = (u, v) if fused else (convert(a, c, u), convert(b, c, v))
            expected = gym.mul(gym.linear(BASES[a], u), gym.linear(BASES[b], v), m, 2)
            if gym.linear(BASES[c], gym.evaluate(ts, x, y)) != expected:
                return False
    ends = sinks(graph)
    actual_xor += sum(CONV[schedule[i]][CANON] for i in ends)
    if (score, rank, xor) != (weight * actual_rank + actual_xor, actual_rank, actual_xor):
        return False
    for inputs in itertools.product(range(4), repeat=-min(p for ps in graph for p in ps)):
        ref, got = [], []
        for i, (p, q) in enumerate(graph):
            u, v = (inputs[-k - 1] if k < 0 else ref[k] for k in (p, q))
            ref.append(gym.mul(u, v, mod_at(modulus, i), 2))
            u, v = (inputs[-k - 1] if k < 0 else got[k] for k in (p, q))
            c = schedule[i]
            if not fused:
                u, v = convert(basis_at(schedule, p), c, u), convert(basis_at(schedule, q), c, v)
            got.append(gym.evaluate(terms[i], u, v))
        if any(convert(schedule[i], CANON, got[i]) != ref[i] for i in ends):
            return False
    return True


def run():
    rows = []
    for name, graph in GRAPHS.items():
        for modulus, weight, fused in itertools.product(range(4, 8), (1, 4, 16), (False, True)):
            for arm, width in (("fixed", 0), ("greedy", 1), ("beam4", 4), ("exact", None), ("quotient", None)):
                start = time.process_time()
                result, expanded = (fixed(graph, modulus, weight, fused) if width == 0 else
                                    solve(graph, modulus, weight, fused, width, compact=arm == "quotient"))
                elapsed = time.process_time() - start
                if not verify(graph, modulus, weight, fused, result):
                    raise ValueError("invalid schedule")
                score, rank, xor, schedule = result
                rows.append(dict(graph=name, modulus=modulus, weight=weight, fused=fused, arm=arm,
                                 score=score, products=rank, xors=xor, schedule=schedule,
                                 expanded=expanded, cpu_seconds=elapsed))
    return rows


def mixed_run():
    """Public deterministic qualification roots; each gate has its own quotient kernel."""
    rows = []
    rng = random.Random(20261201)
    for name, graph in GRAPHS.items():
        for root in range(16):
            modulus = tuple(rng.randrange(4, 8) for _ in graph)
            weight = (1, 4, 16)[root % 3]
            for fused in (False, True):
                for arm, width in (("fixed", 0), ("greedy", 1), ("beam4", 4), ("exact", None), ("quotient", None)):
                    start = time.process_time()
                    result, expanded = (fixed(graph, modulus, weight, fused) if width == 0 else
                                        solve(graph, modulus, weight, fused, width, compact=arm == "quotient"))
                    elapsed = time.process_time() - start
                    if not verify(graph, modulus, weight, fused, result):
                        raise ValueError("invalid mixed schedule")
                    score, rank, xor, schedule = result
                    rows.append(dict(graph=name, root=root, modulus=modulus, weight=weight, fused=fused,
                                     arm=arm, score=score, products=rank, xors=xor, schedule=schedule,
                                     expanded=expanded, cpu_seconds=elapsed))
    return rows


if __name__ == "__main__":
    print(json.dumps({"homogeneous": run(), "mixed": mixed_run()}, indent=2))
