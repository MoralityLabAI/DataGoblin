"""Coordinate-permutation quotient for the additive binary gate cost."""
import argparse
import itertools
import json
import time

import numpy as np

from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_03.learn import Problem, instance

REPS = tuple(i for i, b in enumerate(s.BASES) if b[0] < b[1])
CLASS = tuple(REPS.index(s.BASES.index(tuple(sorted(b)))) for b in s.BASES)


def audit():
    count = 0
    for m, weight, a, b, c in itertools.product(range(4, 8), (1, 4, 16), range(6), range(6), range(6)):
        for fused in (False, True):
            expected = s.choices(m, a, b, c, weight, fused)[:3]
            got = s.choices(m, REPS[CLASS[a]], REPS[CLASS[b]], REPS[CLASS[c]], weight, fused)[:3]
            # Explicit mode charges conversion to a common basis: still permutation invariant.
            if expected != got:
                raise AssertionError((m, weight, a, b, c, fused, expected, got))
            count += 1
    for a, b in itertools.product(range(6), repeat=2):
        assert s.CONV[a][b] == s.CONV[REPS[CLASS[a]]][REPS[CLASS[b]]]
    return count


class GaugeProblem(Problem):
    def transitions(self, t, ids):
        f, nxt = self.front[t:t + 2]
        states = (ids[:, None] // 3 ** np.arange(len(f))) % 3
        a, b = self.parents(t, t, np.asarray(REPS)[states])
        a, b = (np.broadcast_to(p, (len(ids),)) for p in (a, b))
        c = np.arange(3)
        cost = self.local(t)[a[:, None], b[:, None], np.asarray(REPS)[c]]
        target = np.zeros((len(ids), 3), dtype=np.int64)
        for j, p in enumerate(nxt):
            target += 3**j * (c if p == t else states[:, f.index(p), None])
        return cost, target

    def oracle(self):
        values = [None] * self.n + [np.zeros(1, dtype=np.int32)]
        expanded = 0
        for t in reversed(range(self.n)):
            cost, nxt = self.transitions(t, np.arange(3 ** len(self.front[t])))
            values[t] = (cost + values[t + 1][nxt]).min(axis=1)
            expanded += cost.size
        return values, expanded

    def recover(self, values):
        state, schedule = 0, []
        for t in range(self.n):
            cost, nxt = self.transitions(t, np.array([state]))
            action = int((cost[0] + values[t + 1][nxt[0]]).argmin())
            schedule.append(REPS[action])
            state = int(nxt[0, action])
        return tuple(schedule)


def run():
    checks = audit()
    rows = []
    for w in range(2, 9):
        for root in range(8):
            graph, mod = instance(w, 2000 + 100 * w + root, 12)
            p = GaugeProblem(graph, mod, (1, 4, 16)[root % 3])
            start = time.process_time()
            values, expansions = p.oracle()
            elapsed = time.process_time() - start
            score = int(values[0][0])
            path = p.recover(values)
            assert p.verify(score, path)
            full_expansions = sum(6 ** (len(f) + 1) for f in p.front[:-1])
            if w <= 5:
                full, count = Problem(graph, mod, p.weight).oracle()
                assert count == full_expansions and score == int(full[0][0])
            rows.append(dict(width=w, root=root, optimum=score, schedule=path, expansions=expansions,
                             full_expansions=full_expansions, compared_full=w <= 5, cpu_seconds=elapsed))
    return dict(local_checks=checks, basis_representatives=REPS, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
