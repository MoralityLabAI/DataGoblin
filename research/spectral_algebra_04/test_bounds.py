import itertools
import unittest

import numpy as np

from research.spectral_algebra_03.gauge import GaugeProblem
from research.spectral_algebra_03.learn import instance
from research.spectral_algebra_04.bounds import LEVELS, Relaxation, search


class BoundTests(unittest.TestCase):
    def setUp(self):
        graph, mod = instance(4, 84017, 8)
        self.p = GaugeProblem(graph, mod, 4)

    def test_partitions_cover_suffix_and_nest(self):
        relax = Relaxation(self.p)
        for t in range(self.p.n + 1):
            previous = None
            for level in LEVELS:
                groups = relax.partition(t, level)
                self.assertEqual(sorted(itertools.chain.from_iterable(groups)), list(range(t, self.p.n)))
                self.assertTrue(all(len(g) <= level for g in groups))
                if previous is not None:
                    self.assertTrue(all(any(set(g) <= set(h) for h in groups) for g in previous))
                previous = groups

    def test_every_suffix_bound(self):
        values, _ = self.p.oracle()
        relax = Relaxation(self.p)
        for t, exact in enumerate(values):
            ids = np.arange(len(exact))
            lo, mid, hi = (relax.bound(t, ids, level) for level in LEVELS)
            self.assertTrue(np.all(lo <= mid))
            self.assertTrue(np.all(mid <= hi))
            self.assertTrue(np.all(hi <= exact))

    def test_cluster_against_independent_enumeration(self):
        # Check full suffix cluster minimization on a deliberately tiny graph.
        graph = ((-1, -2), (0, -3), (0, 1))
        p = GaugeProblem(graph, (4, 5, 7), 4)
        relax = Relaxation(p)
        values, _ = p.oracle()
        self.assertEqual(len(relax.partition(0, 4)), 1)
        self.assertEqual(relax.bound(0, [0], 4)[0], values[0][0])

    def test_certified_search(self):
        v, _ = self.p.oracle()
        for policy in ('single', 'pair', 'quad', 'cascade', 'adaptive'):
            row = search(self.p, policy, thresholds=(1, 1))
            self.assertEqual(row['score'], v[0][0])
            self.assertTrue(self.p.verify(row['score'], row['path']))


if __name__ == '__main__':
    unittest.main()
