import unittest

import numpy as np

from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_03.gauge import GaugeProblem, audit
from research.spectral_algebra_03.learn import Problem, instance


class FrontierTests(unittest.TestCase):
    def test_oracle_matches_exhaustive(self):
        graph = s.GRAPHS['diamond']
        mod = (4, 5, 6, 7)
        p = Problem(graph, mod, 4)
        v, _ = p.oracle()
        expected, _ = s.solve(graph, mod, 4, True, None)
        self.assertEqual(v[0][0], expected[0])

    def test_relaxation_and_regret(self):
        graph, mod = instance(3, 17, 4)
        p = Problem(graph, mod, 4)
        v, _ = p.oracle()
        for t in range(p.n):
            ids = np.arange(len(v[t]))
            lb, _ = p.features(t, ids)
            cost, nxt = p.transitions(t, ids)
            r = cost + v[t + 1][nxt] - v[t][:, None]
            self.assertTrue(np.all(lb <= v[t]))
            self.assertTrue(np.all(r >= 0))
            self.assertTrue(np.all(r.min(axis=1) == 0))
        state, score, regret, path = 0, 0, 0, []
        for t in range(p.n):
            c, nxt = p.transitions(t, np.array([state]))
            a = t % 6
            score += int(c[0, a])
            regret += int(c[0, a] + v[t + 1][nxt[0, a]] - v[t][state])
            state = int(nxt[0, a])
            path.append(a)
        self.assertEqual(score - v[0][0], regret)
        self.assertTrue(p.verify(score, tuple(path)))

    def test_gauge(self):
        self.assertEqual(audit(), 5184)
        graph, mod = instance(4, 22, 6)
        full, _ = Problem(graph, mod, 4).oracle()
        p = GaugeProblem(graph, mod, 4)
        v, _ = p.oracle()
        self.assertEqual(full[0][0], v[0][0])
        self.assertTrue(p.verify(int(v[0][0]), p.recover(v)))

    def test_beam(self):
        graph, mod = instance(3, 30, 6)
        p = Problem(graph, mod, 16)
        v, _ = p.oracle()
        for mode in ('cost', 'bound', 'learned'):
            (score, path), _ = p.beam(4, mode, np.zeros(38))
            self.assertGreaterEqual(score, v[0][0])
            self.assertTrue(p.verify(score, path))


if __name__ == '__main__':
    unittest.main()
