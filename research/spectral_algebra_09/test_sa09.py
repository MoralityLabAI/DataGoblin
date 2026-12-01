import itertools
import unittest

import numpy as np

from research.spectral_algebra_05.structural import problem, score
from research.spectral_algebra_08.dual import rebalance, replay, unary_bound
from research.spectral_algebra_08.ledger import audit
from research.spectral_algebra_08.run import solve
from research.spectral_algebra_09.r1cs import Circuit, isolated, measure
from research.spectral_algebra_09.selective import delta, selective


class SelectiveTests(unittest.TestCase):
    def test_exact_gain_and_replay(self):
        rng = np.random.default_rng(923)
        for _ in range(12):
            f = [((0, 1), rng.integers(-4, 9, (3, 3))), ((1, 2), rng.integers(-4, 9, (3, 3))),
                 ((0, 2), rng.integers(-4, 9, (3, 3)))]
            for v in range(3):
                out, _ = rebalance(f, (v,))
                self.assertEqual(unary_bound(out)-unary_bound(f), delta(f, v))
            for policy in ('gain', 'prefix'):
                out, moves = selective(f, (0, 1, 2), 2, policy)
                self.assertLessEqual(len(moves), 2)
                for a in itertools.product(range(3), repeat=3):
                    self.assertEqual(score(f, a), score(out, a))
                    self.assertEqual(score(f, a), score(replay(f, moves), a))

    def test_selective_interval(self):
        p = problem('grid', 4, 100002)
        v, _ = p.oracle()
        opt = int(v[0][0])
        for policy in ('gain', 'prefix'):
            r = solve(p, dual=True, max_nodes=1, shift_policy=lambda f, o: selective(f, o, 2, policy))
            self.assertLessEqual(r['lower'], opt)
            self.assertGreaterEqual(r['upper'], opt)
            self.assertTrue(audit(p, r))


class R1CSTests(unittest.TestCase):
    def test_gates_and_nonboolean_input(self):
        c = Circuit(2)
        a = c.gate('and', 1, 2)
        b = c.gate('xor', 1, 2)
        c.output((a, b))
        for x, y in itertools.product(range(2), repeat=2):
            w = c.witness((x, y), (x & y, x ^ y))
            self.assertTrue(c.check(w))
            w[a] ^= 1
            self.assertFalse(c.check(w))
        w = c.witness((0, 0), (0, 0))
        w[1] = 2
        self.assertFalse(c.check(w))
        w[0] = 0
        self.assertFalse(c.check(w))

    def test_all_isolated(self):
        for m, arm in itertools.product(range(4, 16), ('schoolbook', 'rank', 'r1cs')):
            c, cases = isolated(m, arm)
            r = measure(c, cases)
            self.assertEqual(r['constraints'], c.n_inputs+len(c.claims)+c.and_count+c.xor_count)

    def test_backend_specific_cost(self):
        school, _ = isolated(11, 'schoolbook')
        rank, _ = isolated(11, 'rank')
        cost, _ = isolated(11, 'r1cs')
        self.assertLess(rank.and_count, school.and_count)
        self.assertGreater(len(rank.rows), len(school.rows))
        self.assertEqual(len(cost.rows), len(school.rows))
