import copy
import itertools
import unittest

from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import audit, conditioned, mini_bucket, order_for, problem, score, solve


class StructuralTests(unittest.TestCase):
    def test_exact_and_relaxed_against_enumeration(self):
        p = problem("dense", 3, 8)
        factors = Relaxation(p).factors
        expected = min(score(factors, a) for a in itertools.product(range(3), repeat=p.n))
        peak, _, order = order_for(factors, tuple(range(p.n)))
        lower, exact, _, _ = mini_bucket(factors, order, max(3, peak))
        self.assertEqual(lower, expected)
        self.assertEqual(score(factors, exact), expected)
        self.assertLessEqual(mini_bucket(factors, order, 3)[0], expected)

    def test_conditioned_bound(self):
        p = problem("grid", 2, 7)
        factors = Relaxation(p).factors
        for x in range(3):
            residual = conditioned(factors, {1: x})
            expected = min(score(factors, a) for a in itertools.product(range(3), repeat=p.n) if a[1] == x)
            _, _, order = order_for(residual, (0, 2, 3))
            self.assertLessEqual(mini_bucket(residual, order, 3)[0], expected)

    def test_independent_frontier_oracle(self):
        p = problem("grid", 4, 19)
        values, _ = p.oracle()
        optimum = int(values[0][0])
        for policy in ("cheap", "strong", "adaptive"):
            r = solve(p, policy, cap=3, max_nodes=2)
            self.assertLessEqual(r["lower"], optimum)
            self.assertGreaterEqual(r["upper"], optimum)
            self.assertTrue(audit(p, r))

    def test_partial_tree_and_tamper(self):
        p = problem("grid", 7, 95000)
        r = solve(p, "cheap", max_nodes=1)
        self.assertGreater(r["gap"], 0)
        self.assertEqual(r["expanded"], 1)
        self.assertTrue(audit(p, r))
        for kind in ("lower", "missing", "upper", "gap"):
            bad = copy.deepcopy(r)
            if kind == "missing":
                bad["proof"].pop()
            elif kind == "lower":
                bad["proof"][0]["lower"] += 1
            else:
                bad[kind] += 1
            self.assertFalse(audit(p, bad), kind)

    def test_caps(self):
        p = problem("grid", 3, 3)
        for cap in (2, 6):
            with self.assertRaises(ValueError):
                solve(p, "cheap", cap=cap)
        with self.assertRaises(ValueError):
            solve(p, "cheap", max_nodes=0)


if __name__ == "__main__":
    unittest.main()
