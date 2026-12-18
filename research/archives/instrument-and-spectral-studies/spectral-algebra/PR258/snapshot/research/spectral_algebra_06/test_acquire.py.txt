import copy
import unittest

import numpy as np

from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, order_for, problem
from research.spectral_algebra_06.acquire import Cache, OrderCache, audit, solve


class AcquisitionTests(unittest.TestCase):
    def test_exact_key(self):
        c = Cache(2)
        f = [((0,), np.array([1, 2, 3], dtype=np.int64))]
        self.assertEqual(c.get(f, (0,), 5)[0], 1)
        self.assertEqual(c.get(f, (0,), 5)[0], 1)
        self.assertEqual(c.hits, 1)
        f[0][1][0] = 9
        self.assertEqual(c.get(f, (0,), 5)[0], 2)
        self.assertEqual(c.get(f, (0,), 7)[0], 2)
        self.assertEqual(c.hits, 1)
        self.assertEqual(len(c.data), 2)
        self.assertEqual(Cache(0).get(f, (0,), 5)[0], 2)

    def test_symbolic_sibling_reuse(self):
        p = problem('grid', 3, 18)
        factors = Relaxation(p).factors
        remaining = tuple(range(1, p.n))
        c = OrderCache()
        for a in range(3):
            residual = conditioned(factors, {0: a})
            self.assertEqual(c.get(residual, remaining), order_for(residual, remaining))
        self.assertEqual(c.hits, 2)

    def test_budgeted_intervals(self):
        p = problem('grid', 4, 19)
        values, _ = p.oracle()
        opt = int(values[0][0])
        for arm in ('cheap', 'strong', 'threshold', 'learned'):
            model = (np.ones(10), np.zeros((3, 10, 2)))
            row = solve(p, arm, model, cpu_budget=0, cache_orders=True)
            self.assertEqual(row['expanded'], 0)
            self.assertLessEqual(row['lower'], opt)
            self.assertGreaterEqual(row['upper'], opt)
            self.assertTrue(audit(p, row))

    def test_tampering(self):
        p = problem('grid', 7, 95000)
        row = solve(p, 'cheap', cpu_budget=5, max_nodes=1)
        self.assertTrue(audit(p, row))
        for kind in ('bound', 'order', 'branch'):
            r = copy.deepcopy(row)
            cap, order, lb = r['proof'][0]['evidence'][0]
            if kind == 'bound':
                r['proof'][0]['evidence'][0] = (cap, order, lb + 1)
            elif kind == 'order':
                r['proof'][0]['evidence'][0] = (cap, order[:-1], lb)
            else:
                r['proof'].pop()
            self.assertFalse(audit(p, r), kind)

    def test_cache_equivalence(self):
        p = problem('grid', 7, 95000)
        a = solve(p, 'strong', cpu_budget=5, max_nodes=3)
        b = solve(p, 'strong', cpu_budget=5, max_nodes=3, cache_orders=True)
        for key in ('lower', 'upper', 'path', 'proof', 'expanded', 'entries'):
            self.assertEqual(a[key], b[key])
        self.assertGreater(b['order_hits'], 0)
        self.assertTrue(audit(p, b))
