import copy
import itertools
import unittest

import numpy as np

from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import problem, score
from research.spectral_algebra_08.dual import apply_shift, rebalance, replay, unary_bound
from research.spectral_algebra_08.ledger import Ledger, audit
from research.spectral_algebra_08.run import solve


class DualTests(unittest.TestCase):
    def test_pointwise_invariance_and_monotonicity(self):
        rng = np.random.default_rng(72)
        for _ in range(30):
            factors = [((0, 1), rng.integers(-10, 30, (3, 3))),
                       ((1, 2), rng.integers(-10, 30, (3, 3))),
                       ((0, 2), rng.integers(-10, 30, (3, 3))),
                       ((1,), rng.integers(-10, 30, 3))]
            shifted, moves = rebalance(factors, (0, 1, 2), 3)
            self.assertGreaterEqual(unary_bound(shifted), unary_bound(factors))
            for x in itertools.product(range(3), repeat=3):
                self.assertEqual(score(factors, x), score(shifted, x))
            for (_, a), (_, b) in zip(shifted, replay(factors, moves), strict=True):
                np.testing.assert_array_equal(a, b)

    def test_tampered_shifts(self):
        factors = [((0,), np.array([1, 2, 3])), ((0,), np.array([2, 3, 1]))]
        for shift in ([[1, 0, 0], [0, 0, 0]], [[1, 0], [-1, 0]],
                      [[1.0, 0, 0], [-1.0, 0, 0]], [[10**10, 0, 0], [-10**10, 0, 0]]):
            with self.assertRaises(ValueError):
                apply_shift(factors, 0, shift)

    def test_reference_oracle(self):
        for root in (81, 82, 83):
            p = problem('grid', 4, root)
            values, _ = p.oracle()
            opt = int(values[0][0])
            for dual in (False, True):
                r = solve(p, dual=dual, max_nodes=2)
                self.assertLessEqual(r['lower'], opt)
                self.assertGreaterEqual(r['upper'], opt)
                self.assertTrue(audit(p, r))


class LedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = problem('grid', 8, 99001)
        cls.r = solve(cls.p, dual=True, max_nodes=1)
        if cls.r['expanded'] != 1:
            raise AssertionError('fixture did not branch')

    def make_ledger(self):
        root = copy.deepcopy(self.r['proof'][0])
        root['branch'] = None
        return Ledger(self.p, root, self.r['upper'], self.r['path'])

    def test_atomic_transaction(self):
        ledger = self.make_ledger()
        before = ledger.fingerprint()
        v = self.r['proof'][0]['branch']
        children = copy.deepcopy(self.r['proof'][1:])
        invalid = copy.deepcopy(children)
        invalid[-1]['evidence'][0]['lower'] += 1
        for bad in (children[:2], [children[0], children[0], children[2]], invalid):
            with self.assertRaises(ValueError):
                ledger.commit((), v, bad, self.r['upper'], self.r['path'])
            self.assertEqual(ledger.fingerprint(), before)
        old = ledger.snapshot()
        ledger.commit((), v, children, self.r['upper'], self.r['path'])
        self.assertEqual(old['proof'][0]['branch'], None)
        self.assertTrue(audit(self.p, ledger.snapshot()))
        self.assertEqual(ledger.snapshot()['proof'], self.r['proof'])
        with self.assertRaises(ValueError):
            ledger.commit((), v, children, self.r['upper'], self.r['path'])

    def test_cold_tamper(self):
        self.assertTrue(audit(self.p, self.r))
        for kind in ('shift', 'missing', 'duplicate', 'bound', 'upper'):
            bad = copy.deepcopy(self.r)
            if kind == 'shift':
                e = next(e for r in bad['proof'] for e in r['evidence'] if e['moves'])
                e['moves'][0][1][0][0] += 1
            elif kind == 'missing':
                bad['proof'].pop()
            elif kind == 'duplicate':
                bad['proof'].append(bad['proof'][-1])
            elif kind == 'bound':
                bad['proof'][0]['lower'] += 1
            else:
                bad['upper'] += 1
            self.assertFalse(audit(self.p, bad), kind)

    def test_equal_work(self):
        a = solve(self.p, 'full', dual=True, max_nodes=2)
        b = solve(self.p, 'incremental', dual=True, max_nodes=2)
        for k in ('lower', 'upper', 'path', 'proof', 'expanded', 'entries'):
            self.assertEqual(a[k], b[k])
        self.assertLess(b['node_checks'], a['node_checks'])

    def test_changed_factors_fail_replay(self):
        other = problem('grid', 8, 99002)
        self.assertFalse(audit(other, self.r))
        # Factor construction must be local to the selected problem.
        self.assertNotEqual(score(Relaxation(other).factors, [0]*other.n),
                            score(Relaxation(self.p).factors, [0]*self.p.n))
