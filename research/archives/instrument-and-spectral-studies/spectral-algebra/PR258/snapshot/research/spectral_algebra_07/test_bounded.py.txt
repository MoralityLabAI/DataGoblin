import copy
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, mini_bucket, problem
from research.spectral_algebra_06.acquire import audit
from research.spectral_algebra_07.bounded import atomic_write, isolated, solve
from research.spectral_algebra_07.compiled import StructuralCache, compile_program, evaluate


class BoundedTests(unittest.TestCase):
    def test_compiled_equivalence(self):
        cache = StructuralCache(128)
        for family, size in [('grid', 5), ('dense', 8), ('sparse', 9)]:
            p = problem(family, size, 98002)
            factors = Relaxation(p).factors
            remaining = tuple(range(1, p.n))
            for x, cap, reverse in itertools.product(range(3), (5, 7), (False, True)):
                residual = conditioned(factors, {0: x})
                _, _, order = cache.order(residual, remaining)
                order = order[::-1] if reverse else order
                self.assertEqual(cache.get(residual, order, cap), mini_bucket(residual, order, cap))
        self.assertGreater(cache.program_hits, 0)

    def test_fresh_numeric_values_and_scope_rejection(self):
        cache = StructuralCache(1)
        f = [((0,), np.array([1, 2, 3], dtype=np.int64))]
        self.assertEqual(cache.get(f, (0,), 3)[0], 1)
        f[0][1][0] = 9
        self.assertEqual(cache.get(f, (0,), 3)[0], 2)
        self.assertEqual(cache.program_hits, 1)
        p = compile_program(((0,),), (0,), 3)
        with self.assertRaises(ValueError):
            evaluate(p, [((1,), np.array([1, 2, 3]))])
        with self.assertRaises(ValueError):
            evaluate(p, [((0,), np.array([1, 2]))])

    def test_exact_oracle(self):
        p = problem('grid', 4, 98000)
        values, _ = p.oracle()
        opt = int(values[0][0])
        for policy in ('direct', 'threshold', 'portfolio', 'direct_uncached'):
            r = solve(p, policy, max_nodes=3)
            self.assertLessEqual(r['lower'], opt)
            self.assertGreaterEqual(r['upper'], opt)
            self.assertTrue(audit(p, r))

    def test_equal_work(self):
        p = problem('grid', 7, 95000)
        a = solve(p, 'direct', max_nodes=2)
        b = solve(p, 'direct_uncached', max_nodes=2)
        for k in ('lower', 'upper', 'path', 'proof', 'expanded', 'entries'):
            self.assertEqual(a[k], b[k])
        self.assertGreater(a['program_hits'], 0)

    def test_atomic_publication_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'state.json'
            atomic_write(p, {'lower': 3})
            original = p.read_bytes()
            with self.assertRaises(TypeError):
                atomic_write(p, {'bad': object()})
            self.assertEqual(p.read_bytes(), original)

    def test_interrupted_worker(self):
        # An extremely short CPU timer may kill before a checkpoint, which must be unresolved.
        r = isolated('grid', 10, 98000, 'direct', 0.0001)
        if r['status'] == 'verified':
            self.assertTrue(audit(problem('grid', 10, 98000), r))
        else:
            self.assertEqual(r['status'], 'unresolved')
            self.assertNotIn('upper', r)

    def test_tampering(self):
        p = problem('grid', 7, 95000)
        r = solve(p, 'direct', max_nodes=1)
        bad = copy.deepcopy(r)
        bad['proof'][0]['lower'] += 1
        self.assertFalse(audit(p, bad))
