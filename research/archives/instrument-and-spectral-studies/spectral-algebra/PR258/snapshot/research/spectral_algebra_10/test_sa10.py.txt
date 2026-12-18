import copy
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.spectral_algebra_05.structural import mini_bucket, score
from research.spectral_algebra_09.r1cs import Circuit
from research.spectral_algebra_10 import export, split
from research.spectral_algebra_10.synthesis import SharedCircuit, isolated


class QualificationTests(unittest.TestCase):
    def test_split_bound_and_replay(self):
        rng = np.random.default_rng(101)
        for _ in range(30):
            f = [((0, 1), rng.integers(-5, 10, (3, 3))),
                 ((0, 2), rng.integers(-5, 10, (3, 3))),
                 ((1, 2), rng.integers(-5, 10, (3, 3)))]
            order = (0, 1, 2)
            optimum = min(score(f, a) for a in itertools.product(range(3), repeat=3))
            lower, moves, _ = split.evaluate(f, order, 2)
            self.assertLessEqual(lower, optimum)
            self.assertEqual(split.evaluate(f, order, 2, moves)[0], lower)
            self.assertEqual(split.evaluate(f, order, 3)[0], optimum)
            self.assertLessEqual(mini_bucket(f, order, 2)[0], optimum)
            bad = copy.deepcopy(moves)
            bad[0]['shifts'][0][0] += 1
            with self.assertRaises(ValueError):
                split.evaluate(f, order, 2, bad)
            with self.assertRaises(ValueError):
                split.evaluate(f, order, 2, [])

    def test_multioutput_sharing(self):
        c = SharedCircuit(4)
        x, y = c.parities([[1, 2, 3], [1, 2, 4]])
        self.assertEqual(c.xor_count, 3)
        self.assertIsNone(c.parity([1, 1]))
        self.assertEqual(c.gate('and', 1, 1), 1)
        c.output((x, y))
        for a,b,d,e in itertools.product(range(2), repeat=4):
            self.assertTrue(c.check(c.witness((a,b,d,e),(a^b^d,a^b^e))))

    def test_binary_roundtrip(self):
        for cls in (Circuit, SharedCircuit):
            c, cases = isolated(11, 'rank', cls)
            for a,b in cases:
                r,w,bad,pub=export.encode(c,c.witness(a,b))
                self.assertTrue(export.check_binary(r,w))
                self.assertFalse(export.check_binary(r,bad))
                self.assertEqual(pub,list(b))
                with self.assertRaises(ValueError):
                    export.check_binary(r[:-1],w)

    def test_fixture_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            rows=export.run(d)
            self.assertEqual(len(rows),6)
            self.assertLess(max(r['constraints'] for r in rows),256)
            for row in rows:
                root=Path(d)/row['name']
                self.assertTrue(export.check_binary(root.with_suffix('.r1cs').read_bytes(),root.with_suffix('.wtns').read_bytes()))
                self.assertFalse(export.check_binary(root.with_suffix('.r1cs').read_bytes(),root.with_suffix('.bad.wtns').read_bytes()))
