import unittest

from research.spectral_algebra_03.gauge import GaugeProblem
from research.spectral_algebra_03.learn import instance
from research.spectral_algebra_04.eliminate import ScopeLimit, eliminate


class EliminationTests(unittest.TestCase):
    def test_exact(self):
        for width in (2, 3, 4):
            graph, mod = instance(width, 97000 + width, 6)
            p = GaugeProblem(graph, mod, 4)
            values, _ = p.oracle()
            result = eliminate(p)
            self.assertEqual(result['score'], int(values[0][0]))
            self.assertEqual(sorted(result['order']), list(range(p.n)))
            self.assertTrue(p.verify(result['score'], result['path']))

    def test_scope_cap(self):
        graph, mod = instance(3, 97012, 6)
        p = GaugeProblem(graph, mod, 4)
        with self.assertRaises(ScopeLimit):
            eliminate(p, max_scope=1)

    def test_alternate_order_resolves_blocked_root(self):
        graph, mod = instance(24, 86404, 16)
        p = GaugeProblem(graph, mod, 4)
        result = eliminate(p, max_scope=12)
        self.assertLessEqual(result['max_scope'], 12)
        self.assertTrue(p.verify(result['score'], result['path']))


if __name__ == '__main__':
    unittest.main()
