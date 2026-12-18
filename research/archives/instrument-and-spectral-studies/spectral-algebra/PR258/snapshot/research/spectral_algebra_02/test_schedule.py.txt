import unittest

from research.spectral_algebra_02 import schedule as s


class ScheduleTests(unittest.TestCase):
    def test_basis_conversion(self):
        for a in range(6):
            for b in range(6):
                for x in range(4):
                    self.assertEqual(s.convert(b, a, s.convert(a, b, x)), x)

    def test_all_local_transitions(self):
        for m in range(4, 8):
            for a in range(6):
                for b in range(6):
                    for c in range(6):
                        for fused in (False, True):
                            _, _, _, ts = s.choices(m, a, b, c, 4, fused)
                            for x in range(4):
                                for y in range(4):
                                    u, v = (x, y) if fused else (s.convert(a, c, x), s.convert(b, c, y))
                                    result = s.gym.linear(s.BASES[c], s.gym.evaluate(ts, u, v))
                                    expect = s.gym.mul(s.gym.linear(s.BASES[a], x), s.gym.linear(s.BASES[b], y), m, 2)
                                    self.assertEqual(result, expect)

    def test_quotient_matches_oracle(self):
        for graph in s.GRAPHS.values():
            m = tuple(4 + i % 4 for i in range(len(graph)))
            for fused in (False, True):
                expected, full = s.solve(graph, m, 4, fused, None)
                result, compact = s.solve(graph, m, 4, fused, None, compact=True)
                self.assertEqual(expected, result)
                self.assertLess(compact, full)
                self.assertTrue(s.verify(graph, m, 4, fused, result))

    def test_cost_tamper(self):
        graph = s.GRAPHS['diamond']
        result, _ = s.solve(graph, 5, 4, True, None)
        self.assertFalse(s.verify(graph, 5, 4, True, (result[0] + 1, *result[1:])))


if __name__ == '__main__':
    unittest.main()
