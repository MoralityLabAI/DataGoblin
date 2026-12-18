import unittest

from research.spectral_algebra_01 import gym


class ExactTests(unittest.TestCase):
    def test_index_and_frontiers(self):
        result = gym.run()
        self.assertEqual(result['indexed_tensors'], 256)
        self.assertEqual(result['enumerated_subsets'], 20854)
        ranks = [c['fixed_frontier'][0]['rank'] for c in result['cases'][:4]]
        self.assertEqual(ranks, [3, 3, 2, 3])
        for case in result['cases'][:4]:
            self.assertEqual(case['fixed_frontier'][0]['rank'], case['native_frontier'][0]['rank'])
            self.assertLessEqual(case['external_frontier'][0]['xor_external'], case['fixed_frontier'][0]['xor_native'])

    def test_all_basis_and_mutation(self):
        self.assertEqual(len(list(gym.bases(2))), 6)
        self.assertEqual(len(list(gym.bases(3))), 168)
        terms = gym.schoolbook(7, (1, 2))
        self.assertTrue(gym.verify(terms, 7, (1, 2)))
        self.assertFalse(gym.verify(terms[:-1], 7, (1, 2)))
        self.assertFalse(gym.verify(((0, 1, 1),), 7, (1, 2)))
        self.assertFalse(gym.verify(terms, 7, (1, 1)))
        self.assertFalse(gym.verify(terms, 3, (1, 2)))

    def test_field_lower_bounds(self):
        self.assertEqual(gym.field_lower_bound(7, 2), 3)
        self.assertEqual(gym.field_lower_bound(11, 3), 6)
        self.assertEqual(gym.field_lower_bound(13, 3), 6)
        self.assertIsNone(gym.field_lower_bound(8, 3))
        for modulus in (11, 13):
            self.assertEqual(len(gym.pairwise(modulus, 3)), 6)

    def test_pairwise(self):
        for modulus in range(8, 16):
            terms = gym.pairwise(modulus, 3)
            self.assertLessEqual(len(terms), 6)
            self.assertTrue(gym.verify(terms, modulus, (1, 2, 4)))


if __name__ == '__main__':
    unittest.main()
