"""Small deterministic regression tests; full campaigns are run separately."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('creative_induction_tail_gym', Path(__file__).with_name('gym.py'))
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class CreativeInductionTest(unittest.TestCase):
    def fixture(self, terms):
        return dict(seed=1, family='fixture', n=12, price=1, tag=0, confidence=0,
                    source=[15, 240, 3840], target=terms)

    def test_cross_witness(self):
        o = ci.Oracle(self.fixture([0, 5, 16]))
        self.assertEqual(o.diff(0, 3, 12), 1)
        u, v = ci.split_cross(o, 3, 12)
        self.assertEqual((u, v), (1, 4))
        self.assertEqual(o.events[-1][0], 'witness')

    def test_overlapping_repair(self):
        w = self.fixture([0, 3, 31, 256])
        o = ci.Oracle(w)
        ci.install(o, list(ci.bits((1 << o.n)-1)))
        class Probes:
            def __init__(self):
                self.i = 0
            def randrange(self, _):
                self.i += 1
                return (3, 31)[self.i % 2]
        ci.residual(o, Probes())
        self.assertEqual(o.model, set(w['target']))
        self.assertGreater(sum(e[0] == 'subcube' for e in o.events), 0)
        for x in range(1 << o.n):
            self.assertEqual(ci.evaluate(o.model, x), ci.evaluate(w['target'], x))

    def test_budget_and_cache(self):
        w = self.fixture([3])
        w['price'] = 4
        o = ci.Oracle(w)
        for x in range(ci.CAP // 4):
            o.ask(x)
        self.assertEqual(o.ask(0), 0)
        with self.assertRaises(ci.Exhausted):
            o.ask(ci.CAP // 4)
        self.assertEqual(o.cost, ci.CAP)
        self.assertEqual(len(o.cache), ci.CAP // 4)

    def test_all_arms_replay(self):
        for family in ('motif', 'chain', 'unseen'):
            w = ci.world(44, family, 12, 1)
            for arm in ci.ARMS:
                with self.subTest(family=family, arm=arm):
                    r = ci.episode(w, arm, {}, {})
                    ci.verify(w, r)
                    self.assertEqual(r, ci.episode(w, arm, {}, {}))

    def test_four_split_disjoint(self):
        used = set()
        splits = [ci.worlds(10000, 2, ci.FAMILIES, used),
                  ci.worlds(100000, 4, ci.FAMILIES + ('unseen',), used),
                  ci.worlds(200000, 3, ci.FAMILIES, used),
                  ci.worlds(300000, 4, ci.FAMILIES + ('unseen',), used)]
        self.assertEqual([len(s) for s in splits], [72, 168, 108, 168])
        self.assertEqual(len(used), sum(map(len, splits)))
        self.assertTrue(all(w['family'] != 'unseen' for w in splits[0]+splits[2]))


if __name__ == '__main__':
    unittest.main()
