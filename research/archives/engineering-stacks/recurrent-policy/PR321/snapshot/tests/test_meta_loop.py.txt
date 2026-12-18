import random

from datagoblin.training_gym import meta_loop as m


def test_all_arms_and_caps():
    for family in (*m.TRAIN, *m.HOLDOUT):
        for i in range(16):
            p = m.problem(family, 3, i)
            for arm in m.ARMS:
                score, visits = m.execute(p, arm)
                assert 0 <= score <= 1
                assert 0 <= visits <= p[3]
            n, root, edges, _ = p
            for arm in m.ARMS:
                assert m.execute((n, root, edges, len(edges) * n), arm)[0] == 1


def test_episode_and_replay():
    rows = m.training(1, 8)
    p = m.problem("cyclic", 2, 0)
    for mode in ("random", "fixed", "direction", "static", "adaptive"):
        value, visits, receipts = m.episode(p, mode, rows, random.Random(0))
        assert len(receipts) == 2
        assert value == max(receipts.values())
        assert visits <= 2 * p[3]
    assert m.report(1, 2, 4) == m.report(1, 2, 4)
    assert m.report(1, 2, 4)["promotion_authorized"] is False
