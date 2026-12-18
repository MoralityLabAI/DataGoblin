import numpy as np

from datagoblin.hillclimb import filtration_curation as c


def test_equal_row_budgets():
    rng = np.random.default_rng(5)
    x, y = rng.random((200, 27)), rng.normal(size=200)
    pilot = set(np.random.default_rng(5).choice(200, 64, replace=False))
    for arm in c.ARMS:
        ids = c.select(x, y, 128, 5, arm)
        assert len(ids) == len(set(ids)) == 128
        assert pilot <= set(ids)
        assert (ids >= 0).all() and (ids < len(y)).all()
        assert np.array_equal(ids, c.select(x, y, 128, 5, arm))
