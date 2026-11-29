"""Independent causal update and prefix-survival accounting."""
from Agonist.cpu_runner.fg_x5_policy import (
    SurvivalPolicy,
    estimate,
    offline_survival,
    prefix_acceptance,
    update,
)


def no_lookup(history, limit):
    return []


def test_prefix_survival_counts_rejected_tail():
    cells = {}
    update(cells, "ctx", [1, 2, 3, 4], 2)
    assert cells["ctx"][:4] == [[1, 1], [1, 1], [0, 1], [0, 1]]
    assert prefix_acceptance([1, 2, 3], [1, 9, 3]) == 1


def test_causal_rejection_feedback():
    table = {(8,): ((1, 2, 3, 4, 5, 6, 7, 8), 12, (1.,)*8)}
    global_cells, local_cells = {}, {}
    for _ in range(10):
        update(global_cells, "ctx1", table[(8,)][0], 8)
        update(local_cells, ("ctx1", (8,)), table[(8,)][0], 8)
    costs = {0: 1., 1: 1.1, 2: 1.3, 4: 1.6, 8: 2.}
    p = SurvivalPolicy(table, global_cells, local_cells, costs, no_lookup, online=True)
    history = [4, 8]
    assert len(p(history, 8)) == 8
    assert p.feedback == 0
    p.observe(history)
    assert p.feedback == 0
    p.observe([4, 8, 1, 99])
    assert p.feedback == 1 and p.feedback_accepted == 1
    assert p.online_local[("ctx1", (8,))][:3] == [[1, 1], [0, 1], [0, 1]]
    before = estimate(global_cells, local_cells, {}, {}, "ctx1", (8,), 8)
    after = estimate(global_cells, local_cells, p.online_global, p.online_local, "ctx1", (8,), 8)
    assert after < before
    p.observe([4, 8, 1, 99, 3, 4])
    assert p.feedback == 1
    other = SurvivalPolicy(table, global_cells, local_cells, costs, no_lookup, online=True)
    assert other.online_local == {} and other.feedback == 0


def test_calibration_all_context_orders():
    path = tuple([2, 1]*4)
    table = {(1,): (path, 20, (1.,)*8), (2, 1): (path, 20, (1.,)*8)}
    g, loc = offline_survival(table, [([2, 1]*4, [2, 1]*12)], no_lookup)
    assert set(g) == {"ctx1", "ctx2"}
    assert g["ctx1"] == g["ctx2"]
    assert loc[("ctx2", (2, 1))][7][0] > 0
