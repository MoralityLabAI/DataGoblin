"""Independent causal update and prefix-survival accounting."""
from Agonist.cpu_runner.fg_x5_policy import (
    CompiledScores,
    CompiledSurvivalPolicy,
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


def test_compiled_policy_exact_score_and_causal_replay():
    import random

    rng = random.Random(177)
    table = {}
    global_cells, local_cells = {}, {}
    for tok in range(5):
        path = tuple(rng.randrange(5) for _ in range(8))
        key = (tok,)
        table[key] = (path, 10, (1.,)*8)
        for _ in range(24):
            n = rng.randrange(9)
            update(global_cells, "ctx1", path, n)
            update(local_cells, ("ctx1", key), path, n)
    # Ensure speculation is selected so updates and invalidation are exercised.
    costs = {0: 1., 1: 1.01, 2: 1.02, 4: 1.03, 8: 1.04}
    compiled = CompiledScores(global_cells, local_cells, costs)
    for online in (False, True):
        a = SurvivalPolicy(table, global_cells, local_cells, costs, no_lookup, online=online)
        b = CompiledSurvivalPolicy(table, global_cells, local_cells, costs, no_lookup,
                                   online=online, compiled=compiled)
        history = [0]
        for _ in range(40):
            # Direct exact comparison of every score, including an unseen key.
            for key in [(t,) for t in range(6)]:
                for length in (1, 2, 4, 8):
                    assert a.score("ctx1", key, length) == b.score("ctx1", key, length)
            ga, gb = a(history, 8), b(history, 8)
            assert ga == gb
            # Commit a prefix and a known mismatch, or all guesses plus next token.
            n = rng.randrange(len(ga)+1)
            next_token = (ga[n]+1) % 5 if n < len(ga) else rng.randrange(5)
            history.extend([*ga[:n], next_token])
        a.observe(history)
        b.observe(history)
        assert a.sources == b.sources and a.feedback == b.feedback
        assert a.online_local == b.online_local
        assert b.cache_hits > 0
        if online:
            assert b.cache_misses > 0
