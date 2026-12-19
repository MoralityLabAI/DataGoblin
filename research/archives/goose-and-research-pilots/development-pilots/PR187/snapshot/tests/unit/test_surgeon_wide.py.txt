from random import Random

from datagoblin.environments import surgeon_wide as sw


def test_bit_parallel_extraction():
    assert sw.differential() == 4608
    assert all(row['checks'] == row['width'] for row in sw.extraction_benchmark())


def test_pruning_preserves_exact_value_on_random_truth_tables():
    rng = Random(42)
    for n in (3, 4, 5):
        for _ in range(24):
            masks = sw.normalize(rng.getrandbits(1 << n) for _ in range(3))
            cold, pruned = sw.Planner(False), sw.Planner(True)
            for h in range(n + 1):
                assert cold.solve(n, masks, h)[:2] == pruned.solve(n, masks, h)[:2]


def test_irrelevant_field_and_local_query_witness():
    n = 5
    masks = sw.build(n, ((0, (2, -4)),))
    live, reduced = sw.reduce_axes(n, masks)
    assert live == (1, 3)
    assert reduced == sw.build(2, ((0, (1, -2)),))
    a, b, i = sw.Planner(True).solve(n, masks, 2)
    assert a == 8
    assert b == -48
    assert i in live


def test_wide_benchmark_preserves_values_and_queries():
    rows = sw.benchmark()
    sparse = [r for r in rows if r['cohort'] == 'sparse' and r['width'] == 12]
    assert sparse[1]['backups'] < sparse[0]['backups']
    assert any(r['width'] == 16 and r['roots'] == 18 for r in rows)
