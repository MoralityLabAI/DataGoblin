import random
from dec_diagnostic import generate, solve_distance, solve_balls, world


def test_repetition_for_corruption():
    s = {'predictions': [[0,0,0],[1,1,1]], 'costs': [1,1,1], 'budget': 3, 't': 1}
    assert solve_distance(s) == solve_balls(s) == {'selected':[0,1,2], 'cost':3, 'min_distance':3, 'closest_pair':[0,1]}


def test_infeasible():
    s = {'predictions': [[0,0,0],[1,1,1]], 'costs': [1,1,1], 'budget': 2, 't': 1}
    assert solve_distance(s) == solve_balls(s) == {'selected':None, 'max_distance':2, 'witness':[0,1], 'witness_cost':2, 'closest_pair':[0,1]}


def test_indistinguishable():
    s = {'predictions': [[0,1],[0,1],[1,0]], 'costs': [1,2], 'budget': 3, 't': 0}
    assert solve_distance(s) == solve_balls(s) == {'selected':None, 'max_distance':0, 'witness':[], 'witness_cost':0, 'closest_pair':[0,1]}


def test_ties():
    s = {'predictions': [[0,0,0],[1,1,1]], 'costs': [2,1,1], 'budget': 3, 't': 0}
    assert solve_distance(s) == solve_balls(s) == {'selected':[1], 'cost':1, 'min_distance':1, 'closest_pair':[0,1]}


def test_zero_budget():
    s = {'predictions': [[0],[1]], 'costs': [1], 'budget': 0, 't': 0}
    assert solve_distance(s) == solve_balls(s) == {'selected':None, 'max_distance':0, 'witness':[], 'witness_cost':0, 'closest_pair':[0,1]}


def test_random():
    for seed in range(12):
        s = world(random.Random(seed), seed % 2 == 0)
        assert solve_distance(s) == solve_balls(s)


def test_generation():
    a, r = generate(4, 2)
    assert (a,r) == generate(4,2)
    assert len(a) == 4 and r['unique_root_hashes'] == 6
    assert all(x['split'] == 'train_candidate' for x in a)
