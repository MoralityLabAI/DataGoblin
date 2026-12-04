from fractions import Fraction as F
import random
from dec_research_budget import (generate, coverage_enum, coverage_dp, coverage_greedy,
    coverage_world, effect_direct, effect_reweight, effect_world, arb_odds, arb_joint, arb_world)


def test_replay_and_disjoint_roots():
    a, r = generate(8, 4)
    assert (a, r) == generate(8, 4)
    assert len(a) == 24 and r['unique_root_hashes'] == 36
    assert len({x['root_sha256'] for x in a}) == 24
    assert min(x['root_seed'] for x in a) > 43261201
    assert all(x['split'] == 'train_candidate' and x['status'] == 'candidate_not_admitted' for x in a)


def test_greedy_overlap_trap():
    s = {'weights':[6,5,5], 'budget':4, 'experiments':[
        {'cost':3,'branches':[0,1]}, {'cost':2,'branches':[0]}, {'cost':2,'branches':[1,2]}]}
    assert coverage_enum(s) == coverage_dp(s) == {'selected':[1,2],'cost':4,'covered_weight':16}
    # Greedy marginal ratio actually picks experiment 2, then 1 in this fixture.
    # A separate trap below forces a ratio mistake.
    t = {'weights':[7,6,6], 'budget':4, 'experiments':[
        {'cost':1,'branches':[0]}, {'cost':2,'branches':[0,1]}, {'cost':2,'branches':[2]}]}
    assert coverage_enum(t) == coverage_dp(t) == {'selected':[1,2],'cost':4,'covered_weight':19}
    assert coverage_greedy(t)['covered_weight'] < 19


def test_coverage_ties_and_empty_budget():
    s = {'weights':[1,1], 'budget':2, 'experiments':[
        {'cost':1,'branches':[0]}, {'cost':1,'branches':[0]}, {'cost':2,'branches':[0]}]}
    assert coverage_enum(s) == coverage_dp(s) == {'selected':[0],'cost':1,'covered_weight':1}
    s['budget']=0
    assert coverage_enum(s) == coverage_dp(s) == {'selected':[],'cost':0,'covered_weight':0}


def test_coverage_randomized():
    for seed in range(60):
        s=coverage_world(random.Random(seed), bool(seed%2))
        assert coverage_enum(s)==coverage_dp(s)
        assert coverage_greedy(s)['covered_weight'] <= coverage_enum(s)['covered_weight']


def test_simpson_reversal():
    s={'strata':[{'treated_n':10,'treated_y':9,'control_n':100,'control_y':80,'target_weight':1},
                 {'treated_n':100,'treated_y':20,'control_n':10,'control_y':1,'target_weight':1}]}
    r=effect_direct(s)
    assert r==effect_reweight(s)
    assert F(r['standardized_difference'])==F(1,10)
    assert F(r['pooled_difference'])<0


def test_effect_randomized():
    for seed in range(60):
        s=effect_world(random.Random(seed),bool(seed%2))
        assert effect_direct(s)==effect_reweight(s)


def test_arbitration_copy_invariance_and_flip():
    s={'prior':'1/2','sources':[{'reliability':'9/10','judgment':1,'copies':1},
                               {'reliability':'3/5','judgment':0,'copies':10}]}
    r=arb_odds(s)
    assert r==arb_joint(s)=={'posterior':'6/7','chosen':1}
    assert arb_odds(s,True)['chosen']==0
    s['sources'][1]['copies']=100
    assert arb_odds(s)==arb_joint(s)==r


def test_arbitration_exact_tie():
    s={'prior':'1/2','sources':[{'reliability':'4/5','judgment':1,'copies':4},
                               {'reliability':'4/5','judgment':0,'copies':1}]}
    assert arb_odds(s)==arb_joint(s)=={'posterior':'1/2','chosen':0}


def test_arbitration_randomized():
    for seed in range(100):
        s=arb_world(random.Random(seed),bool(seed%2))
        assert arb_odds(s)==arb_joint(s)
