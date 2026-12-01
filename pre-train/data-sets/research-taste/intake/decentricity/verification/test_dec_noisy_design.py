from fractions import Fraction as F
import random
import pytest
from dec_noisy_design import solve_posterior, solve_mass, signature, world, generate


def fixture():
    return {'weights':[1,1], 'p1':[[1],[9]], 'costs':['1/100'], 'budget':1}


def test_exact_informative_measurement():
    s=fixture()
    assert solve_posterior(s)==solve_mass(s)=={'action':0,'utility':'81/100','stop_utility':'1/2','gain':'31/100'}


def test_stop_and_tie():
    s=fixture(); s['costs']=['8/25']
    assert solve_posterior(s)==solve_mass(s)=={'action':None,'utility':'1/2','stop_utility':'1/2','gain':'0'}
    s['budget']=0; s['costs']=['1/100']
    assert solve_posterior(s)==solve_mass(s)=={'action':None,'utility':'1/2','stop_utility':'1/2','gain':'0'}


def test_uninformative_signal():
    s=fixture(); s['p1']=[[9],[9]]
    assert solve_posterior(s)==solve_mass(s)=={'action':None,'utility':'1/2','stop_utility':'1/2','gain':'0'}


def test_smallest_index_tie():
    s=fixture(); s['p1']=[[1,1],[9,9]]; s['costs']=['1/100','1/100']
    assert solve_posterior(s)==solve_mass(s)
    assert solve_mass(s)['action']==0


def test_invariance():
    s=world(random.Random(4), True)
    t=dict(s, weights=[w*3 for w in reversed(s['weights'])],p1=[[10-x if j==0 else x for j,x in enumerate(row)] for row in reversed(s['p1'])])
    assert signature(s)==signature(t)
    assert solve_posterior(s)==solve_posterior(t)==solve_mass(t)
    t['costs']=list(t['costs']); t['costs'][0]='3/7'
    assert signature(s)!=signature(t)


def test_reject_bad_inputs():
    for bad in (dict(fixture(),weights=[0,1]),dict(fixture(),budget=2),dict(fixture(),p1=[[0],[9]]),dict(fixture(),costs=['0'])):
        for solve in (solve_posterior,solve_mass):
            with pytest.raises(ValueError): solve(bad)


def test_randomized_and_budget_monotonicity():
    for seed in range(24):
        s=world(random.Random(seed),bool(seed%2)); a=solve_posterior(s)
        assert a==solve_mass(s)
        assert F(a['gain'])>=0
        assert F(a['utility'])>=F(solve_posterior(s,1)['utility'])


def test_generator_replay():
    rows,receipt=generate(4,2)
    assert (rows,receipt)==generate(4,2)
    assert len(rows)==4 and receipt['unique_root_hashes']==6
    assert all(r['split']=='train_candidate' and r['status']=='candidate_not_admitted' for r in rows)
