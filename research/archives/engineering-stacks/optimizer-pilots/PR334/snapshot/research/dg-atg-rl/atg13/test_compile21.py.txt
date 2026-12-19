from dataclasses import replace
from fractions import Fraction as F

from algebraic20 import Q, S, T, Policy, fixtures
from compile21 import bernstein, bounds, check_cover, compile_rule, cover, exact_check, verify


def test_bernstein_and_cover():
    p=(S-Q(1,3))**2+(T-Q(3,2))**2+Q(1,100)
    a,b=bounds(bernstein(p,F(1),F(2)))
    for i in range(9):
        for j in range(9):
            v=F(p.subs({S:Q(i,8),T:1+Q(j,8)}))
            assert a<=v<=b
    paths,_=cover((p,),F(1),F(2))
    assert paths and len(paths)>1 and check_cover((p,),F(1),F(2),paths)
    assert not check_cover((p,),F(1),F(2),paths[:-1])
    assert cover((-p,),F(1),F(2))[0] is None


def test_compiled_policy():
    for name,p in fixtures():
        if name not in ('multiclass','varying_odds'):
            continue
        c=compile_rule(p)
        assert verify(p,c)
        r=c['rule']
        assert r.signed_bits()<=64
        assert sum(r.counts(0))==1<<r.prob_bits
        scale=1<<r.state_bits
        for k in range(0,scale+1,scale//32):
            exact_check(p,r,k)
            if k<scale:
                exact_check(p,r,k,Q(2*k+1,2*scale))
        assert not verify(p,{**c,'paths':()})
        assert not verify(p,{**c,'qmin':c['qmin']*2})
        assert not verify(p,{**c,'rule':replace(r,odds_num=r.odds_num+1)})
        assert not verify(p,{**c,'rule':replace(r,weights=tuple(tuple(2*v for v in row) for row in r.weights))})


def test_equality_and_narrow_margin():
    p=dict(fixtures())
    assert compile_rule(p['log2'])['status']=='no_open_cell'
    assert compile_rule(p['sqrt2'])['status']=='no_open_cell'
    assert compile_rule(p['log2_gap'])['status']=='unsat'
    narrow=Policy((1,1),(0,1),(0,1),Q(1,6)-Q(1,1024),Q(1,6)+Q(1,1024),Q(2),'kl')
    assert compile_rule(narrow,odds_ladder=(2,),prob_ladder=(8,))['status']=='unknown'
    c=compile_rule(narrow)
    assert c['status']=='compiled' and verify(narrow,c)
    exact_check(narrow,c['rule'],0)
    assert c['rule'].odds_bits>2 and c['rule'].prob_bits>8
