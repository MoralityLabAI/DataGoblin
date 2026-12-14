from dataclasses import replace
from fractions import Fraction as F
from random import Random

import pytest
import sympy as sp

from algebraic20 import S, T, Q, Policy, fixtures as single_fixtures
from compile21 import compile_rule as single_compile, verify as single_verify
from runtime21 import Rule as SingleRule
from two_odds22 import (CENTERS, U, Rule, check, compile_rule, cover, fixtures, native,
                        oracle, signed_bits, tensor, verify)


def lift(r: SingleRule):
    return Rule(r.weights,tuple((e,0) for e in r.exponents),(r.odds_num,1),(r.odds_bits,0),r.prob_bits,r.state_bits)


def exact_check(p,r,counts,state,true_state):
    s=sp.Rational(true_state)
    assert abs(F(s)-F(state,1<<r.sb))<=F(1,1<<(r.sb+1))
    w=[F(sp.sympify(x).subs(S,s)) for x in p.weights]
    old=[x/sum(w) for x in w]
    q=[F(x,1<<r.pb) for x in counts]
    assert min(q)>0 and sum(q)==1
    for reward,lo,hi in p.rewards:
        gain=sum((b-a)*F(sp.sympify(x).subs(S,s)) for a,b,x in zip(old,q,reward,strict=True))
        assert F(sp.sympify(lo).subs(S,s))<=gain<=F(sp.sympify(hi).subs(S,s))
    assert sum(a*a/b for a,b in zip(old,q,strict=True))<=F(sp.sympify(p.ratio).subs(S,s))


def test_tensor_cover():
    p=(S-F(1,3))**2+(T-F(3,2))**2+(U-F(3,2))**2+F(1,100)
    box=((F(0),F(1)),(F(1),F(2)),(F(1),F(2)))
    b=tensor(p,box)
    for s in (F(0),F(1,3),F(1)):
        for t in (F(1),F(3,2),F(2)):
            for u in (F(1),F(3,2),F(2)):
                assert min(b.values())<=F(p.subs({S:s,T:t,U:u}))<=max(b.values())
    paths=cover((p,),box)
    assert paths and len(paths)>1 and check((p,),box,paths)
    assert not check((p,),box,paths[:-1])
    assert cover((-p,),box) is None


def test_two_odds_and_native(tmp_path):
    run=native(tmp_path/'kernel.so')
    for name,p in fixtures():
        c=compile_rule(p,CENTERS if name!='equality' else ((F(2),F(2)),))
        if name=='equality':
            assert c['status']=='unknown'
            continue
        assert c['status']=='compiled' and verify(p,c)
        r=c['rule']; assert signed_bits(r)<=64
        assert not verify(p,{**c,'paths':()})
        assert not verify(p,{**c,'rule':replace(r,weights=tuple(tuple(v*2 for v in w) for w in r.weights))})
        for state in range((1<<r.sb)+1):
            out=run(r,state)
            assert out==oracle(r,state)
            if state%128==0:
                exact_check(p,r,out,state,F(state,1<<r.sb))
                if state<1<<r.sb:
                    exact_check(p,r,out,state,F(2*state+1,1<<(r.sb+1)))


def test_legacy_and_failure(tmp_path):
    run=native(tmp_path/'kernel.so')
    narrow=Policy((1,1),(0,1),(0,1),Q(1,6)-Q(1,1024),Q(1,6)+Q(1,1024),Q(2),'kl')
    for name,p in (*single_fixtures(),('narrow',narrow)):
        if name not in ('multiclass','varying_odds','narrow'):
            continue
        c=single_compile(p); assert single_verify(p,c)
        r=lift(c['rule'])
        for state in range((1<<r.sb)+1):
            assert run(r,state)==oracle(r,state)==c['rule'].counts(state)
    r=Rule(((1,), (1,)),((0,0),(1,1)),(1,1),(0,0),8,12)
    assert run(r,0)==(128,128)
    # Remainder tie is assigned by action index.
    tie=replace(r,weights=((1,),(1,),(1,)),exponents=((0,0),)*3)
    assert run(tie,0)==(86,85,85)
    with pytest.raises(OverflowError):
        run(replace(r,weights=((1<<62,),(1,))),0)
    with pytest.raises(OverflowError):
        run(replace(r,nums=(1<<62,1<<62)),0)
    for bad in (replace(r,sb=31),replace(r,exponents=((0,0),)),replace(r,weights=((1,),(-1,)))):
        with pytest.raises(ValueError):
            run(bad,0)
    with pytest.raises(ValueError):
        run(r,(1<<r.sb)+1)


def test_random_checked_kernel(tmp_path):
    run=native(tmp_path/'kernel.so')
    rng=Random(2222)
    for _ in range(200):
        n=rng.randint(2,8)
        weights=tuple((40,rng.randint(-10,10),rng.randint(-10,10)) for _ in range(n))
        exponents=tuple(tuple(rng.randrange(3) for _ in range(2)) for _ in range(n))
        r=Rule(weights,exponents,(rng.randrange(4,12),rng.randrange(4,12)),(2,2),8,6)
        assert signed_bits(r)<=64
        for state in (0,1,32,63,64):
            assert run(r,state)==oracle(r,state)
