"""Independent numerical checks and adversarial certificate-cover tests."""

from fractions import Fraction as F
from random import Random

import mpmath as mp

from mixture_cert import UNIT, bound, evaluate, midpoint, search, verify
from panel14 import fixture, numeric


def m(x):
    return mp.mpf(x.numerator)/x.denominator


def oracle(states, constraints, point):
    gains, kls = [], []
    for z, a, b, r in states:
        old, d1, d2, rewards = [list(map(m,v)) for v in (z,a,b,r)]
        new = [x+m(point[0])*y+m(point[1])*w for x,y,w in zip(old,d1,d2,strict=True)]
        p,q = [[mp.exp(x)/sum(mp.exp(y) for y in logits) for x in logits] for logits in (old,new)]
        gains.append(sum((v-u)*r0 for u,v,r0 in zip(p,q,rewards,strict=True)))
        kls.append(sum(u*mp.log(u/v) for u,v in zip(p,q,strict=True)))
    return sum(gains)/len(gains),[sum(m(w)*k for w,k in zip(ws,kls,strict=True)) for ws,_ in constraints]


def test_box_bounds():
    rng=Random(3990)
    with mp.workdps(80):
        for seed in range(6):
            states,cons=fixture(4000+seed,'random')
            for _ in range(4):
                box=tuple(tuple(sorted(F(rng.randrange(17),16) for _ in range(2))) for _ in range(2))
                lam=tuple(F(rng.randrange(6),2) for _ in cons)
                upper,center,gain,_=bound(states,cons,box,lam,48)
                g,_=oracle(states,cons,center)
                assert m(gain[0])-mp.mpf('1e-70')<=g<=m(gain[1])+mp.mpf('1e-70')
                for _ in range(8):
                    p=tuple(a+(b-a)*F(rng.randrange(17),16) for a,b in box)
                    g,k=oracle(states,cons,p)
                    if all(x<=m(b) for x,(_,b) in zip(k,cons,strict=True)):
                        assert upper is not None and g<=m(upper)+mp.mpf('1e-70')


def test_certificate_and_cover():
    states,cons=fixture(4100,'complementary')
    _,_,lam,points,_=numeric(states,cons)
    tol=F(1,1000)
    c=search(states,cons,multipliers=lam,witnesses=points,tolerance=tol)
    evaluate.cache_clear()
    assert verify(states,cons,c) and c['upper']-c['lower']<=tol
    assert not verify(states,cons,{**c,'leaves':c['leaves'][1:]})
    assert not verify(states,cons,{**c,'leaves':c['leaves']+c['leaves'][:1]})
    assert not verify(states,cons,{**c,'upper':c['lower']-1})
    assert not verify(states,cons,{**c,'point':(F(1),F(1))})
    partial=search(states,cons,max_boxes=1)
    assert verify(states,cons,partial) and partial['upper']-partial['lower']>tol
    axis=(UNIT[0],(F(0),F(0)))
    ac=search(states,cons,domain=axis,tolerance=tol)
    assert verify(states,cons,ac,axis) and c['lower']>ac['upper']


def test_constant_and_shift():
    s,c=fixture(4200,'random')
    shifted=tuple(tuple(tuple(x+F(10**20) for x in row) for row in state) for state in s)
    assert evaluate(s,midpoint(UNIT),40)==evaluate(shifted,midpoint(UNIT),40)
    flat=tuple((z,(F(5),)*len(z),(F(-7),)*len(z),r) for z,a,b,r in s)
    out=search(flat,c,max_boxes=1)
    assert verify(flat,c,out) and out['upper']-out['lower']<F(1,1000)
