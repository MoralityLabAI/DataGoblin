"""Numerical cross-checks and adversarial cover mutations."""
from fractions import Fraction as F
from random import Random

import mpmath as mp

from robust19 import bounds, fixtures, search, verify


def test_enclosures():
    rng=Random(9200)
    with mp.workdps(70):
        def m(v):
            return mp.mpf(v.numerator)/v.denominator
        def p(row,t):
            return sum(m(v)*t**i for i,v in enumerate(row))
        for _ in range(40):
            problem=tuple(tuple(F(rng.randrange(-8,9),8) for _ in range(3)) for _ in range(6))
            boxes=tuple(tuple(sorted(F(rng.randrange(17),16) for _ in range(2))) for _ in range(3))
            slacks=bounds(problem,boxes[:2],boxes[2],48)
            for _ in range(6):
                u,v,s=[m(a+(b-a)*F(rng.randrange(17),16)) for a,b in boxes]
                z,a,b,lo,hi,cap=[p(row,s) for row in problem]
                d=u*a+v*b
                old=1/(1+mp.exp(-z)); new=1/(1+mp.exp(-z-d))
                k=mp.log1p(mp.exp(z+d))-mp.log1p(mp.exp(z))-old*d
                for actual,(l,h) in zip((new-old-lo,hi-new+old,cap-k),slacks,strict=True):
                    assert m(l)-mp.mpf('1e-65')<=actual<=m(h)+mp.mpf('1e-65')


def test_covers():
    for name,p,d in fixtures():
        cert=search(p,d,outer_cap=127,state_cap=63)
        assert verify(p,d,cert)
        assert cert['status']=={'complementary':'sat','conflict':'unsat','equality':'unknown',
                                'equality_gap':'unsat','grid_trap':'unsat'}[name]
        if cert['status']=='sat':
            assert not verify(p,d,{**cert,'cover':cert['cover'][1:]})
            assert not verify(p,d,{**cert,'point':(F(0),F(0))})
        else:
            assert not verify(p,d,{**cert,'rejected':{},'unknown':()})
            if cert['status']=='unsat':
                bad=dict(cert['rejected']); bad[next(iter(bad))]=F(2)
                assert not verify(p,d,{**cert,'rejected':bad})
            else:
                assert not verify(p,d,{**cert,'status':'unsat'})


def test_grid_and_equality():
    cases={name:(p,d) for name,p,d in fixtures()}
    from robust19 import mid, point, verdict
    p,d=cases['grid_trap']; x=point(tuple(map(mid,d)))
    assert all(verdict(bounds(p,x,(F(i,16),F(i,16)),32))=='inside' for i in range(17))
    assert verdict(bounds(p,d,(F(13,32),F(13,32)),32))=='outside'
    p,d=cases['equality']
    cert=search(p,d,outer_cap=1,state_cap=8)
    assert cert['status']=='unknown' and verify(p,d,cert)
