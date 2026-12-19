from fractions import Fraction as F
from random import Random

import mpmath as mp
import sympy as sp

from algebraic20 import S,T,Q,Policy,decide,fixtures,universal,verify
from log_sign20 import decide_sign,normalize,polynomial_interval


def test_full_cover():
    wanted = ['sat','unsat','sat','sat','unsat','sat','sat']
    for (name,p),status in zip(fixtures(),wanted,strict=True):
        c = decide(p.constraints(),p.domain)
        assert c['status']==status, name
        assert verify(p,c)
        assert not verify(p,{**c,'cells':c['cells'][:-1]})
        assert not verify(p,{**c,'status':'unsat' if status=='sat' else 'sat'})
        if name in ('log2','sqrt2','interior_contact'):
            assert len(c['feasible'])==1
            kind,a,b,_ = c['cells'][c['feasible'][0]]
            assert kind=='point' and a==b
            assert sp.simplify(a**2-2)==0 if name=='sqrt2' else a==2


def test_sturm_contacts():
    for t in (Q(1), sp.CRootOf(T*T-2,1)):
        assert universal(0*T, t)
        assert not universal(0*T,t,strict=True)
        assert universal(S*(1-S)*(S-T/3)**2,t)
        assert not universal(S*(1-S)*(S-T/3)**2,t,strict=True)
        assert not universal(S*(1-S)*(S-T/3),t)
        assert not universal(-S*(1-S),t)
        assert universal(1+S*(1-S),t,strict=True)
    # Isolated algebraic witness due to simultaneous factor-root collision.
    c=decide(((S-T/3)**2, -(T*T-2)**2),(Q(1),Q(2)))
    assert c['status']=='sat' and len(c['feasible'])==1
    # Degree drop at boundary, identically zero specializations, equal endpoint roots.
    c=decide(((T-1)*S-1, (T-2)*(1-S)),(Q(1),Q(2)))
    assert c['status']=='unsat'
    c=decide(((T-1)*S, -(T-1)*S),(Q(1),Q(1)))
    assert c['status']=='sat' and len(c['cells'])==1


def test_policy_equivalence_numeric():
    with mp.workdps(70):
        rng=Random(31)
        for _,p in fixtures():
            polys=p.constraints()
            for _ in range(8):
                s,t=Q(rng.randrange(65),64),Q(rng.randrange(65)+32,32)
                mpq=lambda x: mp.mpf(int(x.p))/int(x.q)
                vals=lambda row:[mpq(sp.sympify(v).subs(S,s)) for v in row]
                w=vals(p.weights); rewards=vals(p.rewards)
                old=[v/sum(w) for v in w]
                z=[v*mpq(t)**e for v,e in zip(w,p.exponents,strict=True)]
                new=[v/sum(z) for v in z]
                gain=sum((b-a)*r for a,b,r in zip(old,new,rewards,strict=True))
                kl=sum(a*mp.log(a/b) for a,b in zip(old,new,strict=True))
                renyi=mp.log(sum(a*a/b for a,b in zip(old,new,strict=True)))
                slacks=[gain-mpq(sp.sympify(p.lower).subs(S,s)),mpq(sp.sympify(p.upper).subs(S,s))-gain,
                        mp.log(mpq(sp.sympify(p.ratio).subs(S,s)))-(kl if p.mode=='kl' else renyi)]
                assert kl<=renyi+mp.mpf('1e-65')
                for expr,slack in zip(polys,slacks,strict=True):
                    value=expr.subs({S:s,T:t})
                    if abs(slack)>mp.mpf('1e-60'):
                        assert (value>0)==(slack>0)


def test_prime_logs():
    u,v,w=sp.symbols('u v w')
    assert decide_sign(u*w-2*u*v,(u,v,w),(2,3,9))['status']=='zero'
    assert decide_sign(u,(u,),(1,))['status']=='zero'
    assert decide_sign(u*u-v,(u,v),(2,3))['status']=='negative'
    expr=10**30*u-693147180559945309417232121458
    assert decide_sign(expr,(u,),(2,),(32,64))['status']=='unknown'
    c=decide_sign(expr,(u,),(2,))
    assert c['status']=='positive' and c['bits']==128
    e,ps,gs=normalize(u*u+v*w-7*u,(u,v,w),(Q(3,2),6,Q(1,5)))
    with mp.workdps(100):
        value=mp.log(mp.mpf(3)/2)**2+mp.log(6)*mp.log(mp.mpf(1)/5)-7*mp.log(mp.mpf(3)/2)
        a,b=polynomial_interval(e,ps,gs,128)
        cv=lambda q:mp.mpf(q.numerator)/q.denominator
        assert cv(a)<=value<=cv(b)
