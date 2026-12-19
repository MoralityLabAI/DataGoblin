"""Public small-policy coefficient synthesis; no model or device work."""

import json
import time
from fractions import Fraction as F
from random import Random

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from mixture_cert import UNIT, evaluate as exact_evaluate, search, verify


def fixture(seed, mode):
    rng = Random(seed)
    states = []
    for s in range(2):
        if mode == 'complementary':
            z = (F(0),)*3
            a = (F(0), F(1), F(-1)) if s == 0 else (F(0),)*3
            b = (F(0), F(1), F(-1)) if s == 1 else (F(0),)*3
            r = (F(0), F(1), F(-1))
        elif mode == 'cancellation':
            z = tuple(F(rng.randrange(-4,5),4) for _ in range(3))
            r = (F(0), F(1), F(-1))
            a = (F(0), F(3), F(1)) if s == 0 else (F(0), F(-2), F(2))
            b = (F(0), F(-2), F(-2)) if s == 0 else (F(0), F(3), F(-3))
        else:
            z, a, b = [tuple(F(rng.randrange(-8,9),4) for _ in range(4)) for _ in range(3)]
            r = tuple(F(rng.randrange(-4,5),4) for _ in range(4))
        states.append((z,a,b,r))
    constraints = (((F(1,2),F(1,2)),F(1,20)), ((F(0),F(1)),F(3,40)))
    return tuple(states), constraints


def numeric(states, constraints, domain=UNIT):
    z, a, b, reward = np.array(states,dtype=float).transpose(1,0,2)
    d = np.stack((a,b),axis=-1)
    p = softmax(z,axis=1)
    oldmean = (p[:,:,None]*d).sum(axis=1)
    oldreward = (p*reward).sum(axis=1)
    weights, budgets = [np.array(x,dtype=float) for x in zip(*constraints,strict=True)]
    oldpart = logsumexp(z,axis=1)

    def evaluate(x):
        logits = z + d @ x
        q = softmax(logits,axis=1)
        mean = (q[:,:,None]*d).sum(axis=1)
        qr = (q*reward).sum(axis=1)
        gain = np.mean(qr-oldreward)
        dg = ((q*(reward-qr[:,None]))[:,:,None]*d).sum(axis=1).mean(axis=0)
        kl = weights @ (logsumexp(logits,axis=1)-oldpart-oldmean@x)
        dk = weights @ (mean-oldmean)
        return gain,dg,kl,dk

    limits = [tuple(map(float,p)) for p in domain]
    starts = [(a+(b-a)*t,c+(d-c)*v) for t,v in ((0.,0.),(.5,.5),(1.,0.),(0.,1.),(1.,1.))
              for (a,b),(c,d) in (limits,)]
    best = None
    for start in starts:
        sol = minimize(lambda x:-evaluate(x)[0],start,jac=lambda x:-evaluate(x)[1],
                       method='SLSQP',bounds=limits,
                       constraints=[{'type':'ineq','fun':lambda x:budgets-evaluate(x)[2],
                                     'jac':lambda x:-evaluate(x)[3]}],options={'ftol':1e-12,'maxiter':100})
        g,_,k,_ = evaluate(sol.x)
        if np.all(k<=budgets+1e-9) and (best is None or g>best[0]):
            best=(float(g),sol)
    if best is None:
        raise RuntimeError('numerical optimizer found no feasible point')
    g, sol = best
    x = sol.x
    # Numerical multipliers only suggest a tighter valid rational bound.
    raw = getattr(sol,'multipliers',np.zeros(len(constraints)))
    lam = tuple(F(max(0.,float(v))).limit_denominator(1<<16) for v in raw[:len(constraints)])
    if len(lam)!=len(constraints):
        lam = (F(0),)*len(constraints)
    # Every supplied point is checked by the exact solver; boundary equality is not assumed.
    witnesses = tuple(tuple(F(float(v*factor)).limit_denominator(1<<20) for v in x)
                      for factor in (1.,.99999,.9999,.999,.99))
    grid = np.array([[u,v] for u in np.linspace(*limits[0],33) for v in np.linspace(*limits[1],33)])
    feasible = [gg for p0 in grid for gg,_,k,_ in (evaluate(p0),) if np.all(k<=budgets)]
    return g, x.tolist(), lam, witnesses, max(feasible,default=0.)


def solve_case(states,constraints,domain=UNIT,*,tol=F(1,1000),max_boxes=2000):
    num,x,lam,points,grid = numeric(states,constraints,domain)
    t=time.perf_counter()
    cert=search(states,constraints,domain=domain,multipliers=lam,witnesses=points,tolerance=tol,max_boxes=max_boxes)
    elapsed=time.perf_counter()-t
    exact_evaluate.cache_clear()
    tcheck=time.perf_counter()
    assert verify(states,constraints,cert,domain)
    check_seconds=time.perf_counter()-tcheck
    assert cert['point'] is not None
    lower,upper=cert['lower'],cert['upper']
    return {'lower':float(lower),'upper':float(upper),'gap':float(upper-lower),'boxes':cert['visited'],
            'leaves':len(cert['leaves']),'point':[float(v) for v in cert['point']],
            'numeric':num,'numeric_point':x,'grid33':float(grid),'seconds':elapsed,
            'multipliers':[float(v) for v in lam],'qualified':upper-lower<=tol,
            'check_seconds':check_seconds,'lower_exact':str(lower),'upper_exact':str(upper)}


def experiment():
    rows=[]
    for mode,seed in [('complementary',3000),('cancellation',3001),('random',3002),('random',3003),('random',3004),('random',3005)]:
        states,constraints=fixture(seed,mode)
        mixed=solve_case(states,constraints)
        axes=[solve_case(states,constraints,domain=d) for d in ((UNIT[0],(F(0),F(0))),((F(0),F(0)),UNIT[1]))]
        advantage=F(mixed['lower_exact'])-max(F(a['upper_exact']) for a in axes)
        for result in (mixed,*axes):
            del result['lower_exact'],result['upper_exact']
        rows.append({'mode':mode,'seed':seed,'mixed':mixed,'axes':axes,'certified_advantage':float(advantage),'mixture_strictly_better':advantage>0})
    return rows


if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
