"""ATG-24: sampled-reward control with continuum-certified odds policies."""

import json
import math
import tempfile
import time
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp

from batch23 import library, prepare
from scale23 import check_shared, cover_fast
from two_odds22 import Problem, S, constraints, neighborhood, oracle, rule

SB, PB, OB = 8, 12, 6
H = 1 << SB
ROUNDS = (64, 256, 1024, 4096)
NAMES = ('compiled', 'grid', 'dense', 'free', 'compiled_lcb')
CENTERS = tuple(product(tuple(F(i, 4) for i in range(5, 12)), repeat=2))


def problem():
    # The narrow interior requirement is known to the controller; rewards are not.
    peak = sp.Rational(3, 50) - 64*(S-sp.Rational(13, 32))**2
    return Problem((1, 1+S/4, 1+(1-S)/4), ((0, 0), (1, 0), (0, 1)),
                   (((0, 1, 0), peak, 1), ((0, 0, 1), sp.Rational(1, 40), 1)), sp.Rational(3, 2))


def old(s):
    w = (F(1), 1+s/4, 1+(1-s)/4)
    return tuple(x/sum(w) for x in w)


def old_array(s):
    w = np.stack((np.ones_like(s), 1+s/4, 1+(1-s)/4), axis=-1)
    return w/w.sum(-1, keepdims=True)


def nearest(s):
    return round(s*H)


def exact_slacks(s, counts):
    p = old(s)
    q = tuple(F(int(x), 1 << PB) for x in counts)
    assert min(q)>0 and sum(q)==1
    a, b = q[1]-p[1], q[2]-p[2]
    return (a-F(3, 50)+64*(s-F(13, 32))**2, 1-a, b-F(1, 40), 1-b,
            F(3, 2)-sum(x*x/y for x,y in zip(p,q,strict=True)))


def numeric_slacks(s, q):
    p = old_array(s)
    a, b = q[..., 1]-p[..., 1], q[..., 2]-p[..., 2]
    return np.stack((a-.06+64*(s-13/32)**2, 1-a, b-.025, 1-b,
                     1.5-np.sum(p*p/q, axis=-1)), axis=-1)


def compile_library():
    p = problem()
    records, tables = [], []
    state_grid = [F(i, 2*H) for i in range(2*H+1)]
    s = np.array(state_grid, float)
    ids = [nearest(v) for v in state_grid]
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        lib = library(Path(td)/'kernel.so')
        build_seconds = time.perf_counter()-t0
        for center in CENTERS:
            t = time.perf_counter()
            r = rule(p,tuple(int(x*(1 << OB)) for x in center),(OB,OB),PB,SB)
            run = prepare(lib,r,list(range(H+1)))
            table = run('fixed',True)
            native_seconds = time.perf_counter()-t
            # Same executed policy for every filter. Exact point audit, not a continuum proof.
            t = time.perf_counter()
            coarse = all(min(exact_slacks(F(i,8),table[nearest(F(i,8))]))>=0 for i in range(9))
            grid_seconds = time.perf_counter()-t
            t = time.perf_counter()
            dense = bool(np.min(numeric_slacks(s,np.asarray(table)[ids]/(1 << PB)))>=0)
            dense_seconds = time.perf_counter()-t
            t = time.perf_counter()
            witness = next((v for v in (F(0),F(1),F(13,32),*state_grid)
                            if min(exact_slacks(v,table[nearest(v)]))<0),None)
            if witness is None:
                box = neighborhood(r)
                assert all(a<=c<=d<=b for (a,b),(c,d) in zip(p.domain,box[1:],strict=True))
                polys = constraints(p,box,PB,SB)
                paths,visits = cover_fast(polys,box,cap=4095,depth=24) if polys is not None else (None,0)
                if paths is not None:
                    assert check_shared(polys,box,paths,cap=4095,depth=24)
                    status='compiled'
                else:
                    status='unknown'
            else:
                status,paths,visits='refuted',None,0
            cert_seconds = time.perf_counter()-t
            records.append(dict(center=[str(x) for x in center],status=status,grid=coarse,dense=dense,
                                witness=str(witness) if witness is not None else None,
                                leaves=len(paths or ()),visits=visits,native_seconds=native_seconds,
                                grid_seconds=grid_seconds,dense_seconds=dense_seconds,cert_seconds=cert_seconds))
            tables.append(table)
    q = np.asarray(tables,dtype=float)/(1 << PB)
    return records,q,build_seconds


def family(qtable, s):
    p = old_array(s)
    ids = np.rint(s*H).astype(int)
    q = np.concatenate((p[None],qtable[:,ids]),axis=0)
    return p,q


def design(p,q):
    envelope = np.max(np.abs(q-p[None]),axis=0)
    total = envelope.sum(1,keepdims=True)
    b = .5*p+.5*np.divide(envelope,total,out=p.copy(),where=total>0)
    h = (q-p[None])/b[None]
    variance = .25*np.mean(np.sum(b[None]*h*h,axis=-1),axis=-1)
    width = np.max(np.abs(h),axis=(1,2))
    return b,h,variance,width


def reward_table(s, seed, mode):
    rng = np.random.default_rng(seed)
    limits = ((0.,1.),)*3 if mode=='random' else ((0.,.2),(.2,.55),(.75,1.))
    a,b = np.array([rng.uniform(lo,hi,2) for lo,hi in limits]).T
    return a[None]+s[:,None]*(b-a)[None]


def sample(b,reward,rng,count):
    ids = rng.integers(len(b),size=count)
    a = (rng.random(count)[:,None]>=np.cumsum(b[ids],axis=1)).sum(1).clip(0,b.shape[1]-1)
    y = (rng.random(count)<reward[ids,a]).astype(float)
    return ids,a,y


def episode(records,qtable,seed,mode):
    # Fixed reference policy; repeated evidence checkpoints, no moving-policy momentum.
    start = time.perf_counter()
    s = np.arange(2*H+1)/(2*H)
    test = (np.arange(2*H)+.5)/(2*H)
    p,q = family(qtable,s)
    pt,qt = family(qtable,test)
    b,h,var,width = design(p,q)
    reward = reward_table(s,seed,mode)
    heldout = reward_table(test,seed,mode)
    rng = np.random.default_rng(seed+20000)
    setup_seconds = time.perf_counter()-start
    t0 = time.perf_counter()
    ids,a,y = sample(b,reward,rng,ROUNDS[-1])
    samples_seconds = time.perf_counter()-t0
    masks = {name:np.array([True]+[r['status']=='compiled' if name.startswith('compiled') else
                      r[name] if name in ('grid','dense') else True for r in records]) for name in NAMES}
    t = math.log(len(q)*len(ROUNDS)/.05)
    truth = np.mean(np.sum((q-p[None])*reward,axis=-1),axis=1)
    test_gain = np.mean(np.sum((qt-pt[None])*heldout,axis=-1),axis=1)
    results = []
    t0 = time.perf_counter()
    for n in ROUNDS:
        mean = np.mean(h[:,ids[:n],a[:n]]*(y[:n]-.5),axis=1)
        lcb = mean-np.sqrt(2*var*t/n)-2*width*t/(3*n)
        selected = {}
        for name,mask in masks.items():
            score = lcb if name.endswith('lcb') else mean
            i = int(np.argmax(np.where(mask,score,-np.inf)))
            status = 'abstain' if i==0 else records[i-1]['status']
            selected[name] = dict(index=i,status=status,gain=float(truth[i]),test_gain=float(test_gain[i]),
                                  regret=float(np.max(test_gain[mask])-test_gain[i]),estimate=float(mean[i]),
                                  lcb=float(lcb[i]))
        results.append(dict(n=n,covered=bool(np.all(lcb<=truth+1e-12)),arms=selected))
    score_seconds = time.perf_counter()-t0
    return dict(seed=seed,mode=mode,results=results,setup_seconds=setup_seconds,sample_seconds=samples_seconds,
                score_seconds=score_seconds,total_seconds=time.perf_counter()-start)


def test_estimator_and_library():
    records,table,_ = compile_library()
    assert any(r['status']=='compiled' for r in records)
    assert any(r['grid'] and r['status']=='refuted' for r in records)
    assert all(r['dense'] for r in records if r['status']=='compiled')
    # Independent exact count oracle at endpoints, interior and the trap.
    p=problem()
    for rec,center,counts in zip(records,CENTERS,table,strict=True):
        r=rule(p,tuple(int(x*(1 << OB)) for x in center),(OB,OB),PB,SB)
        states = range(H+1) if rec['status']=='compiled' else (0,1,H,nearest(F(13,32)))
        for k in states:
            assert tuple((counts[k]*(1 << PB)).astype(int))==oracle(r,k)
        if rec['status']=='compiled':
            for i in range(2*H+1):
                s=F(i,2*H)
                assert min(exact_slacks(s,counts[nearest(s)]*(1 << PB)))>=0
        if rec['status']=='refuted':
            s=F(rec['witness'])
            assert min(exact_slacks(s,tuple((counts[nearest(s)]*(1 << PB)).astype(int))))<0
    s=np.arange(2*H+1)/(2*H)
    p,q=family(table,s); b,h,_,_=design(p,q)
    reward=reward_table(s,2400,'random')
    np.testing.assert_allclose(np.mean(np.sum(b[None]*h*(reward-.5),axis=-1),axis=1),
                               np.mean(np.sum((q-p[None])*reward,axis=-1),axis=1),atol=1e-14)
    row=episode(records,table,2401,'favor2')
    assert all(x['arms']['compiled']['status']!='refuted' and x['arms']['compiled_lcb']['status']!='refuted'
               for x in row['results'])


def experiment():
    records,table,build=compile_library()
    episodes=[episode(records,table,i,m) for m in ('random','favor2') for i in range(2400,2432)]
    return dict(records=records,build_seconds=build,episodes=episodes)


if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
