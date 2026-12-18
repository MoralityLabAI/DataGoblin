"""Constructed fresh-root subcell stress panel, CPU only."""
import json
import time
from random import Random

import sympy as sp

from cell25 import S, nonnegative, problem_polys, slacks, verify_table


def run(seed, degree, mode, sb=5):
    rng = Random(seed)
    H = 1 << sb
    w = tuple(1+sum(sp.Rational(rng.randrange(1,9),16)*S**i for i in range(1,degree+1)) for _ in range(2))
    count = rng.randrange(3,6)
    row = (8-count,count)
    q = tuple(sp.Rational(x,8) for x in row)
    z = sum(w)
    # Using reward (0,Z) gives polynomial ideal gain q1*Z-W1.
    gain = q[1]*z-w[1]
    center = sp.Rational(2*rng.randrange(2*H)+1,4*H)
    radius = sp.Rational(1,8*H)
    shift = {'positive':radius**2,'contact':0,'dip':-radius**2}[mode]
    margin = (S-center)**2+shift
    p = problem_polys(w,(((0,z),gain-margin,gain+1),),4)
    ps = slacks(p,q)
    t = time.perf_counter()
    grid = all(all(v.eval(sp.Rational(i,2*H))>=0 for v in ps) for i in range(2*H+1))
    grid_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter()
    hybrid = verify_table(p,(row,)*(H+1),sb,3)
    hybrid_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter()
    direct = all(nonnegative(v,max(0,sp.Rational(2*k-1,2*H)),min(1,sp.Rational(2*k+1,2*H)))
                 for k in range(H+1) for v in ps)
    direct_ms = (time.perf_counter()-t)*1000
    assert grid and direct == (mode!='dip') == (hybrid['status']=='verified')
    return dict(seed=seed,degree=degree,mode=mode,grid=grid,hybrid=hybrid,direct=direct,
                grid_ms=grid_ms,hybrid_ms=hybrid_ms,direct_ms=direct_ms)


if __name__=='__main__':
    print(json.dumps([run(seed,degree,mode) for degree in (2,4,6) for seed in range(2500,2504)
                      for mode in ('positive','contact','dip')],indent=2))
