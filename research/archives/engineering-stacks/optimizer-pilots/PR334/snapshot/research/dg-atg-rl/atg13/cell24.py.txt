"""ATG-24B: exact fixed-payload verification of the one-state bandit fixture."""

import json
import time
from fractions import Fraction as F

from bandit24 import H, PB, compile_library, exact_slacks, nearest


VERTEX = F(13, 32) + F(1, 1664)


def fixed_cells(table):
    """Exact full-domain verdict for problem() in bandit24, not arbitrary policies.

    Each rounding cell has constant output probabilities. Four gain slacks
    have minima at endpoints or VERTEX, and the Renyi slack is concave.
    Check closures, then turn strict boundary failures into actual witnesses.
    """
    if len(table) != H+1:
        raise ValueError('invalid table length')
    minimum = None
    for k, row in enumerate(table):
        counts = tuple(map(int, row))
        if tuple(row)!=counts or len(counts)!=3 or min(counts)<=0 or sum(counts)!=1<<PB:
            raise ValueError('invalid count vector')
        lo, hi = max(F(0),F(2*k-1,2*H)), min(F(1),F(2*k+1,2*H))
        points = (lo, hi, min(hi,max(lo,VERTEX)))
        for s in points:
            slack = min(exact_slacks(s,counts))
            minimum = slack if minimum is None else min(slack,minimum)
            if slack<0:
                # At a rounding tie the adjacent cell may own s. Strict
                # negativity and continuity imply a nearby interior witness.
                boundary=s
                for _ in range(64):
                    if nearest(s)==k and min(exact_slacks(s,counts))<0:
                        return {'status':'refuted','witness':str(s),'cells':k+1}
                    s=(boundary+(lo+hi)/2)/2 if s==boundary else (s+boundary)/2
                return {'status':'unknown','witness':None,'cells':k+1}
    return {'status':'verified','min_slack':str(minimum),'cells':H+1}


def audit(records, table):
    out=[]
    for rec, counts in zip(records,table,strict=True):
        t=time.perf_counter()
        result=fixed_cells(counts*(1<<PB))
        elapsed=time.perf_counter()-t
        if rec['status']=='compiled':
            assert result['status']=='verified'
        if rec['status']=='refuted':
            assert result['status']=='refuted'
        if result['status']=='refuted':
            s=F(result['witness'])
            assert min(exact_slacks(s,counts[nearest(s)]*(1<<PB)))<0
        out.append({**result,'center':rec['center'],'bernstein':rec['status'],
                    'coarse':rec['grid'],'dense':rec['dense'],'seconds':elapsed})
    return out


def test_fixed_cells():
    records,table,_=compile_library()
    results=audit(records,table)
    assert sum(r['status']=='verified' for r in results)==9
    assert sum(r['status']=='refuted' for r in results)==40
    assert all(r['dense']==(r['status']=='verified') for r in results)
    assert sum(r['bernstein']=='unknown' and r['status']=='verified' for r in results)==2
    assert all(F(r['min_slack'])>=0 for r in results if r['status']=='verified')


if __name__=='__main__':
    records,table,_=compile_library()
    print(json.dumps(audit(records,table),indent=2))
