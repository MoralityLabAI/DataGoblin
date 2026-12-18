"""ATG-23: separable exact Bernstein transform and bounded shared-cover checker."""
import json
import time
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from statistics import median

import sympy as sp

from two_odds22 import VARS, check, constraints, fixtures, neighborhood, rule, split, tensor


def tensor_fast(expr, box, max_cells=20000):
    p = sp.Poly(expr, *VARS, domain=sp.QQ)
    degrees = tuple(max(0, int(p.degree(v))) for v in VARS) if not p.is_zero else (0,)*3
    if len(box) != 3 or any(a > b for a, b in box):
        raise ValueError('invalid box')
    if prod(d+1 for d in degrees) > max_cells:
        raise ValueError('coefficient budget exceeded')
    keys = tuple(product(*(range(d+1) for d in degrees)))
    data = dict.fromkeys(keys, F(0))
    data.update((k, F(v)) for k, v in p.terms())
    for axis, (d, (a, b)) in enumerate(zip(degrees, box, strict=True)):
        transform = [[sum(F(comb(i,j)*comb(k,j),comb(d,j))*a**(i-j)*(b-a)**j
                          for j in range(min(i,k)+1)) for i in range(d+1)] for k in range(d+1)]
        out = {}
        for key in keys:
            if key[axis]:
                continue
            fiber = [key[:axis]+(i,)+key[axis+1:] for i in range(d+1)]
            row = [data[i] for i in fiber]
            for k, index in enumerate(fiber):
                out[index] = sum(x*y for x,y in zip(transform[k],row,strict=True))
        data = out
    return data


def cover_fast(polys, box, cap=511, depth=12):
    stack = [('', tuple(tensor_fast(p,box) for p in polys))]
    leaves = []
    visits = 0
    while stack:
        path, bs = stack.pop()
        visits += 1
        if all(min(b.values()) >= 0 for b in bs):
            leaves.append(path)
        elif any(max(b.values()) < 0 for b in bs) or len(path) >= depth or visits+len(stack)+2 > cap:
            return None, visits
        else:
            halves = [split(b,len(path)%3) for b in bs]
            stack.extend((path+str(i),tuple(h[i] for h in halves)) for i in (1,0))
    return tuple(sorted(leaves)), visits


def check_shared(polys, box, paths, cap=511, depth=12):
    """Check the complete binary cover; split each internal node exactly once."""
    if not paths or len(paths) > (cap+1)//2 or any(len(p)>depth or set(p)-set('01') for p in paths):
        return False
    leaves = set(paths)
    if len(leaves) != len(paths):
        return False
    ordered = sorted(leaves)
    if any(b.startswith(a) for a,b in zip(ordered,ordered[1:])) or sum(F(1,2**len(p)) for p in leaves)!=1:
        return False
    stack = [('',tuple(tensor_fast(p,box) for p in polys))]
    visited = 0
    while stack:
        path,bs = stack.pop()
        visited += 1
        if visited > cap:
            return False
        if path in leaves:
            if any(min(b.values()) < 0 for b in bs):
                return False
        else:
            if len(path) >= depth:
                return False
            halves = [split(b,len(path)%3) for b in bs]
            stack.extend((path+str(i),tuple(h[i] for h in halves)) for i in (1,0))
    return visited == 2*len(leaves)-1


def measure(fn, repeats=3):
    ts=[]
    for _ in range(repeats):
        start=time.perf_counter(); out=fn(); ts.append(time.perf_counter()-start)
    return out, 1000*median(ts)


def dense_fixture(d):
    return sp.Poly.from_dict({k:sp.Rational((sum((i+1)*j for i,j in enumerate(k))%9)-4,7)
                              for k in product(range(d+1),repeat=3)}, VARS).as_expr()


def experiment():
    box=((F(0),F(1)),(F(1),F(2)),(F(1),F(2)))
    rows=[]
    for d in (2,4,6,8):
        p=dense_fixture(d)
        old,oldt=measure(lambda:tensor(p,box),1)
        new,newt=measure(lambda:tensor_fast(p,box))
        assert old==new
        rows.append(dict(degree=d,cells=len(new),old_ms=oldt,new_ms=newt,ratio=oldt/newt))
    actual=[]
    for name,p in fixtures():
        if name=='equality':
            continue
        bits,pb=(8,16) if name=='narrow' else (2,12) if name=='complementary' else (2,8)
        r=rule(p,(2<<bits,2<<bits),(bits,bits),pb,12)
        rect=neighborhood(r); polys=constraints(p,rect,pb,12)
        assert polys is not None
        old,oldt=measure(lambda:tuple(tensor(v,rect) for v in polys))
        new,newt=measure(lambda:tuple(tensor_fast(v,rect) for v in polys))
        assert old==new
        (paths,visits),_=measure(lambda:cover_fast(polys,rect))
        assert check(polys,rect,paths) and check_shared(polys,rect,paths)
        actual.append(dict(name=name,cells=sum(map(len,new)),old_ms=oldt,new_ms=newt,leaves=len(paths),visits=visits))
    # Force a finer valid cover to isolate checker reuse; not a claim of natural search size.
    s,t,u=VARS; p=(s-F(1,3))**2+(t-F(3,2))**2+(u-F(3,2))**2+F(1,100)
    paths,_=cover_fast((p,),box); assert paths
    covers=[]
    for level in (0,2,4):
        fine=tuple(a+''.join(z) for a in paths for z in product('01',repeat=level))
        old,oldt=measure(lambda:check((p,),box,fine))
        new,newt=measure(lambda:check_shared((p,),box,fine,cap=8191,depth=20))
        assert old and new
        covers.append(dict(leaves=len(fine),old_ms=oldt,new_ms=newt,ratio=oldt/newt,
                           old_splits=sum(map(len,fine)),new_splits=len(fine)-1))
    return dict(transform=rows,policy=actual,covers=covers)


def test_transform_and_cover():
    box=((F(-1,3),F(2,3)),(F(2),F(3)),(F(1,2),F(1,2)))
    for d in (0,1,2,3):
        for p in (dense_fixture(d),sp.Integer(0)):
            assert tensor_fast(p,box)==tensor(p,box)
    s,t,u=VARS
    p=(s-F(1,3))**2+(t-F(5,2))**2+(u-F(1,2))**2+F(1,100)
    paths,_=cover_fast((p,),box)
    assert paths and check((p,),box,paths) and check_shared((p,),box,paths)
    assert not check_shared((p,),box,paths[:-1])
    assert not check_shared((-p,),box,paths)
    assert not check_shared((p,),box,paths+(paths[0],))
    assert not check_shared((p,),box,paths,cap=1)
    assert cover_fast((-p,),box)[0] is None
    try:
        tensor_fast(dense_fixture(2),box,max_cells=26)
    except ValueError:
        pass
    else:
        raise AssertionError('coefficient budget ignored')


if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
