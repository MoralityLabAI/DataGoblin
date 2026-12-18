"""ATG-25: exact fixed-cell polynomial policy verification."""
from functools import lru_cache
from math import comb

import sympy as sp

S = sp.Symbol("s")


def poly(x):
    return sp.Poly(x, S, domain=sp.QQ)


def nonnegative(p, a, b):
    """Exact sign on a closed rational interval, including even contacts."""
    if p.is_zero:
        return True
    if p.eval(a) < 0 or p.eval(b) < 0:
        return False
    if a == b:
        return True
    if p.degree() == 0:
        return p.LC() >= 0
    for f, m in p.sqf_list()[1]:
        if m % 2:
            for x in (a, b):
                if f.eval(x) == 0:
                    f = f.exquo(poly(S-x))
            if f.degree() > 0 and f.count_roots(a, b):
                return False
    for i in range(1, p.degree()+2):
        y = p.eval(a+(b-a)*sp.Rational(i,p.degree()+2))
        if y:
            return y > 0
    raise AssertionError("nonzero polynomial")


def bernstein_positive(p, a, b):
    if p.is_zero:
        return True
    n = p.degree()
    powers = [sum(p.nth(i)*comb(i,j)*a**(i-j)*(b-a)**j
                  for i in range(j,n+1)) for j in range(n+1)]
    return all(sum(powers[j]*sp.Rational(comb(k,j),comb(n,j))
                   for j in range(k+1)) >= 0 for k in range(n+1))


def problem_polys(weights, rewards, ratio):
    w = tuple(poly(v) for v in weights)
    if not w or any(v.is_zero or not nonnegative(v,0,1) or v.count_roots(0,1) for v in w):
        raise ValueError("strictly positive weights required")
    z = sum(w)
    r = tuple((tuple(poly(x) for x in v),poly(l),poly(h)) for v,l,h in rewards)
    if any(len(v)!=len(w) for v,_,_ in r):
        raise ValueError("reward shape")
    return w,z,r,poly(ratio)


@lru_cache(maxsize=4096)
def slacks(problem, q):
    w,z,rewards,budget = problem
    if len(q)!=len(w) or min(q)<=0 or sum(q)!=1:
        raise ValueError("positive normalized probabilities required")
    out=[]
    for r,l,h in rewards:
        gain = z*sum(x*y for x,y in zip(q,r,strict=True))-sum(x*y for x,y in zip(w,r,strict=True))
        out.extend((gain-l*z,h*z-gain))
    out.append(budget*z*z-sum(v*v/x for v,x in zip(w,q,strict=True)))
    return tuple(out)


def verify_table(problem, table, sb, pb):
    """Complete verdict for the table, nearest-grid state encoding.
    Closure checks are equivalent to the contract for continuous slacks,
    since each nonempty cell interior is assigned to that cell.
    """
    H,Q=1<<sb,1<<pb
    if len(table)!=H+1:
        raise ValueError("table length")
    fast=slow=0
    for k,row in enumerate(table):
        if any(type(v) is not int for v in row) or sum(row)!=Q or min(row)<=0:
            raise ValueError("invalid counts")
        a,b=max(0,sp.Rational(2*k-1,2*H)),min(1,sp.Rational(2*k+1,2*H))
        for j,p in enumerate(slacks(problem,tuple(sp.Rational(v,Q) for v in row))):
            if bernstein_positive(p,a,b):
                fast+=1
            else:
                slow+=1
                if not nonnegative(p,a,b):
                    return dict(status="refuted",cell=k,constraint=j,fast=fast,slow=slow)
    return dict(status="verified",fast=fast,slow=slow)


def test_signs():
    for a,b in ((0,1),(sp.Rational(1,3),sp.Rational(2,3))):
        x=(a+b)/2
        assert nonnegative(poly((S-x)**2),a,b)
        assert not nonnegative(poly(-(S-x)**2),a,b)
        assert not nonnegative(poly(S-x),a,b)
        assert nonnegative(poly((S-a)*(b-S)),a,b)
        assert nonnegative(poly(0),a,b)
    assert nonnegative(poly(S-1),1,1)
    assert not nonnegative(poly(S-1),0,0)


def test_subcell():
    # Old p=(1/2,1/2), executed q=(1/4,3/4).
    sb,pb=4,2
    table=((1,3),)*((1<<sb)+1)
    # A negative dip between every point of the 33-point dense lattice.
    l=sp.Rational(1,4)-(S-sp.Rational(1,64))**2+sp.Rational(1,10000)
    p=problem_polys((1,1),(((0,1),l,1),),2)
    assert all(all(v.eval(sp.Rational(i,32))>=0 for v in slacks(p,(sp.Rational(1,4),sp.Rational(3,4)))) for i in range(33))
    assert verify_table(p,table,sb,pb)["status"]=="refuted"
    p=problem_polys((1,1),(((0,1),l-sp.Rational(1,10000),1),),2)
    assert verify_table(p,table,sb,pb)["status"]=="verified"


def test_polynomial_weights():
    for w in ((0,1),(S,1),((S-sp.Rational(1,2))**2,1)):
        try:
            problem_polys(w,(),2)
        except ValueError:
            pass
        else:
            raise AssertionError('nonpositive weight accepted')
    p=problem_polys((1+S**2,2-S+S**4),(((S,1-S),-1,1),),4)
    assert verify_table(p,((2,2),)*17,4,2)["status"]=="verified"
    p=problem_polys((1+S**2,2-S+S**4),(),1)
    assert verify_table(p,((2,2),)*17,4,2)["status"]=="refuted"
