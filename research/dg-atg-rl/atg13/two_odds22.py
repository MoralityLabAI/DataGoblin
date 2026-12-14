"""ATG-22: bounded two-odds continuum compilation and native int64 wrapper."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb, lcm, prod
from pathlib import Path
import ctypes as C
import subprocess

import sympy as sp

from compile21 import bernstein, bounds
from algebraic20 import S, T

U = sp.Symbol('u')
VARS = (S, T, U)


@dataclass(frozen=True)
class Problem:
    weights: tuple
    exponents: tuple
    rewards: tuple  # (reward vector, lower polynomial, upper polynomial) per constraint
    ratio: object
    domain: tuple = ((F(1), F(3)), (F(1), F(3)))


@dataclass(frozen=True)
class Rule:
    weights: tuple
    exponents: tuple
    nums: tuple
    ob: tuple
    pb: int
    sb: int


def tensor(expr, box):
    p = sp.Poly(expr, *VARS, domain=sp.QQ)
    degrees = tuple(max(0, int(p.degree(v))) for v in VARS) if not p.is_zero else (0,)*3
    keys = tuple(product(*(range(d+1) for d in degrees)))
    power = dict.fromkeys(keys, F(0))
    for ex, c in p.terms():
        for k in product(*(range(i+1) for i in ex)):
            power[k] += F(c)*prod(comb(i,j)*a**(i-j)*(b-a)**j
                                  for i,j,(a,b) in zip(ex,k,box,strict=True))
    return {k: sum(power[j]*prod(F(comb(ki,ji),comb(di,ji))
                                 for ki,ji,di in zip(k,j,degrees,strict=True))
                   for j in product(*(range(i+1) for i in k))) for k in keys}


def split(b, axis):
    d = max(k[axis] for k in b)
    left,right = {},{}
    for k in b:
        if k[axis]:
            continue
        keys = [k[:axis]+(i,)+k[axis+1:] for i in range(d+1)]
        row = [b[j] for j in keys]
        l,r = [row[0]],[row[-1]]
        while len(row)>1:
            row = [(x+y)/2 for x,y in zip(row[:-1],row[1:],strict=True)]
            l.append(row[0]); r.append(row[-1])
        left.update(zip(keys,l,strict=True)); right.update(zip(keys,r[::-1],strict=True))
    return left,right


def cover(polys, box, cap=511, depth=12):
    stack=[('',tuple(tensor(p,box) for p in polys))]; leaves=[]; visits=0
    while stack:
        path,bs=stack.pop(); visits+=1
        if all(min(b.values())>=0 for b in bs):
            leaves.append(path)
        elif any(max(b.values())<0 for b in bs) or len(path)>=depth or visits+len(stack)+2>cap:
            return None
        else:
            halves=[split(b,len(path)%3) for b in bs]
            stack.extend((path+str(i),tuple(h[i] for h in halves)) for i in (1,0))
    return tuple(sorted(leaves))


def check(polys,box,paths):
    if not paths or len(set(paths))!=len(paths) or any(set(p)-set('01') for p in paths):
        return False
    paths=sorted(paths)
    if any(b.startswith(a) for a,b in zip(paths,paths[1:])) or sum(F(1,2**len(p)) for p in paths)!=1:
        return False
    base=tuple(tensor(p,box) for p in polys)
    for path in paths:
        bs=base
        for j,i in enumerate(path):
            bs=tuple(split(b,j%3)[int(i)] for b in bs)
        if any(min(b.values())<0 for b in bs):
            return False
    return True


def constraints(p,box,pb,sb):
    w=tuple(sp.Poly(x,S,domain=sp.QQ).as_expr() for x in p.weights)
    e=p.exponents
    if len(e)!=len(w) or not all(len(v)==2 and all(isinstance(i,int) and 0<=i<=8 for i in v) for v in e):
        raise ValueError('invalid exponent shape')
    ratio=sp.Poly(p.ratio,S,domain=sp.QQ).as_expr()
    ranges=[bounds(bernstein(x)) for x in w]
    if min(a for a,_ in ranges)<=0 or bounds(bernstein(ratio))[0]<=0:
        raise ValueError('positive weights and trust ratio required')
    lo=[prod(a**k for (a,_),k in zip(box[1:],v,strict=True)) for v in e]
    hi=[prod(b**k for (_,b),k in zip(box[1:],v,strict=True)) for v in e]
    zmin=sum(a*l for (a,_),l in zip(ranges,lo,strict=True))
    zmax=sum(b*h for (_,b),h in zip(ranges,hi,strict=True))
    qmin=min(a*l/zmax for (a,_),l in zip(ranges,lo,strict=True))
    deriv=[max(abs(a),abs(b)) for a,b in (bounds(bernstein(sp.diff(x,S))) for x in w)]
    es=sum(a*h for a,h in zip(deriv,hi,strict=True))/zmin*F(1,1<<(sb+1))
    tv=es+F(len(w),1<<(pb+1)); loss=(es+F(1,1<<pb))/qmin
    if loss>=1:
        return None
    terms=[T**a*U**b for a,b in e]; z0=sum(w); z1=sum(x*y for x,y in zip(w,terms,strict=True)); den=z0*z1
    polys=[]
    for r,l,h in p.rewards:
        r=tuple(sp.Poly(x,S,domain=sp.QQ).as_expr() for x in r)
        l,h=(sp.Poly(x,S,domain=sp.QQ).as_expr() for x in (l,h))
        rr=[bounds(bernstein(x)) for x in r]
        reserve=(max(b for _,b in rr)-min(a for a,_ in rr))*tv
        n=sum(x*y*z for x,y,z in zip(w,r,terms,strict=True))*z0-sum(x*y for x,y in zip(w,r,strict=True))*z1
        polys.extend((n-(l+sp.Rational(reserve))*den,(h-sp.Rational(reserve))*den-n))
    a,b=map(max,zip(*e,strict=True)); k=T**a*U**b
    polys.append(ratio*sp.Rational(1-loss)*z0**2*k-z1*sum(x*T**(a-i)*U**(b-j) for x,(i,j) in zip(w,e,strict=True)))
    return tuple(sp.expand(x) for x in polys)


def rule(p,nums,ob,pb,sb):
    w=[sp.Poly(x,S,domain=sp.QQ) for x in p.weights]
    degree=max(int(x.degree()) for x in w)
    rows=tuple(tuple(F(x.nth(i)) for i in range(degree+1)) for x in w)
    den=lcm(*(v.denominator for row in rows for v in row))
    return Rule(tuple(tuple(int(v*den) for v in row) for row in rows),p.exponents,nums,ob,pb,sb)


def neighborhood(r):
    return ((F(0),F(1)),)+tuple((F(2*n-1,1<<(b+1)),F(2*n+1,1<<(b+1))) for n,b in zip(r.nums,r.ob,strict=True))


def compile_rule(p, centers, *, odds=(2,4,6,8,12), probs=(8,12,16), sb=12):
    attempts=0
    for bits,center,pb in product(odds,centers,probs):
        r=rule(p,tuple(round(x*(1<<bits)) for x in center),(bits,bits),pb,sb)
        box=neighborhood(r)
        if any(not (a<=c<=d<=b and c>0) for (a,b),(c,d) in zip(p.domain,box[1:],strict=True)):
            continue
        attempts+=1
        if signed_bits(r)>64:
            continue
        polys=constraints(p,box,pb,sb)
        if polys is None:
            continue
        # A cheap exact point rejection before full tensor conversion.
        if any(x.subs({S:s,T:sp.Rational(r.nums[0],1<<bits),U:sp.Rational(r.nums[1],1<<bits)})<0
               for x in polys for s in (0,sp.Rational(1,2),1)):
            continue
        paths=cover(polys,box)
        if paths is not None:
            return {'status':'compiled','rule':r,'paths':paths,'attempts':attempts}
    return {'status':'unknown','attempts':attempts}


def verify(p,c):
    if c['status']!='compiled':
        return False
    r=c['rule']
    validate_rule(r)
    box=neighborhood(r)
    if signed_bits(r)>64 or r!=rule(p,r.nums,r.ob,r.pb,r.sb) or any(not (a<=x<=y<=b and x>0) for (a,b),(x,y) in zip(p.domain,box[1:],strict=True)):
        return False
    polys=constraints(p,box,r.pb,r.sb)
    return polys is not None and check(polys,box,c['paths'])


def validate_rule(r):
    n=len(r.weights)
    if not 1<=n<=16 or len(r.exponents)!=n or len(r.nums)!=2 or len(r.ob)!=2:
        raise ValueError('invalid rule shape')
    d=len(r.weights[0])-1
    if not 0<=d<=8 or any(len(w)!=d+1 for w in r.weights):
        raise ValueError('invalid polynomial degree')
    if any(len(e)!=2 or any(type(v) is not int or not 0<=v<=8 for v in e) for e in r.exponents):
        raise ValueError('invalid exponents')
    if any(type(v) is not int or not 0<=v<=30 for v in r.ob) or any(type(v) is not int or not 1<=v<=30 for v in (r.sb,r.pb)):
        raise ValueError('invalid bit widths')
    if any(type(v) is not int or v<=0 for v in r.nums) or any(type(v) is not int for w in r.weights for v in w):
        raise ValueError('invalid integer payload')


def signed_bits(r):
    validate_rule(r)
    d=len(r.weights[0])-1
    scale=1<<r.sb
    budget=1<<r.pb
    den=tuple(1<<b for b in r.ob)
    maxe=tuple(map(max,zip(*r.exponents,strict=True)))
    mass=sum(sum(map(abs,w))*scale**d*prod(n**k*b**(m-k) for n,b,m,k in zip(r.nums,den,maxe,e,strict=True))
             for w,e in zip(r.weights,r.exponents,strict=True))
    return 1+max(mass*budget,scale**d,scale,budget,*r.nums,*den).bit_length()


def native(path):
    subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(Path(__file__).with_name('runtime22.c')),'-o',str(path)],check=True)
    lib=C.CDLL(str(path)); f=lib.atg_counts
    i64=C.c_int64; ip=C.POINTER(C.c_int); lp=C.POINTER(i64)
    f.argtypes=[C.c_int,C.c_int,i64,C.c_int,C.c_int,lp,ip,lp,ip,lp]; f.restype=C.c_int

    def counts(r,state):
        validate_rule(r)
        if type(state) is not int:
            raise ValueError('integer state required')
        n=len(r.weights); d=len(r.weights[0])-1
        flat=tuple(v for row in r.weights for v in row)
        if any(not -(1<<63)<=v<(1<<63) for v in (*flat,*r.nums,state)):
            raise OverflowError('int64 argument')
        out=(i64*n)(*([-999]*n))
        status=f(n,d,state,r.sb,r.pb,(i64*len(flat))(*flat),(C.c_int*(2*n))(*(v for e in r.exponents for v in e)),
                 (i64*2)(*r.nums),(C.c_int*2)(*r.ob),out)
        if status:
            assert list(out)==[-999]*n
            raise OverflowError('checked intermediate') if status==-2 else ValueError('invalid runtime input')
        return tuple(out)
    return counts


def oracle(r,state):
    s=F(state,1<<r.sb)
    t=tuple(F(n,1<<b) for n,b in zip(r.nums,r.ob,strict=True))
    mass=[sum(c*s**i for i,c in enumerate(w))*prod(x**k for x,k in zip(t,e,strict=True))
          for w,e in zip(r.weights,r.exponents,strict=True)]
    probs=[x/sum(mass)*(1<<r.pb) for x in mass]
    q=[int(x) for x in probs]
    for i in sorted(range(len(q)),key=lambda i:(q[i]-probs[i],i))[:(1<<r.pb)-sum(q)]:
        q[i]+=1
    return tuple(q)


def fixtures():
    q=sp.Rational
    r1,r2=(0,1,0),(0,0,1)
    e=((0,0),(1,0),(0,1))
    yield 'complementary',Problem((1,1,1),e,((r1,q(1,25),q(1,4)),(r2,q(1,25),q(1,4))),q(3,2))
    yield 'varying',Problem((1,1+S/4,1+(1-S)/4),e,((r1,q(1,40),q(1,4)),(r2,q(1,40),q(1,4))),q(3,2))
    yield 'narrow',Problem((1,1,1),e,tuple((r,q(1,15)-q(1,2048),q(1,15)+q(1,2048)) for r in (r1,r2)),q(3,2))
    yield 'equality',Problem((1,1,1),e,tuple((r,q(1,15),q(1,15)) for r in (r1,r2)),q(3,2))


CENTERS=tuple(product((F(3,2),F(2),F(5,2)),repeat=2))
