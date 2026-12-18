"""Bounded rational certificates for exists-coefficients / forall-state binary policies."""

from fractions import Fraction as F
from functools import lru_cache
import json

ZERO = F(0)
ONE = F(1)
UNIT = (ZERO, ONE)


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def sub(a, b):
    return a[0]-b[1], a[1]-b[0]


def mul(a, b):
    p = [x*y for x in a for y in b]
    return min(p), max(p)


def poly(coeff, x):
    out = (ZERO, ZERO)
    for c in reversed(coeff):
        out = add(mul(out, x), (c, c))
    return out


def down(x, bits):
    return F(x.numerator * (1 << bits) // x.denominator, 1 << bits)


def up(x, bits):
    return -down(-x, bits)


@lru_cache(maxsize=32768)
def expneg(x, bits):
    assert x <= 0 and bits >= 16
    k = 0
    while x < -F(1, 2):
        x /= 2
        k += 1
    work = bits+k+8
    t = total = ONE
    j = 0
    while True:
        j += 1
        t *= x/j
        total += t
        if abs(t) <= F(1, 1 << work):
            lo, hi = sorted((total, total-t))
            break
    lo, hi = down(lo, work), up(hi, work)
    for _ in range(k):
        lo, hi = down(lo*lo, work), up(hi*hi, work)
    return down(lo, bits), up(hi, bits)


@lru_cache(maxsize=32768)
def logunit(x, bits):
    assert 1 <= x <= 2
    y = (x-1)/(x+1)
    t, total, j = y, ZERO, 1
    while True:
        total += 2*t/j
        t *= y*y
        j += 2
        tail = 2*t/(j*(1-y*y))
        if tail <= F(1, 1 << bits):
            return down(total, bits), up(total+tail, bits)


def sigmoid(x, bits):
    lo, hi = expneg(-abs(x), bits)
    if x >= 0:
        return 1/(1+hi), 1/(1+lo)
    return lo/(1+lo), hi/(1+hi)


def softplus(x, bits):
    lo, hi = expneg(-abs(x), bits)
    shift = max(ZERO, x)
    return shift+logunit(1+lo, bits)[0], shift+logunit(1+hi, bits)[1]


def mid(x):
    return (x[0]+x[1])/2


def rad(x):
    return (x[1]-x[0])/2


def split(box):
    i = max(range(len(box)), key=lambda j: rad(box[j]))
    a, b = box[i]
    if a == b:
        return ()
    m = (a+b)/2
    return tuple(box[:i]+(v,)+box[i+1:] for v in ((a,m),(m,b)))


def point(x):
    return tuple((v,v) for v in x)


@lru_cache(maxsize=32768)
def center_values(z, d, bits):
    p = sigmoid(z, bits)
    gain = sub(sigmoid(z+d, bits), p)
    kl = sub(sub(softplus(z+d, bits), softplus(z, bits)), mul(p, (d,d)))
    return gain, (max(ZERO, kl[0]), max(ZERO, kl[1]))


def bounds(problem, box, state, bits):
    """Intervals for three slacks; >=0 means feasible."""
    zc, ac, bc, lower, upper, budget = problem
    z = poly(zc, state)
    d = add(mul(poly(ac, state), box[0]), mul(poly(bc, state), box[1]))
    gain, kl = center_values(mid(z), mid(d), bits)
    dm = max(abs(d[0]), abs(d[1]))
    # |G_z| <= min(1/4, |d|/4), |G_d| <= 1/4.
    ge = min(ONE, dm)*rad(z)/4+rad(d)/4
    # |K_z| <= d^2/8, |K_d| <= |d|/4 by sigmoid Taylor.
    ke = dm*dm*rad(z)/8+dm*rad(d)/4
    gain = gain[0]-ge, gain[1]+ge
    kl = max(ZERO, kl[0]-ke), kl[1]+ke
    return sub(gain, poly(lower, state)), sub(poly(upper, state), gain), sub(poly(budget, state), kl)


def verdict(slacks):
    if any(b < 0 for _, b in slacks):
        return 'outside'
    return 'inside' if all(a >= 0 for a, _ in slacks) else 'unknown'


def cover(paths):
    p = sorted(paths)
    return (bool(p) and len(p)==len(set(p)) and all(not set(x)-set('01') for x in p)
            and not any(b.startswith(a) for a,b in zip(p,p[1:]))
            and sum(F(1, 2**len(x)) for x in p)==1)


def reconstruct(box, path):
    for bit in path:
        box = split(box)[int(bit)]
    return box


def state_check(problem, x, bits, cap):
    """Check a rational witness or locate a strict state counterexample."""
    stack = [('', UNIT)]
    leaves, visited = [], 0
    box = point(x)
    while stack and visited < cap:
        path, s = stack.pop()
        visited += 1
        # Endpoint samples aid strict refutation, including domain boundaries.
        for t in (s[0], mid(s), s[1]):
            if verdict(bounds(problem,box,(t,t),bits))=='outside':
                return 'outside', t, visited
        if verdict(bounds(problem,box,s,bits))=='inside':
            leaves.append(path)
        else:
            if rad(s)==0:
                return 'unknown', None, visited
            for digit, child in reversed(list(zip('01',split((s,)),strict=True))):
                stack.append((path+digit,child[0]))
    return ('inside', tuple(leaves),visited) if not stack else ('unknown',None,visited)


def validate(problem, domain, bits):
    if (len(problem)!=6 or any(not row or any(not isinstance(v,F) for v in row) for row in problem)
            or len(domain)!=2 or any(len(r)!=2 or any(not isinstance(v,F) for v in r) or r[0]>r[1] for r in domain)
            or not isinstance(bits,int) or bits<16):
        raise ValueError('expected rational polynomials, rational boxes and bits >=16')


def search(problem, domain=(UNIT,UNIT), *, bits=32, outer_cap=255, state_cap=127):
    """Return a witness cover, a full exclusion cover, or explicit unresolved leaves."""
    validate(problem,domain,bits)
    if outer_cap<1 or state_cap<1:
        raise ValueError('positive budgets required')
    pending=[('',domain)]
    rejected, unknown = {}, []
    outer=states=0
    while pending and outer<outer_cap:
        path, box=pending.pop(0)
        outer+=1
        # Exclusion at a common rational state rules out all x in this box.
        samples=[ZERO,ONE,F(1,2),F(1,4),F(3,4)]
        status,data,used=state_check(problem,tuple(map(mid,box)),bits,state_cap)
        states+=used
        if status=='inside':
            return dict(status='sat',point=tuple(map(mid,box)),cover=data,outer=outer,states=states,bits=bits)
        if status=='outside':
            samples.insert(0,data)
        for s in samples:
            if verdict(bounds(problem,box,(s,s),bits))=='outside':
                rejected[path]=s
                break
        else:
            children=split(box)
            if not children:
                unknown.append(path)
            else:
                pending.extend((path+i,c) for i,c in zip('01',children,strict=True))
    unknown.extend(p for p,_ in pending)
    return dict(status='unknown' if unknown else 'unsat',rejected=rejected,unknown=tuple(unknown),
                outer=outer,states=states,bits=bits)


def verify(problem, domain, cert):
    bits=cert['bits']
    validate(problem,domain,bits)
    if cert['status']=='sat':
        x=cert['point']; paths=cert['cover']
        return (len(x)==2 and all(isinstance(t,F) and lo<=t<=hi for t,(lo,hi) in zip(x,domain,strict=True))
                and cover(paths) and all(verdict(bounds(problem,point(x),reconstruct((UNIT,),p)[0],bits))=='inside' for p in paths))
    rejected=cert['rejected']; unknown=cert['unknown']
    paths=tuple(rejected)+tuple(unknown)
    if cert['status']!=('unknown' if unknown else 'unsat') or not cover(paths):
        return False
    return all(isinstance(s,F) and 0<=s<=1 and verdict(bounds(problem,reconstruct(domain,p),(s,s),bits))=='outside'
               for p,s in rejected.items())


def fixtures():
    def p(*x):
        return tuple(F(v) for v in x)
    unit=(UNIT,UNIT)
    # Exponential constraints on a continuum of states, all rational coefficients.
    yield 'complementary', (p(-1,2),p(1,-1),p(0,1),p('0.08'),p(1),p('0.04')),unit
    yield 'conflict', (p(0),p(1,3),p(1,3),p('0.08'),p(1),p('0.05')),unit
    # Equality boundary forces sigmoid(u)=2/3, hence u=log(2).
    yield 'equality', (p(0),p(1),p(0),p('1/6','-1/4'),p('5/12','-1/4'),p(1)), (UNIT,(ZERO,ZERO))
    yield 'equality_gap', (p(0),p(1),p(0),p(F(1,6)+F(1,512),'-1/4'),p('5/12','-1/4'),p(1)), (UNIT,(ZERO,ZERO))
    # Negative displacement at s=13/32, positive at every point of a 17-point grid.
    c=F(13,32)
    yield 'grid_trap', (p(0),p(64*c*c-F(1,100),-128*c,64),p(0),p('0.005'),p(1),p(40)), ((F(1,2),ONE),(ZERO,ZERO))


def panel():
    result=[]
    for name,problem,domain in fixtures():
        cert=search(problem,domain)
        assert verify(problem,domain,cert)
        grid=all(verdict(bounds(problem,point(tuple(map(mid,domain))),(F(i,16),F(i,16)),32))=='inside' for i in range(17))
        result.append(dict(name=name,status=cert['status'],outer=cert['outer'],states=cert['states'],grid_mid=grid,
                           witness=[str(x) for x in cert.get('point',())],
                           leaves=len(cert.get('cover',cert.get('rejected',{}))),unknown=len(cert.get('unknown',()))))
    return result


if __name__=='__main__':
    print(json.dumps(panel(),indent=2))
