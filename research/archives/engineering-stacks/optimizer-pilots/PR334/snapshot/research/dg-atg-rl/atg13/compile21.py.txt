"""ATG-21: offline Bernstein certificates and integer policy compilation."""

import json
from dataclasses import replace
from fractions import Fraction as F
from math import comb, lcm

import sympy as sp

from algebraic20 import Q, S, T, Policy, decide, fixtures
from runtime21 import Rule


def bernstein(expr, lo=F(1), hi=F(1)):
    """Exact tensor Bernstein coefficients on [0,1] x [lo,hi]."""
    p = sp.Poly(expr, S, T, domain=sp.QQ)
    m, n = (max(0, int(p.degree(v))) for v in (S,T)) if not p.is_zero else (0,0)
    a = [[F(0) for _ in range(n+1)] for _ in range(m+1)]
    for (i,j), c in p.terms():
        for k in range(j+1):
            a[i][k] += F(c)*comb(j,k)*lo**(j-k)*(hi-lo)**k
    return tuple(tuple(sum(a[i][j]*F(comb(k,i),comb(m,i))*F(comb(l,j),comb(n,j))
                           for i in range(k+1) for j in range(l+1))
                       for l in range(n+1)) for k in range(m+1))


def halves(b, axis):
    if axis == 1:
        left,right = halves(tuple(zip(*b,strict=True)),0)
        return tuple(zip(*left,strict=True)),tuple(zip(*right,strict=True))
    level = b
    left,right = [level[0]],[level[-1]]
    while len(level)>1:
        level = tuple(tuple((x+y)/2 for x,y in zip(a,b,strict=True)) for a,b in zip(level[:-1],level[1:],strict=True))
        left.append(level[0]); right.append(level[-1])
    return tuple(left),tuple(reversed(right))


def bounds(b):
    return min(map(min,b)),max(map(max,b))


def cover(polys, lo, hi, *, depth=12, cap=2047):
    stack=[('',tuple(bernstein(p,lo,hi) for p in polys))]; leaves=[]; visited=0
    while stack:
        path, bs=stack.pop(); visited+=1
        ranges=[bounds(b) for b in bs]
        if min(a for a,_ in ranges)>=0:
            leaves.append(path)
        elif any(b<0 for _,b in ranges) or len(path)>=depth or visited+len(stack)+2>cap:
            return None,visited
        else:
            pairs=[halves(b,len(path)%2) for b in bs]
            for i in (1,0):
                stack.append((path+str(i),tuple(pair[i] for pair in pairs)))
    return tuple(sorted(leaves)),visited


def check_cover(polys,lo,hi,paths):
    if not paths or len(set(paths))!=len(paths) or any(set(p)-set('01') for p in paths):
        return False
    ordered=sorted(paths)
    if any(b.startswith(a) for a,b in zip(ordered,ordered[1:])) or sum(F(1,2**len(p)) for p in paths)!=1:
        return False
    bs=tuple(bernstein(p,lo,hi) for p in polys)
    for path in paths:
        sub=bs
        for j,i in enumerate(path):
            sub=tuple(halves(b,j%2)[int(i)] for b in sub)
        if any(bounds(b)[0]<0 for b in sub):
            return False
    return True


def tightened(policy,lo,hi,prob_bits,state_bits):
    """Reserve gain and KL slack for input and output quantization."""
    w=[bounds(bernstein(p)) for p in policy.weights]
    r=[bounds(bernstein(p)) for p in policy.rewards]
    if min(a for a,_ in w)<=0 or lo<=0:
        return None
    e=[x-min(policy.exponents) for x in policy.exponents]
    den=sum(b*hi**k for (_,b),k in zip(w,e,strict=True))
    qmin=min(a*lo**k/den for (a,_),k in zip(w,e,strict=True))
    scale=1<<prob_bits
    derivative=[max(abs(a),abs(b)) for a,b in (bounds(bernstein(sp.diff(x,S))) for x in policy.weights)]
    den_lo=sum(a*lo**k for (a,_),k in zip(w,e,strict=True))
    slope=sum(a*hi**k for a,k in zip(derivative,e,strict=True))/den_lo
    state_error=slope*F(1,1<<(state_bits+1))
    loss=(F(1,scale)+state_error)/qmin
    if loss>=1:
        return None
    gain=(max(b for _,b in r)-min(a for a,_ in r))*(F(len(w),2*scale)+state_error)
    p=replace(policy,lower=policy.lower+Q(gain),upper=policy.upper-Q(gain),ratio=policy.ratio*Q(1-loss))
    return p.constraints(),qmin,gain,loss


def build_rule(policy,num,odds_bits,prob_bits,state_bits):
    p=[sp.Poly(w,S,domain=sp.QQ) for w in policy.weights]
    degree=max(int(w.degree()) for w in p)
    coeff=[tuple(F(w.nth(i)) for i in range(degree+1)) for w in p]
    den=lcm(*(v.denominator for row in coeff for v in row))
    rows=tuple(tuple(int(v*den) for v in row) for row in coeff)
    e=tuple(i-min(policy.exponents) for i in policy.exponents)
    return Rule(rows,e,num,odds_bits,prob_bits,state_bits)


def compile_rule(policy, *, odds_ladder=(2,4,6,8,12,16), prob_ladder=(8,12,16,24), state_bits=12):
    cells=decide(policy.constraints(),policy.domain)
    if cells['status']=='unsat':
        return {'status':'unsat','attempts':0}
    samples=[F(cells['cells'][i][3]) for i in cells['feasible'] if cells['cells'][i][0]=='open']
    if not samples:
        return {'status':'no_open_cell','attempts':0}
    attempts=0
    for ob in odds_ladder:
        for sample in samples:
            num=round(sample*(1<<ob)); center=F(num,1<<ob); radius=F(1,1<<(ob+1))
            lo,hi=center-radius,center+radius
            if not F(policy.domain[0])<=lo<=hi<=F(policy.domain[1]):
                continue
            for pb in prob_ladder:
                attempts+=1
                data=tightened(policy,lo,hi,pb,state_bits)
                if data is None:
                    continue
                polys,qmin,gain,loss=data
                paths,visited=cover(polys,lo,hi)
                if paths is not None:
                    return dict(status='compiled',rule=build_rule(policy,num,ob,pb,state_bits),lo=lo,hi=hi,
                                paths=paths,qmin=qmin,gain=gain,loss=loss,attempts=attempts,visited=visited)
    return {'status':'unknown','attempts':attempts}


def verify(policy,receipt):
    if receipt['status']!='compiled':
        return False
    r=receipt['rule']
    if not all(isinstance(v,int) and v>=1 for v in (r.odds_num,r.odds_bits,r.prob_bits,r.state_bits)):
        return False
    center=F(r.odds_num,1<<r.odds_bits); radius=F(1,1<<(r.odds_bits+1))
    lo,hi=center-radius,center+radius
    if (lo,hi)!=(receipt['lo'],receipt['hi']) or not F(policy.domain[0])<=lo<=hi<=F(policy.domain[1]):
        return False
    if r!=build_rule(policy,r.odds_num,r.odds_bits,r.prob_bits,r.state_bits):
        return False
    data=tightened(policy,lo,hi,r.prob_bits,r.state_bits)
    if data is None:
        return False
    polys,qmin,gain,loss=data
    return (qmin,gain,loss)==(receipt['qmin'],receipt['gain'],receipt['loss']) and check_cover(polys,lo,hi,receipt['paths'])


def exact_check(policy,rule,state,true_state=None):
    """Independent rational check of represented output, gain and KL/Renyi guard."""
    s=Q(state,1<<rule.state_bits) if true_state is None else Q(true_state)
    assert 0<=s<=1 and abs(s-Q(state,1<<rule.state_bits))<=Q(1,1<<(rule.state_bits+1))
    w=[F(sp.sympify(v).subs(S,s)) for v in policy.weights]
    p=[v/sum(w) for v in w]
    r=[F(sp.sympify(v).subs(S,s)) for v in policy.rewards]
    q=[F(v,1<<rule.prob_bits) for v in rule.counts(state)]
    gain=sum((b-a)*v for a,b,v in zip(p,q,r,strict=True))
    assert sum(q)==1 and min(q)>0
    assert F(sp.sympify(policy.lower).subs(S,s))<=gain<=F(sp.sympify(policy.upper).subs(S,s))
    ratio=F(sp.sympify(policy.ratio).subs(S,s))
    if policy.mode=='kl':
        d=lcm(*(v.denominator for v in p)); prod=F(1)
        for a,b in zip(p,q,strict=True):
            prod*=(a/b)**int(d*a)
        assert prod<=ratio**d
    else:
        assert sum(a*a/b for a,b in zip(p,q,strict=True))<=ratio


def panel():
    rows=[]
    narrow=Policy((1,1),(0,1),(0,1),Q(1,6)-Q(1,1024),Q(1,6)+Q(1,1024),Q(2),'kl')
    for name,p in (*fixtures(),('narrow',narrow)):
        c=compile_rule(p)
        row={'name':name,'status':c['status'],'attempts':c['attempts']}
        if c['status']=='compiled':
            assert verify(p,c)
            r=c['rule']; scale=1<<r.state_bits
            for state in range(0,scale+1,scale//128):
                exact_check(p,r,state)
                if state<scale:
                    exact_check(p,r,state,Q(2*state+1,2*scale))
            row.update(odds=str(F(r.odds_num,1<<r.odds_bits)),odds_bits=r.odds_bits,prob_bits=r.prob_bits,
                       leaves=len(c['paths']),visited=c['visited'],qmin=float(c['qmin']),gain_reserve=float(c['gain']),
                       relative_prob_reserve=float(c['loss']),checked_states=257,signed_bits=r.signed_bits())
        rows.append(row)
    return rows


if __name__=='__main__':
    print(json.dumps(panel(),indent=2))
