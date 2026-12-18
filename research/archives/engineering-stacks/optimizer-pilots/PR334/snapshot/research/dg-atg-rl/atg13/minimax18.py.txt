"""ATG-18: cost-constrained minimax behavior design and exact rational gap checks."""
import json
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog, minimize


def arrays(p, qs, costs):
    p, qs, c = [np.asarray(v, float) for v in (p, qs, costs)]
    a = (qs-p[None])**2/(4*p.shape[0])
    return p, a.reshape(len(qs), -1), c.ravel()/len(p)


def values(a, b):
    return np.sum(a/b, axis=1)


def fit(p, qs, costs, cap, kappa):
    """Floating proposal only. Exact checking is separate."""
    p, a, c = arrays(p, qs, costs)
    n, j = p.shape
    floor = float(kappa)*p.ravel()
    scale = max(values(a, p.ravel()).max(), 1e-12)
    a = a/scale
    eq = np.repeat(np.eye(n), j, axis=1)
    eq = np.column_stack((eq, np.zeros(n)))
    x0 = np.r_[p.ravel(), values(a, p.ravel()).max()]
    sol = minimize(lambda x: x[-1], x0, jac=lambda x: np.r_[np.zeros(n*j), 1.],
                   bounds=[(v, 1.) for v in floor]+[(0., None)], method='SLSQP',
                   constraints=[{'type':'eq', 'fun':lambda x: eq@x-1, 'jac':lambda x: eq},
                                {'type':'ineq', 'fun':lambda x: x[-1]-values(a,x[:-1]),
                                 'jac':lambda x: np.column_stack((a/x[:-1]**2,np.ones(len(a))))},
                                {'type':'ineq', 'fun':lambda x: float(cap)-c@x[:-1],
                                 'jac':lambda x: np.r_[-c,0.]}],
                   options={'ftol':1e-12,'maxiter':400})
    return sol.x[:-1].reshape(p.shape), bool(sol.success)


def simplex(row):
    v = tuple(F(max(0.,float(x))) for x in row)
    return tuple(x/sum(v) for x in v)


def cost(b, costs):
    return sum(x*y for row,cr in zip(b,costs,strict=True) for x,y in zip(row,cr,strict=True))/len(b)


def feasible(b, p, costs, cap, kappa):
    return (len(b)==len(p) and all(len(row)==len(pr) and sum(row)==1 and
            all(x>0 and x>=kappa*y for x,y in zip(row,pr,strict=True))
            for row,pr in zip(b,p,strict=True)) and cost(b,costs)<=cap)


def rationalize(b, p, costs, cap, kappa):
    v = tuple(simplex(row) for row in b)
    for mix in (F(1,10**8),F(1,10**6),F(1,10000),F(1,100),F(1)):
        r = tuple(tuple((1-mix)*x+mix*y for x,y in zip(row,pr,strict=True))
                  for row,pr in zip(v,p,strict=True))
        if feasible(r,p,costs,cap,kappa):
            return r
    raise ValueError('old policy not feasible')


def multipliers(p, qs, costs, cap, kappa, b):
    """LP selects a supporting tangent and cost multiplier, not a proof."""
    pf, a, c = arrays(p,qs,costs)
    x = np.asarray(b,float).ravel(); floor = float(kappa)*pf.ravel()
    n,j = pf.shape; k = len(a)
    g = -a/x**2
    intercept = values(a,x)+g@(floor-x)
    # Variables: lambda (simplex), nu >= 0, per-context minimum z (free).
    mat = np.column_stack((-g.T,-c,np.repeat(np.eye(n),j,axis=0)))
    obj = -np.r_[intercept,c@floor-float(cap),np.full(n,1-float(kappa))]
    sol = linprog(obj,A_ub=mat,b_ub=np.zeros(n*j),A_eq=[np.r_[np.ones(k),np.zeros(n+1)]],
                  b_eq=[1.],bounds=[(0.,None)]*(k+1)+[(None,None)]*n,method='highs')
    if not sol.success:
        raise RuntimeError(sol.message)
    return simplex(sol.x[:k]),F(max(0.,float(sol.x[k])))


def certificate(p, qs, costs, cap, kappa, b, lam, nu):
    """Exact Fraction check of a primal upper and tangent-dual lower bound."""
    if not feasible(b,p,costs,cap,kappa) or len(lam)!=len(qs) or sum(lam)!=1 or min(lam)<0 or nu<0:
        raise ValueError('invalid certificate witness')
    n = len(p)
    if not all(sum(row)==1 and min(row)>0 for row in p) or any(
            sum(row)!=1 or min(row)<0 for q in qs for row in q):
        raise ValueError('invalid input distributions')
    f = [sum((x-y)**2/z for qr,pr,br in zip(q,p,b,strict=True)
             for x,y,z in zip(qr,pr,br,strict=True))/(4*n) for q in qs]
    lower = sum(l*v for l,v in zip(lam,f,strict=True))-nu*cap
    for s,(pr,br,cr) in enumerate(zip(p,b,costs,strict=True)):
        grad = [-sum(l*(q[s][a]-pr[a])**2 for l,q in zip(lam,qs,strict=True))/(4*n*z*z)
                for a,z in enumerate(br)]
        v = [g+nu*c/n for g,c in zip(grad,cr,strict=True)]
        lower += -sum(g*z for g,z in zip(grad,br,strict=True))
        lower += kappa*sum(x*y for x,y in zip(v,pr,strict=True))+(1-kappa)*min(v)
    return max(F(0),lower),max(f)


def exact_values(p, qs, b):
    return tuple(sum((x-y)**2/z for qr,pr,br in zip(q,p,b,strict=True)
                 for x,y,z in zip(qr,pr,br,strict=True))/(4*len(p)) for q in qs)


def inverse(p, qs, costs, kappa, target, interior):
    """Minimize exploration cost at the fixed target variance. Exact tangent gap."""
    pf,a,c = arrays(p,qs,costs); n,j = pf.shape; k=len(a)
    floor = float(kappa)*pf.ravel()
    eq = np.repeat(np.eye(n),j,axis=1)
    a = a/float(target)
    sol = minimize(lambda x:c@x,np.asarray(interior,float).ravel(),jac=lambda x:c,
                   bounds=[(v,1.) for v in floor],method='SLSQP',
                   constraints=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq},
                                {'type':'ineq','fun':lambda x:1-values(a,x),'jac':lambda x:a/x**2}],
                   options={'ftol':1e-12,'maxiter':400})
    v=tuple(simplex(row) for row in sol.x.reshape(pf.shape))
    for mix in (F(1,10**8),F(1,10**6),F(1,10000),F(1,100),F(1)):
        b=tuple(tuple((1-mix)*x+mix*y for x,y in zip(row,pr,strict=True))
                for row,pr in zip(v,interior,strict=True))
        fv=exact_values(p,qs,b)
        if feasible(b,p,costs,F(1),kappa) and max(fv)<=target:
            break
    else:
        raise ValueError('no feasible inverse witness')
    # The unscaled gradients and LP give nonnegative tangent multipliers.
    _,a,c=arrays(p,qs,costs); x=np.asarray(b,float).ravel(); g=-a/x**2
    intercept=values(a,x)-float(target)+g@(floor-x)
    mat=np.column_stack((-g.T,np.repeat(np.eye(n),j,axis=0)))
    lp=linprog(-np.r_[intercept,np.full(n,1-float(kappa))],A_ub=mat,b_ub=c,
               bounds=[(0.,None)]*k+[(None,None)]*n,method='highs')
    if not lp.success:
        raise RuntimeError(lp.message)
    lam=tuple(F(max(0.,float(v))) for v in lp.x[:k])
    lower=sum(l*(f-target) for l,f in zip(lam,fv,strict=True))
    for s,(pr,br,cr) in enumerate(zip(p,b,costs,strict=True)):
        grad=[-sum(l*(q[s][a]-pr[a])**2 for l,q in zip(lam,qs,strict=True))/(4*n*z*z)
              for a,z in enumerate(br)]
        v=[g+c/n for g,c in zip(grad,cr,strict=True)]
        lower-=sum(g*z for g,z in zip(grad,br,strict=True))
        lower+=kappa*sum(x*y for x,y in zip(v,pr,strict=True))+(1-kappa)*min(v)
    upper=cost(b,costs)
    assert lower<=upper
    return b,max(F(0),lower),upper,bool(sol.success)


def baseline(p, qs, costs, cap, kappa, mode):
    if mode=='old':
        return p
    target=[]
    for s,row in enumerate(p):
        e=tuple(max(abs(q[s][a]-v) for q in qs) for a,v in enumerate(row))
        target.append(tuple(F(1,len(row)) for _ in row) if mode=='uniform' else
                      tuple(v/sum(e) for v in e) if sum(e) else row)
    increase=cost(target,costs)-cost(p,costs)
    eta=min(1-kappa,(cap-cost(p,costs))/increase) if increase>0 else 1-kappa
    return tuple(tuple((1-eta)*x+eta*y for x,y in zip(row,t,strict=True)) for row,t in zip(p,target,strict=True))


def metrics(p,qs,costs,b,rewards):
    pf,a,c=arrays(p,qs,costs); bf=np.asarray(b,float)
    dif=np.asarray(qs,float)-pf[None]
    v=values(a,bf.ravel()); width=np.max(np.abs(dif/bf[None]),axis=(1,2))
    t=np.log(len(qs)/.05); margin=np.sqrt(2*v*t/(128*len(p)))+2*width*t/(3*128*len(p))
    return {'variance':float(max(v)), 'margin':float(max(margin)), 'cost':float(cost(b,costs)),
            'collected_reward':float(np.mean(np.sum(bf*np.asarray(rewards,float),axis=1)))}


def fixture(seed,kind):
    rng=np.random.default_rng(seed); n,j=3,5
    def row(v):
        return tuple(F(int(x),int(sum(v))) for x in v)
    p=tuple(row(rng.integers(1,20,j)) for _ in range(n))
    if kind=='rare':
        p=tuple(row([1,200,300,250,249]) for _ in range(n))
    qs=[p]
    for k in range(4):
        rows=[]
        for s,pr in enumerate(p):
            if kind=='disjoint':
                t=tuple(F(int(a==(k+s)%j)) for a in range(j))
            elif kind=='rare':
                t=tuple(F(int(a==0)) if k<2 else F(int(a==(k+s)%j)) for a in range(j))
            else:
                t=row(rng.integers(1,20,j))
            mix=F(k+1,20)
            rows.append(tuple((1-mix)*x+mix*y for x,y in zip(pr,t,strict=True)))
        qs.append(tuple(rows))
    costs=tuple(tuple(F(int(x),10) for x in rng.integers(0,11,j)) for _ in range(n))
    if kind=='rare':
        costs=tuple((F(1),F(0),F(0),F(0),F(0)) for _ in range(n))
    rewards=tuple(tuple(F(int(x)) for x in rng.integers(0,2,j)) for _ in range(n))
    if kind=='rare':
        rewards=tuple((F(1),F(0),F(0),F(0),F(0)) for _ in range(n))
    return p,tuple(qs),costs,rewards


def run(seed,kind,allowance):
    p,qs,c,rewards=fixture(seed,kind); kappa=F(1,2); cap=cost(p,c)+allowance
    candidate,success=fit(p,qs,c,cap,kappa)
    b=rationalize(candidate,p,c,cap,kappa)
    lam,nu=multipliers(p,qs,c,cap,kappa,b)
    lo,hi=certificate(p,qs,c,cap,kappa,b,lam,nu)
    arms={'minimax':metrics(p,qs,c,b,rewards)}
    env=baseline(p,qs,c,cap,kappa,'envelope')
    target=max(exact_values(p,qs,env))
    ib,il,iu,isol=inverse(p,qs,c,kappa,target,b) if hi<target else (env,F(0),cost(env,c),False)
    for mode in ('old','uniform','envelope'):
        v=baseline(p,qs,c,cap,kappa,mode)
        assert feasible(v,p,c,cap,kappa)
        arms[mode]=metrics(p,qs,c,v,rewards)
    return dict(seed=seed,kind=kind,allowance=float(allowance),success=success,
                lower=float(lo),upper=float(hi),relative_gap=float((hi-lo)/hi) if hi else 0.,strict_envelope=hi<target,arms=arms,
                inverse={'lower':float(il),'upper':float(iu),'success':isol,
                         'metrics':metrics(p,qs,c,ib,rewards)})


def test_certificate():
    for kind in ('random','disjoint','rare'):
        p,q,c,_=fixture(9111,kind); cap=cost(p,c)+F(1,100); kappa=F(1,2)
        x,_=fit(p,q,c,cap,kappa); b=rationalize(x,p,c,cap,kappa)
        lam,nu=multipliers(p,q,c,cap,kappa,b)
        lo,hi=certificate(p,q,c,cap,kappa,b,lam,nu)
        assert 0<=lo<=hi and hi-lo<=hi*F(1,1000)
        env=baseline(p,q,c,cap,kappa,'envelope'); target=max(exact_values(p,q,env))
        ib,il,iu,_=inverse(p,q,c,kappa,target,b)
        assert max(exact_values(p,q,ib))<=target and il<=iu<=cost(env,c)
        assert iu-il<=F(1,10000)
        for mode in ('old','uniform','envelope'):
            v=baseline(p,q,c,cap,kappa,mode)
            _,upper=certificate(p,q,c,cap,kappa,v,lam,nu)
            assert lo<=upper
        try:
            certificate(p,q,c,cap,kappa,b,lam,-F(1))
        except ValueError:
            pass
        else:
            raise AssertionError('accepted negative multiplier')


def test_two_actions():
    p=((F(999,1000),F(1,1000)),); q=(p,((F(9,10),F(1,10)),)); c=((F(0),F(1)),)
    cap=F(1,20); kappa=F(1,2)
    b=((1-cap,cap),); lam=(F(0),F(1))
    a=(F(99,1000)**2)/4
    nu=a/cap**2-a/(1-cap)**2
    lo,hi=certificate(p,q,c,cap,kappa,b,lam,nu)
    assert lo==hi==a*(1/cap+1/(1-cap))


if __name__=='__main__':
    print(json.dumps([run(s,k,a) for k in ('random','disjoint','rare')
                      for a in (F(1,100),F(1,20)) for s in range(9000,9012)],indent=2))
