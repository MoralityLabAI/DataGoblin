"""ATG-15: Fisher mixture controller and nonlinear recurrent replay, CPU only."""

import json
import time
from fractions import Fraction as F

import numpy as np
from scipy.special import logsumexp, softmax

from mixture_cert import evaluate, quantities, search, verify
from panel14 import fixture, numeric
from policy_cert import classify


class Policy:
    def __init__(self, z, d, reward, weights, budgets):
        self.z, self.d, self.reward = z, d, reward
        self.weights, self.budgets = weights, budgets
        self.p = softmax(z, axis=-1)
        self.part = logsumexp(z, axis=-1)
        self.mean = np.einsum('sa,sai->si', self.p, d)
        center = d - self.mean[:, None, :]
        fisher = np.einsum('sa,sai,saj->sij', self.p, center, center)
        self.h = np.einsum('ks,sij->kij', weights, fisher)
        self.g = np.einsum('sa,sa,sai->i', self.p, reward, center) / len(z)

    def metrics(self, x):
        return self.endpoint(self.z + self.d @ x)

    def endpoint(self, z):
        q = softmax(z, axis=-1)
        k = logsumexp(z, axis=-1) - self.part - np.sum(self.p * (z - self.z), axis=-1)
        return float(np.mean(np.sum((q - self.p) * self.reward, axis=-1))), self.weights @ k

    def fisher_ray(self, rays=65):
        t = np.linspace(0, 1, rays)
        r = np.stack((1-t, t), axis=1)
        curvature = np.maximum(np.einsum('ri,kij,rj->kr', r, self.h, r), 1e-300)
        cap = np.minimum(1 / np.max(r, axis=1), np.min(np.sqrt(2*self.budgets[:, None]/curvature), axis=0))
        points = r * cap[:, None]
        score = points @ self.g
        return points[score.argmax()] if score.max() > 0 else np.zeros(2)

    def polish(self, ray):
        """Numerical affine KL bisection + feasible ray samples, not global reward optimization."""
        if not np.any(ray):
            return ray.copy()
        ray = ray / np.max(ray)
        lo, hi = 0., 1.
        safe = lambda x: np.all(self.metrics(x)[1] <= self.budgets * (1-1e-9))  # noqa: E731
        if safe(ray):
            lo = 1.
        else:
            for _ in range(32):
                mid = (lo+hi)/2
                if safe(mid*ray):
                    lo = mid
                else:
                    hi = mid
        points = [ray * (lo*t) for t in np.linspace(0, 1, 17)]
        return max(points, key=lambda x: self.metrics(x)[0])


def as_policy(s, c):
    z, a, b, r = np.array(s, dtype=float).transpose(1, 0, 2)
    w, budget = zip(*c, strict=True)
    return Policy(z, np.stack((a,b), axis=-1), r, np.array(w,float), np.array(budget,float))


def affine_panel():
    rows = []
    for mode, root in [('complementary', 5000), ('cancellation', 5001)] + [('random', i) for i in range(5002, 5010)]:
        s,c = fixture(root, mode)
        p = as_policy(s,c)
        t = time.perf_counter()
        quadratic = p.fisher_ray()
        mix = p.polish(quadratic)
        elapsed = time.perf_counter()-t
        axes = [p.polish(np.eye(2)[j]) for j in range(2)]
        best = max([mix,*axes],key=lambda x:p.metrics(x)[0])
        _,_,lam,points,_ = numeric(s,c)
        rational = lambda x: tuple(F(float(v)) for v in x)  # noqa: E731
        cert = search(s,c,multipliers=lam,witnesses=(*points,rational(best)),max_boxes=1500)
        evaluate.cache_clear()
        assert verify(s,c,cert)
        _, gain, _, kl, _ = quantities(s,c,rational(best),48)
        assert all(k[1]<=b for k,(_,b) in zip(kl,c,strict=True))
        rows.append(dict(mode=mode,root=root,quadratic_gain=p.metrics(quadratic)[0],
                         quadratic_viol=bool(np.any(p.metrics(quadratic)[1]>p.budgets+1e-12)),
                         polished_gain=p.metrics(mix)[0],axis_gain=max(p.metrics(x)[0] for x in axes),
                         gain_lower=float(gain[0]),opt_lower=float(cert['lower']),opt_upper=float(cert['upper']),
                         regret_upper=float(cert['upper']-gain[0]),boxes=cert['visited'],seconds=elapsed))
    return rows


def logits(x,w,r,k=3):
    h=[np.zeros_like(x)]
    for _ in range(k):
        h.append(np.tanh(x+h[-1]@w))
    return h,np.stack([a@r for a in h[2:]])


def jvp(h,w,r,d):
    u=np.zeros_like(h[0]); out=[]
    for k in range(1,len(h)):
        u=(u@w+h[k-1]@d)*(1-h[k]**2)
        if k>=2:
            out.append(u@r)
    return np.stack(out)


def gradient(h,w,r,dz):
    adj=dz@r.T; g=np.zeros_like(w)
    for k in range(len(h)-1,0,-1):
        adj*=1-h[k]**2
        g+=h[k-1].T@adj
        adj=adj@w.T
    return g


def remainder_range(w,d,r,depth=3):
    """Uniform exact-real bound on action range of logit Taylor remainder at t=1."""
    a=np.linalg.norm(w,2)+np.linalg.norm(d,2)
    b=np.linalg.norm(d,2)
    h=np.sqrt(w.shape[0]); u=v=0.
    pair=max(np.linalg.norm(r[:,i]-r[:,j]) for i in range(r.shape[1]) for j in range(i))
    out=[]
    for k in range(1,depth+1):
        z1=a*u+(b*h if k>1 else 0.)
        v=a*v+2*b*u+z1*z1
        u=z1
        if k>=2:
            out.append(.5*pair*v)
    return np.array(out)


def transfer_bound(ka, rho, weights):
    """Weighted affine KL and per-state error range -> actual KL upper bound."""
    return (np.sqrt(np.maximum(ka,0.))+np.sqrt(weights@(rho*rho)/8))**2


def replay(root,delta):
    rng=np.random.default_rng(root)
    d,n,actions=12,16,5
    w=rng.normal(size=(d,d))/(2*np.sqrt(d))
    r=rng.normal(size=(d,actions))/np.sqrt(d)
    x=rng.normal(size=(n,d)); teacher=rng.normal(size=w.shape)/np.sqrt(d)
    labels=logits(x,teacher,r)[1][-1].argmax(axis=1)
    h,z=logits(x,w,r); p=softmax(z[-1],axis=1)
    rewards=np.eye(actions)[labels]
    # Four sampled actions/context, binary immediate reward; known labels used by controller.
    u=rng.random((4,n)); picks=(u[:,:,None]>=np.cumsum(p,axis=1)[None]).sum(2).clip(0,actions-1)
    g=gradient(h,w,r,((np.eye(actions)[picks]-p)*(picks==labels)[...,None]).mean(0)/n)
    us,s,vt=np.linalg.svd(g,full_matrices=False)
    raw=g; damp=(us*(s/np.hypot(s,.25*max(s[0],1e-12))))@vt
    directions=np.stack([a*.5/max(np.linalg.norm(a,2),1e-12) for a in (raw,damp)])
    ds=np.stack([jvp(h,w,r,a).reshape(2*n,actions) for a in directions],axis=-1)
    weights=np.zeros((2,2*n)); weights[0,:n]=1/n; weights[1,n:]=1/n
    policy=Policy(z.reshape(2*n,actions),ds,np.concatenate((np.zeros_like(rewards),2*rewards)),weights,np.full(2,delta))
    proposal=policy.polish(policy.fisher_ray())
    axes=[policy.polish(np.eye(2)[j]) for j in range(2)]

    def endpoint(coef):
        m=np.einsum('i,ijk->jk',coef,directions)
        actual=logits(x,w+m,r)[1].reshape(2*n,actions)
        pred=policy.z+ds@coef
        ga,ka=policy.metrics(coef); gn,kn=policy.endpoint(actual)
        rho=np.ptp(actual-pred,axis=1)
        theoretical=np.repeat(remainder_range(w,m,r),n)
        assert np.all(rho<=theoretical+1e-12)
        measured=transfer_bound(ka,rho,weights)
        prior=transfer_bound(ka,theoretical,weights)
        assert np.all(kn<=measured+1e-12) and np.all(kn<=prior+1e-12)
        return gn,kn,prior,ga,ka

    def guard(coef,prior=False):
        # Feasible-endpoint bisection, no global monotonicity claim for weight path.
        lo,hi=0.,1.
        good=endpoint(np.zeros(2))
        e=endpoint(coef)
        if np.all(e[2 if prior else 1]<=delta*(1-1e-8)):
            return coef,e
        for _ in range(16):
            mid=(lo+hi)/2
            e=endpoint(mid*coef)
            if np.all(e[2 if prior else 1]<=delta*(1-1e-8)):
                lo,good=mid,e
            else:
                hi=mid
        return lo*coef,good

    def exact_endpoint(coef):
        m=np.einsum('i,ijk->jk',coef,directions)
        actual=logits(x,w+m,r)[1].reshape(2*n,actions)
        # Exact subtraction of represented logits, before any float subtraction.
        pairs=[]
        for old,new in zip(policy.z,actual,strict=True):
            oldq,newq=[tuple(F(float(v)) for v in row) for row in (old,new)]
            pairs.append((oldq,tuple(b-a for a,b in zip(oldq,newq,strict=True))))
        cons=tuple((tuple(F(int(v!=0),n) for v in row),F(str(delta))) for row in weights)
        return classify(tuple(pairs),cons,F(1),48)=='inside'

    selected,e=guard(proposal); strict,pe=guard(proposal,True)
    axis=[guard(a)[1][0] for a in axes]
    # Stronger numerical control: choose best feasible actual endpoint on each axis grid.
    axisgrid=max([e0[0] for i in range(2) for t in np.linspace(0,1,65)
                  for e0 in (endpoint(np.eye(2)[i]*t),) if np.all(e0[1]<=delta)],default=0.)
    original=endpoint(proposal)
    assert exact_endpoint(selected) and exact_endpoint(strict)
    return dict(root=root,delta=delta,affine_gain=original[3],actual_unchecked_gain=original[0],
                unchecked_violation=bool(np.any(original[1]>delta+1e-12)),guard_gain=e[0],
                prior_gain=pe[0],axis_gain=max(axis),axisgrid_gain=axisgrid,
                guard_shrunk=bool(np.any(selected!=proposal)),prior_shrunk=bool(np.any(strict!=proposal)),
                prior_factor=float(np.linalg.norm(strict)/max(np.linalg.norm(proposal),1e-30)),
                guard_kl=float(max(e[1])),prior_kl=float(max(pe[1])))


def test_jvp_transfer():
    rng=np.random.default_rng(421); x,w,r,d=[rng.normal(size=s)/3 for s in ((5,4),(4,4),(4,3),(4,4))]
    h,z=logits(x,w,r)
    derivative=jvp(h,w,r,d)
    fd=(logits(x,w+1e-5*d,r)[1]-logits(x,w-1e-5*d,r)[1])/2e-5
    np.testing.assert_allclose(derivative,fd,atol=1e-9)
    for delta in (.003,.03):
        row=replay(89,delta)
        assert row['guard_kl']<=delta and row['prior_kl']<=delta


def test_controller():
    for mode in ('complementary','cancellation','random'):
        s,c=fixture(5000,mode); p=as_policy(s,c)
        a=p.fisher_ray(); b=p.polish(a)
        assert np.all(np.einsum('i,kij,j->k',a,p.h,a)<=2*p.budgets+1e-12)
        assert np.all(p.metrics(b)[1]<=p.budgets+1e-12)
        assert p.metrics(b)[0]>=-1e-14


if __name__=='__main__':
    print(json.dumps(dict(affine=affine_panel(),replay=[replay(i,d) for d in (.003,.03) for i in range(5100,5112)]),indent=2))
