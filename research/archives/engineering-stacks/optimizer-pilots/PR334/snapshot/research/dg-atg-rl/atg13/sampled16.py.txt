"""ATG-16: independent sampled-reward selection with finite-candidate confidence bounds."""

import json
import math
import time

import numpy as np
from scipy.special import logsumexp, softmax

from controller15 import gradient, logits

CAPS = (1.25, 2., 4., math.inf)
ARMS = ('raw', 'damped', 'axis', 'mix', 'lcb', 'penalty')


def draw(p, uniforms, labels):
    actions = (uniforms[..., None] >= np.cumsum(p, axis=1)[None]).sum(2).clip(0, p.shape[1]-1)
    return actions, (actions == labels[None]).astype(float)


def confidence(p, qs, actions, rewards, failure=.05, caps=CAPS):
    """Conditional on a fixed candidate panel and independent stratified samples.

    Return empirical gains and simultaneous lower confidence bounds for mean
    immediate reward on the fixed contexts. Exact-real probability statement;
    these floating computations are not interval-certified.
    """
    if not (0 < failure < 1) or not caps or any(c < 1 for c in caps):
        raise ValueError('invalid confidence settings')
    if np.any(p <= 0) or not np.isfinite(qs).all() or np.any(qs < 0):
        raise ValueError('invalid probability support')
    if not np.allclose(p.sum(1), 1, atol=1e-12, rtol=0) or not np.allclose(qs.sum(2), 1, atol=1e-12, rtol=0):
        raise ValueError('probabilities must sum to one')
    if actions.shape != rewards.shape or actions.shape[1] != len(p) or not actions.size:
        raise ValueError('invalid stratified samples')
    if not np.isfinite(rewards).all() or np.any((rewards < 0) | (rewards > 1)):
        raise ValueError('rewards must lie in [0,1]')
    if np.any((actions < 0) | (actions >= p.shape[1])):
        raise ValueError('invalid actions')
    w = qs / p[None]
    if not np.isfinite(w).all():
        raise ValueError('nonfinite likelihood ratio')
    num = actions.size
    t = math.log(len(qs)*len(caps)/failure)
    states = np.arange(len(p))[None, :]
    raw = np.mean((w[:, states, actions]-1)*(rewards-.5)[None], axis=(1,2))
    bounds, margins, biases = [], [], []
    for cap in caps:
        h = np.minimum(w, cap)-1
        sample = np.mean(h[:, states, actions]*(rewards-.5)[None], axis=(1,2))
        # Known design variance bound (conditional on p,qs; no reward oracle).
        v = .25*np.mean(np.sum(p[None]*h*h, axis=2), axis=1)
        b = np.max(np.abs(h), axis=(1,2))
        tail = .5*np.mean(np.sum(p[None]*(w-np.minimum(w,cap)), axis=2), axis=1)
        margin = np.sqrt(2*v*t/num) + 2*b*t/(3*num)
        bounds.append(sample-tail-margin)
        margins.append(margin)
        biases.append(tail)
    bounds = np.stack(bounds)
    return raw, bounds.max(axis=0), bounds, np.stack(margins), np.stack(biases)


def sampled_gradient(h, w, r, p, actions, rewards):
    dz = ((np.eye(p.shape[1])[actions]-p)*(rewards-.5)[...,None]).mean(0)/len(p)
    return gradient(h,w,r,dz)


def directions(g):
    u,s,v = np.linalg.svd(g,full_matrices=False)
    damp = (u*(s/np.hypot(s,.25*max(s[0],1e-12))))@v
    return np.stack([a*.5/max(np.linalg.norm(a,2),1e-12) for a in (g,damp)])


def candidates(x,w,r,ds,z,delta,rays=9):
    """Generate the panel using logits and proposal directions only, no selection rewards."""
    p=softmax(z,axis=-1); part=logsumexp(z,axis=-1)

    def endpoint(update):
        nz=logits(x,w+update,r)[1]
        k=(logsumexp(nz,axis=-1)-part-np.sum(p*(nz-z),axis=-1)).mean(1)
        return softmax(nz[-1],axis=-1),k

    updates=[np.zeros_like(w)]; qs=[p[-1]]; kinds=[-1]; kls=[0.]
    for i,t in enumerate(np.linspace(0,1,rays)):
        d=(1-t)*ds[0]+t*ds[1]
        lo,hi=0.,1.
        if max(endpoint(d)[1])<=delta*(1-1e-8):
            lo=1.
        else:
            for _ in range(12):
                mid=(lo+hi)/2
                if max(endpoint(mid*d)[1])<=delta*(1-1e-8):
                    lo=mid
                else:
                    hi=mid
        for f in (.5,1.):
            update=lo*f*d
            q,k=endpoint(update)
            # Do not assume nonlinear KL is monotone even for the smaller candidate.
            if np.all(np.isfinite(k)) and max(k)<=delta*(1-1e-8):
                updates.append(update); qs.append(q); kinds.append(0 if i==0 else 1 if i==rays-1 else 2)
                kls.append(float(max(k)))
    return np.stack(updates),np.stack(qs),np.array(kinds),np.array(kls)


def select(raw,lcb,kinds,arm):
    allowed=np.ones(len(kinds),dtype=bool)
    if arm=='raw':
        allowed=(kinds==-1)|(kinds==0)
    elif arm=='damped':
        allowed=(kinds==-1)|(kinds==1)
    elif arm=='axis':
        allowed=kinds!=2
    score=lcb if arm=='lcb' else .75*raw+.25*lcb if arm=='penalty' else raw
    return int(np.argmax(np.where(allowed,score,-np.inf)))


def fixture(root,n=32,d=12):
    rng=np.random.default_rng(root); actions=5
    w=rng.normal(size=(d,d))/(2*np.sqrt(d)); r=rng.normal(size=(d,actions))/np.sqrt(d)
    x,test=rng.normal(size=(2,n,d)); teacher=rng.normal(size=w.shape)/np.sqrt(d)
    labels,test_labels=[logits(v,teacher,r)[1][-1].argmax(1) for v in (x,test)]
    return rng,w,r,x,test,labels,test_labels


def panel_step(root,m,delta=.03):
    rng,w,r,x,test,labels,test_labels=fixture(root)
    h,z=logits(x,w,r); p=softmax(z[-1],axis=1)
    ap,rp=draw(p,rng.random((4,len(x))),labels)
    ds=directions(sampled_gradient(h,w,r,p,ap,rp))
    updates,qs,kinds,kls=candidates(x,w,r,ds,z,delta)
    # Separate RNG draw groups; neither candidate geometry nor proposal gradient uses selection rewards.
    a,y=draw(p,rng.random((m,len(x))),labels)
    av,yv=draw(p,rng.random((m,len(x))),labels)
    raw,lcb,bounds,_,_=confidence(p,qs,a,y)
    audit=confidence(p,qs,av,yv)[0]
    reuse=confidence(p,qs,ap,rp)[0]  # deliberately invalid for confidence; bias diagnostic only
    # Oracle is used only by the evaluator after all proposed selection scores are formed.
    true=(qs[:,np.arange(len(x)),labels]-p[np.arange(len(x)),labels]).mean(1)
    pt=softmax(logits(test,w,r)[1][-1],axis=1)
    base=pt[np.arange(len(test)),test_labels].mean()
    result={}
    for arm in (*ARMS,'reuse','oracle'):
        i=int(reuse.argmax()) if arm=='reuse' else int(true.argmax()) if arm=='oracle' else select(raw,lcb,kinds,arm)
        qt=softmax(logits(test,w+updates[i],r)[1][-1],axis=1)
        result[arm]=dict(gain=float(true[i]),test_gain=float(qt[np.arange(len(test)),test_labels].mean()-base),
                         estimate=float(reuse[i] if arm=='reuse' else raw[i]),audit=float(audit[i]),
                         lcb=float(lcb[i]),zero=bool(i==0),interior=bool(kinds[i]==2),kl=float(kls[i]))
    return dict(root=root,samples=m,coverage=bool(np.all(bounds<=true[None]+1e-12)),arms=result)


def training(root,steps=40,m=16,delta=.03):
    rng,initial,r,x,test,labels,test_labels=fixture(root)
    proposal=rng.random((steps,4,len(x))); selection=rng.random((steps,m,len(x)))
    start=softmax(logits(test,initial,r,6)[1],axis=-1)
    base=start[:,np.arange(len(test)),test_labels].mean(1)
    result={}
    for arm in ARMS:
        w=initial.copy(); stats=[]; t0=time.perf_counter()
        for ap,aselect in zip(proposal,selection,strict=True):
            h,z=logits(x,w,r); p=softmax(z[-1],axis=1)
            aa,yy=draw(p,ap,labels)
            ds=directions(sampled_gradient(h,w,r,p,aa,yy))
            updates,qs,kinds,kls=candidates(x,w,r,ds,z,delta)
            a,y=draw(p,aselect,labels)
            raw,lcb,_,_,_=confidence(p,qs,a,y)
            i=select(raw,lcb,kinds,arm)
            w=w+updates[i]
            stats.append([i==0,kinds[i]==2,kls[i]])
        elapsed=time.perf_counter()-t0
        q=softmax(logits(test,w,r,6)[1],axis=-1)
        value=q[:,np.arange(len(test)),test_labels].mean(1)
        result[arm]=dict(reward=value.tolist(),gain=(value-base).tolist(),stats=np.mean(stats,axis=0).tolist(),seconds=elapsed)
    return result


def rare_panel(roots=256):
    # Fixed old rare-action mass, q moves mass into rare rewarding action. Both q candidates fixed in advance.
    p=np.array([[.999,.001]]); qs=np.array([p,[[.98,.02]],[[.9,.1]]]); labels=np.array([1]); rows=[]
    for root in range(roots):
        rng=np.random.default_rng(7000+root)
        a,y=draw(p,rng.random((128,1)),labels)
        raw,lcb,bs,margin,bias=confidence(p,qs,a,y)
        truth=qs[:,0,1]-p[0,1]
        rows.append(dict(covered=bool(np.all(bs<=truth[None]+1e-12)),zero_reward=not np.any(y),
                         raw=raw.tolist(),lcb=lcb.tolist(),best_cap=bs[:,2].argmax().item(),
                         cap_bounds=bs[:,2].tolist()))
    return dict(coverage=np.mean([v['covered'] for v in rows]),zero_reward=np.mean([v['zero_reward'] for v in rows]),
                mean_raw=np.mean([v['raw'] for v in rows],axis=0).tolist(),
                mean_cap_bounds=np.mean([v['cap_bounds'] for v in rows],axis=0).tolist(),
                lcb_select_nonzero=np.mean([np.argmax(v['lcb'])!=0 for v in rows]))


def test_estimator():
    p=np.array([[.8,.2],[.3,.7]]); qs=np.array([p,[[.6,.4],[.4,.6]]]); rewards=np.array([[0.,1.],[1.,0.]])
    true=np.mean(np.sum((qs-p)*rewards,axis=2),axis=1)
    # Exact enumeration of one sample per state checks expected estimates and clipped bias interval.
    expected=np.zeros(2); clipped=np.zeros((len(CAPS),2))
    for a in range(2):
        for b in range(2):
            acts=np.array([[a,b]]); y=rewards[np.arange(2),acts]
            prob=p[0,a]*p[1,b]
            raw,_,bs,margins,bias=confidence(p,qs,acts,y)
            expected+=prob*raw; clipped+=prob*(bs+margins)
    np.testing.assert_allclose(expected,true,atol=1e-15)
    assert np.all(clipped<=true[None]+1e-15)
    assert np.allclose(clipped[-1],true)


def test_replay():
    row=panel_step(6400,8)
    assert all(a['kl']<=.03 for a in row['arms'].values())
    assert row['arms']['oracle']['gain']>=row['arms']['mix']['gain']-1e-12
    assert row['arms']['lcb']['lcb']>=-1e-12
    result=training(6401,steps=2,m=4)
    assert all(v['stats'][2]<=.03 for v in result.values())


if __name__=='__main__':
    print(json.dumps(dict(panel=[panel_step(i,m) for m in (4,16,64,256) for i in range(6000,6032)],
                          training=[training(i) for i in range(6100,6112)],rare=rare_panel()),indent=2))
