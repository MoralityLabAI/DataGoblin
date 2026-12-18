#!/usr/bin/env python3
"""Standalone CPU reference oracles for RH-COMP-08..12 (synthetic only).
Run: python rh_comp_08_12.py
No dependencies or model/API calls. Interval endpoints are inclusive.
"""
from functools import lru_cache
from heapq import heappush, heappop
from itertools import combinations
import json
import random


def factoring_frontier(blocks, root0, closure0, k):
    """blocks = (uses, body, reference, overhead, admissible); at most k."""
    options = []
    for m in range(k+1):
        for ids in combinations([i for i,b in enumerate(blocks) if b[4]], m):
            r = sum(blocks[i][0]*(blocks[i][1]-blocks[i][2]) for i in ids)
            c = sum((blocks[i][0]-1)*blocks[i][1]-blocks[i][0]*blocks[i][2]-blocks[i][3] for i in ids)
            options.append((root0-r, closure0-c, ids))
    frontier = [p for p in options if not any(q[0]<=p[0] and q[1]<=p[1] and q[:2]!=p[:2] for q in options)]
    return sorted(frontier), options


def schedule_audit(weights, edges):
    """Direct weighted DAG model; allocations precede release. No external handles."""
    n=len(weights); full=(1<<n)-1
    assert all(w>=0 for w in weights)
    pred=[0]*n; succ=[0]*n
    for u,v in edges:
        assert 0<=u<n and 0<=v<n and u!=v
        pred[v]|=1<<u; succ[u]|=1<<v
    def ready(s):
        return [v for v in range(n) if not s>>v&1 and pred[v]&s==pred[v]]
    @lru_cache(None)
    def live(s, keep):
        return sum(w for v,w in enumerate(weights) if s>>v&1 and (succ[v]&~s or (keep and not succ[v])))
    def cost(s,v,keep): return live(s,keep)+weights[v]
    @lru_cache(None)
    def solve(s,keep):
        if s==full:return 0,()
        assert ready(s), 'cycle'
        return min((max(cost(s,v,keep), p), (v,)+path)
                   for v in ready(s) for p,path in [solve(s|1<<v,keep)])
    p0,o0=solve(0,False); p1,o1=solve(0,True)
    @lru_cache(None)
    def common(s):
        if s==full:return ()
        for v in ready(s):
            if cost(s,v,False)<=p0 and cost(s,v,True)<=p1:
                tail=common(s|1<<v)
                if tail is not None:return (v,)+tail
        return None
    star=max((w+sum(weights[u] for u in range(n) if pred[v]>>u&1) for v,w in enumerate(weights)),default=0)
    sinks=sum(w for v,w in enumerate(weights) if not succ[v])
    assert star<=p0<=p1<=p0+sinks and p1>=sinks
    return {'star':star,'release_opt':p0,'retention_opt':p1,'release_gap':p0-star,
            'retention_gap':p1-star,'convention_penalty':p1-p0,'release_order':o0,
            'retention_order':o1,'common_order':common(0)}


def latest_end(intervals, cap):
    """Maximum-cardinality subset of inclusive intervals, variable capacity."""
    T=len(cap); starts=[[] for _ in cap]; ends=[[] for _ in range(T+1)]
    assert all(c>=0 for c in cap)
    for i,(a,b) in enumerate(intervals):
        assert 0<=a<=b<T
        starts[a].append((b,i)); ends[b+1].append(i)
    active=set(); kept=set(); heap=[]
    for t,c in enumerate(cap):
        active.difference_update(ends[t])
        for b,i in starts[t]:
            active.add(i); kept.add(i); heappush(heap,(-b,-i))
        while len(active)>c:
            while -heap[0][1] not in active:heappop(heap)
            _,ni=heappop(heap); i=-ni; active.remove(i); kept.remove(i)
    return kept


def interval_dual(intervals, cap):
    """Integral dual via shortest path over selected time points, O(T^2+n).
    Edge i->j charges intervals lying wholly inside the open gap (i,j),
    plus cap[j] when j is a real time. The sentinels are -1 and T.
    """
    T=len(cap); n=len(intervals); by_start=[[] for _ in cap]; ends=[0]*T
    assert all(c>=0 for c in cap)
    for a,b in intervals:
        assert 0<=a<=b<T
        by_start[a].append(b); ends[b]+=1
    dp={-1:0}; prev={}
    for i in range(-1,T):
        if i>=0:
            for b in by_start[i]:ends[b]-=1
        gap=0
        for j in range(i+1,T+1):
            if j-1>=0:gap+=ends[j-1]
            val=dp[i]+gap+(cap[j] if j<T else 0)
            if j not in dp or val<dp[j]:dp[j]=val;prev[j]=i
    selected=[]; j=T
    while j!=-1:
        j=prev[j]
        if j>=0:selected.append(j)
    selected.sort(); ts=set(selected); prefix=[0]
    for t in range(T):prefix.append(prefix[-1]+(t in ts))
    uncovered=[i for i,(a,b) in enumerate(intervals) if prefix[b+1]==prefix[a]]
    value=sum(cap[t] for t in selected)+len(uncovered)
    assert value==dp[T]
    return {'times':selected,'uncovered_intervals':uncovered,'value':value}


def verify_interval_certificate(intervals, cap, kept, dual):
    if not set(kept)<=set(range(len(intervals))):return False
    if not all(sum(a<=t<=b for i,(a,b) in enumerate(intervals) if i in kept)<=c for t,c in enumerate(cap)):return False
    ts=set(dual['times']); zs=set(dual['uncovered_intervals'])
    if not ts<=set(range(len(cap))) or not zs<=set(range(len(intervals))):return False
    if not all(i in zs or any(a<=t<=b for t in ts) for i,(a,b) in enumerate(intervals)):return False
    return len(kept)==dual['value']==sum(cap[t] for t in ts)+len(zs)


def gf2_basis(rows):
    pivots={}
    for x in rows:
        while x:
            i=x.bit_length()-1
            if i in pivots:x^=pivots[i]
            else:pivots[i]=x;break
    return tuple(pivots[i] for i in sorted(pivots))


def pullback(row, action):
    out=0
    while row:
        b=row&-row; row^=b; out^=action[b.bit_length()-1]
    return out


def moore_closure(observations, actions, d):
    assert all(0<=x<1<<d for x in observations)
    assert all(len(a)==d and all(0<=x<1<<d for x in a) for a in actions)
    basis=gf2_basis(observations); ranks=[len(basis)]
    while True:
        nxt=gf2_basis((*basis,*(pullback(f,a) for f in basis for a in actions)))
        if len(nxt)==len(basis):break
        basis=nxt;ranks.append(len(basis))
    assert len(ranks)-1<=d-ranks[0]
    return {'basis':basis,'ranks':ranks,'horizon':len(ranks)-1,'classes':1<<len(basis)}


def brute_intervals(intervals,cap):
    best=0
    for s in range(1<<len(intervals)):
        if s.bit_count()<=best:continue
        if all(sum(a<=t<=b for i,(a,b) in enumerate(intervals) if s>>i&1)<=c for t,c in enumerate(cap)):
            best=s.bit_count()
    return best


def test():
    rng=random.Random(20261129)
    cnt={}
    # Exact counterexample, all three legal orders.
    ce=schedule_audit([10,11,10,6],[(0,1),(0,2),(1,3)])
    assert (ce['star'],ce['release_opt'],ce['retention_opt'],ce['common_order'])==(21,21,27,None)
    cnt['sink_counterexample']=ce
    # Exhaustive schedules on random small DAGs, checked against both DP optima and intersection.
    common_count=0
    for _ in range(384):
        n=rng.randint(1,7); w=[rng.randint(0,9) for _ in range(n)]
        e=[(u,v) for u in range(n) for v in range(u+1,n) if rng.random()<.3]
        a=schedule_audit(w,e); vals=[]
        from itertools import permutations
        for p in permutations(range(n)):
            ix={v:i for i,v in enumerate(p)}
            if not all(ix[u]<ix[v] for u,v in e):continue
            done=set(); peaks=[0,0]; sinks=set(range(n))-{u for u,v in e}
            for v in p:
                live={u for u,j in e if u in done and j not in done}
                for k in range(2):
                    use=live|(done&sinks) if k else live
                    peaks[k]=max(peaks[k],w[v]+sum(w[u] for u in use))
                done.add(v)
            vals.append(tuple(peaks))
        opts=tuple(min(p[k] for p in vals) for k in range(2))
        assert opts==(a['release_opt'],a['retention_opt'])
        assert (opts in vals)==(a['common_order'] is not None)
        common_count+=opts in vals
    cnt['schedule_oracle_trials']=384;cnt['schedule_common_optima']=common_count
    # Independent exhaustive interval oracle, plus polynomial dual certificates.
    for _ in range(2048):
        T=rng.randint(1,9); cap=[rng.randrange(4) for _ in range(T)]
        intervals=[]
        for i in range(rng.randrange(11)):
            a=rng.randrange(T); intervals.append((a,rng.randrange(a,T)))
        k=latest_end(intervals,cap); dual=interval_dual(intervals,cap)
        assert len(k)==brute_intervals(intervals,cap)
        assert verify_interval_certificate(intervals,cap,k,dual)
    cnt['interval_oracle_and_dual_trials']=2048
    # Explicit word-functional expansion; enumerate all state signatures.
    for _ in range(512):
        d=rng.randint(1,6); obs=[rng.randrange(1<<d) for i in range(rng.randrange(4))]
        actions=[[rng.randrange(1<<d) for _ in range(d)] for _ in range(rng.randrange(1,3))]
        m=moore_closure(obs,actions,d); words=set(obs); depth=0
        while True:
            nxt=words|{pullback(f,a) for f in words for a in actions}
            if len(gf2_basis(nxt))==len(gf2_basis(words)):break
            words=nxt;depth+=1
        classes={tuple((f&x).bit_count()%2 for f in words) for x in range(1<<d)}
        assert len(classes)==m['classes'] and depth==m['horizon']
    cnt['moore_oracle_trials']=512
    # Verify single-use formula, threshold, top-k additive optimum, phase boundary.
    for _ in range(512):
        n=rng.randint(1,8);k=rng.randint(0,n)
        blocks=[(rng.randint(1,5),rng.randint(1,10),rng.randint(0,6),rng.randint(0,5),rng.random()<.8) for _ in range(n)]
        for u,b,c,h,ok in blocks:
            gain=(u-1)*b-u*c-h
            if u==1:assert gain==-c-h
            if b>c:assert (gain>0)==(u*(b-c)>b+h)
        fr,opts=factoring_frontier(blocks,100,200,k)
        gains=sorted(((u-1)*b-u*c-h for u,b,c,h,ok in blocks if ok),reverse=True)
        best=200-sum(max(0,g) for g in gains[:k]);assert best==min(p[1] for p in opts)
        rcrit=min(p[0] for p in opts if p[1]==best)
        assert min(p[1] for p in opts if p[0]<=rcrit)==best
        stricter=[p[1] for p in opts if p[0]<rcrit]
        assert not stricter or min(stricter)>best
    cnt['factoring_oracle_trials']=512
    return cnt

if __name__=='__main__': print(json.dumps(test(),indent=2))
