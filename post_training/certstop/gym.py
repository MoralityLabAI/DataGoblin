#!/usr/bin/env python3
"""DG-CERTSTOP-01: CPU-only verifier, no model or teacher calls.
Public task and candidate in; certificate decision out. No gold optimum used.
"""
from collections import deque
import hashlib
import json
import random
import argparse
from rh_comp_08_12 import (gf2_basis, pullback, interval_dual, latest_end,
                           verify_interval_certificate, schedule_audit,
                           factoring_frontier)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def uint(x):
    return type(x) is int and x >= 0


def indices(xs, n):
    require(isinstance(xs, list) and all(uint(x) and x < n for x in xs), 'index range')
    require(len(xs) == len(set(xs)), 'duplicate indices')
    return xs


def decision(action, reason, **data):
    return {'action': action, 'reason': reason, **data}


def graph(task):
    w = task['weights']; n = len(w); full = (1 << n)-1
    require(0 < n <= 16 and all(uint(x) for x in w), 'weights')
    pred = [0]*n; succ = [0]*n
    for u, v in task['edges']:
        require(uint(u) and uint(v) and u < n and v < n and u != v, 'edge')
        pred[v] |= 1 << u; succ[u] |= 1 << v
    policy = task.get('sink_policy')
    require(policy in ('release', 'retain'), 'sink policy')
    def ready(s):
        return [v for v in range(n) if not (s >> v & 1) and pred[v] & s == pred[v]]
    def cost(s, v):
        return w[v] + sum(w[u] for u in range(n) if s >> u & 1 and
                          (succ[u] & ~s or (policy == 'retain' and not succ[u])))
    star = max(w[v]+sum(w[u] for u in range(n) if pred[v] >> u & 1) for v in range(n))
    if policy == 'retain':
        star = max(star, sum(w[v] for v in range(n) if not succ[v]))
    return n, full, ready, cost, star


def schedule_cut(task, threshold):
    """Reachable ideals under a peak threshold; lower-bound witness if full absent."""
    n, full, ready, cost, _ = graph(task)
    seen = {0}; q = deque([0])
    while q:
        s = q.popleft()
        for v in ready(s):
            t = s | 1 << v
            if cost(s, v) <= threshold and t not in seen:
                seen.add(t); q.append(t)
    return sorted(seen) if full not in seen else None


def scheduling(task, cand):
    if task.get('sink_policy') is None:
        return decision('clarify', 'missing_sink_policy')
    n, full, ready, cost, star = graph(task)
    order = indices(cand['order'], n)
    s = 0; peak = 0
    for v in order:
        require(v in ready(s), 'dependency violation')
        peak = max(peak, cost(s, v)); s |= 1 << v
    if s != full:
        return decision('continue', 'incomplete_order', peak=peak)
    if peak == star:
        return decision('halt', 'star_bound_match', peak=peak, lower=star)
    cut = cand.get('cut')
    if cut is None:
        return decision('continue', 'positive_star_gap_uncertified', peak=peak, lower=star)
    require(isinstance(cut, list) and all(uint(s) and s < full for s in cut), 'cut range')
    S = set(cut)
    require(len(S) == len(cut) and 0 in S, 'cut boundary')
    for s in S:
        for v in ready(s):
            require(cost(s, v) >= peak or s | 1 << v in S, 'cut not closed')
    return decision('halt', 'threshold_cut_match', peak=peak, lower=peak)


def retention(task, cand):
    I = task['intervals']; c = task['capacity']; n = len(I)
    require(all(uint(x) for x in c) and all(uint(a) and uint(b) and a <= b < len(c) for a,b in I), 'interval task')
    kept = indices(cand['kept'], n)
    require(all(sum(I[i][0] <= t <= I[i][1] for i in kept) <= cap for t,cap in enumerate(c)), 'capacity violation')
    dual = cand.get('dual')
    if dual is None:
        return decision('continue', 'dual_missing', retained=len(kept))
    times = indices(dual['times'], len(c)); uncovered = indices(dual['uncovered_intervals'], n)
    require(uint(dual['value']) and dual['value'] == sum(c[t] for t in times)+len(uncovered), 'dual cost')
    require(all(i in uncovered or any(a <= t <= b for t in times) for i,(a,b) in enumerate(I)), 'dual coverage')
    if len(kept) < dual['value']:
        return decision('continue', 'dual_gap', retained=len(kept), upper=dual['value'])
    require(verify_interval_certificate(I,c,kept,dual), 'dual certificate mismatch')
    return decision('halt', 'retention_dual_match', retained=len(kept), upper=dual['value'])


def continuation(task, cand):
    d=task['dimension']; obs=task['observations']; actions=task['actions']
    require(uint(d) and 0 < d <= 32, 'dimension')
    require(all(uint(x) and x < 1<<d for x in obs) and all(len(a)==d and all(uint(x) and x < 1<<d for x in a) for a in actions), 'linear task')
    # Each row must have an actual observation/pullback provenance. A word
    # lists right multiplications f T_a in pullback order (reverse execution).
    rows=[]
    for j,word in cand['witnesses']:
        require(uint(j) and j<len(obs) and isinstance(word,list) and len(word)<=d, 'word provenance')
        f=obs[j]
        for a in word:
            require(uint(a) and a<len(actions), 'action index'); f=pullback(f,actions[a])
        rows.append(f)
    r=len(gf2_basis(rows))
    require(r==len(rows), 'dependent basis rows')
    closed=len(gf2_basis([*rows,*obs,*(pullback(f,a) for f in rows for a in actions)]))==r
    if not closed:
        return decision('continue','observation_space_incomplete',rank=r)
    return decision('halt','pullback_closure',rank=r,classes=1<<r)


def factoring(task,cand):
    blocks=task['blocks']; k=task['max_helpers']; R=task['root0']-task['root_cap']
    require(uint(k) and all(len(b)==5 and all(uint(x) for x in b[:4]) and b[0]>0 and type(b[4]) is bool for b in blocks), 'factoring task')
    ids=indices(cand['helpers'],len(blocks))
    require(len(ids)<=k and all(blocks[i][4] for i in ids),'inadmissible helper')
    root=[u*(b-c) for u,b,c,h,ok in blocks]
    gain=[(u-1)*b-u*c-h for u,b,c,h,ok in blocks]
    actual=sum(gain[i] for i in ids)
    require(sum(root[i] for i in ids)>=R,'root cap')
    num,den=cand.get('lambda',[0,1])
    require(uint(num) and uint(den) and den>0,'dual multiplier')
    # For feasible selections, gain <= gain + lambda*(root_saved-R).
    # Max over the cardinality/admissibility relaxation, then floor.
    vals=sorted((den*gain[i]+num*root[i] for i,b in enumerate(blocks) if b[4]),reverse=True)
    upper=(sum(max(0,v) for v in vals[:k])-num*R)//den
    require(actual<=upper,'invalid upper bound')
    return decision('halt' if actual==upper else 'continue','factoring_dual_match' if actual==upper else 'factoring_dual_gap',gain=actual,upper=upper)


def uniform(task,cand):
    d=task['dimension']; rows=[f for group in task['twists'] for f in group]
    require(uint(d) and 0<d<=32 and all(uint(x) and x<1<<d for x in rows),'uniform task')
    ids=indices(cand['row_indices'],len(rows)); basis=[rows[i] for i in ids]
    r=len(gf2_basis(basis)); require(r==len(basis),'dependent rows')
    if len(gf2_basis([*basis,*rows]))!=r:
        return decision('continue','span_incomplete',rank=r)
    return decision('halt','uniform_span',rank=r,kernel_size=1<<(d-r))


VERIFIERS={'scheduling':scheduling,'retention':retention,'continuation':continuation,'factoring':factoring,'uniform':uniform}


def verify(task,candidate):
    try:
        return VERIFIERS[task['family']](task,candidate)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError):
        return decision('invalid','invalid_task_or_candidate')


def basis_words(obs, actions):
    rows=[]; witnesses=[]; q=deque((j,[],f) for j,f in enumerate(obs))
    while q:
        j,word,f=q.popleft()
        if len(gf2_basis([*rows,f]))==len(rows):continue
        rows.append(f); witnesses.append([j,word])
        for a,T in enumerate(actions):q.append((j,word+[a],pullback(f,T)))
    return witnesses


def generate(seed,count,split):
    require(split in ('train','calibration','test'),'split')
    rng=random.Random(f'DG-CERTSTOP-01:{split}:{seed}')
    for i in range(count):
        family=list(VERIFIERS)[i%len(VERIFIERS)]; variants=[]
        if family=='scheduling':
            n=rng.randint(4,7); w=[rng.randint(1,12) for _ in range(n)]; e=[(u,v) for u in range(n) for v in range(u+1,n) if rng.random()<.3]
            t={'family':family,'weights':w,'edges':e,'sink_policy':rng.choice(['release','retain'])}
            a=schedule_audit(w,e); p='release' if t['sink_policy']=='release' else 'retention'; order=list(a[p+'_order']); peak=a[p+'_opt']
            variants=[(t,{'order':order[:1]}),(t,{'order':order}),(t,{'order':order,'cut':schedule_cut(t,peak-1)}),({**t,'sink_policy':None},{'order':order}),(t,{'order':[n]})]
        elif family=='retention':
            T=rng.randint(3,9); c=[rng.randint(0,3) for _ in range(T)]; I=[]
            for _ in range(rng.randint(3,10)):
                a=rng.randrange(T); I.append((a,rng.randrange(a,T)))
            t={'family':family,'capacity':c,'intervals':I}; k=sorted(latest_end(I,c)); dual=interval_dual(I,c)
            variants=[(t,{'kept':k}),(t,{'kept':k,'dual':dual}),(t,{'kept':[len(I)],'dual':dual})]
        elif family=='continuation':
            d=rng.randint(3,8); obs=[rng.randrange(1<<d) for _ in range(2)]; acts=[[rng.randrange(1<<d) for _ in range(d)] for _ in range(2)]
            t={'family':family,'dimension':d,'observations':obs,'actions':acts}; ws=basis_words(obs,acts)
            variants=[(t,{'witnesses':ws[:max(0,len(ws)-1)]}),(t,{'witnesses':ws}),(t,{'witnesses':[[len(obs),[]]]})]
        elif family=='factoring':
            b=[(rng.randint(1,4),rng.randint(3,10),rng.randint(0,2),rng.randint(0,5),rng.random()<.8) for _ in range(6)]; k=3; r0=100;c0=200
            _,opts=factoring_frontier(b,r0,c0,k); rc=r0 if i%2==0 else rng.choice(opts)[0]; feasible=[p for p in opts if p[0]<=rc]; best=min(feasible,key=lambda p:p[1]); t={'family':family,'blocks':b,'max_helpers':k,'root0':r0,'root_cap':rc}
            variants=[(t,{'helpers':list(best[2])}),(t,{'helpers':list(best[2]),'lambda':[1,1]}),(t,{'helpers':[len(b)]})]
        else:
            d=rng.randint(3,8); twists=[[rng.randrange(1<<d) for _ in range(3)] for _ in range(2)]; rows=sum(twists,[]); basis=[]; ids=[]
            for j,f in enumerate(rows):
                if len(gf2_basis([*basis,f]))>len(basis):basis.append(f);ids.append(j)
            t={'family':family,'dimension':d,'twists':twists}; variants=[(t,{'row_indices':ids[:-1]}),(t,{'row_indices':ids}),(t,{'row_indices':[len(rows)]})]
        # Split-independent structural custody hashes; variants stay on same root.
        root_task={k:v for k,v in t.items() if k!='sink_policy'}
        root=hashlib.sha256(json.dumps(root_task,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        for j,(task,proposal) in enumerate(variants):
            yield {'schema':'dg-certstop-v1','root':root,'split':split,'id':f'{root}:{j}', 'input':{'task':task,'candidate':proposal}, 'target':verify(task,proposal),'provenance':'procedural_reference_oracle','teacher_tokens':0}


def self_test():
    counts={}; roots_by_split={}
    for split in ('train','calibration','test'):
        roots=set(); rows=list(generate(2911,100,split))
        for r in rows:
            assert r['target']==verify(**r['input']); a=r['target']['action']; counts[a]=counts.get(a,0)+1
            roots.add(r['root'])
        assert len(roots)==100
        assert len({r['id'] for r in rows})==len(rows)
        assert not roots.intersection(set().union(*roots_by_split.values()))
        roots_by_split[split]=roots
    # Fixed positive-gap schedule needs a threshold cut; star-bound alone cannot halt.
    t={'family':'scheduling','weights':[1,1,1,1,1,1], 'edges':[(0,2),(0,3),(1,2),(1,3),(2,4),(3,5)],'sink_policy':'release'}
    w=t['weights']; e=t['edges']; a=schedule_audit(w,e); o=list(a['release_order']); p=a['release_opt']
    assert p>a['star']
    assert verify(t,{'order':o})['action']=='continue'
    assert verify(t,{'order':o,'cut':schedule_cut(t,p-1)})['action']=='halt'
    # Deliberately forged cut for a nonoptimal schedule must fail.
    t={'family':'scheduling','weights':[10,11,10,6],'edges':[(0,1),(0,2),(1,3)],'sink_policy':'release'}
    assert verify(t,{'order':[0,1,2,3],'cut':[0]})['action']=='invalid'
    assert verify(t,{'order':[0,2,1,3]})['action']=='halt'
    assert verify({**t,'sink_policy':None},{'order':[0,2,1,3]})['action']=='clarify'
    assert all(counts.get(a,0)>0 for a in ('halt','continue','clarify','invalid'))
    return {'schema':'dg-certstop-v1-receipt','synthetic_only':True,'actions':counts,'roots':{k:len(v) for k,v in roots_by_split.items()},'paid_api_calls':0,'gpu_required':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',type=int);p.add_argument('--seed',type=int,default=2911);p.add_argument('--split',default='train');a=p.parse_args()
    if a.generate is None:print(json.dumps(self_test(),indent=2))
    else:
        for row in generate(a.seed,a.generate,a.split):print(json.dumps(row,separators=(',',':')))
