"""RTA-01: research decisions under a finite, public hypothesis model."""
import argparse
import json
import hashlib
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean
from pathlib import Path

TRAIN = ('parity2', 'parity3', 'nuisance', 'null')
TRANSFER = ('parity4', 'and3', 'mux')
PRICE = .06
RIDGE = 1.0


@dataclass(frozen=True)
class World:
    prior: tuple
    truth: int
    tests: tuple
    costs: tuple
    budget: int
    penalty: float


def world(family, seed):
    r = random.Random(seed)
    bits = [sum(1 << x for x in range(32) if x >> i & 1) for i in range(5)]
    allmask = (1 << 32) - 1
    a, b, c, d, e = r.sample(bits, 5)
    if family.startswith('parity'):
        k = int(family[-1]); truth = 0
        for bit in (a,b,c,d)[:k]: truth ^= bit
    elif family == 'and3': truth = a & b & c
    elif family == 'mux': truth = (a & b) | ((allmask ^ a) & c)
    elif family in ('nuisance','null'): truth = e
    else: raise ValueError(family)
    ps = [r.uniform(.35,.65) for _ in bits]
    if family == 'null': ps[bits.index(e)] = r.uniform(.04,.12)
    prior = tuple(math.prod(p if x >> i & 1 else 1-p for i,p in enumerate(ps)) for x in range(32))
    tests = list(zip((a,b,c,d,e), (r.randint(1,2) for _ in bits)))
    if family == 'null': tests[-1] = (e,6)
    elif family != 'parity4': tests[-1] = (e,r.randint(1,2))
    # A direct test and a partially informative composite compete with primitive tests.
    tests += [(truth, r.randint(4,6) if family != 'null' else 6),
              (a ^ (b & c),r.randint(1,3))]
    r.shuffle(tests)
    return World(prior,truth,tuple(t for t,_ in tests),tuple(c for _,c in tests),r.randint(3,5),r.uniform(1.2,2.4))


class Problem:
    def __init__(self,w):
        self.w=w; self.root=((1<<len(w.prior))-1,(1<<len(w.tests))-1,w.budget)

    @lru_cache(maxsize=None)
    def mass(self,m):
        return math.fsum(p for x,p in enumerate(self.w.prior) if m>>x&1)

    @lru_cache(maxsize=None)
    def stop(self,m):
        p=self.mass(m & self.w.truth)/self.mass(m)
        return max((0.,-1),(p-self.w.penalty*(1-p),1),(1-p-self.w.penalty*p,0))

    def options(self,s):
        m,avail,b=s
        return [i for i,c in enumerate(self.w.costs) if avail>>i&1 and c<=b and m&self.w.tests[i] and m&~self.w.tests[i]]

    def branches(self,s,i):
        m,avail,b=s; yes=m&self.w.tests[i]; no=m&~self.w.tests[i]
        for part in (no,yes):
            if part: yield self.mass(part)/self.mass(m),(part,avail^(1<<i),b-self.w.costs[i])

    def q(self,s,i,h):
        return -PRICE*self.w.costs[i]+sum(p*self.value(t,h-1)[0] for p,t in self.branches(s,i))

    @lru_cache(maxsize=None)
    def value(self,s,h):
        v=self.stop(s[0])[0]; action=-1
        if h>0:
            for i in self.options(s):
                q=self.q(s,i,h)
                if q>v+1e-12: v,action=q,i
        return v,action

    def sampled_return(self,s,i,x,net=True):
        total=0.
        while i!=-1:
            if net: total-=PRICE*self.w.costs[i]
            s=next(t for _,t in self.branches(s,i) if t[0]>>x&1)
            i=self.value(s,s[2])[1]
        pred=self.stop(s[0])[1]
        return total+(0. if pred==-1 else 1. if pred==int(self.w.truth>>x&1) else -self.w.penalty)

    def features(self,s,i):
        m,_,b=s; stop=self.stop(m)[0]; c=self.w.costs[i]
        br=list(self.branches(s,i)); p=br[-1][0]
        g1=self.q(s,i,1)-stop; g2=self.q(s,i,2)-stop
        py=self.mass(m&self.w.truth)/self.mass(m)
        def ent(z): return -sum(t*math.log2(t) for t in (z,1-z) if t>0)
        ig=ent(py)-sum(a*ent(self.mass(t[0]&self.w.truth)/self.mass(t[0])) for a,t in br)
        # All entries derive from public hypotheses, current evidence and depth <= 2.
        return (1.,stop,b/5,c/5, (b-c)/5, ent(p),ig,g1,g2,g2-g1,
                g1/(PRICE*c),g2/(PRICE*c),self.w.penalty/2.4,
                len(self.options(s))/7,math.log2(m.bit_count())/5,
                g2*(b-c)/5,ig*(b-c)/5)

    @lru_cache(maxsize=None)
    def free_bound(self,s):
        # Reveal every currently affordable test for free. Any feasible future
        # adaptive strategy observes a subset of this information.
        m=s[0]; parts=[m]
        for i in self.options(s):
            t=self.w.tests[i]
            parts=[q for part in parts for q in (part&t,part&~t) if q]
        return math.fsum(self.mass(q)*self.stop(q)[0] for q in parts)/self.mass(m)

    def upper(self,s,i):
        return -PRICE*self.w.costs[i]+sum(p*self.free_bound(t) for p,t in self.branches(s,i))

    def policy_value(self,policy):
        @lru_cache(maxsize=None)
        def rec(s):
            a=policy(self,s)
            if a==-1: return self.stop(s[0])[0]
            assert a in self.options(s)
            return -PRICE*self.w.costs[a]+sum(p*rec(t) for p,t in self.branches(s,a))
        return rec(self.root)

    def clear(self):
        self.mass.cache_clear(); self.stop.cache_clear(); self.value.cache_clear(); self.free_bound.cache_clear()


def solve(a,b):
    n=len(b); aug=[list(row)+[v] for row,v in zip(a,b)]
    for j in range(n):
        k=max(range(j,n),key=lambda i:abs(aug[i][j])); aug[j],aug[k]=aug[k],aug[j]
        z=aug[j][j]; aug[j]=[v/z for v in aug[j]]
        for i in range(n):
            if i!=j:
                z=aug[i][j]; aug[i]=[u-z*v for u,v in zip(aug[i],aug[j])]
    return [row[-1] for row in aug]


def fit(rows,label):
    n=len(rows[0]['features']); a=[[0.]*n for _ in range(n)]; b=[0.]*n
    for row in rows:
        x=row['features']; y=row[label]
        for i in range(n):
            b[i]+=x[i]*y
            for j in range(n): a[i][j]+=x[i]*x[j]
    for i in range(n): a[i][i]+=RIDGE
    return solve(a,b)


def training_rows(n,seed):
    r=random.Random(seed); rows=[]
    for j in range(n):
        p=Problem(world(TRAIN[j%len(TRAIN)],seed*100003+j)); seen=set()
        for _ in range(5):
            s=p.root
            while p.options(s):
                if s not in seen:
                    seen.add(s); m=s[0]; base=p.stop(m)[0]
                    xs=[x for x in range(len(p.w.prior)) if m>>x&1]
                    # One sampled world shared across counterfactual candidates at this state.
                    x=r.choices(xs,weights=[p.w.prior[x] for x in xs],k=1)[0]
                    for i in p.options(s):
                        rows.append(dict(root=j,state=s,action=i,features=p.features(s,i),
                            expected=p.q(s,i,s[2])-base,
                            realized=p.sampled_return(s,i,x)-base,
                            outcome=p.sampled_return(s,i,x,False)-base))
                i=r.choice(p.options(s)); br=list(p.branches(s,i))
                s=r.choices([t for _,t in br],weights=[v for v,_ in br],k=1)[0]
        p.clear()
    return rows


def learned(weights,guard=False):
    def policy(p,s):
        best=(0.,-1)
        for i in p.options(s):
            if guard and p.upper(s,i)<=p.stop(s[0])[0]+1e-12: continue
            v=math.fsum(x*y for x,y in zip(weights,p.features(s,i)))
            if v>best[0]+1e-12: best=(v,i)
        return best[1]
    return policy


def first(p,s):
    return next(iter(p.options(s)),-1)


def entropy_policy(p,s):
    best=(0.,-1)
    for i in p.options(s):
        x=p.features(s,i); gain=x[6]-PRICE*p.w.costs[i]
        if gain>best[0]+1e-12: best=(gain,i)
    return best[1]


def run(train_n,confirm_n,seeds):
    results=[]; counts=[]
    for j in range(seeds):
        rows=training_rows(train_n,17+j); counts.append(len(rows))
        models={k:learned(fit(rows,k)) for k in ('expected','realized','outcome')}
        models['guarded']=learned(fit(rows,'expected'),guard=True)
        policies={'stop':lambda p,s:-1,'first':first,'info':entropy_policy,
                  'greedy':lambda p,s:p.value(s,1)[1], 'depth2':lambda p,s:p.value(s,2)[1],**models}
        for family in (*TRAIN,*TRANSFER):
            for t in range(confirm_n):
                # Confirm roots remain identical across training seeds for paired comparisons.
                p=Problem(world(family,9_000_000+1009*t+7919*((*TRAIN,*TRANSFER).index(family))))
                oracle=p.value(p.root,p.root[2])[0]
                for name,policy in policies.items():
                    val=p.policy_value(policy)
                    results.append(dict(seed=j,family=family,root=t,arm=name,value=val,oracle=oracle,regret=max(0.,oracle-val),root_stop=policy(p,p.root)==-1))
                p.clear()
    return counts,results


def summary(rows):
    return [dict(split=name,arm=a,n=len(rr),value=round(mean(r['value'] for r in rr),6),regret=round(mean(r['regret'] for r in rr),6),stops=round(mean(r['root_stop'] for r in rr),6))
            for name,fs in [('train_families',TRAIN),('transfer',TRANSFER),('null',('null',)),('all',(*TRAIN,*TRANSFER))]
            for a in sorted({r['arm'] for r in rows})
            if (rr:=[r for r in rows if r['family'] in fs and r['arm']==a])]



def public_state(p,s):
    m,_,b=s; ids=[x for x in range(32) if m>>x&1]
    return dict(budget=b,price=PRICE,wrong_penalty=p.w.penalty,
                hypotheses=[dict(id=x,prob=p.w.prior[x]/p.mass(m),claim=int(p.w.truth>>x&1)) for x in ids],
                actions=[dict(id=i,cost=p.w.costs[i],predictions=[int(p.w.tests[i]>>x&1) for x in ids],features=p.features(s,i)) for i in p.options(s)],
                stop_value=p.stop(m)[0],stop_claim=p.stop(m)[1])


def state_id(state):
    return hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def export_data(directory,n,seed):
    """Separate decision-time inputs, counterfactual labels, chronological episodes."""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    grouped={}; counts=dict(states=0,labels=0,episodes=0)
    for row in training_rows(n,seed): grouped.setdefault((row['root'],row['state']),[]).append(row)
    with (directory/'states.jsonl').open('w') as sf,(directory/'labels.jsonl').open('w') as lf,(directory/'episodes.jsonl').open('w') as ef:
        emit=lambda file,obj:file.write(json.dumps(obj,sort_keys=True)+'\n')
        for j in range(n):
            fam=TRAIN[j%len(TRAIN)]; p=Problem(world(fam,seed*100003+j))
            for (root,s),rows in grouped.items():
                if root!=j: continue
                state=public_state(p,s); uid=state_id(state)
                gains={-1:0.,**{r['action']:r['expected'] for r in rows}}
                pairs=[(a,b) for a in gains for b in gains if gains[a]>gains[b]+.03]
                emit(sf,dict(id=uid,state=state)); counts['states']+=1
                emit(lf,dict(id=uid,source=dict(root=j,seed=seed,family=fam),expected_gain=gains,
                             preferred_pairs=pairs,actions=rows)); counts['labels']+=1
            # One oracle and one random exploration transcript. The observed bit is
            # appended after the decision; neither policy is told the sampled state.
            for arm in ('oracle','random'):
                rng=random.Random(10937*seed+j); x=rng.choices(range(32),weights=p.w.prior,k=1)[0]
                s=p.root; events=[]
                while True:
                    state=public_state(p,s)
                    i=p.value(s,s[2])[1] if arm=='oracle' else rng.choice([-1,*p.options(s)])
                    event=dict(state=state,action=i)
                    if i==-1:
                        event['terminal_claim']=p.stop(s[0])[1]; events.append(event); break
                    event['observed']=int(p.w.tests[i]>>x&1); events.append(event)
                    s=next(t for _,t in p.branches(s,i) if t[0]>>x&1)
                emit(ef,dict(source=dict(root=j,seed=seed,family=fam,policy=arm),events=events)); counts['episodes']+=1
            p.clear()
    return counts


def self_test():
    for f in (*TRAIN,*TRANSFER):
        p=Problem(world(f,1)); s=p.root
        assert abs(p.mass(s[0])-1)<1e-12
        for i in p.options(s):
            assert abs(sum(v for v,_ in p.branches(s,i))-1)<1e-12
            expected=sum(p.w.prior[x]*p.sampled_return(s,i,x) for x in range(32))
            assert abs(expected-p.q(s,i,s[2]))<1e-10
            assert p.upper(s,i)>=p.q(s,i,s[2])-1e-10
        assert abs(p.policy_value(lambda p,s:p.value(s,s[2])[1])-p.value(s,s[2])[0])<1e-10
        assert p.value(s,1)[0]<=p.value(s,2)[0]+1e-12<=p.value(s,s[2])[0]+2e-12
        p.clear()
    assert training_rows(4,17)==training_rows(4,17)
    rows=training_rows(4,17); assert all(math.isfinite(w) for w in fit(rows,'expected'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--train',type=int,default=48); ap.add_argument('--confirm',type=int,default=12); ap.add_argument('--seeds',type=int,default=3); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--records',action='store_true'); ap.add_argument('--export'); args=ap.parse_args()
    if min(args.train,args.confirm,args.seeds)<1: ap.error('positive counts required')
    if args.self_test: self_test()
    counts,rows=run(args.train,args.confirm,args.seeds)
    print(json.dumps(dict(train_rows=counts,summary=summary(rows),**({'records':rows} if args.records else {}),**({'export':export_data(args.export,args.train,17)} if args.export else {})),indent=2))
