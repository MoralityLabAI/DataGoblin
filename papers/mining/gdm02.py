"""GDM-02: charged pilot mining with a hidden exact population evaluator."""
import argparse
import itertools
import json
import math
import random
from collections import defaultdict

N, BUDGET, CAP, PILOT, FIT = 8, 7, 160, 384, 1024
COST, QUERY, PREVIEW = .02, .001, .003
FAMILIES = ('parity2', 'parity3', 'parity4', 'parity5', 'majority3', 'null')
GATES = (0., .05, .10, .20, .35, .55)


def cost(mask, costs):
    return sum(c for i,c in enumerate(costs) if mask >> i & 1)


def population(family, seed):
    rng = random.Random(seed)
    k = 0 if family == 'null' else int(family[-1])
    target = rng.sample(range(6), k)
    probs = [rng.uniform(.42,.58) for _ in range(6)]
    probs += [rng.uniform(.02,.12) if k else .5, rng.uniform(.18,.35), rng.choice((0.,.04,.12))]
    perm = list(range(N)); rng.shuffle(perm)
    costs = tuple(rng.randint(1,3) for _ in range(N))
    dist = defaultdict(float)
    for b in itertools.product((0,1), repeat=9):
        p = math.prod(q if bit else 1-q for bit,q in zip(b,probs))
        t = sum(b[i] for i in target)
        y = (int(t>=2) if family=='majority3' else t%2)^b[6]
        d = y^b[7] if k else b[7]
        x = (*b[:6],d,d^b[8])
        dist[sum(x[j]<<i for i,j in enumerate(perm)),y] += p
    return tuple((x,y,p) for (x,y),p in sorted(dist.items()) if p), costs, sum(1<<perm.index(i) for i in target)


def sample(dist,n,seed):
    return random.Random(seed).choices([(x,y) for x,y,_ in dist],weights=[p for _,_,p in dist],k=n)


def fit(rows,mask):
    counts = defaultdict(lambda:[.5,.5])
    for x,y in rows:
        counts[x&mask][y]+=1
    return {x:(a/(a+b),b/(a+b)) for x,(a,b) in counts.items()}


def loss(model,weighted,mask):
    return math.fsum(-p*math.log2(model.get(x&mask,(.5,.5))[y]) for x,y,p in weighted)


def empirical(rows):
    return [(x,y,1/len(rows)) for x,y in rows]


def entropy(dist,mask):
    counts=defaultdict(lambda:[0.,0.])
    for x,y,p in dist:
        counts[x&mask][y]+=p
    return math.fsum(-p*math.log2(p/(a+b)) for a,b in counts.values() for p in (a,b) if p)


class Pilot:
    """Only public costs and charged pilot scores are used by the policy."""
    def __init__(self,costs,rows,cap=CAP,preview_cap=N):
        self.costs,self.cap,self.preview_cap=costs,cap,preview_cap
        self._rows=rows
        self.visible,self.cache,self.events=0,{0:0.},[]
        self._base=loss(fit(rows[:PILOT//2],0),empirical(rows[PILOT//2:]),0)

    @property
    def calls(self):
        return len(self.cache)-1

    def score(self,mask):
        if mask in self.cache:
            return self.cache[mask]
        if self.calls>=self.cap or (self.visible|mask).bit_count()>self.preview_cap:
            return None
        if cost(mask,self.costs)>BUDGET:
            raise ValueError('unaffordable candidate')
        self.visible|=mask
        a=[(x&mask,y) for x,y in self._rows[:PILOT//2]]
        b=[(x&mask,y) for x,y in self._rows[PILOT//2:]]
        v=self._base-loss(fit(a,mask),empirical(b),mask)-COST*cost(mask,self.costs)
        self.cache[mask]=v
        self.events.append((mask,round(v,9)))
        return v


def choose(pilot,arm,seed,gate=0.):
    chosen=0
    if arm=='random':
        order=list(range(N)); random.Random(seed).shuffle(order)
        for i in order:
            m=chosen|(1<<i)
            if cost(m,pilot.costs)<=BUDGET:
                chosen=m
        return chosen,[chosen]
    limit={'greedy':1,'joint2':2,'joint3':3,'joint5':5,'adaptive':5}[arm]
    trace=[]
    while True:
        base=pilot.cache[chosen]
        best,best_v=chosen,base
        remaining=[i for i in range(N) if not chosen>>i&1]
        for depth in range(1,min(limit,len(remaining))+1):
            for group in itertools.combinations(remaining,depth):
                m=chosen|sum(1<<i for i in group)
                if cost(m,pilot.costs)>BUDGET:
                    continue
                v=pilot.score(m)
                if v is not None and v>best_v+1e-12:
                    best,best_v=m,v
            if arm=='adaptive' and best_v-base>=gate:
                break
            if pilot.calls>=pilot.cap:
                break
        if best==chosen:
            return chosen,trace
        chosen=best; trace.append(chosen)


def evaluate(family,seed,arms,gate=0.):
    dist,costs,target=population(family,seed)
    rows=sample(dist,PILOT,seed^0x539AA7)
    train=sample(dist,FIT,seed^0x917C31)
    baseline=entropy(dist,0)
    oracle=max(baseline-entropy(dist,m)-COST*cost(m,costs) for m in range(1<<N) if cost(m,costs)<=BUDGET)
    results=[]
    for arm in arms:
        p=Pilot(costs,rows)
        chosen,trace=choose(p,arm,seed^0xCAFE,gate)
        utility=baseline-loss(fit(train,chosen),dist,chosen)-COST*cost(chosen,costs)
        net=utility-QUERY*p.calls-PREVIEW*p.visible.bit_count()
        results.append(dict(family=family,seed=seed,arm=arm,cost=cost(chosen,costs),calls=p.calls,previews=p.visible.bit_count(),net=net,utility=utility,regret=oracle-utility,oracle=oracle,feasible_target=cost(target,costs)<=BUDGET,recovered=bool(target and chosen&target==target),selected=chosen,stopped=chosen==0,trace=dict(costs=costs,events=p.events,trajectory=trace)))
    return results


def sweep(seeds,offset,arms,gate=0.):
    return [r for i,f in enumerate(FAMILIES) for s in range(seeds) for r in evaluate(f,offset+1009*s+7919*i,arms,gate)]


def aggregate(rows):
    out=[]
    for f in ('ALL',*FAMILIES):
        for arm in sorted({r['arm'] for r in rows}):
            rr=[r for r in rows if r['arm']==arm and (f=='ALL' or r['family']==f)]
            if not rr:
                continue
            avg=lambda key:round(math.fsum(r[key] for r in rr)/len(rr),6)
            eligible=[r for r in rr if r['family'].startswith('parity') and r['feasible_target']]
            out.append(dict(family=f,arm=arm,n=len(rr),net=avg('net'),utility=avg('utility'),regret=avg('regret'),calls=avg('calls'),cost=avg('cost'),previews=avg('previews'),recovered=sum(r['recovered'] for r in eligible),feasible_parity=len(eligible),stopped=sum(r['stopped'] for r in rr)))
    return out


def self_test():
    for family in FAMILIES:
        d,c,t=population(family,42)
        assert abs(sum(p for _,_,p in d)-1)<1e-10
        assert entropy(d,0)>=entropy(d,t)-1e-10
        p=Pilot(c,sample(d,PILOT,99),cap=1,preview_cap=1)
        assert p.score(0)==0 and p.score(1) is not None and p.score(1)==p.cache[1]
        assert p.score(2) is None and p.calls==1
        result=evaluate(family,42,['greedy','adaptive'],.2)
        assert result==evaluate(family,42,['greedy','adaptive'],.2)
        for r in result:
            assert r['cost']<=BUDGET and r['calls']<=CAP and r['previews']<=N and r['regret']>=-1e-9
            assert all(cost(m,c)<=BUDGET for m,_ in r['trace']['events'])
            assert all(a&b==a for a,b in zip(r['trace']['trajectory'],r['trace']['trajectory'][1:]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,default=12)
    p.add_argument('--dev-seeds',type=int,default=8)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--records',action='store_true')
    a=p.parse_args()
    if min(a.seeds,a.dev_seeds)<1:
        p.error('positive seed counts required')
    if a.self_test:
        self_test()
    dev=[]
    for gate in GATES:
        r=sweep(a.dev_seeds,100000,['adaptive'],gate)
        dev.append((gate,math.fsum(x['net'] for x in r)/len(r)))
    best=max(dev,key=lambda x:(x[1],-x[0]))[0]
    rows=sweep(a.seeds,2000000,['random','greedy','joint2','joint3','joint5','adaptive'],best)
    print(json.dumps(dict(gate=best,dev=dev,confirm=aggregate(rows),**({'records':rows} if a.records else {})),indent=2))


if __name__=='__main__':
    main()
