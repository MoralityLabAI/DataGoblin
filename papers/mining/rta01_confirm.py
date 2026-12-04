"""Independent confirmation after the exploratory RTA-01 guard design."""
import argparse
import json
import random
from collections import defaultdict
from statistics import mean
from rta01 import (TRAIN, TRANSFER, Problem, world, training_rows, fit, learned,
                   summary)


def confirm(n, seeds, offset):
    rows = []
    families = (*TRAIN, *TRANSFER)
    for j in range(seeds):
        train = training_rows(48, 17+j)
        models = {k: learned(fit(train, k)) for k in ('expected', 'realized', 'outcome')}
        models['guarded'] = learned(fit(train, 'expected'), guard=True)
        models['greedy'] = lambda p,s:p.value(s,1)[1]
        models['depth2'] = lambda p,s:p.value(s,2)[1]
        for f in families:
            for t in range(n):
                p = Problem(world(f, offset+1009*t+7919*families.index(f)))
                oracle = p.value(p.root,p.root[2])[0]
                for name, policy in models.items():
                    v = p.policy_value(policy)
                    rows.append(dict(seed=j,family=f,root=t,arm=name,value=v,oracle=oracle,
                                     regret=max(0.,oracle-v),root_stop=policy(p,p.root)==-1))
                p.clear()
    return rows


def paired(rows, a, b, families):
    groups = defaultdict(dict)
    for r in rows:
        if r['family'] in families:
            groups[r['family'],r['root'],r['seed']][r['arm']] = r['value']
    roots = defaultdict(list)
    for (f,t,j),v in groups.items():
        roots[f,t].append(v[a]-v[b])
    values = [mean(v) for v in roots.values()]
    rng = random.Random(12345)
    draws = sorted(mean(rng.choices(values,k=len(values))) for _ in range(5000))
    return dict(a=a,b=b,roots=len(values),difference=mean(values),lo=draws[125],hi=draws[4874])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=int,default=32)
    ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--offset',type=int,default=20_000_000)
    args = ap.parse_args()
    if min(args.roots,args.seeds)<1: ap.error('positive counts required')
    rows = confirm(args.roots,args.seeds,args.offset)
    comparisons = [('expected','realized'),('expected','outcome'),('guarded','greedy'),('guarded','depth2'),('guarded','expected')]
    print(json.dumps(dict(offset=args.offset,summary=summary(rows),intervals={
        split:[paired(rows,a,b,fs) for a,b in comparisons]
        for split,fs in [('all',(*TRAIN,*TRANSFER)),('transfer',TRANSFER)]}),indent=2))
