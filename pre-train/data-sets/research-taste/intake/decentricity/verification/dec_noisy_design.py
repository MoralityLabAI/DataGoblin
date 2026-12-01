"""Exact Bayesian experiment selection under noisy measurements."""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache, reduce
import hashlib
import itertools
import json
from math import gcd
from pathlib import Path
import random

SEED = 100261201
FAMILY = 'noisy_experiment_design'
INSTRUCTION = (
    'Exactly one hypothesis is true, with prior proportional to weights. For each experiment, '
    'p1[i][j] gives the probability of observing 1 under hypothesis i, in tenths. '
    'Outcomes are conditionally independent given the true hypothesis. Each experiment can '
    'be used once; at most budget experiments may be run, with adaptive decisions after '
    'each outcome. At stopping, receive the sum of squared posterior probabilities. '
    'Subtract the listed rational cost for every experiment performed. Maximize expected '
    'net score, with ties favoring stop, then the smallest experiment index. Return action '
    '(null for stop), optimal utility, stop_utility, and gain over stopping as reduced rational strings.'
)


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def sha(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def validate(s):
    w, p, costs, budget = s['weights'], s['p1'], s['costs'], s['budget']
    if len(w) < 2 or len(p) != len(w) or not costs or any(type(x) is not int or x <= 0 for x in w):
        raise ValueError('invalid hypotheses')
    if any(len(row) != len(costs) or any(type(x) is not int or not 1 <= x <= 9 for x in row) for row in p):
        raise ValueError('invalid likelihoods')
    if any(F(c) <= 0 for c in costs) or type(budget) is not int or not 0 <= budget <= len(costs):
        raise ValueError('invalid costs or budget')


def result(action, utility, stop):
    return {'action': action, 'utility': str(utility), 'stop_utility': str(stop), 'gain': str(utility-stop)}


def solve_posterior(s, cap=None):
    """Recursion over normalized rational posteriors and outcome probabilities."""
    validate(s)
    p, costs = s['p1'], tuple(map(F, s['costs']))
    prior = tuple(F(w, sum(s['weights'])) for w in s['weights'])
    @lru_cache(None)
    def rec(q, available, left):
        best = (sum(x*x for x in q), None)
        if left:
            for j in available:
                value = -costs[j]
                rest = tuple(k for k in available if k != j)
                for y in (0, 1):
                    joint = tuple(q[i]*F(p[i][j] if y else 10-p[i][j], 10) for i in range(len(q)))
                    py = sum(joint)
                    value += py*rec(tuple(x/py for x in joint), rest, left-1)[0]
                if value > best[0]:
                    best = value, j
        return best
    v, action = rec(prior, tuple(range(len(costs))), s['budget'] if cap is None else min(cap, s['budget']))
    return result(action, v, sum(x*x for x in prior))


def solve_mass(s):
    """Integer path masses, minimizing pairwise posterior loss plus cost."""
    validate(s)
    p, costs = s['p1'], tuple(map(F, s['costs']))
    @lru_cache(None)
    def rec(w, available, left):
        total = sum(w)
        best = (F(2*sum(a*b for a,b in itertools.combinations(w,2)), total), None)
        if left:
            for j in available:
                rest = tuple(k for k in available if k != j)
                z = tuple(a*(10-p[i][j]) for i,a in enumerate(w))
                o = tuple(a*p[i][j] for i,a in enumerate(w))
                loss = total*costs[j] + (rec(z, rest, left-1)[0]+rec(o, rest, left-1)[0])/10
                if loss < best[0]:
                    best = loss, j
        return best
    w = tuple(s['weights']); total = sum(w)
    loss, action = rec(w, tuple(range(len(costs))), s['budget'])
    return result(action, 1-loss/total, F(sum(x*x for x in w), total*total))


def world(rng, dev):
    n, m = (4, 5) if dev else (3, 4)
    columns = []
    for _ in range(m):
        lo, hi = rng.choice([(1,9),(2,8),(3,7),(4,6),(4,5)])
        col = [rng.choice([lo,hi]) for _ in range(n)]
        if dev and rng.random() < .3:
            col[rng.randrange(n)] = rng.randint(1,9)
        columns.append(col)
    return {'weights': [rng.randint(1,7) for _ in range(n)],
            'p1': [list(row) for row in zip(*columns)],
            'costs': [str(F(rng.randint(1,7),100)) for _ in range(m)],
            'budget': rng.choice([2,3]) if dev else 2}


def signature(s):
    """Hypothesis relabeling, prior scaling, and binary outcome polarity are immaterial."""
    validate(s)
    g = reduce(gcd,s['weights'])
    choices = []
    for order in itertools.permutations(range(len(s['weights']))):
        columns = []
        for j in range(len(s['costs'])):
            col = tuple(s['p1'][i][j] for i in order)
            columns.append(min(col,tuple(10-x for x in col)))
        choices.append((tuple(s['weights'][i]//g for i in order),tuple(columns)))
    return sha({'family': FAMILY,'canonical':min(choices),'costs':[str(F(x)) for x in s['costs']], 'budget':s['budget']})


def generate(train=512, dev=128):
    if not 1<=train<=4096 or not 1<=dev<=512:
        raise ValueError('invalid counts')
    records, stats, seen = [], {}, set()
    for split,count in [('train_candidate',train),('public_dev',dev)]:
        st=Counter(roots=count); regret=F(0)
        for i in range(count):
            seed=SEED+i+(500000 if split=='public_dev' else 0)
            s=world(random.Random(seed),split=='public_dev')
            root=sha({'family':FAMILY,'input':s})
            if root in seen:
                raise ValueError('duplicate root')
            seen.add(root)
            a,b=solve_posterior(s),solve_mass(s)
            assert a==b,(seed,a,b)
            base=solve_posterior(s,cap=1)
            gap=F(a['utility'])-F(base['utility'])
            assert gap>=0
            st['agreement']+=1
            st['optimal_probe']+=int(a['action'] is not None)
            st['one_probe_exact']+=int(base==a)
            st['one_probe_action_agreement']+=int(base['action']==a['action'])
            st['strict_adaptive_gain']+=int(gap>0)
            st['myopic_stop_but_optimal_probe']+=int(base['action'] is None and a['action'] is not None)
            regret+=gap
            if split=='train_candidate':
                records.append({'id':f'DEC-VFY-{FAMILY}-{i:04d}','family':FAMILY,'root_seed':seed,'root_sha256':root,
                    'design_packet_ids':['DEC-TASTE-EX-01-R1','DEC-TASTE-SW-01-R1','DEC-TASTE-UW-01-R1'],
                    'prompt':INSTRUCTION+'\nInput: '+canon(s),'response':canon(a),
                    'status':'candidate_not_admitted','lane_candidate':'verified_synthetic','split':split,
                    'source_text_copied':False,'checker':'two_same_author_reference_implementations'})
        stats[split]={**st,'one_probe_regret_sum':str(regret),'one_probe_mean_regret':float(regret/count)}
    return records,{'schema':'decentricity_wave14_noisy_design_v1','seed':SEED,'candidate_records':len(records),
                    'unique_root_hashes':len(seen),'results':stats,'production_tokens':None,'admitted_training_tokens':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--train',type=int,default=512); parser.add_argument('--dev',type=int,default=128)
    a=parser.parse_args(); rows,receipt=generate(a.train,a.dev); a.out.mkdir(parents=True,exist_ok=False)
    data=''.join(canon(r)+'\n' for r in rows).encode(); (a.out/'new_candidates.jsonl').write_bytes(data)
    receipt['candidate_jsonl_sha256']=hashlib.sha256(data).hexdigest()
    (a.out/'new_receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
