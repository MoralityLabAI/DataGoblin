"""Original research-design fixtures. Generated output is candidate-only."""
import argparse
from fractions import Fraction as F
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import random

SEED = 60261201
FAMILIES = ('coverage_budget', 'stratified_effect', 'correlated_arbitration')
DESIGN = {'coverage_budget': ['DEC-TASTE-EX-01-R1'],
          'stratified_effect': ['DEC-TASTE-DIS-01-R1', 'DEC-TASTE-NA-02-R1'],
          'correlated_arbitration': ['DEC-TASTE-SW-01-R1', 'DEC-TASTE-SW-02-R1']}
INSTRUCTIONS = {
    'coverage_budget': 'Select experiments of total cost at most budget. Each covered branch contributes its weight once. Maximize total covered weight; ties prefer lower total cost, then lexicographically smaller sorted experiment indices. Return selected indices, cost and covered weight.',
    'stratified_effect': 'Rows specify mutually exclusive strata. Within each stratum assume exchangeability of treatment and control, consistency and positivity. Compute treated and control outcome rates pooled across strata, then standardize both rates to the target population using target_weight. Return pooled_difference, standardized_difference, and their difference (pooled minus standardized) as reduced rational strings.',
    'correlated_arbitration': 'Exactly one of two hypotheses is correct. Prior probability of hypothesis 1 is prior. Each source supplies one binary judgment with symmetric reliability conditional on the true hypothesis. Distinct sources are conditionally independent; copies of one source judgment add no information. Return the exact posterior probability of hypothesis 1 as a reduced fraction string and the chosen hypothesis (1 only if posterior exceeds 1/2).',
}


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def score(s, chosen):
    covered = {b for i in chosen for b in s['experiments'][i]['branches']}
    return {'selected': list(chosen), 'cost': sum(s['experiments'][i]['cost'] for i in chosen),
            'covered_weight': sum(s['weights'][b] for b in covered)}


def rank(r):
    return -r['covered_weight'], r['cost'], r['selected']


def coverage_world(rng, dev):
    n, m = (10, 10) if dev else (7, 7)
    # Random weighted coverage instances with overlapping branches.
    weights = [rng.randint(2, 12) for _ in range(n)]
    experiments = [{'cost': rng.randint(1, 5), 'branches': sorted(rng.sample(range(n), rng.randint(1, 4)))} for _ in range(m)]
    return {'weights': weights, 'experiments': experiments, 'budget': rng.randint(4, 9)}


def coverage_enum(s):
    n = len(s['experiments'])
    feasible = (score(s, idx) for k in range(n+1) for idx in combinations(range(n), k))
    return min((r for r in feasible if r['cost'] <= s['budget']), key=rank)


def coverage_dp(s):
    # For a given coverage mask and cost retain the best suffix; reverse traversal
    # makes lexicographic tie breaking safe under prepending indices.
    dp = {(0, 0): ()}
    for i in reversed(range(len(s['experiments']))):
        e = s['experiments'][i]
        mask = sum(1 << b for b in e['branches'])
        nxt = dict(dp)
        for (old, c), ids in dp.items():
            nc = c + e['cost']
            if nc > s['budget']:
                continue
            k, seq = (old | mask, nc), (i,) + ids
            if k not in nxt or seq < nxt[k]:
                nxt[k] = seq
        dp = nxt
    def result(key, ids):
        mask, cost = key
        return {'selected': list(ids), 'cost': cost,
                'covered_weight': sum(w for j, w in enumerate(s['weights']) if mask >> j & 1)}
    return min((result(k, v) for k, v in dp.items()), key=rank)


def coverage_greedy(s):
    ids = []
    while True:
        old = score(s, ids)
        choices = [score(s, sorted(ids + [i])) for i in range(len(s['experiments'])) if i not in ids]
        choices = [r for r in choices if r['cost'] <= s['budget'] and r['covered_weight'] > old['covered_weight']]
        if not choices:
            return old
        best = min(choices, key=lambda r: (-F(r['covered_weight']-old['covered_weight'], r['cost']-old['cost']), rank(r)))
        ids = best['selected']


def effect_world(rng, dev):
    rows = []
    for i in range(4 if dev else 3):
        # Vary assignment and base rate together, creating confounding.
        nt = rng.randint(3, 12) * (i+1)
        nc = rng.randint(3, 12) * (4-i)
        pc = F(4-i, 5)
        pt = min(F(1), max(F(0), pc + F(rng.choice([-2,-1,1,2]), 10)))
        rows.append({'treated_n': nt, 'treated_y': round(nt*pt), 'control_n': nc,
                     'control_y': round(nc*pc), 'target_weight': rng.randint(1, 8)})
    return {'strata': rows}


def effect_result(pooled, std):
    return {'pooled_difference': str(pooled), 'standardized_difference': str(std), 'bias': str(pooled-std)}


def effect_direct(s):
    r = s['strata']
    pooled = F(sum(x['treated_y'] for x in r),sum(x['treated_n'] for x in r))-F(sum(x['control_y'] for x in r),sum(x['control_n'] for x in r))
    std = sum((x['target_weight']*(F(x['treated_y'],x['treated_n'])-F(x['control_y'],x['control_n'])) for x in r),F(0))/sum(x['target_weight'] for x in r)
    return effect_result(pooled,std)


def effect_reweight(s):
    # Expand binary outcomes and give each member an inverse-stratum-size weight.
    r = s['strata']; p, q = [], []
    total = sum(x['target_weight'] for x in r)
    for arm in ('treated','control'):
        obs = [(y,F(x['target_weight'],total*x[arm+'_n'])) for x in r for y in [1]*x[arm+'_y']+[0]*(x[arm+'_n']-x[arm+'_y'])]
        p.append(F(sum(y for y,_ in obs),len(obs)))
        q.append(sum((y*w for y,w in obs),F(0)))
    return effect_result(p[0]-p[1],q[0]-q[1])


def arb_world(rng, dev):
    sources = [{'reliability': str(F(rng.randint(6,9),10)), 'judgment': rng.randrange(2), 'copies': rng.randint(1,7 if dev else 4)} for _ in range(5 if dev else 3)]
    return {'prior': str(F(rng.randint(2,8),10)), 'sources': sources}


def arb_odds(s, count_copies=False):
    prior = F(s['prior']); odds = prior/(1-prior)
    for x in s['sources']:
        p = F(x['reliability']); lr = p/(1-p) if x['judgment']==1 else (1-p)/p
        odds *= lr**(x['copies'] if count_copies else 1)
    posterior = odds/(1+odds)
    return {'posterior': str(posterior), 'chosen': int(posterior>F(1,2))}


def arb_joint(s):
    # Direct finite joint probability, without odds arithmetic.
    prior = F(s['prior']); weights = []
    for h in (0,1):
        mass = prior if h else 1-prior
        for x in s['sources']:
            r = F(x['reliability'])
            mass *= r if h==x['judgment'] else 1-r
        weights.append(mass)
    p = weights[1]/sum(weights)
    return {'posterior': str(p), 'chosen': int(weights[1]>weights[0])}


def generate(train=256, dev=64):
    rows, stats, seen = [], {}, set()
    for fi, family in enumerate(FAMILIES):
        stats[family] = {}
        for split,count in [('train_candidate',train),('public_dev',dev)]:
            st = {'roots':count,'reference_agreement':0,'baseline_exact':0,'baseline_primary_correct':0,'baseline_gap_sum':'0'}
            for i in range(count):
                seed = SEED+fi*1000000+(500000 if split=='public_dev' else 0)+i
                rng = random.Random(seed); d = split=='public_dev'
                if family=='coverage_budget':
                    s=coverage_world(rng,d); target=coverage_enum(s); alt=coverage_dp(s); base=coverage_greedy(s)
                    ok=base['covered_weight']==target['covered_weight']; gap=target['covered_weight']-base['covered_weight']; exact=base==target
                elif family=='stratified_effect':
                    s=effect_world(rng,d); target=effect_direct(s); alt=effect_reweight(s)
                    ok=F(target['pooled_difference'])==F(target['standardized_difference']); exact=ok; gap=abs(F(target['bias']))
                else:
                    s=arb_world(rng,d); target=arb_odds(s); alt=arb_joint(s); base=arb_odds(s,True)
                    ok=base['chosen']==target['chosen']; exact=base==target; gap=abs(F(base['posterior'])-F(target['posterior']))
                assert target==alt,(family,seed,target,alt)
                st['reference_agreement']+=1; st['baseline_exact']+=int(exact); st['baseline_primary_correct']+=int(ok)
                st['baseline_gap_sum']=str(F(st['baseline_gap_sum'])+gap)
                root=digest(canon({'family':family,'input':s}))
                if root in seen: raise ValueError('duplicate root')
                seen.add(root)
                if split=='train_candidate':
                    rows.append({'id':f'DEC-VFY-{family}-{i:04d}','family':family,'root_seed':seed,'root_sha256':root,
                                 'design_packet_ids':DESIGN[family], 'prompt':INSTRUCTIONS[family]+'\nInput: '+canon(s),'response':canon(target),
                                 'status':'candidate_not_admitted','lane_candidate':'verified_synthetic','split':split,'source_text_copied':False,
                                 'checker':'two_same_author_reference_implementations'})
            stats[family][split]=st
    return rows, {'schema':'decentricity_wave12_v1','seed':SEED,'candidate_records':len(rows),'unique_root_hashes':len(seen),'results':stats,
                  'production_tokens':None,'admitted_training_tokens':0,
                  'limitations':['Synthetic finite worlds; no model performance claim.','Same-author algorithm pairs; no external audit.', 'Public diagnostic roots are not independent evaluation.','No production tokenizer or cross-corpus semantic dedup.']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--train',type=int,default=256); p.add_argument('--dev',type=int,default=64); a=p.parse_args()
    if not 1<=a.train<=4096 or not 1<=a.dev<=512: p.error('invalid root counts')
    rows, r=generate(a.train,a.dev); a.out.mkdir(parents=True,exist_ok=False)
    payload=''.join(canon(x)+'\n' for x in rows).encode(); (a.out/'synthetic_candidates.jsonl').write_bytes(payload)
    r['candidate_jsonl_sha256']=hashlib.sha256(payload).hexdigest(); r['learner_text_characters']=sum(len(x['prompt'])+1+len(x['response']) for x in rows)
    (a.out/'receipt.json').write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print(json.dumps(r,sort_keys=True,indent=2))


if __name__=='__main__': main()
