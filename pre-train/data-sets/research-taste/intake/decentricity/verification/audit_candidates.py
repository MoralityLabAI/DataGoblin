"""Conservative equivalence-group audit for the staged synthetic curriculum."""
import argparse
from collections import Counter, defaultdict
from functools import reduce
import hashlib
import itertools as it
import json
from math import gcd
from pathlib import Path


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def scale_weights(rows, key):
    factor = reduce(gcd, (x[key] for x in rows))
    return [dict(x, **{key: x[key] // factor}) for x in rows]


def signature(family, s):
    """Use only explicit invariances; no embedding or cross-corpus claims."""
    s = json.loads(canon(s))
    if family == 'correlated_arbitration':
        s['sources'] = sorted(({k: x[k] for k in ('reliability', 'judgment')}
                               for x in s['sources']), key=canon)
    elif family == 'memory_revision':
        s['deliveries'] = [json.loads(x) for x in sorted({canon(x) for x in s['deliveries']})]
    elif family == 'certificate_dag':
        for node in s['nodes']:
            node.pop('confidence', None)
            node['refs'].sort(key=canon)
    elif family == 'stratified_effect':
        s['strata'] = sorted(scale_weights(s['strata'], 'target_weight'), key=canon)
    elif family in ('costly_observation', 'shard_leakage'):
        agg = Counter()
        for row in s['worlds']:
            w = row.pop('weight')
            agg[canon(row)] += w
        s['worlds'] = scale_weights([dict(json.loads(k), weight=w) for k,w in sorted(agg.items())], 'weight')
    elif family == 'coverage_budget':
        for x in s['experiments']:
            x['branches'].sort()
        # Experiment indices and their tie-breaking are preserved.
    elif family == 'rule_revision':
        s['queries'].sort()
        for version in ('old', 'new'):
            for rule in s[version]:
                rule['when'].sort()
    elif family == 'typed_evidence':
        for name in ('evidence', 'rules'):
            if name == 'rules':
                for rule in s[name]:
                    rule['requires'].sort()
            s[name] = [json.loads(x) for x in sorted({canon(x) for x in s[name]})]
        for a in s['actions']:
            a['requires'].sort()
    elif family == 'robust_diagnosis':
        # Isomorphism of hypothesis/test indices and binary measurement polarity.
        # Index-valued answers can differ, so group rather than equate the JSON labels.
        h = s['predictions']
        variants = []
        for order in it.permutations(range(len(h))):
            cols = []
            for j,cost in enumerate(s['costs']):
                bits = tuple(h[i][j] for i in order)
                cols.append((cost, min(bits, tuple(1-x for x in bits))))
            variants.append(tuple(sorted(cols)))
        s = {'columns': min(variants), 't': s['t'], 'budget': s['budget']}
    else:
        raise ValueError('unknown family: ' + family)
    return hashlib.sha256(canon({'family': family, 'input': s}).encode()).hexdigest()


def audit(rows):
    groups = defaultdict(list)
    for r in rows:
        prompt, raw = r['prompt'].split('\nInput: ',1)
        s = json.loads(raw)
        expect = hashlib.sha256(canon({'family':r['family'],'input':s}).encode()).hexdigest()
        # Prior generators use ensure_ascii=False but all fixture inputs are ASCII.
        if expect != r['root_sha256']:
            raise ValueError('root hash mismatch: ' + r['id'])
        if r['split'] != 'train_candidate' or r['status'] != 'candidate_not_admitted':
            raise ValueError('invalid candidate state')
        groups[signature(r['family'],s)].append(r)
    for k in ('id','root_seed','root_sha256','prompt'):
        if len({r[k] for r in rows}) != len(rows):
            raise ValueError('duplicate '+k)
    # Deterministic representative, favoring oldest seed and then id.
    selected = sorted((min(g,key=lambda r:(r['root_seed'],r['id'])) for g in groups.values()),key=lambda r:(r['root_seed'],r['id']))
    collisions = [{'signature':k,'kept':min(g,key=lambda r:(r['root_seed'],r['id']))['id'],
                   'members':[r['id'] for r in g],'family':g[0]['family']}
                  for k,g in sorted(groups.items()) if len(g)>1]
    return selected, {'input_records':len(rows),'retained_records':len(selected),'removed_equivalent_variants':len(rows)-len(selected),
                      'input_family_counts':dict(Counter(r['family'] for r in rows)),
                      'retained_family_counts':dict(Counter(r['family'] for r in selected)),
                      'groups':collisions,'scope':'Explicit invariances within staged synthetic records only; no cross-corpus or embedding comparison.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    rows=[json.loads(line) for file in a.inputs for line in file.read_text().splitlines() if line.strip()]
    kept,receipt=audit(rows)
    a.out.mkdir(parents=True,exist_ok=False)
    data=''.join(canon(x)+'\n' for x in kept).encode()
    (a.out/'pruned_candidates.jsonl').write_bytes(data)
    receipt['pruned_sha256']=hashlib.sha256(data).hexdigest()
    receipt['learner_text_characters']=sum(len(r['prompt'])+1+len(r['response']) for r in kept)
    (a.out/'structural_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='groups'},indent=2))


if __name__=='__main__': main()
