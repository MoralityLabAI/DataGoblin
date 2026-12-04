"""Replay wave 13 structural audit and consolidate verified noisy-design candidates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from audit_candidates import audit
from dec_noisy_design import FAMILY, canon, sha, signature, solve_mass, solve_posterior

PRIOR_SHA = 'c944c7db4036a16269bc07fd5a15a87b0bc6c48bdf15883923ce902e9fa2c7ee'


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def combine(prior,new):
    old,receipt=audit(prior)
    if len(old)!=len(prior):
        raise ValueError('prior audit changed row count')
    groups={}; removed=[]
    for r in sorted(new,key=lambda x:(x['root_seed'],x['id'])):
        if r['family']!=FAMILY or r['split']!='train_candidate' or r['status']!='candidate_not_admitted' or r['source_text_copied'] is not False:
            raise ValueError('unexpected candidate type')
        s=json.loads(r['prompt'].split('\nInput: ',1)[1])
        if r['root_sha256']!=sha({'family':FAMILY,'input':s}):
            raise ValueError('root hash mismatch')
        target=json.loads(r['response'])
        if target!=solve_mass(s) or target!=solve_posterior(s):
            raise ValueError('target mismatch')
        k=signature(s)
        if k in groups:
            if json.loads(groups[k]['response'])!=target:
                raise ValueError('invariance target mismatch')
            removed.append({'kept':groups[k]['id'],'removed':r['id'],'signature':k})
        else:
            groups[k]=r
    all_rows=prior+new
    for field in ('id','root_seed','root_sha256','prompt'):
        if len({r[field] for r in all_rows})!=len(all_rows):
            raise ValueError('duplicate '+field)
    rows=sorted(old+list(groups.values()),key=lambda r:(r['root_seed'],r['id']))
    return rows,{'prior_records':len(prior),'prior_reaudit_retained':len(old),'new_records':len(new),
                 'retained_records':len(rows),'new_structural_variants_removed':len(removed),'removed':removed,
                 'family_counts':dict(Counter(x['family'] for x in rows)),
                 'learner_text_characters':sum(len(x['prompt'])+1+len(x['response']) for x in rows),
                 'production_tokens':None,'admitted_training_tokens':0,
                 'limitations':['Prior candidates receive the earlier structural audit; new targets replayed by same-author solvers.',
                                'No independent evaluation or cross-corpus semantic deduplication.','No production tokenizer available.']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--prior',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if hashlib.sha256(a.prior.read_bytes()).hexdigest()!=PRIOR_SHA:
        raise ValueError('prior payload hash mismatch')
    rows,receipt=combine(load(a.prior),load(a.new));a.out.mkdir(parents=True,exist_ok=False)
    data=''.join(canon(r)+'\n' for r in rows).encode();(a.out/'pruned_candidates.jsonl').write_bytes(data)
    receipt['pruned_sha256']=hashlib.sha256(data).hexdigest()
    (a.out/'consolidation_receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
