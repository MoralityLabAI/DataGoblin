#!/usr/bin/env python3
"""Bind the guarded release to an explicitly reviewed, unchanged source inventory."""
import argparse,collections,json
from planned_intake import validate
from prune import P,file_sha
from review_gate import verified_candidates,dump
from eval_guard import guarded

def verify_coverage(source,plan_path,review):
    p,sha=validate(source,plan_path)
    mp=review/'manifest.json'; cp=review/'source_coverage.json'
    m=json.loads(mp.read_text()); c=json.loads(cp.read_text())
    if m.get('complete') is not True or m.get('source_plan_sha256')!=sha or m.get('source_coverage_sha256')!=file_sha(cp) or c.get('plan_sha256')!=sha or c.get('status')!='private_review_only' or m.get('source_revision')!=p.get('source_revision'): raise ValueError('source coverage binding mismatch')
    ledger=c['entries']; totals=collections.Counter(); claimed=collections.Counter(); seen=set()
    if len(ledger)!=len(p['entries']): raise ValueError('missing source dispositions')
    for i,(e,l) in enumerate(zip(p['entries'],ledger)):
        if l['entry']!=i or l['decision']!=e['decision'] or type(l['rows']) is not int or l['rows']<0 or any(type(n) is not int or n<=0 for n in l['counts'].values()) or sum(l['counts'].values())!=l['rows'] or l['counts'].get('schema_error',0): raise ValueError('invalid source ledger')
        if e['decision']=='exclude' and l['rows']: raise ValueError('excluded member processed')
        totals.update(l['counts']); claimed[i]=l['counts'].get('candidate',0)
    if sum(totals.values())!=m['counts']['conversations_seen'] or sum(e['decision']=='include' for e in p['entries'])!=m['counts']['source_members'] or any(m['counts'].get(k)!=v for k,v in totals.items()): raise ValueError('source totals mismatch')
    actual=collections.Counter()
    for r in verified_candidates(review):
        i,n=r.get('source_entry'),r.get('source_ordinal')
        if type(i) is not int or not 0<=i<len(ledger) or type(n) is not int or not 1<=n<=ledger[i]['rows'] or ledger[i]['decision']!='include' or (i,n) in seen: raise ValueError('candidate source pointer mismatch')
        seen.add((i,n)); actual[i]+=1
    if actual!=claimed: raise ValueError('candidate source count mismatch')
    return {'plan_sha256':sha,'coverage_sha256':file_sha(cp),'manifest_sha256':file_sha(mp),'included_entries':sum(e['decision']=='include' for e in p['entries']),'excluded_entries':sum(e['decision']=='exclude' for e in p['entries']),'conversations_seen':sum(totals.values())}

def release(source,plan_path,review,lexical_dir,semantic_dir,holdout_dir,decisions,tokenizer_path,out):
    receipt=verify_coverage(source,plan_path,review)
    result=guarded(review,lexical_dir,semantic_dir,holdout_dir,decisions,tokenizer_path,out)
    dump(out/'planned_admission.json',{'status':'private_human_approved','source_coverage':receipt,'guarded_admission_sha256':file_sha(out/'guarded_admission.json'),'release_sha256':file_sha(out/'release.json'),'admitted':result})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='cmd',required=True)
    v=s.add_parser('verify'); r=s.add_parser('admit')
    for sub in (v,r):
        for a in ('source','plan_path','review'): sub.add_argument(a,type=P)
    for a in ('lexical_dir','semantic_dir','holdout_dir','decisions','tokenizer_path','out'): r.add_argument(a,type=P)
    args=vars(p.parse_args()); cmd=args.pop('cmd'); print(json.dumps({'verify':verify_coverage,'admit':release}[cmd](**args),indent=2))
if __name__=='__main__': main()
