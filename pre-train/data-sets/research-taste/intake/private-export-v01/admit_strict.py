#!/usr/bin/env python3
"""Require a local semantic audit and independent tokenizer recount before v0.2 admission."""
import argparse, collections, json
from prune import P, file_sha
from review_gate import admit, jsonl, verified_candidates, dump

ALLOWED_DISTINCTIONS={'distinct_result','distinct_context','distinct_method'}

def validate_semantic(review,lexical_dir,semantic_dir,decisions):
    a=json.loads((lexical_dir/'audit.json').read_text()); s=json.loads((semantic_dir/'semantic_receipt.json').read_text())
    msha=file_sha(review/'manifest.json')
    if s.get('complete') is not True or s.get('status')!='private_similarity_review' or s.get('encoder',{}).get('kind')!='local_sentence_transformer':
        raise ValueError('completed local semantic encoder audit required; lexical/fixture scores do not qualify')
    if s['candidate_manifest_sha256']!=msha or a['candidate_manifest_sha256']!=msha or s['queue_sha256']!=file_sha(semantic_dir/'semantic_queue.jsonl'):
        raise ValueError('semantic receipt mismatch')
    def refs(r): return collections.Counter((x['sha256'],x['rows']) for x in r['references'])
    if not s['references'] or refs(s)!=refs(a): raise ValueError('reference coverage differs between audits')
    def keyed(path):
        d={}
        for r in jsonl(path):
            if r['id'] in d: raise ValueError('duplicate row')
            d[r['id']]=r
        return d
    q=keyed(semantic_dir/'semantic_queue.jsonl'); d=keyed(decisions); l=keyed(lexical_dir/'queue.jsonl')
    if set(q)!=set(d) or set(q)!=set(l) or s['counts']['candidates']!=len(q): raise ValueError('decision/audit coverage mismatch')
    for id,r in d.items():
        if r.get('decision')!='approve': continue
        expected={(x['kind'],x['other_id']) for x in q[id]['matches']}
        verdicts={}
        for v in r.get('semantic_matches',[]):
            k=(v['kind'],v['other_id'])
            if k in verdicts or v.get('outcome') not in ALLOWED_DISTINCTIONS or not isinstance(v.get('reason'),str) or not v['reason'].strip(): raise ValueError('invalid semantic adjudication')
            verdicts[k]=v
            if k[0]=='candidate':
                other=d.get(k[1])
                if other is None: raise ValueError('unknown related candidate')
                if other.get('decision')=='approve' and (r.get('group_id')!=other.get('group_id') or r.get('split')!=other.get('split')):
                    raise ValueError('related approved candidates must share group and split')
        if set(verdicts)!=expected: raise ValueError('every semantic match needs adjudication')
    return file_sha(semantic_dir/'semantic_receipt.json')

def recount(review,tokenizer_path,encode=None):
    m=json.loads((review/'manifest.json').read_text()); sha=file_sha(tokenizer_path)
    if m.get('tokenizer_sha256')!=sha: raise ValueError('training tokenizer hash mismatch')
    if encode is None:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(tokenizer_path)); encode=lambda t:len(tok.encode(t,add_special_tokens=False).ids)
    total=0
    for r in verified_candidates(review):
        n=encode(r['text'])
        if type(r['tokens']) is not int or r['tokens']!=n: raise ValueError('candidate tokenizer recount mismatch')
        total+=n
    if m['candidate_tokens']!=total or file_sha(tokenizer_path)!=sha: raise ValueError('token total or tokenizer changed')
    return total

def strict(review,lexical_dir,semantic_dir,decisions,tokenizer_path,out):
    sha=validate_semantic(review,lexical_dir,semantic_dir,decisions)
    total=recount(review,tokenizer_path)
    result=admit(review,lexical_dir,decisions,out)
    dump(out/'strict_admission.json',{'status':'private_human_approved','semantic_receipt_sha256':sha,'tokenizer_sha256':file_sha(tokenizer_path),'candidate_tokens_recounted':total,'release_sha256':file_sha(out/'release.json'),'admitted':result})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('review','lexical_dir','semantic_dir','decisions','tokenizer_path','out'): p.add_argument(arg,type=P)
    print(json.dumps(strict(**vars(p.parse_args())),indent=2))
if __name__=='__main__': main()
