#!/usr/bin/env python3
"""Private evaluation holdout fingerprint guard; conservative matches require exclusion."""
import argparse, collections, hashlib, json, sqlite3
from prune import P, normal, digest, words, file_sha
from review_gate import safe_dir, dump, jsonl, emit, verified_candidates
from admit_strict import strict

def minimizers(text,k=16,w=16):
    """Rightmost minimum of each window of k-gram hashes; matches >= k+w-1 words survive."""
    seq=words(text); q=collections.deque(); last=-1
    for i in range(len(seq)-k+1):
        h=hashlib.blake2b(' '.join(seq[i:i+k]).encode(),digest_size=16).hexdigest()
        while q and q[-1][1]>=h: q.pop()
        q.append((i,h))
        while q and q[0][0]<=i-w: q.popleft()
        if i>=w-1 and q[0][0]!=last:
            last=q[0][0]; yield q[0][1]
    # Short records: use every available k-gram, not just a window minimum.
    if k<=len(seq)<k+w-1:
        for i in range(len(seq)-k+1): yield hashlib.blake2b(' '.join(seq[i:i+k]).encode(),digest_size=16).hexdigest()

def normalized_id(text): return digest(' '.join(words(text)))

def audit(review,out,holdouts,k=16,w=16):
    if not holdouts or not 4<=k<=64 or not 1<=w<=64: raise ValueError('invalid holdout guard configuration')
    out=safe_dir(out); db=sqlite3.connect(out/'holdout.sqlite'); msha=file_sha(review/'manifest.json'); refs=[]; stats=collections.Counter()
    try:
        db.executescript('CREATE TABLE docs(id TEXT PRIMARY KEY); CREATE TABLE semantic_ids(id TEXT PRIMARY KEY); CREATE TABLE fp(h TEXT,id TEXT,PRIMARY KEY(h,id)) WITHOUT ROWID;')
        for p in holdouts:
            sha=file_sha(p); n=0
            for r in jsonl(p):
                t=r.get('text')
                if not isinstance(t,str) or not words(t): raise ValueError('invalid holdout text')
                id=normalized_id(t)
                db.execute('INSERT OR IGNORE INTO semantic_ids VALUES(?)',(digest(normal(t)),))
                if db.execute('INSERT OR IGNORE INTO docs VALUES(?)',(id,)).rowcount:
                    db.executemany('INSERT OR IGNORE INTO fp VALUES(?,?)',((h,id) for h in set(minimizers(t,k,w))))
                n+=1
            if not n or file_sha(p)!=sha: raise ValueError('empty or changed holdout')
            refs.append({'sha256':sha,'rows':n}); stats['holdout_rows']+=n
        db.commit()
        with (out/'semantic_holdout_ids.jsonl').open('w',encoding='utf-8') as f:
            for (id,) in db.execute('SELECT id FROM semantic_ids ORDER BY id'): emit(f,{'id':id})
        with (out/'holdout_queue.jsonl').open('w',encoding='utf-8') as f:
            for r in verified_candidates(review):
                exact=db.execute('SELECT 1 FROM docs WHERE id=?',(normalized_id(r['text']),)).fetchone() is not None
                hits=collections.Counter()
                # Scan both full candidate and individual turns for normalized exact short records.
                exact_turn=any(db.execute('SELECT 1 FROM docs WHERE id=?',(normalized_id(t['content']),)).fetchone() for t in r.get('messages',[]) if isinstance(t,dict) and isinstance(t.get('content'),str) and words(t['content']))
                # Query every candidate k-gram; the holdout index stores minimizers only.
                # Guarantees a shared normalized run of >= k+w-1 words for long holdouts,
                # and a shared k-gram for short holdouts. Common phrases can cause false positives.
                for h in set(minimizers(r['text'],k,1)):
                    for (id,) in db.execute('SELECT id FROM fp WHERE h=?',(h,)): hits[id]+=1
                matched=bool(exact or exact_turn or hits)
                emit(f,{'id':r['id'],'block_training':matched,'exact':exact,'exact_turn':bool(exact_turn),'matching_holdout_documents':len(hits),'max_shared_fingerprints':max(hits.values(),default=0)})
                stats['candidate_rows']+=1; stats['blocked_rows']+=matched
        if file_sha(review/'manifest.json')!=msha: raise ValueError('candidate manifest changed')
        receipt={'status':'private_holdout_guard','complete':True,'candidate_manifest_sha256':msha,'queue_sha256':file_sha(out/'holdout_queue.jsonl'),'holdouts':refs,'holdout_ids_sha256':file_sha(out/'semantic_holdout_ids.jsonl'),'config':{'k':k,'w':w,'guaranteed_normalized_run_words':k+w-1},'counts':dict(stats),'coverage':'caller supplied holdouts; lexical guard only; no paraphrase guarantee'}
        dump(out/'holdout_receipt.json',receipt); return receipt
    finally: db.close()

def validate(review,lexical_dir,semantic_dir,holdout_dir,decisions):
    p=holdout_dir/'holdout_receipt.json'; h=json.loads(p.read_text()); q=holdout_dir/'holdout_queue.jsonl'; msha=file_sha(review/'manifest.json')
    if h.get('complete') is not True or h.get('status')!='private_holdout_guard' or h.get('candidate_manifest_sha256')!=msha or h.get('queue_sha256')!=file_sha(q) or not h.get('holdouts'): raise ValueError('invalid holdout receipt')
    # All supplied holdouts must also be included in BOTH underlying audit reference sets.
    wanted=collections.Counter((x['sha256'],x['rows']) for x in h['holdouts'])
    for path in (lexical_dir/'audit.json',semantic_dir/'semantic_receipt.json'):
        refs=collections.Counter((x['sha256'],x['rows']) for x in json.loads(path.read_text())['references'])
        if wanted-refs: raise ValueError('holdout missing from reference audit')
    def keyed(path):
        d={}
        for r in jsonl(path):
            if r['id'] in d: raise ValueError('duplicate holdout or decision row')
            d[r['id']]=r
        return d
    queue=keyed(q); d=keyed(decisions); ids={r['id'] for r in verified_candidates(review)}
    if set(queue)!=ids or set(d)!=ids or h['counts'].get('candidate_rows',0)!=len(ids): raise ValueError('holdout coverage mismatch')
    for id,r in d.items():
        if type(queue[id].get('block_training')) is not bool: raise ValueError('invalid holdout row')
        if r.get('decision')=='approve' and r.get('split')=='train' and queue[id]['block_training']: raise ValueError('holdout overlap blocks training')
    # Semantic matches to supplied holdouts also block training, even if reviewed as distinct.
    hp=holdout_dir/'semantic_holdout_ids.jsonl'
    if h.get('holdout_ids_sha256')!=file_sha(hp): raise ValueError('holdout IDs receipt mismatch')
    held=set(keyed(hp))
    sq=semantic_dir/'semantic_queue.jsonl'; sr=json.loads((semantic_dir/'semantic_receipt.json').read_text())
    if sr.get('queue_sha256')!=file_sha(sq): raise ValueError('semantic queue mismatch')
    sem=keyed(sq)
    if set(sem)!=ids: raise ValueError('semantic queue coverage mismatch')
    for id,r in d.items():
        if r.get('decision')=='approve' and r.get('split')=='train' and any(m['kind']=='reference' and m['other_id'] in held for m in sem[id]['matches']): raise ValueError('semantic holdout match blocks training')
    return file_sha(p)

def guarded(review,lexical_dir,semantic_dir,holdout_dir,decisions,tokenizer_path,out):
    sha=validate(review,lexical_dir,semantic_dir,holdout_dir,decisions)
    result=strict(review,lexical_dir,semantic_dir,decisions,tokenizer_path,out)
    dump(out/'guarded_admission.json',{'status':'private_human_approved','holdout_receipt_sha256':sha,'strict_admission_sha256':file_sha(out/'strict_admission.json'),'release_sha256':file_sha(out/'release.json'),'admitted':result})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('audit'); a.add_argument('review',type=P); a.add_argument('out',type=P); a.add_argument('holdouts',nargs='+',type=P); a.add_argument('--k',type=int,default=16); a.add_argument('--w',type=int,default=16)
    g=sub.add_parser('admit'); [g.add_argument(x,type=P) for x in ('review','lexical_dir','semantic_dir','holdout_dir','decisions','tokenizer_path','out')]
    args=vars(p.parse_args()); cmd=args.pop('cmd'); print(json.dumps({'audit':audit,'admit':guarded}[cmd](**args),indent=2))
if __name__=='__main__': main()
