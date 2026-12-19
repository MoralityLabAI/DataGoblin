#!/usr/bin/env python3
"""Local review queue, passage-overlap audit and fail-closed admission."""
import argparse, collections, hashlib, json, os, pathlib, sqlite3, zipfile, unicodedata
from prune import P, digest, normal, words, file_sha, RX, FENCE

CHECKS = ('privacy', 'rights', 'quality', 'claim_status', 'semantic_dedup', 'eval_contamination', 'no_code', 'context_integrity')
LANES = {'research-taste', 'native-research'}

def safe_dir(p):
    p=p.resolve()
    if any((x/'.git').exists() for x in (p,*p.parents)): raise ValueError('private output inside Git worktree')
    os.umask(0o077); p.mkdir(parents=True,exist_ok=False,mode=0o700); return p

def dump(p,obj): p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def jsonl(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict): raise ValueError('expected object')
                yield row

def emit(f,row): f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')

def inventory(source,out):
    out=safe_dir(out); items=[]
    paths=[source] if source.is_file() else sorted(p for p in source.rglob('*') if p.is_file())
    if not paths: raise ValueError('no input files')
    def category(n):
        n=n.lower()
        if n.endswith(('.json','.jsonl','.json.gz','.jsonl.gz')):
            return 'v01_auto' if 'conversation' in P(n).name and not n.endswith(('.json.gz','.jsonl.gz')) else 'explicit_review'
        return 'other_review'
    for p in paths:
        name=p.name if source.is_file() else p.relative_to(source).as_posix()
        row={'path':name,'bytes':p.stat().st_size,'sha256':file_sha(p),'category':category(name)}
        if p.suffix.lower()=='.zip':
            row['category']='archive_review'; row['members']=[]
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    if not i.is_dir(): row['members'].append({'path':i.filename,'bytes':i.file_size,'category':category(i.filename)})
        items.append(row)
    dump(out/'inventory.json',{'status':'private_inventory','files':items,'complete_for_pruning':False})
    return {'files':len(items),'bytes':sum(x['bytes'] for x in items),'archive_members':sum(len(x.get('members',[])) for x in items)}

def verified_candidates(review):
    m=json.loads((review/'manifest.json').read_text())
    if m.get('status')!='private_review_only' or m.get('admitted_tokens')!=0: raise ValueError('not a review-only manifest')
    seen=set(); files=set()
    for s in m['shards']:
        name=s['file']
        if name!=P(name).name or name in files: raise ValueError('unsafe/duplicate shard name')
        files.add(name); p=review/name
        if p.is_symlink() or p.stat().st_size!=s['bytes'] or file_sha(p)!=s['sha256']: raise ValueError('shard integrity mismatch')
        for r in jsonl(p):
            t=r['text']; id=r['id']
            if not isinstance(t,str) or id!=digest(normal(t)) or id in seen or r['status']!='private_review_only' or r['lane'] not in LANES: raise ValueError('invalid candidate')
            seen.add(id); yield r
    if len(seen)!=m['counts'].get('candidate',0): raise ValueError('candidate count mismatch')

def signatures(t):
    # Content-defined sampling of 24-word windows; full exact hashes are independent.
    w=words(t); out=set()
    for i in range(max(0,len(w)-23)):
        h=hashlib.blake2b(' '.join(w[i:i+24]).encode(),digest_size=8).hexdigest()
        if int(h[-2:],16)<16: out.add(h)
    return out

class Index:
    def __init__(self,p):
        self.db=sqlite3.connect(p)
        self.db.executescript('CREATE TABLE docs(id TEXT PRIMARY KEY, kind TEXT, n INTEGER); CREATE TABLE fp(h TEXT,id TEXT,PRIMARY KEY(h,id)) WITHOUT ROWID;')
    def add(self,t,kind):
        id=digest(normal(t)); sig=signatures(t)
        if self.db.execute('INSERT OR IGNORE INTO docs VALUES(?,?,?)',(id,kind,len(sig))).rowcount:
            self.db.executemany('INSERT INTO fp VALUES(?,?)',((h,id) for h in sig))
        return id
    def match(self,t):
        id=digest(normal(t)); sig=signatures(t)
        exact=self.db.execute('SELECT kind FROM docs WHERE id=?',(id,)).fetchone()
        if exact: return {'kind':exact[0],'id':id,'exact':True,'shared':len(sig),'candidate_fraction':1.0,'reference_fraction':1.0}
        counts=collections.Counter()
        for h in sig:
            for (other,) in self.db.execute('SELECT id FROM fp WHERE h=?',(h,)): counts[other]+=1
        if not counts: return None
        other,n=max(counts.items(),key=lambda x:(x[1],x[0])); kind,total=self.db.execute('SELECT kind,n FROM docs WHERE id=?',(other,)).fetchone()
        # Flag repeated prefixes as well as near-identical documents. Never drop automatically.
        if n<3 or n/max(1,min(len(sig),total))<.25: return None
        return {'kind':kind,'id':other,'exact':False,'shared':n,'candidate_fraction':round(n/max(1,len(sig)),5),'reference_fraction':round(n/max(1,total),5)}

def audit(review,out,references):
    if not references: raise ValueError('provide existing corpus JSONL reference files')
    out=safe_dir(out); idx=Index(out/'overlap.sqlite'); receipt=[]; stats=collections.Counter()
    try:
        for p in references:
            n=0; sha=file_sha(p)
            for r in jsonl(p):
                if not isinstance(r.get('text'),str) or not r['text'].strip(): raise ValueError('reference needs nonempty text')
                idx.add(r['text'],'existing_corpus'); n+=1
            if n==0: raise ValueError('empty reference file')
            if file_sha(p)!=sha: raise ValueError('reference changed during audit')
            receipt.append({'sha256':sha,'rows':n}); stats['reference_rows']+=n
        with (out/'queue.jsonl').open('w',encoding='utf-8') as f:
            for r in verified_candidates(review):
                hit=idx.match(r['text']); stats['candidate_rows']+=1
                if hit: stats['exact_overlap' if hit['exact'] else 'passage_overlap']+=1
                idx.add(r['text'],'candidate')
                emit(f,{'id':r['id'],'lane':r['lane'],'tokens':r['tokens'],'overlap':hit,'flags':r['flags'],'decision':'pending','checks':{k:False for k in CHECKS},'group_id':None,'reviewer':None,'split':None})
        idx.db.commit()
    finally: idx.db.close()
    dump(out/'audit.json',{'status':'private_review_only','candidate_manifest_sha256':file_sha(review/'manifest.json'),'queue_sha256':file_sha(out/'queue.jsonl'),'references':receipt,'counts':dict(stats),'reference_coverage':'caller_supplied_only','semantic_dedup':'manual_or_external_required'})
    return dict(stats)

def admit(review,audit_dir,decisions,out):
    m=json.loads((review/'manifest.json').read_text()); a=json.loads((audit_dir/'audit.json').read_text())
    if not m.get('complete') or not m.get('tokenizer_sha256'): raise ValueError('complete tokenized intake required')
    if a['candidate_manifest_sha256']!=file_sha(review/'manifest.json') or a['queue_sha256']!=file_sha(audit_dir/'queue.jsonl') or not a['references']: raise ValueError('audit receipt mismatch')
    queue={r['id']:r for r in jsonl(audit_dir/'queue.jsonl')}; approvals={}; splits={}
    for d in jsonl(decisions):
        id=d['id']
        if id not in queue or id in approvals: raise ValueError('unknown or repeated decision')
        if d.get('decision') not in ('approve','reject'): raise ValueError('explicit decision required')
        if d['decision']=='approve':
            if not all(d.get('checks',{}).get(k) is True for k in CHECKS) or not isinstance(d.get('reviewer'),str) or not d['reviewer'].strip() or not isinstance(d.get('group_id'),str) or not d['group_id'].strip() or d.get('split') not in ('train','eval'): raise ValueError('incomplete approval')
            if queue[id]['overlap']: raise ValueError('overlap requires a revised candidate and fresh audit')
            g=d['group_id']; s=d['split']
            if splits.setdefault(g,s)!=s: raise ValueError('group split leakage')
        approvals[id]=d
    if set(approvals)!=set(queue): raise ValueError('every candidate requires explicit decision')
    # Prevalidate candidate shards and approvals before creating any release output.
    total=collections.Counter()
    for r in verified_candidates(review):
        if r['id'] not in queue: raise ValueError('candidate absent from audit')
        if approvals[r['id']]['decision']=='approve':
            if type(r['tokens']) is not int or r['tokens']<=0 or any(p.search(unicodedata.normalize('NFKC',r['text'])) for p in RX.values()) or FENCE.search(r['text']): raise ValueError('candidate failed final screen')
            total['approved_rows']+=1; total['approved_tokens']+=r['tokens']
    out=safe_dir(out); files={}; counts=collections.Counter()
    try:
        for r in verified_candidates(review):
            d=approvals[r['id']]
            if d['decision']!='approve': continue
            key=r['lane']+'-'+d['split']; path=out/(key+'.jsonl')
            if key not in files: files[key]=path.open('w',encoding='utf-8')
            emit(files[key],{'id':r['id'],'text':r['text'],'tokens':r['tokens'],'lane':r['lane'],'split':d['split'],'group_id':d['group_id']}); counts[key]+=r['tokens']
    finally:
        for f in files.values(): f.close()
    dump(out/'release.json',{'status':'private_human_approved','input_manifest_sha256':file_sha(review/'manifest.json'),'audit_sha256':file_sha(audit_dir/'audit.json'),'decisions_sha256':file_sha(decisions),'tokenizer_sha256':m['tokenizer_sha256'],'source_revision':m.get('source_revision'),'counts':dict(total),'tokens_by_lane_split':dict(counts),'shards':[{'file':p.name,'bytes':p.stat().st_size,'sha256':file_sha(p)} for p in sorted(out.glob('*.jsonl'))]})
    return dict(total)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('inventory'); i.add_argument('source',type=P); i.add_argument('out',type=P)
    a=sub.add_parser('audit'); a.add_argument('review',type=P); a.add_argument('out',type=P); a.add_argument('references',nargs='+',type=P)
    r=sub.add_parser('admit'); r.add_argument('review',type=P); r.add_argument('audit_dir',type=P); r.add_argument('decisions',type=P); r.add_argument('out',type=P)
    args=vars(p.parse_args()); cmd=args.pop('cmd'); print(json.dumps({'inventory':inventory,'audit':audit,'admit':admit}[cmd](**args),indent=2))
if __name__=='__main__': main()
