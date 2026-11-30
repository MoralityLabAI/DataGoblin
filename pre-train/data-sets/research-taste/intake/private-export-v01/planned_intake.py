#!/usr/bin/env python3
"""Inventory-bound, resumable PRIVATE candidate intake; never uploads or admits."""
import argparse, collections, contextlib, gzip, io, json, os, shutil, sqlite3, tempfile, zipfile, zlib
from prune import P, candidate, Dedup, file_sha
from stream_records import records, DEFAULT_MAX_CHARS
from review_gate import safe_dir, dump, verified_candidates

VERSION = 'planned-intake-v05'
SUPPORTED = ('.json', '.jsonl', '.json.gz', '.jsonl.gz', '.parquet')

def supported(name): return name.lower().endswith(SUPPORTED)
def outside(source, out):
    s, o = source.resolve(), out.resolve()
    if o == s or (s.is_dir() and s in o.parents): raise ValueError('output inside source')
    if any((p/'.git').exists() for p in (o,*o.parents)): raise ValueError('private output inside Git')
    return o

def scan(source):
    if not source.exists(): raise ValueError('missing source')
    files = [source] if source.is_file() else sorted(p for p in source.rglob('*') if p.is_file())
    if not files: raise ValueError('empty source')
    inventory=[]; entries=[]
    for p in files:
        path=p.name if source.is_file() else p.relative_to(source).as_posix()
        inventory.append({'path':path,'bytes':p.stat().st_size,'sha256':file_sha(p)})
        if p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                members=[m for m in z.infolist() if not m.is_dir()]
                if len({m.filename for m in members})!=len(members): raise ValueError('ambiguous duplicate ZIP names')
                for m in sorted(members,key=lambda x:x.filename):
                    entries.append({'path':path,'member':m.filename,'bytes':m.file_size,'crc32':m.CRC,'supported':supported(m.filename)})
        else: entries.append({'path':path,'member':None,'bytes':p.stat().st_size,'supported':supported(path)})
    if not entries: raise ValueError('no source entries')
    return inventory, entries

def plan(source,out,revision=None):
    out=outside(source,out); inventory, entries=scan(source)
    for e in entries: e.update(decision='pending',reason='',suggestion='inspect_for_conversations' if e['supported'] else 'inspect_or_exclude')
    out=safe_dir(out)
    dump(out/'plan.json',{'version':VERSION,'source_revision':revision,'inventory':inventory,'entries':entries})
    return {'files':len(inventory),'entries':len(entries),'supported':sum(e['supported'] for e in entries)}

def validate(source,plan_path):
    sha=file_sha(plan_path); p=json.loads(plan_path.read_text()); inv, entries=scan(source)
    if p.get('version')!=VERSION or p.get('inventory')!=inv: raise ValueError('source inventory changed')
    actual=p.get('entries',[])
    if len(actual)!=len(entries): raise ValueError('unaccounted source entries')
    for a,e in zip(actual,entries):
        if {k:a.get(k) for k in e}!=e: raise ValueError('entry inventory changed')
        if a.get('decision') not in ('include','exclude') or not isinstance(a.get('reason'),str) or not a['reason'].strip(): raise ValueError('every entry requires disposition and reason')
        if a['decision']=='include' and not e['supported']: raise ValueError('unsupported included format')
    if not any(a['decision']=='include' for a in actual): raise ValueError('no included source')
    if file_sha(plan_path)!=sha: raise ValueError('plan changed')
    return p,sha

@contextlib.contextmanager
def open_entry(source,e):
    p=source if source.is_file() else source/e['path']; name=e['member'] or e['path']
    with contextlib.ExitStack() as stack:
        if e['member'] is not None:
            z=stack.enter_context(zipfile.ZipFile(p)); f=stack.enter_context(z.open(e['member']))
        else: f=stack.enter_context(p.open('rb'))
        if name.lower().endswith('.gz'):
            f=stack.enter_context(gzip.GzipFile(fileobj=f)); name=name[:-3]
        yield f,name.lower()

def read_entry(source,e,max_chars=DEFAULT_MAX_CHARS):
    with open_entry(source,e) as (f,name):
        if name.endswith('.parquet'):
            import pyarrow.parquet as pq
            # ParquetFile requires seekable file objects; ZIP may be slow, but remains local.
            for batch in pq.ParquetFile(f).iter_batches(batch_size=128): yield from batch.to_pylist()
        else: yield from records(f,name,max_chars=max_chars)

def connect(out,binding):
    db=sqlite3.connect(out/'state.sqlite'); db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=FULL')
    db.executescript('CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS progress(entry INTEGER PRIMARY KEY,n INTEGER NOT NULL,done INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS counts(entry INTEGER,reason TEXT,n INTEGER,PRIMARY KEY(entry,reason)); CREATE TABLE IF NOT EXISTS payload(seq INTEGER PRIMARY KEY,id TEXT UNIQUE,entry INTEGER,ordinal INTEGER,lane TEXT,tokens INTEGER,nbytes INTEGER,row TEXT); CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY,h TEXT,n INTEGER); CREATE TABLE IF NOT EXISTS bands(b INTEGER,k INTEGER,id TEXT); CREATE INDEX IF NOT EXISTS lookup ON bands(b,k);')
    b=json.dumps(binding,sort_keys=True); old=db.execute("SELECT v FROM meta WHERE k='binding'").fetchone()
    if old and old[0]!=b: db.close(); raise ValueError('resume binding mismatch; use a new workspace')
    if not old: db.execute("INSERT INTO meta VALUES('binding',?)",(b,)); db.commit()
    return db

def materialize(db,out,p,plan_sha,token_sha,shard_bytes,codec):
    target=out/'review'; tmp=P(tempfile.mkdtemp(prefix='.review-build-',dir=out)); handles={}; shards=[]; ix=collections.Counter(); lanes=collections.Counter(); total=collections.Counter(); ledger=[]
    try:
        for entry,reason,n in db.execute('SELECT entry,reason,n FROM counts ORDER BY entry,reason'): total[reason]+=n
        for i,e in enumerate(p['entries']):
            row=db.execute('SELECT n,done FROM progress WHERE entry=?',(i,)).fetchone()
            if e['decision']=='include' and (row is None or not row[1]): raise ValueError('incomplete source member')
            ledger.append({'entry':i,'decision':e['decision'],'rows':row[0] if row else 0,'counts':dict(db.execute('SELECT reason,n FROM counts WHERE entry=?',(i,)))})
        total['conversations_seen']=sum(x['rows'] for x in ledger); total['source_members']=sum(x['decision']=='include' for x in ledger)
        if total['conversations_seen']!=sum(sum(x['counts'].values()) for x in ledger): raise ValueError('unreconciled row counts')
        token_count=0
        for lane,tokens,nbytes,row in db.execute('SELECT lane,tokens,nbytes,row FROM payload ORDER BY seq'):
            data=(zlib.decompress(row) if codec=='zlib' else row.encode('utf-8'))+b'\n'
            if lane not in handles or (handles[lane].tell() and handles[lane].tell()+len(data)>shard_bytes):
                if lane in handles: handles[lane].close()
                ix[lane]+=1; path=tmp/f'{lane}-{ix[lane]:05d}.jsonl'; handles[lane]=path.open('wb'); shards.append(path)
            handles[lane].write(data); lanes[lane]+=1; total['candidate_utf8_bytes']+=nbytes; token_count+=tokens or 0
        for f in handles.values(): f.close()
        if sum(lanes.values())!=total['candidate']: raise ValueError('candidate count mismatch')
        dump(tmp/'source_coverage.json',{'status':'private_review_only','plan_sha256':plan_sha,'entries':ledger})
        manifest={'schema_version':1,'status':'private_review_only','source_revision':p.get('source_revision'),'source_plan_sha256':plan_sha,'source_coverage_sha256':file_sha(tmp/'source_coverage.json'),'counts':dict(total),'lanes':dict(lanes),'tokenizer_sha256':token_sha,'candidate_tokens':token_count if token_sha else None,'admitted_tokens':0,'complete':bool(total['conversations_seen'] and not total['schema_error']),'shards':[{'file':s.name,'bytes':s.stat().st_size,'sha256':file_sha(s)} for s in shards]}
        dump(tmp/'manifest.json',manifest); sum(1 for _ in verified_candidates(tmp))
        if target.exists(): raise ValueError('review already exists; verify existing result')
        tmp.rename(target); return manifest
    finally:
        for f in handles.values(): f.close()
        if tmp.exists(): shutil.rmtree(tmp)

def run(source,plan_path,out,tokenizer=None,shard_bytes=64*1024*1024,batch_size=64,interrupt_after=None,codec='zlib',max_chars=DEFAULT_MAX_CHARS):
    if batch_size<1 or shard_bytes<1024 or max_chars<1 or codec not in ('zlib','plain'): raise ValueError('invalid intake configuration')
    out=outside(source,out); p,sha=validate(source,plan_path); os.umask(0o077)
    if not out.exists(): out=safe_dir(out)
    if not out.is_dir(): raise ValueError('workspace must be a directory')
    token_sha=file_sha(tokenizer) if tokenizer else None; tok=None
    if tokenizer:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(tokenizer))
    binding={'version':VERSION,'plan_sha256':sha,'tokenizer_sha256':token_sha,'shard_bytes':shard_bytes,'codec':codec,'max_record_chars':max_chars,'reader':'bounded-v06'}
    # Crash leaves a lock; remove only after checking the original process is dead.
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as f: f.write(str(os.getpid())+'\n')
    db=None
    try:
        db=connect(out,binding); d=Dedup.__new__(Dedup); d.db=db
        if (out/'review').exists():
            review=out/'review'; m=json.loads((review/'manifest.json').read_text())
            if m.get('source_plan_sha256')!=sha or m.get('tokenizer_sha256')!=token_sha or m.get('source_coverage_sha256')!=file_sha(review/'source_coverage.json'): raise ValueError('completed review binding mismatch')
            sum(1 for _ in verified_candidates(review)); return m
        committed=0
        for i,e in enumerate(p['entries']):
            if e['decision']!='include': continue
            prior=db.execute('SELECT n,done FROM progress WHERE entry=?',(i,)).fetchone(); offset=prior[0] if prior else 0
            if prior and prior[1]: continue
            n=0; pending=0
            for n,c in enumerate(read_entry(source,e,max_chars),1):
                if n<=offset: continue
                try: r,reason=candidate(c)
                except (ValueError,TypeError,AttributeError,KeyError): r,reason=None,'schema_error'
                if r is not None:
                    dup=d.check(r)
                    if dup: reason=dup
                    else:
                        r['tokens']=len(tok.encode(r['text'],add_special_tokens=False).ids) if tok else None
                        r['source_entry']=i; r['source_ordinal']=n
                        encoded=json.dumps(r,ensure_ascii=False,separators=(',',':'))
                        stored=zlib.compress(encoded.encode('utf-8'),level=3) if codec=='zlib' else encoded
                        db.execute('INSERT INTO payload(id,entry,ordinal,lane,tokens,nbytes,row) VALUES(?,?,?,?,?,?,?)',(r['id'],i,n,r['lane'],r['tokens'],len(r['text'].encode()),stored))
                db.execute('INSERT INTO counts VALUES(?,?,1) ON CONFLICT(entry,reason) DO UPDATE SET n=n+1',(i,reason))
                pending+=1
                if pending>=batch_size:
                    db.execute('INSERT OR REPLACE INTO progress VALUES(?,?,0)',(i,n)); db.commit(); committed+=pending; pending=0
                    if interrupt_after is not None and committed>=interrupt_after: raise InterruptedError('synthetic interruption after durable commit')
            if n<offset: raise ValueError('source shortened after checkpoint')
            db.execute('INSERT OR REPLACE INTO progress VALUES(?,?,1)',(i,n)); db.commit()
        # Full content re-verification before publication of a review manifest.
        _,after=validate(source,plan_path)
        if sha!=after or (tokenizer and file_sha(tokenizer)!=token_sha): raise ValueError('source or tokenizer changed during intake')
        return materialize(db,out,p,sha,token_sha,shard_bytes,codec)
    finally:
        if db is not None: db.close()
        (out/'RUN.lock').unlink()

def main():
    a=argparse.ArgumentParser(description=__doc__); sub=a.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('plan'); p.add_argument('source',type=P); p.add_argument('out',type=P); p.add_argument('--revision')
    r=sub.add_parser('run'); r.add_argument('source',type=P); r.add_argument('plan_path',type=P); r.add_argument('out',type=P); r.add_argument('--tokenizer-json',dest='tokenizer',type=P); r.add_argument('--batch-size',type=int,default=64); r.add_argument('--shard-bytes',type=int,default=64*1024*1024)
    r.add_argument('--codec',choices=('zlib','plain'),default='zlib'); r.add_argument('--max-chars',type=int,default=DEFAULT_MAX_CHARS)
    args=vars(a.parse_args()); cmd=args.pop('cmd'); result={'plan':plan,'run':run}[cmd](**args)
    print(json.dumps(result if cmd=='plan' else {k:result[k] for k in ('status','counts','candidate_tokens','admitted_tokens','complete')},indent=2)); return 0 if cmd=='plan' or result['complete'] else 2
if __name__=='__main__': raise SystemExit(main())
