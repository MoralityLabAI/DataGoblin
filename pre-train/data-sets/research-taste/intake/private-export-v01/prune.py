#!/usr/bin/env python3
"""Private, review-only ChatGPT export intake. Never uploads data."""
import argparse, collections, gzip, hashlib, json, os, pathlib, re, sqlite3, unicodedata, zipfile

P = pathlib.Path
RULES = {
    'credential': r'(?i)\b(?:sk-[a-z0-9_-]{16,}|hf_[a-z0-9]{16,}|gh[pousr]_[a-z0-9_]{16,}|AKIA[A-Z0-9]{16}|xox[baprs]-[a-z0-9-]{12,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?i:password|api[_ -]?key|seed phrase|mnemonic|access[_ -]?token|authorization)\s*[:=]\s*\S+',
    'contact': r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\w)\+\d[\d ().-]{8,}\d|\b\d{3}[-.]\d{3}[-.]\d{4}\b',
    'personal_path': r'(?i)(?:[a-z]:[\\/]users[\\/]|/home/|/Users/|file://|app\.notion\.com/|drive\.google\.com/|docs\.google\.com/)',
    'personal_or_confidential': r'(?i)\b(?:my (?:address|passport|phone number|medical record|diagnosis|bank account|credit card|private key|password|home address|salary|tax return|spouse|girlfriend|boyfriend|child)|confidential|under nda|internal only|do not share|private repository|private repo|client secrets|system prompt|model set context|user knowledge memories)\b',
    'payment_or_id': r'(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)|(?<!\d)(?:\d[ -]?){13,19}(?!\d)',
}
RX = {k: re.compile(v) for k,v in RULES.items()}
TECH = re.compile(r'\b(?:research|hypothesis|experiment|benchmark|ablation|baseline|counterexample|theorem|proof|lemma|model|training|gradient|tokenizer|transformer|mechanistic|inference|dataset|evaluation|verifier|gym|simulation|algorithm|complexity|cryptograph\w*|quantum|statistical|calibration|replication|architecture|reward|policy|convergence|test(?:ing)?|game|design|solver|measurement|reproducib\w*)\b',re.I)
TASTE = re.compile(r'\b(?:ablation|baseline|counterexample|confound\w*|falsif\w*|hypothesis|held.out|failure mode|negative result|control group|reproducib\w*|uncertainty|calibration|repair|trade.off|sanity check|verification)\b',re.I)
FENCE = re.compile(r'```[^\n]*\n[\s\S]*?(?:```|\Z)|~~~[^\n]*\n[\s\S]*?(?:~~~|\Z)')

def digest(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def file_sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def normal(s): return unicodedata.normalize('NFC',s).replace('\r\n','\n').replace('\r','\n')
def words(s): return re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold())

def active_messages(c):
    if isinstance(c.get('mapping'),dict):
        m=c['mapping']; cur=c.get('current_node'); visited=set(); chain=[]
        if not isinstance(cur,str) or cur not in m: raise ValueError('missing active node')
        while cur is not None:
            if cur in visited or cur not in m: raise ValueError('broken graph')
            visited.add(cur); node=m[cur]; chain.append(node.get('message')); cur=node.get('parent')
        return reversed(chain)
    if isinstance(c.get('messages'),list): return iter(c['messages'])
    raise ValueError('unknown conversation schema')

def candidate(c):
    turns=[]; skipped=0; code_removed=0; risks=set()
    for msg in active_messages(c):
        if not isinstance(msg,dict): continue
        author=msg.get('author') or {}; role=author.get('role') or msg.get('role')
        if role not in ('user','assistant'): continue
        md=msg.get('metadata') or {}
        if msg.get('channel') not in (None,'final') or msg.get('recipient') not in (None,'all') or md.get('is_visually_hidden_from_conversation') or md.get('is_hidden') or md.get('is_user_system_message') or md.get('attachments') or md.get('is_context_message'):
            skipped+=1; continue
        content=msg.get('content')
        if isinstance(content,dict) and content.get('content_type')=='text':
            parts=content.get('parts') or []
            if not isinstance(parts,list) or not all(isinstance(x,str) for x in parts): skipped+=1; continue
            content='\n'.join(parts)
        if not isinstance(content,str): skipped+=1; continue
        # Screen before deleting code so credentials in code also quarantine the conversation.
        content=unicodedata.normalize('NFC',content)
        screening=unicodedata.normalize('NFKC',content)
        risks.update(k for k,p in RX.items() if p.search(screening))
        content,n=FENCE.subn('[code omitted]',content); code_removed+=n
        content=content.strip()
        if not content: continue
        turns.append({'role':role,'content':content})
    if risks: return None,'privacy:'+','.join(sorted(risks))
    if not turns or not any(t['role']=='user' for t in turns) or not any(t['role']=='assistant' for t in turns): return None,'incomplete'
    text='\n\n'.join(t['role']+':\n'+t['content'] for t in turns)
    terms={x.casefold() for x in TECH.findall(text)}; taste={x.casefold() for x in TASTE.findall(text)}
    if len(words(text))<100 or len(terms)<3: return None,'low_research_signal'
    flags=['human_privacy_review','rights_review','claims_unverified','cross_corpus_dedup_pending']
    if skipped: flags.append('context_omitted')
    if code_removed: flags.append('code_omitted')
    if any(t['role']=='user' and len(words(t['content']))>400 for t in turns): flags.append('long_user_excerpt')
    lane='research-taste' if len(taste)>=2 else 'native-research'
    return {'id':digest(normal(text)), 'text':text, 'messages':turns,'lane':lane,'status':'private_review_only','flags':flags,'research_terms':len(terms),'taste_terms':len(taste)},'candidate'

def simhash(text):
    w=words(text); grams=set(zip(w,w[1:],w[2:])); acc=[0]*64
    for gram in grams:
        h=int.from_bytes(hashlib.blake2b(' '.join(gram).encode(),digest_size=8).digest(),'big')
        for i in range(64): acc[i]+=1 if h>>i&1 else -1
    return sum((x>0)<<i for i,x in enumerate(acc)),len(w)

class Dedup:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.executescript('CREATE TABLE docs(id TEXT PRIMARY KEY,h TEXT,n INTEGER); CREATE TABLE bands(b INTEGER,k INTEGER,id TEXT); CREATE INDEX lookup ON bands(b,k);')
    def check(self,r):
        key=r['id']
        if self.db.execute('SELECT 1 FROM docs WHERE id=?',(key,)).fetchone(): return 'exact_duplicate'
        h,n=simhash(r['text']); hits=set()
        for i in range(4):
            k=(h>>(16*i))&65535
            for old,oh,on in self.db.execute('SELECT d.id,d.h,d.n FROM bands b JOIN docs d ON d.id=b.id WHERE b.b=? AND b.k=?',(i,k)):
                if old not in hits and min(n,on)>=.9*max(n,on) and (h^int(oh,16)).bit_count()<=3:
                    if 'near_duplicate_review' not in r['flags']: r['flags'].append('near_duplicate_review')
                hits.add(old)
        self.db.execute('INSERT INTO docs VALUES(?,?,?)',(key,hex(h),n))
        self.db.executemany('INSERT INTO bands VALUES(?,?,?)',[(i,(h>>(16*i))&65535,key) for i in range(4)])
        return None

def records(f,name):
    if name.endswith('.jsonl'):
        for line in f:
            if line.strip(): yield json.loads(line)
    else:
        # Native exports are JSON arrays. Stream with ijson when available.
        try: import ijson
        except ImportError:
            data=f.read(64*1024*1024+1)
            if len(data)>64*1024*1024: raise RuntimeError('install ijson for large arrays')
            arr=json.loads(data)
            if not isinstance(arr,list): raise ValueError('expected array')
            yield from arr
        else:
            import io
            stream=io.BufferedReader(f) if not hasattr(f,'peek') else f
            if not stream.peek(4096).lstrip().startswith(b'['): raise ValueError('expected array')
            try: yield from ijson.items(stream,'item')
            except ijson.JSONError as e: raise ValueError('invalid JSON array') from e

def sources(path):
    if path.is_file(): paths=[path]
    else: paths=sorted(p for p in path.rglob('*') if p.is_file() and ('conversation' in p.name.lower() or p.suffix=='.zip'))
    for p in paths:
        if p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                for item in sorted(z.infolist(),key=lambda i:i.filename):
                    name=item.filename.lower()
                    if 'conversation' in P(name).name and name.endswith(('.json','.jsonl')):
                        with z.open(item) as f: yield f,name
        elif p.name.lower().endswith(('.json','.jsonl','.json.gz','.jsonl.gz')):
            if p.suffix=='.gz':
                with gzip.open(p,'rb') as f: yield f,p.name[:-3].lower()
            else:
                with p.open('rb') as f: yield f,p.name.lower()

def run(source,out,tokenizer=None,shard_bytes=64*1024*1024,revision=None):
    out=out.resolve()
    if any((p/'.git').exists() for p in (out,*out.parents)): raise ValueError('output must be outside Git worktrees')
    if not source.exists(): raise ValueError('source missing')
    os.umask(0o077); out.mkdir(parents=True,exist_ok=False,mode=0o700)
    db=Dedup(out/'dedup.sqlite'); counts=collections.Counter(); lanes=collections.Counter(); shards=[]; handles={}; index={}; token_sha=None; tok=None
    if tokenizer:
        from tokenizers import Tokenizer
        token_sha=hashlib.sha256(tokenizer.read_bytes()).hexdigest(); tok=Tokenizer.from_file(str(tokenizer))
    def write(r):
        lane=r['lane']; r['tokens']=len(tok.encode(r['text'],add_special_tokens=False).ids) if tok else None
        data=(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8')
        if lane not in handles or (handles[lane].tell() and handles[lane].tell()+len(data)>shard_bytes):
            if lane in handles: handles[lane].close()
            index[lane]=index.get(lane,0)+1; p=out/f'{lane}-{index[lane]:05d}.jsonl'; handles[lane]=p.open('wb'); shards.append(p)
        handles[lane].write(data); lanes[lane]+=1; counts['candidate_utf8_bytes']+=len(r['text'].encode()); counts['candidate_tokens']+=r['tokens'] or 0
    try:
        for f,name in sources(source):
            counts['source_members']+=1
            try:
                for c in records(f,name):
                    counts['conversations_seen']+=1
                    try: r,reason=candidate(c)
                    except (ValueError,TypeError,AttributeError,KeyError): counts['schema_error']+=1; continue
                    if r is None: counts[reason]+=1; continue
                    dup=db.check(r)
                    if dup: counts[dup]+=1; continue
                    write(r); counts['candidate']+=1
            except (ValueError,RuntimeError,TypeError,UnicodeError): counts['member_parse_error']+=1
    finally:
        for f in handles.values(): f.close()
        db.db.commit(); db.db.close()
    manifest={'schema_version':1,'status':'private_review_only','source_revision':revision,'counts':{k:v for k,v in counts.items() if k!='candidate_tokens' or tok is not None},'lanes':dict(lanes),'tokenizer_sha256':token_sha,'candidate_tokens':counts['candidate_tokens'] if tok else None,'admitted_tokens':0,'complete':bool(counts['source_members'] and counts['conversations_seen'] and not counts['member_parse_error'] and not counts['schema_error']),'shards':[{'file':p.name,'bytes':p.stat().st_size,'sha256':file_sha(p)} for p in shards]}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_mutually_exclusive_group(required=True); s.add_argument('--source',type=P); s.add_argument('--repo'); p.add_argument('--revision',default='main'); p.add_argument('--output',type=P,required=True); p.add_argument('--tokenizer-json',type=P); p.add_argument('--shard-bytes',type=int,default=64*1024*1024); a=p.parse_args(); revision=None
    if a.shard_bytes<1024: p.error('shard size must be at least 1024')
    if a.repo:
        from huggingface_hub import HfApi,snapshot_download
        info=HfApi().dataset_info(a.repo,revision=a.revision); revision=info.sha
        if not revision: p.error('could not pin source revision')
        a.source=P(snapshot_download(a.repo,repo_type='dataset',revision=revision,allow_patterns=['*conversation*.json','*conversation*.jsonl','*conversation*.json.gz','*conversation*.jsonl.gz','*.zip']))
    m=run(a.source,a.output,a.tokenizer_json,a.shard_bytes,revision); print(json.dumps({k:m[k] for k in ('status','counts','candidate_tokens','admitted_tokens','complete')},indent=2)); return 0 if m['complete'] else 2

if __name__=='__main__': raise SystemExit(main())
