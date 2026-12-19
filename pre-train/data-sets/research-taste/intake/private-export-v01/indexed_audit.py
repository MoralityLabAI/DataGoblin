#!/usr/bin/env python3
"""Disk-backed LSH triage with exact cosine reranking and sampled exhaustive recall.

This receipt is deliberately ineligible for strict training admission.
"""
import argparse, collections, hashlib, json, sqlite3, time
import numpy as np
from prune import P, digest, normal, file_sha
from review_gate import safe_dir, dump, jsonl, emit, verified_candidates
from semantic_audit import segments, numbers, LexicalEncoder, LocalEncoder

class VectorIndex:
    def __init__(self, out, tables=12, bits=12, seed=20261201, probe=1):
        if not 1<=tables<=64 or not 1<=bits<=24 or probe not in (0,1): raise ValueError('invalid LSH configuration')
        self.out=out; self.tables=tables; self.bits=bits; self.seed=seed; self.probe=probe
        self.db=sqlite3.connect(out/'index.sqlite')
        self.db.executescript('CREATE TABLE meta(i INTEGER PRIMARY KEY,doc TEXT,kind TEXT,a INTEGER,b INTEGER,num TEXT); CREATE TABLE buckets(t INTEGER,k INTEGER,i INTEGER,PRIMARY KEY(t,k,i)) WITHOUT ROWID;')
        self.f=(out/'vectors.f32').open('wb'); self.n=0; self.dim=None; self.v=None
    def keys(self,v):
        # Unsigned <= 24-bit bucket keys fit SQLite INTEGER.
        signs=(v@self.planes.T)>=0
        return (signs.reshape(len(v),self.tables,self.bits)* (1<<np.arange(self.bits,dtype=np.int64))).sum(axis=2)
    def append(self, enc, rows):
        v=np.asarray(enc.encode([r[-1] for r in rows]),dtype=np.float32)
        if v.ndim!=2 or len(v)!=len(rows) or not np.isfinite(v).all(): raise ValueError('invalid encoder output')
        norm=np.linalg.norm(v,axis=1)
        if np.any(norm<=0): raise ValueError('zero embedding')
        v=v/norm[:,None]
        if self.dim is None:
            self.dim=v.shape[1]; self.planes=np.random.default_rng(self.seed).standard_normal((self.tables*self.bits,self.dim),dtype=np.float32)
        if v.shape[1]!=self.dim: raise ValueError('encoder dimension changed')
        keys=self.keys(v); v.tofile(self.f)
        self.db.executemany('INSERT INTO meta VALUES(?,?,?,?,?,?)',((self.n+j,*r[:-1]) for j,r in enumerate(rows)))
        self.db.executemany('INSERT INTO buckets VALUES(?,?,?)',((t,int(k),self.n+j) for j,row in enumerate(keys) for t,k in enumerate(row)))
        self.n+=len(rows)
    def finish(self):
        self.f.close(); self.db.commit()
        if not self.n: raise ValueError('empty index')
        self.v=np.memmap(self.out/'vectors.f32',mode='r',dtype=np.float32,shape=(self.n,self.dim))
    def meta(self,i): return self.db.execute('SELECT doc,kind,a,b,num FROM meta WHERE i=?',(i,)).fetchone()
    def neighbors(self,i,cap):
        keys=self.keys(np.asarray(self.v[i:i+1]))[0]; ids=set()
        for t,k in enumerate(keys):
            k=int(k); probes=[k]+([k^(1<<b) for b in range(self.bits)] if self.probe else [])
            for q in probes:
                for (j,) in self.db.execute('SELECT i FROM buckets WHERE t=? AND k=?',(t,q)):
                    ids.add(j)
                    if len(ids)>cap: raise ValueError('LSH neighbor cap exceeded; increase bits/cap, no complete receipt')
        return sorted(ids)
    def eligible(self,i,j):
        a=self.meta(i); b=self.meta(j)
        return not (b[1]=='candidate' and a[0]==b[0])
    def indexed(self,i,threshold,cap,block):
        ids=self.neighbors(i,cap); out={}; q=self.v[i]
        for start in range(0,len(ids),block):
            block_ids=ids[start:start+block]; scores=self.v[block_ids]@q
            for j,s in zip(block_ids,scores):
                if s>=threshold and self.eligible(i,j): out[j]=float(s)
        return out,len(ids)
    def exact(self,i,threshold,block):
        q=self.v[i]; out={}
        for start in range(0,self.n,block):
            scores=self.v[start:min(start+block,self.n)]@q
            for k in np.flatnonzero(scores>=threshold):
                j=start+int(k)
                if self.eligible(i,j): out[j]=float(scores[k])
        return out
    def close(self):
        if not self.f.closed: self.f.close()
        if self.v is not None and getattr(self.v,'_mmap',None) is not None: self.v._mmap.close()
        self.v=None; self.db.close()

def audit(review,out,references,encoder,threshold=.90,width=80,stride=60,tables=12,bits=12,seed=20261201,probe=1,neighbor_cap=20000,sample=128,max_segments=2000000,batch=128,block=2048):
    if not references or not 0<threshold<=1 or not 0<stride<=width or min(neighbor_cap,sample,max_segments,batch,block)<1: raise ValueError('invalid audit configuration')
    out=safe_dir(out); idx=VectorIndex(out,tables,bits,seed,probe); buf=[]; receipts=[]; manifest_sha=file_sha(review/'manifest.json'); started=time.monotonic()
    def add(text,id,kind):
        for a,b,s in segments(text,width,stride):
            if idx.n+len(buf)>=max_segments: raise ValueError('segment budget exceeded')
            # Hash numerical signatures; no numeric strings in the index metadata.
            buf.append((id,kind,a,b,digest(json.dumps(numbers(s))),s))
            if len(buf)>=batch: idx.append(encoder,buf); buf.clear()
    def flush():
        if buf: idx.append(encoder,buf); buf.clear()
    try:
        for p in references:
            sha=file_sha(p); rows=0
            for r in jsonl(p):
                t=r.get('text')
                if not isinstance(t,str) or not t.strip(): raise ValueError('reference needs text')
                add(t,digest(normal(t)),'reference'); rows+=1
            if not rows or file_sha(p)!=sha: raise ValueError('empty or changed reference')
            receipts.append({'sha256':sha,'rows':rows})
        flush(); ref_n=idx.n; ids=[]
        for r in verified_candidates(review): ids.append(r['id']); add(r['text'],r['id'],'candidate')
        flush(); idx.finish()
        if file_sha(review/'manifest.json')!=manifest_sha: raise ValueError('candidate manifest changed')
        rng=np.random.default_rng(seed+1); qn=idx.n-ref_n
        chosen=set(map(int,rng.choice(qn,size=min(sample,qn),replace=False)+ref_n)) if qn else set()
        stats=collections.Counter(); hits={}; last=None
        def emit_doc(f,doc):
            if doc is None: return
            rows=sorted(hits.values(),key=lambda r:(-r['score'],r['kind'],r['other_id']))
            emit(f,{'id':doc,'matches':rows,'decision':'pending'}); stats['candidate_rows']+=1; stats['matched_documents']+=len(rows); hits.clear()
        with (out/'indexed_queue.jsonl').open('w',encoding='utf-8') as f:
            for i in range(ref_n,idx.n):
                a=idx.meta(i)
                if a[0]!=last: emit_doc(f,last); last=a[0]
                approx,n=idx.indexed(i,threshold,neighbor_cap,block); stats['reranked_pairs']+=n
                if i in chosen:
                    exact=idx.exact(i,threshold,block); stats['sample_queries']+=1; stats['exact_threshold_pairs']+=len(exact); stats['retrieved_threshold_pairs']+=len(exact.keys() & approx.keys()); stats['sample_queries_with_miss']+=bool(exact.keys()-approx.keys())
                    # Include missed exact hits from the sampled queries in the triage queue.
                    approx.update(exact)
                for j,s in approx.items():
                    b=idx.meta(j); key=(b[1],b[0]); conflict=a[4]!=b[4]; old=hits.get(key)
                    if old is None or s>old['score']:
                        row={'other_id':b[0],'kind':b[1],'score':s,'candidate_words':[a[2],a[3]],'other_words':[b[2],b[3]],'numeric_difference':conflict or bool(old and old['numeric_difference'])}
                        hits[key]=row
                    elif conflict: old['numeric_difference']=True
            emit_doc(f,last)
        if stats['candidate_rows']!=len(ids): raise ValueError('candidate queue coverage mismatch')
        if file_sha(review/'manifest.json')!=manifest_sha: raise ValueError('manifest changed during search')
        recall=stats['retrieved_threshold_pairs']/stats['exact_threshold_pairs'] if stats['exact_threshold_pairs'] else None
        receipt={'status':'private_indexed_triage_only','complete':True,'admission_eligible':False,'candidate_manifest_sha256':manifest_sha,'queue_sha256':file_sha(out/'indexed_queue.jsonl'),'references':receipts,'encoder':encoder.identity,'config':{'threshold':threshold,'width':width,'stride':stride,'tables':tables,'bits':bits,'seed':seed,'probe':probe,'neighbor_cap':neighbor_cap,'sample':sample,'max_segments':max_segments},'counts':{'reference_segments':ref_n,'candidate_segments':qn,'all_pairs':qn*idx.n,'sample_exact_comparisons':len(chosen)*idx.n,**stats},'sampled_pair_recall':recall,'elapsed_seconds':round(time.monotonic()-started,3),'coverage':'approximate search; sampled exact recall is descriptive, not a global guarantee'}
        dump(out/'indexed_receipt.json',receipt); return receipt
    finally: idx.close()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('review',type=P); p.add_argument('out',type=P); p.add_argument('references',nargs='+',type=P)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--model-dir',type=P); g.add_argument('--lexical-baseline',action='store_true')
    for name,default in [('tables',12),('bits',12),('probe',1),('neighbor-cap',20000),('sample',128),('max-segments',2000000),('width',80),('stride',60)]: p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--threshold',type=float,default=.90); a=vars(p.parse_args()); model=a.pop('model_dir'); a.pop('lexical_baseline'); a['encoder']=LocalEncoder(model) if model else LexicalEncoder()
    print(json.dumps(audit(**a),indent=2))
if __name__=='__main__': main()
