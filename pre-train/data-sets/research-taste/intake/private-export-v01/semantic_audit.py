#!/usr/bin/env python3
"""Bounded local similarity audit. Review hints only; no automatic pruning."""
import argparse, collections, json, re
import numpy as np
from prune import P, digest, normal, file_sha
from review_gate import safe_dir, dump, jsonl, emit, verified_candidates

NUM = re.compile(r'(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:%|e[+-]?\d+)?', re.I)

def segments(text, width=80, stride=60):
    """Offsets are word offsets in whitespace-split original text."""
    w=text.split()
    if not w: raise ValueError('empty input')
    for start in range(0,len(w),stride):
        end=min(start+width,len(w))
        yield start,end,' '.join(w[start:end])
        if end==len(w): break

def numbers(t):
    return tuple(sorted(NUM.findall(t)))

class LexicalEncoder:
    kind='lexical_baseline'
    identity={'kind':kind,'implementation':'sklearn HashingVectorizer char_wb 3-5','dimensions':4096}
    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        import sklearn
        self.v=HashingVectorizer(analyzer='char_wb',ngram_range=(3,5),n_features=4096,alternate_sign=False,norm='l2',dtype=np.float32)
        self.identity={**self.identity,'sklearn_version':sklearn.__version__}
    def encode(self, texts): return self.v.transform(texts).toarray()

class LocalEncoder:
    kind='local_sentence_transformer'
    def __init__(self,path):
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
        if not path.is_dir(): raise ValueError('model must be a local directory')
        files=sorted(p for p in path.rglob('*') if p.is_file())
        if not files: raise ValueError('empty model directory')
        self.identity={'kind':self.kind,'files':[{'path':p.relative_to(path).as_posix(),'sha256':file_sha(p)} for p in files], 'sentence_transformers_version':sentence_transformers.__version__}
        self.model=SentenceTransformer(str(path.resolve()),device='cpu',local_files_only=True,trust_remote_code=False)
        self.identity['max_seq_length']=self.model.max_seq_length
    def encode(self,texts):
        for t in texts:
            if len(self.model.tokenizer(t,add_special_tokens=True,truncation=False)['input_ids'])>self.model.max_seq_length:
                raise ValueError('segment exceeds encoder context: reduce width')
        return self.model.encode(texts,show_progress_bar=False,convert_to_numpy=True,normalize_embeddings=True)

def fit_segments(text, width, stride, encoder):
    tok = getattr(getattr(encoder, 'model', None), 'tokenizer', None)
    max_len = getattr(getattr(encoder, 'model', None), 'max_seq_length', None)
    for a, b, s in segments(text, width, stride):
        if tok is None or max_len is None:
            yield a, b, s
            continue
        ids = tok(s, add_special_tokens=True, truncation=False)['input_ids']
        if len(ids) <= max_len:
            yield a, b, s
            continue
        # Split dense math/URL/JSON segments by word/char so each sub-chunk fits <= max_len tokens.
        ws = s.split()
        cur = []
        for w in ws:
            cand = (' '.join(cur + [w])) if cur else w
            if len(tok(cand, add_special_tokens=True, truncation=False)['input_ids']) <= max_len:
                cur.append(w)
            else:
                if cur:
                    yield a, b, ' '.join(cur)
                    cur = []
                if len(tok(w, add_special_tokens=True, truncation=False)['input_ids']) <= max_len:
                    cur = [w]
                else:
                    # Single unspaced token > max_len: split by character slices.
                    step = max(32, len(w) // ((len(tok(w, add_special_tokens=True, truncation=False)['input_ids']) // max_len) + 2))
                    for k in range(0, len(w), step):
                        sub = w[k:k+step]
                        while len(tok(sub, add_special_tokens=True, truncation=False)['input_ids']) > max_len and len(sub) > 1:
                            sub = sub[:len(sub)//2]
                        if sub:
                            yield a, b, sub
        if cur:
            yield a, b, ' '.join(cur)

def audit(review,out,references,encoder,threshold=.90,width=80,stride=60,max_segments=100000,max_pairs=50000000,batch=128,block=512):
    if not references or not 0<threshold<=1 or not 0<stride<=width or min(max_segments,max_pairs,batch,block)<1:
        raise ValueError('invalid audit configuration')
    # Plan input before creating any receipt. Source text stays in private memory/files.
    meta=[]; chunks=[]; ref_receipts=[]
    def add(text,id,kind):
        for a,b,s in fit_segments(text,width,stride,encoder):
            if len(chunks)>=max_segments: raise ValueError('segment budget exceeded; no complete audit')
            meta.append((id,kind,a,b,numbers(s))); chunks.append(s)
    for p in references:
        sha=file_sha(p); n=0
        for r in jsonl(p):
            t=r.get('text')
            if not isinstance(t,str) or not t.strip(): raise ValueError('reference needs text')
            add(t,digest(normal(t)),'reference'); n+=1
        if not n or file_sha(p)!=sha: raise ValueError('empty or changed reference')
        ref_receipts.append({'sha256':sha,'rows':n})
    ref_n=len(chunks); ids=[]; manifest_sha=file_sha(review/'manifest.json')
    for r in verified_candidates(review):
        ids.append(r['id']); add(r['text'],r['id'],'candidate')
    if file_sha(review/'manifest.json')!=manifest_sha: raise ValueError('candidate manifest changed')
    candidate_n=len(chunks)-ref_n
    pairs=candidate_n*len(chunks)
    if pairs>max_pairs: raise ValueError('pair budget exceeded; use larger budget or indexed search with a separate coverage audit')
    out=safe_dir(out); vectors=None; hits={}; counts=collections.Counter()
    if chunks:
        for i in range(0,len(chunks),batch):
            v=np.asarray(encoder.encode(chunks[i:i+batch]),dtype=np.float32)
            if v.ndim!=2 or len(v)!=min(batch,len(chunks)-i) or not np.isfinite(v).all(): raise ValueError('invalid encoder output')
            norms=np.linalg.norm(v,axis=1)
            if np.any(norms<=0): raise ValueError('zero embedding')
            if vectors is None: vectors=np.memmap(out/'vectors.f32',dtype=np.float32,mode='w+',shape=(len(chunks),v.shape[1]))
            if v.shape[1]!=vectors.shape[1]: raise ValueError('encoder dimension changed')
            vectors[i:i+len(v)]=v/norms[:,None]
        vectors.flush()
        for i in range(ref_n,len(chunks),block):
            ie=min(i+block,len(chunks)); a=np.asarray(vectors[i:ie])
            for j in range(0,len(chunks),block):
                je=min(j+block,len(chunks)); sims=a@np.asarray(vectors[j:je]).T
                for x,y in zip(*np.nonzero(sims>=threshold)):
                    u=i+int(x); v=j+int(y); m=meta[u]; n=meta[v]
                    # Same candidate's own windows are not cross-document matches.
                    if n[1]=='candidate' and m[0]==n[0]: continue
                    k=(m[0],n[1],n[0]); score=float(sims[x,y]); old=hits.get(k)
                    conflict=m[4]!=n[4] and bool(m[4] or n[4])
                    row={'other_id':n[0],'kind':n[1],'score':round(score,6),'candidate_words':[m[2],m[3]],'other_words':[n[2],n[3]],'numeric_difference':bool(conflict)}
                    if old is None or score>old[0]:
                        if old and old[1]['numeric_difference']:
                            row['numeric_difference']=True
                            row['numeric_difference_example']=old[1]['numeric_difference_example']
                        hits[k]=(score,row)
                    if conflict:
                        hit=hits[k][1]
                        hit['numeric_difference']=True
                        hit.setdefault('numeric_difference_example', {'candidate_words':[m[2],m[3]],'other_words':[n[2],n[3]]})
    by=collections.defaultdict(list)
    for (id,_,_),(_,hit) in hits.items(): by[id].append(hit)
    with (out/'semantic_queue.jsonl').open('w',encoding='utf-8') as f:
        for id in ids:
            rows=sorted(by[id],key=lambda x:(-x['score'],x['kind'],x['other_id']))
            counts['matched_candidates']+=bool(rows); counts['matched_documents']+=len(rows)
            counts['numeric_difference_pairs']+=sum(r['numeric_difference'] for r in rows)
            emit(f,{'id':id,'matches':rows,'decision':'pending'})
    if vectors is not None:
        if getattr(vectors,'_mmap',None) is not None: vectors._mmap.close()
        del vectors
        (out/'vectors.f32').unlink()
    receipt={'status':'private_similarity_review','complete':True,'candidate_manifest_sha256':manifest_sha,'queue_sha256':file_sha(out/'semantic_queue.jsonl'),'references':ref_receipts,'encoder':encoder.identity,'config':{'threshold':threshold,'width':width,'stride':stride,'max_pairs':max_pairs,'max_segments':max_segments},'counts':{'candidates':len(ids),'reference_segments':ref_n,'candidate_segments':candidate_n,'pair_budget_used':pairs,**counts},'coverage':'caller_supplied_reference_files_only'}
    dump(out/'semantic_receipt.json',receipt)
    return receipt['counts']

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('review',type=P); p.add_argument('out',type=P); p.add_argument('references',nargs='+',type=P)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--model-dir',type=P); g.add_argument('--lexical-baseline',action='store_true')
    p.add_argument('--threshold',type=float,default=.90); p.add_argument('--width',type=int,default=80); p.add_argument('--stride',type=int,default=60); p.add_argument('--max-segments',type=int,default=100000); p.add_argument('--max-pairs',type=int,default=50000000)
    a=p.parse_args(); enc=LocalEncoder(a.model_dir) if a.model_dir else LexicalEncoder()
    print(json.dumps(audit(a.review,a.out,a.references,enc,a.threshold,a.width,a.stride,a.max_segments,a.max_pairs),indent=2))
if __name__=='__main__': main()
