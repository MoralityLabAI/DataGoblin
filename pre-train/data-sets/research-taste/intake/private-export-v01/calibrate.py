#!/usr/bin/env python3
"""Synthetic retrieval/continuation benchmark. Never report these as source results."""
import argparse, json, tempfile, time
import numpy as np
from indexed_audit import VectorIndex
from semantic_audit import LexicalEncoder, numbers
from prune import P

class Vectors:
    identity={'kind':'synthetic_vector_fixture'}
    def __init__(self,v): self.v=v
    def encode(self,texts): return self.v[[int(t) for t in texts]]

def normalize(v): return v/np.linalg.norm(v,axis=1,keepdims=True)

def vector_benchmark(nref=4096,nq=256,dim=96,seed=20261201):
    if not 4<=nq<=nref or dim<4: raise ValueError('invalid fixture size')
    rng=np.random.default_rng(seed); base=normalize(rng.standard_normal((nref,dim)).astype(np.float32)); sel=rng.choice(nref,nq,replace=False)
    targets=np.resize(np.array([.86,.91,.95,.99],dtype=np.float32),nq)
    noise=rng.standard_normal((nq,dim)).astype(np.float32); noise=normalize(noise-(noise*base[sel]).sum(axis=1,keepdims=True)*base[sel]); queries=targets[:,None]*base[sel]+np.sqrt(1-targets[:,None]**2)*noise
    vec=normalize(np.concatenate([base,queries])); enc=Vectors(vec); rows=[(str(i),'reference' if i<nref else 'candidate',0,80,'none',str(i)) for i in range(len(vec))]; result=[]
    for tables,bits,probe in [(4,16,0),(12,12,1),(20,10,1)]:
        with tempfile.TemporaryDirectory() as d:
            idx=VectorIndex(P(d),tables=tables,bits=bits,seed=seed,probe=probe); started=time.monotonic()
            try:
                for i in range(0,len(rows),256): idx.append(enc,rows[i:i+256])
                idx.finish(); exact_total=retrieved=reranked=miss_queries=0; by={str(x):{'exact':0,'retrieved':0} for x in (.86,.91,.95,.99)}
                for q in range(nq):
                    i=nref+q; approx,c=idx.indexed(i,.85,len(rows),2048); exact=idx.exact(i,.85,2048); reranked+=c; exact_total+=len(exact); retrieved+=len(approx.keys() & exact.keys()); miss_queries+=bool(exact.keys()-approx.keys()); bucket=by[str(round(float(targets[q]),2))]; bucket['exact']+=int(int(sel[q]) in exact); bucket['retrieved']+=int(int(sel[q]) in approx)
                result.append({'tables':tables,'bits':bits,'probe':probe,'exact_matches':exact_total,'retrieved_matches':retrieved,'pair_recall':retrieved/exact_total if exact_total else None,'miss_queries':miss_queries,'reranked_pairs':reranked,'all_pairs':nq*len(rows),'rerank_fraction':reranked/(nq*len(rows)),'designed_match_recall_by_cosine':by,'seconds':round(time.monotonic()-started,3)})
            finally: idx.close()
    return result

def text_benchmark():
    encoder=LexicalEncoder(); base='The experiment tests whether the verifier improves calibration. Hold out eight independent seeds, use matched compute and a fixed baseline. The original method solved 74 of 96 held-out cases. Record confidence intervals and negative results. A failure in the ablation requires an independent replication before changing the training budget.'
    examples=[('exact_copy',base),('format_only',base.upper()),('updated_result',base.replace('74 of 96','59 of 96')),('paraphrased_method','To evaluate calibration, compare the verifier against an unchanged baseline with equal compute. Reserve eight separate random seeds for evaluation. The original system succeeded on 74 out of 96 examples. Estimate uncertainty, report failures, and replicate before modifying the budget.'),('same_topic_distinct_design','Measure the verifier on a distribution-shift benchmark. Vary the number of generated proof attempts and compare memory consumption at fixed wall clock time. The primary endpoint is correct proof acceptance, not training loss. Use a randomized schedule to allocate compute.'),('unrelated','A botanical survey observes lichens, ferns and flowering plants along a coastal transect. Samples are collected at high tide and identified by morphology.')]
    v=normalize(encoder.encode([base]+[t for _,t in examples])); return [{'fixture':name,'cosine':round(float(v[0]@v[i+1]),6),'numeric_signature_changed':numbers(base)!=numbers(text)} for i,(name,text) in enumerate(examples)]

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--nref',type=int,default=4096); p.add_argument('--nq',type=int,default=256); p.add_argument('--output',type=P); a=p.parse_args(); receipt={'status':'synthetic_calibration_only','seed':20261201,'reference_vectors':a.nref,'query_vectors':a.nq,'cosine_threshold':.85,'vector_benchmark':vector_benchmark(a.nref,a.nq),'lexical_continuations':text_benchmark()}; s=json.dumps(receipt,indent=2)+'\n'; print(s,end='');
    if a.output:
        with a.output.open('x',encoding='utf-8') as f: f.write(s)
if __name__=='__main__': main()
