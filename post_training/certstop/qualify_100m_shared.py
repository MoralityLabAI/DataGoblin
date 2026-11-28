#!/usr/bin/env python3
"""Train-checkpoint provenance + paired shared-prefill parity on actual FP32 export."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from export_100m import PIN, TOKENIZER, sha, require
from resumable_prefill import load_engine, sweep, DEPTHS

ENGINE = '538b2bce07d71b34f475eda1ea4f86e4348b162d'


def main():
    import torch
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser()
    p.add_argument('--engine-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--dtype',choices=['fp32','bf16'],default='fp32')
    p.add_argument('--new-tokens',type=int,default=4)
    p.add_argument('--max-block-token-visits',type=int,default=250000)
    p.add_argument('--atol',type=float,default=2e-4)
    a=p.parse_args()
    require(not a.out.exists() and 1<=a.threads<=32 and 1<=a.new_tokens<=32 and 0<a.atol<=0.05,'output/budget/tolerance')
    head=subprocess.check_output(['git','-C',str(a.engine_root),'rev-parse','HEAD'],text=True).strip()
    require(head==ENGINE,'wrong CPU engine commit')
    dirty=subprocess.check_output(['git','-C',str(a.engine_root),'status','--porcelain','--untracked-files=no'],text=True)
    require(not dirty.strip(),'tracked engine source changed')
    receipt=json.loads(a.checkpoint.with_suffix(a.checkpoint.suffix+'.receipt.json').read_text())
    require(receipt['schema']=='dg-certstop-100m-native-export-v1' and receipt['manifest_sha256']==PIN and receipt['step']==383 and receipt['positions']==100000000 and receipt['parameters']==999352320 and receipt['tensor_count']==128,'wrong export receipt')
    require(sha(a.checkpoint)==receipt['sha256'],'export hash mismatch')
    require(sha(a.tokenizer)==TOKENIZER,'tokenizer mismatch')
    tok=Tokenizer.from_file(str(a.tokenizer))
    texts=['Compute the rank of the binary matrix with rows 101, 011, 110.',
           'Minimize the peak live weight for a dependency graph with edges 0 to 1, 0 to 2, and 1 to 3.',
           'State an interval retention certificate using a feasible retained subset and a dual upper bound.']
    ids=[tok.encode(t,add_special_tokens=False).ids for t in texts]
    require(tok.get_vocab_size()==49152 and all(0<len(x)+a.new_tokens-1<=2048 for x in ids),'tokenizer/context mismatch')
    bound=2*sum(len(x)+a.new_tokens-1 for x in ids)*sum(10*d+4 for d in DEPTHS)
    require(bound<=a.max_block_token_visits,'visit budget exceeded')
    torch.set_num_threads(a.threads)
    engine=load_engine(a.engine_root/'Agonist/cpu_runner/engine.py')
    start=time.perf_counter()
    model=engine.AlephCPU.load(a.checkpoint,receipt['sha256'],cfg=engine.Config.aleph_1b(),dtype=a.dtype,backend='torch')
    load_s=time.perf_counter()-start
    cases=[]
    for text,tokens in zip(texts,ids,strict=True):
        rows=sweep(model,engine,torch.tensor([tokens],dtype=torch.long),DEPTHS,a.new_tokens)
        cases.append({'prompt':text,'prompt_ids':tokens,'rows':rows})
    rows=[r for c in cases for r in c['rows']]
    cold=sum(r['cold_visits'] for r in rows);shared=sum(r['warm_visits'] for r in rows)
    ok=all(r['token_agreement'] and r['max_logit_abs_error']<=a.atol for r in rows)
    out={'schema':'dg-certstop-100m-shared-parity-v1','status':'pass' if ok else 'fail',
         'manifest_sha256':PIN,'checkpoint_sha256':receipt['sha256'],'tokenizer_sha256':TOKENIZER,'engine_sha':ENGINE,'dtype':a.dtype,'atol':a.atol,
         'load_s':load_s,'elapsed_s':time.perf_counter()-start,'max_logit_abs_error':max(r['max_logit_abs_error'] for r in rows),
         'cold_block_token_visits':cold,'shared_block_token_visits':shared,'cold_model_s':sum(r['cold_s'] for r in rows),'shared_model_s':sum(r['warm_s'] for r in rows),
         'matched_branches':sum(r['token_agreement'] for r in rows),'branches':len(rows),'cases':cases,'note':'Parity of generated tokens and logits, not solution quality.'}
    with a.out.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
    if not ok:raise SystemExit(1)


if __name__=='__main__':main()
