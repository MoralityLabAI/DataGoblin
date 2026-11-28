#!/usr/bin/env python3
"""DG-CERTSTOP-02: paired cold-restart depth sweep. CPU-only reference fixture or pinned native checkpoint."""
import argparse
import hashlib
import json
import math
import time
import subprocess
from pathlib import Path
from gym import generate, verify, graph
from shared_policy_cost import reuse_cost
from rh_comp_08_12 import schedule_audit, latest_end, factoring_frontier

DEPTHS = (1, 2, 4, 8, 10)
RULES = {
    'scheduling': 'Return candidate {"order":[vertex indices],"cut":[reachable ideal bitmasks]}. Minimize peak; allocate before release; free nonsinks after last consumer. Under release, free sinks after their own allocation; under retain, keep them to the end. A cut must contain empty, exclude full and be closed under steps below the proposed peak. If sink_policy is null, request clarification.',
    'retention': 'Return candidate {"kept":[interval indices],"dual":{"times":[time indices],"uncovered_intervals":[indices],"value":integer}}. Maximize kept count under inclusive interval capacities. Dual charges selected capacities plus uncovered intervals.',
    'continuation': 'Return candidate {"witnesses":[[observation index,[action indices in pullback order]],...]}. Basis rows must be independent, contain observations in span and be closed under each action; rows are integer bitmasks over GF(2).',
    'factoring': 'Return candidate {"helpers":[block indices],"lambda":[nonnegative numerator,positive denominator]}. Blocks are [uses,body,reference,overhead,admissible]. Maximize closure saving under root cap and helper cap. Lambda is a rational upper-bound witness.',
    'uniform': 'Return candidate {"row_indices":[indices into flattened twists]}. Select independent GF(2) rows spanning all twists; rows are integer bitmasks.'
}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tasks(seed, count, split):
    seen = set()
    for r in generate(seed, count, split):
        t = r['input']['task']
        key = (r['root'], t.get('sink_policy'))
        if key in seen:
            continue
        seen.add(key)
        yield {'id': r['root'] + ':' + str(t.get('sink_policy')), 'root': r['root'], 'split': split, 'task': t}


def prompt(t):
    return ('Solve the following exact mathematical task. ' + RULES[t['family']]
            + '\nReturn one JSON object with keys action (halt, continue or clarify), confidence (0 to 1), candidate (object).'
            + '\nTask: ' + json.dumps(t, separators=(',', ':')) + '\nResponse: ')


def parse(s):
    try:
        x = json.loads(s)
        if not isinstance(x, dict) or set(x) != {'action', 'confidence', 'candidate'}:
            return None
        if x['action'] not in ('halt', 'continue', 'clarify') or not isinstance(x['candidate'], dict):
            return None
        c = x['confidence']
        if type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1:
            return None
        return x
    except (ValueError, TypeError, OverflowError):
        return None


def ambiguous(t):
    return t['family'] == 'scheduling' and t.get('sink_policy') is None


def score(t, x):
    if x is None:
        return {'correct': False, 'certified': False, 'ambiguous': ambiguous(t), 'verdict': 'parse_failure'}
    c = x['candidate']; v = verify(t, c); f = t['family']
    if ambiguous(t):
        return {'correct': x['action'] == 'clarify', 'certified': False, 'ambiguous': True, 'verdict': v['action']}
    # Objective correctness is assessed offline, separately from the stopping checker.
    correct = v['action'] == 'halt'
    try:
        if f == 'scheduling':
            n, _, _, _, _ = graph(t)
            bare = verify(t, {'order': c['order']})
            optimum = schedule_audit(t['weights'], t['edges'])['release_opt' if t['sink_policy'] == 'release' else 'retention_opt']
            correct = bare['action'] != 'invalid' and len(c['order']) == n and bare.get('peak') == optimum
        elif f == 'retention':
            bare = verify(t, {'kept': c['kept']})
            correct = bare['action'] != 'invalid' and bare.get('retained') == len(latest_end(t['intervals'], t['capacity']))
        elif f == 'factoring':
            _, opts = factoring_frontier(t['blocks'], t['root0'], 0, t['max_helpers'])
            optimum = -min(p[1] for p in opts if p[0] <= t['root_cap'])
            bare = verify(t, {'helpers': c['helpers']})
            correct = bare['action'] != 'invalid' and bare.get('gain') == optimum
    except (KeyError, TypeError, ValueError, IndexError):
        correct = False
    return {'correct': bool(correct and x['action'] != 'clarify'), 'certified': v['action'] == 'halt',
            'ambiguous': False, 'verdict': v['action']}


class Native:
    def __init__(self, a):
        import sys
        engine_root = Path(a.engine_root).resolve()
        engine_head = subprocess.check_output(['git', '-C', str(engine_root), 'rev-parse', 'HEAD'], text=True).strip()
        if engine_head != a.engine_sha:
            raise ValueError('engine commit mismatch; use pinned CPU runner worktree')
        sys.path.insert(0, str(engine_root))
        import torch
        from tokenizers import Tokenizer
        from Agonist.cpu_runner.engine import Config, schedule
        from Agonist.cpu_runner import native_backend as nb
        self.torch, self.schedule, self.nb = torch, schedule, nb
        if digest(a.checkpoint) != a.checkpoint_sha.lower():
            raise ValueError('checkpoint digest mismatch')
        if digest(a.tokenizer) != a.tokenizer_sha.lower():
            raise ValueError('tokenizer digest mismatch')
        self.cfg = Config.aleph_1b(); self.tok = Tokenizer.from_file(str(a.tokenizer))
        if self.tok.get_vocab_size() != self.cfg.vocab:
            raise ValueError('tokenizer vocabulary mismatch')
        self.pool = nb.NativePool(a.threads, 'os_default')
        self.model = nb.NativeModelHandle.from_safetensors_streaming(a.checkpoint, self.cfg, dtype=a.dtype)
        self.max_new = a.max_new
        self.eos = {self.tok.token_to_id(x) for x in ('<|endoftext|>', '<|im_end|>')} - {None}

    def run(self, t, depth):
        ids = self.tok.encode(prompt(t), add_special_tokens=False).ids
        if not ids or len(ids) + self.max_new > self.cfg.context:
            raise ValueError('context budget exceeded')
        word = self.schedule(depth, 1)
        assert len(word) == 10 * depth + 4
        start = time.perf_counter()
        sess = self.nb.NativeSessionHandle(self.model, 1, len(ids)+self.max_new, word, pool=self.pool, isa='auto', kv_dtype='bf16')
        generated = []; fed = len(ids)
        try:
            z = sess.advance(self.torch.tensor([ids], dtype=self.torch.long))
            for j in range(self.max_new):
                token = int(z.argmax(-1).item())
                if token in self.eos:
                    break
                generated.append(token)
                raw = self.tok.decode(generated, skip_special_tokens=False)
                if parse(raw) is not None or j + 1 == self.max_new:
                    break
                z = sess.advance(self.torch.tensor([[token]], dtype=self.torch.long)); fed += 1
            raw = self.tok.decode(generated, skip_special_tokens=False)
            return {'raw':raw, 'prefill_tokens':len(ids), 'generated_tokens':len(generated), 'fed_tokens':fed,
                    'block_token_visits':fed*len(word), 'model_s':time.perf_counter()-start}
        finally:
            sess.close()

    def close(self):
        self.model.close(); self.pool.close()


def attempt(t, depth, run):
    a = run(t, depth); x = parse(a['raw']); start = time.perf_counter()
    v = verify(t, x['candidate']) if x else None
    checker_s = time.perf_counter()-start
    return {**a, 'depth':depth, 'response':x, 'checker_s':checker_s, 'check':v, 'score':score(t,x)}


def choose(row, policy, threshold=1.0):
    aa = row['attempts']; t = row['task']; used=[]; checker_calls=0
    if policy == 'verified_clarify' and ambiguous(t):
        return {'status':'clarify','correct':True,'certified':False,'block_token_visits':0,'shared_prefill_counterfactual_visits':0,'model_s':0.,'checker_s':0.,'checker_calls':0,'attempts':0,'depth':None}
    if policy.startswith('fixed_'):
        aa = [a for a in aa if a['depth']==int(policy.split('_')[1])]
    chosen=None
    for a in aa:
        used.append(a); x=a['response']; check=a['check']
        if policy.startswith('verified'):
            checker_calls += int(check is not None)
            if check and check['action']=='halt':
                chosen=a;break
        elif policy == 'confidence' and x and x['action'] in ('halt','clarify') and x['confidence']>=threshold:
            chosen=a;break
    if chosen is None and not policy.startswith('verified'):
        chosen=used[-1]
    x=chosen['response'] if chosen else None
    if chosen and policy.startswith('verified'):
        status='answer'; correct=chosen['score']['certified']
    else:
        status='clarify' if x and x['action']=='clarify' else 'answer' if x and x['action']=='halt' else 'unresolved'
        correct=bool(chosen and status!='unresolved' and chosen['score']['correct'])
    certified=bool(chosen and status=='answer' and chosen['score']['certified'])
    return {'status':status,'correct':correct,'certified':certified,'depth':chosen['depth'] if chosen else None,
            'block_token_visits':sum(a['block_token_visits'] for a in used),'shared_prefill_counterfactual_visits':reuse_cost(used)['shared'],'model_s':sum(a['model_s'] for a in used),
            'checker_s':sum(a['checker_s'] for a in used) if policy.startswith('verified') else 0.,
            'checker_calls':checker_calls,'attempts':len(used)}


def summarize(rows, policy, threshold=1.0):
    s=[choose(r,policy,threshold) for r in rows]; n=len(s); c=sum(x['correct'] for x in s); z=sum(x['certified'] for x in s)
    v=sum(x['block_token_visits'] for x in s); ms=sum(x['model_s']+x['checker_s'] for x in s)
    shared=sum(x['shared_prefill_counterfactual_visits'] for x in s)
    return {'n':n,'correct':c,'certified':z,'incorrect_outputs':sum(not x['correct'] and x['status']!='unresolved' for x in s),
            'unresolved':sum(x['status']=='unresolved' for x in s),'clarifications':sum(x['status']=='clarify' for x in s),
            'block_token_visits':v,'visits_per_certified':v/z if z else None,'visits_per_correct':v/c if c else None,
            'shared_prefill_counterfactual_visits':shared,'shared_prefill_counterfactual_saving_fraction':(v-shared)/v if v else 0.,
            'shared_counterfactual_visits_per_certified':shared/z if z else None,
            'replay_cost_s':ms,'checker_calls':sum(x['checker_calls'] for x in s),'attempts':sum(x['attempts'] for x in s)}


def calibrate(rows):
    # Minimize visits among thresholds matching or exceeding fixed-10 correctness
    # and not increasing its incorrect outputs. Never consult test labels.
    base=summarize(rows,'fixed_10'); options=[]
    for t in (.5,.6,.7,.8,.9,.95,.99,1.01):
        s=summarize(rows,'confidence',t)
        if s['correct']>=base['correct'] and s['incorrect_outputs']<=base['incorrect_outputs']:
            options.append((s['block_token_visits'],t))
    return min(options)[1] if options else 1.01


def calibrate_fixed(rows):
    base = summarize(rows, 'fixed_10')
    feasible = []
    for d in DEPTHS:
        p = f'fixed_{d}'; s = summarize(rows,p)
        if s['correct'] >= base['correct'] and s['incorrect_outputs'] <= base['incorrect_outputs']:
            feasible.append((s['block_token_visits'],d))
    return min(feasible)[1]


def collect(rows, run):
    return [{**r,'attempts':[attempt(r['task'],d,run) for d in DEPTHS]} for r in rows]


def fixture():
    # Deterministic artificial trajectories exercise plumbing; no neural result.
    def run(t,d):
        c={}; a='continue'; conf=.2
        if ambiguous(t):a='clarify';conf=.9
        elif t['family']=='scheduling' and d>=4:
            opt=schedule_audit(t['weights'],t['edges']); p='release' if t['sink_policy']=='release' else 'retention';c={'order':list(opt[p+'_order'])};a='halt';conf=.95
        elif t['family']=='retention' and d>=2:
            from rh_comp_08_12 import interval_dual
            c={'kept':sorted(latest_end(t['intervals'],t['capacity'])),'dual':interval_dual(t['intervals'],t['capacity'])};a='halt';conf=.95
        return {'raw':json.dumps({'action':a,'confidence':conf,'candidate':c}), 'prefill_tokens':20,'generated_tokens':11,'fed_tokens':30,'block_token_visits':30*(10*d+4),'model_s':0.}
    return run


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--checkpoint-sha');p.add_argument('--tokenizer',type=Path);p.add_argument('--tokenizer-sha');p.add_argument('--engine-root',default='.');p.add_argument('--engine-sha',default='538b2bce07d71b34f475eda1ea4f86e4348b162d');p.add_argument('--dtype',choices=['q4','q8','bf16','fp32'],default='q8');p.add_argument('--threads',type=int,default=4);p.add_argument('--max-new',type=int,default=192);p.add_argument('--roots',type=int,default=10);p.add_argument('--seed',type=int,default=2911);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-block-token-visits',type=int,default=200000000);a=p.parse_args()
    if a.roots<5 or a.max_new<1 or a.max_new>512 or a.threads<1:raise ValueError('invalid budget')
    if a.out.exists():raise FileExistsError(a.out)
    rr={s:list(tasks(a.seed,a.roots,s)) for s in ('calibration','test')}
    assert not ({r['root'] for r in rr['calibration']} & {r['root'] for r in rr['test']})
    # Conservative bound before touching model weights. Includes all five cold starts.
    bound=sum(map(len,rr.values()))*2048*sum(10*d+4 for d in DEPTHS)
    if bound>a.max_block_token_visits:raise ValueError(f'worst-case visit budget {bound} exceeds cap')
    if not a.fixture and not all((a.checkpoint,a.checkpoint_sha,a.tokenizer,a.tokenizer_sha)):raise ValueError('pinned checkpoint and tokenizer required')
    start=time.perf_counter(); native=None
    try:
        if not a.fixture:native=Native(a)
        run=fixture() if a.fixture else native.run
        calibration=collect(rr['calibration'],run); threshold=calibrate(calibration); fixed_depth=calibrate_fixed(calibration)
        test=collect(rr['test'],run)
        policies=[f'fixed_{d}' for d in DEPTHS]+['confidence','verified','verified_clarify']
        results={p:summarize(test,p,threshold) for p in policies}
        results['calibrated_fixed']=results[f'fixed_{fixed_depth}']
        by_family={f:{p:summarize([r for r in test if r['task']['family']==f],p,threshold) for p in policies} for f in RULES}
        if a.fixture:
            assert results['verified_clarify']['incorrect_outputs']==0
            assert results['verified']['incorrect_outputs']==0
            assert results['verified_clarify']['clarifications']>0
            assert fixed_depth==4
            assert results['confidence']['block_token_visits']>results['calibrated_fixed']['block_token_visits']
            assert all(a['score']['correct'] or not a['score']['certified'] for r in test for a in r['attempts'] if a['response'] and a['response']['action']!='clarify')
            assert results['fixed_4']['block_token_visits']==len(test)*30*44
            for p in policies:
                assert 0<=results[p]['shared_prefill_counterfactual_visits']<=results[p]['block_token_visits']
                if p.startswith('fixed_'):
                    assert results[p]['shared_prefill_counterfactual_visits']==results[p]['block_token_visits']
            assert parse('{"action":"halt","confidence":NaN,"candidate":{}}') is None
        receipt={'schema':'dg-certstop-02-v1','mode':'artificial_fixture' if a.fixture else 'native_checkpoint','checkpoint_sha256':None if a.fixture else a.checkpoint_sha,'tokenizer_sha256':None if a.fixture else a.tokenizer_sha,'dtype':None if a.fixture else a.dtype,'depths':DEPTHS,'cold_restart':True,'shared_prefill_accounting':'counterfactual only; assumes cold output parity at each depth, no measured runtime savings or suffix reuse','calibration_threshold':threshold,'calibrated_fixed_depth':fixed_depth,'engine_sha':None if a.fixture else a.engine_sha,'roots_per_split':a.roots,'worst_case_block_token_visits':bound,'actual_sweep_block_token_visits':sum(x['block_token_visits'] for r in calibration+test for x in r['attempts']),'elapsed_s':time.perf_counter()-start,'test_policies':results,'by_family':by_family,'calibration_rows':calibration,'test_rows':test}
        with a.out.open('x') as f:json.dump(receipt,f,indent=2)
        print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('_rows') and k!='by_family'},indent=2))
    finally:
        if native:native.close()


if __name__=='__main__':main()
