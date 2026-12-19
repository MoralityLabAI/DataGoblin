"""Independent receipt and world audit; standard library only."""
import argparse, hashlib, json, itertools, math
from pathlib import Path
D=(6,10,16,32,64)
ARMS=('local_teacher','local_shuffled','compiled_terminal','compiled_anneal','compiled_guard','compiled_random_guard')
SEEDS=(601,607,613)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def trace(w,actions):
    # Independently use inverse adjacency and boolean mode update.
    inv=[{dst:src for src,dst in enumerate(p)} for p in w['permutations']];n=w['start'];m=False;out=[]
    for a in actions:
        n=next(dst for dst,src in inv[int(bool(a)!=m)].items() if src==n);m=m!=bool(w['switch_marks'][n]);out.append([n,int(m)])
    return out

def family(w):
    def c(p):
        s=set(range(8));a=[]
        while s:
            i=min(s);n=0
            while i in s:s.remove(i);i=p[i];n+=1
            a.append(n)
        return sorted(a)
    return tuple(sorted(tuple(c(p)) for p in w['permutations']))

def audit(directory,corpus,prior04,prior05):
    r=load(directory/'results.json');suite=load(directory/'run01/suites.json') if (directory/'run01/suites.json').exists() else load(directory/'suites.json');assert sha(corpus)==r['corpus_sha256']=='c8fa4bdf5904fb91f867b202516ec46d9f15f2a84d0c89f6d3bc4bfd92c4b898'
    for key,p in [('source_sha256',directory/'gym.py'),('protocol_sha256',directory/'PROTOCOL.md'),('prior04_sha256',prior04/'run.py'),('prior05_sha256',prior05/'run.py'),('prior04_results_sha256',prior04/'results.json')]:assert sha(p)==r[key],key
    raw=[json.loads(x) for x in corpus.read_text().splitlines()];assert len(raw)==1314 and len({x['root_sha256'] for x in raw})==714
    roots={digest(x['world']) for x in raw};families={family(x['world']) for x in raw};checked=0
    for x in raw:
        for b in x['branches']:
            t=trace(x['world'],b['actions']+x['query_actions']);assert t[x['depth']-1]==[x['current_node'],b['mode']] and t[-1][0]==b['future_node'];checked+=1
    for split,n in [('cal',32),('dev',64)]:
        assert digest(suite[split])==r['suite_meta'][split]['sha256'];base=None;fs=set()
        for d in D:
            rows=suite[split][str(d)];assert len(rows)==n;rr=[]
            for w,hs,q in rows:
                fs.add(family(w));rr.append(digest(w));assert len(q)==2 and all(len(h)==d for h in hs)
                x,y=[trace(w,h+q) for h in hs];assert x[d-1][0]==y[d-1][0] and x[d-1][1]!=y[d-1][1] and x[-1][0]!=y[-1][0];checked+=2
            assert len(set(rr))==n and not set(rr)&roots;assert base is None or rr==base;base=rr
        assert base==r['suite_meta'][split]['roots'] and len(fs)==2 and not fs&families;roots.update(base);families.update(fs)
    assert {(x['seed'],x['arm']) for x in r['fits']}==set(itertools.product(SEEDS,ARMS)) and len(r['fits'])==18
    count=0;maxdose=0.
    for x in r['fits']:
        assert x['parameters']==848 and x['proposals']==128 and x['calibration_rollouts']==512 and x['accepted']==sum(t['accepted'] for t in x['guard_trace'])
        assert [t['step'] for t in x['guard_trace']]==list(range(1,129));assert x['pretrain_updates']==(256 if x['arm'].startswith('local') else 0)
        for t in x['guard_trace']:
            if x['arm']=='compiled_guard':assert t['accepted']==(t['proposed'][0]>=t['before'][0] and t['proposed'][1]<=t['before'][1]+.0005)
            elif x['arm']!='compiled_random_guard':assert t['accepted']
        for s in ('0','32','64','96','128'):
            for d in D:
                z=x['checkpoints'][s][str(d)];assert len(z['hits'])==z['roots']==64 and all(len(h)==2 for h in z['hits']);assert z['pair']==sum(all(h) for h in z['hits']) and z['branch']==sum(sum(h) for h in z['hits']);count+=128
        for row in x.get('edits',{}).values():
            for method in row['methods'].values():
                if method is None:continue
                assert set(method)=={'1','2','4'}
                for v in method.values():
                    assert 0<=v['mode_overlap']<=1.00001 and v['dose']>=0 and len(v['shams'])==4;assert all(0<=a<=128 for h in [v['hits']]+v['shams'] for a in h);assert v['max_dose_error']<=1e-6;maxdose=max(maxdose,v['max_dose_error'])
    for seed in SEEDS:
        a={x['arm']:x for x in r['fits'] if x['seed']==seed};assert a['compiled_guard']['accepted']==a['compiled_random_guard']['accepted'];assert a['compiled_guard']['checkpoints']['0']==a['compiled_random_guard']['checkpoints']['0']
    assert all(v['pair']==64 and v['mode']==128 for v in r['oracle'].values())
    return {'status':'pass','verified_label_traces':checked,'neural_fits':18,'recomputed_branch_readouts':count,'max_matched_dose_residual':maxdose,'paid_calls':r['paid_calls'],'source_sha256':r['source_sha256'],'result_sha256':sha(directory/'results.json'),'scope':'receipt and independent label audit, not an independent neural replay'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,default=Path(__file__).parent);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--prior04',type=Path,required=True);p.add_argument('--prior05',type=Path,required=True);a=p.parse_args();print(json.dumps(audit(a.dir,a.corpus,a.prior04,a.prior05),indent=2))
