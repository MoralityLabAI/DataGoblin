"""03D: shared-pool residual acquisition and fixed-dictionary pursuit."""
import argparse
import copy
import itertools
import json
import math
import statistics as st
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from sae_muon03b import SAE, BATCH, TOP, assignment, direction
from sae_muon03c import ARMS, RARE, dictionary, draws, conditional, measure, oracle

DEV = (8623, 8630)
CONF = (8641, 8650, 8663, 8672)
RHOS = (.6, .9)
FRACTIONS = (.125, .25)
MODES = ('random', 'residual', 'label')
N, POOL, WEIGHT = 64*BATCH, 131072, .032
KEYS = ('nmse', 'ablation', 'conditional_recall', 'fpr', 'precision', 'readout', 'effect_ratio', 'l0')


def rng(w, lane):
    return torch.Generator().manual_seed(w*100+lane)


def optimizer(model, arm):
    groups = [{'params': [model.bias], 'lr': .003}]
    if arm == 'adamw':
        groups.append({'params': [model.enc, model.dec], 'lr': ARMS[arm]})
    return torch.optim.AdamW(groups, betas=(.9,.95), weight_decay=0., foreach=False)


def train(model, opt, moms, x, arm):
    for b in x.split(BATCH):
        model.zero_grad(set_to_none=True)
        F.mse_loss(model(b), b).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if arm == 'native':
            with torch.no_grad():
                for p,m in zip((model.enc,model.dec),moms,strict=True):
                    m.lerp_(p.grad,.05)
                    p.add_(direction(p.grad.lerp(m,.95),arm),alpha=-ARMS[arm]*.2*math.sqrt(max(p.shape)))
        opt.step()
        with torch.no_grad():
            model.dec.copy_(F.normalize(model.dec,dim=0))
            assert all(torch.isfinite(p).all() for p in model.parameters())


@torch.no_grad()
def score(model,x):
    return torch.cat([(b-model(b)).square().sum(1)/b.square().sum(1).clamp_min(1e-8) for b in x.split(4096)])


def choose(s, active, f, w, mode):
    order = torch.randperm(len(s),generator=rng(w,7))
    k = int(N*f)
    if mode == 'residual':
        order = torch.argsort(s,descending=True,stable=True)
    elif mode == 'label':
        order = torch.cat((order[active[order]],order[~active[order]]))
    elif mode != 'random':
        raise ValueError(mode)
    assert k <= len(order)
    return order[:k]


@torch.no_grad()
def refit(d,x,s):
    best = x.square().sum(1)
    c = torch.zeros(s.shape,dtype=x.dtype)
    for size in range(1,s.shape[1]+1):
        for sub in itertools.combinations(range(s.shape[1]),size):
            a = d.T[s[:,list(sub)]]
            v = torch.linalg.solve(a@a.mT+1e-10*torch.eye(size,dtype=x.dtype),a@x.unsqueeze(-1)).squeeze(-1)
            err = (x-(v.unsqueeze(1)@a).squeeze(1)).square().sum(1)
            keep = (v>=0).all(1)&(err<best)
            best[keep] = err[keep]
            c[keep] = 0
            for j,q in enumerate(sub):
                c[keep,q] = v[keep,j]
    return torch.zeros(len(x),d.shape[1],dtype=x.dtype).scatter_(1,s,c),best


@torch.no_grad()
def pursuit(d,x,initial):
    d,x = d.double(),x.double()
    s = torch.empty(len(x),0,dtype=torch.long)
    r = x.clone()
    for _ in range(TOP):
        logits = r@d
        logits.scatter_(1,s,-float('inf'))
        s = torch.cat((s,logits.argmax(1,keepdim=True)),dim=1)
        z,e = refit(d,x,s)
        r = x-z@d.T
    z2,e2 = refit(d,x,initial.topk(TOP,dim=1).indices)
    z0 = initial.double()
    e0 = (x-z0@d.T).square().sum(1)
    z = torch.where((e2<e)[:,None],z2,z)
    return torch.where((e0<torch.minimum(e,e2))[:,None],z0,z).float()


@torch.no_grad()
def assess(model,a,test,rare):
    x,t = test
    rx,rt = rare
    d = model.dec.detach()
    ix = assignment(a,d)
    e,re = model.encode(x),model.encode(rx)
    out = {}
    for name,z,rz in [('encoder',e,re),('pursuit',pursuit(d,x,e),pursuit(d,rx,re))]:
        m = measure(a,d[:,ix],z[:,ix],t,x,z@d.T,rz[:,ix],rt)
        m['l0'] = float(z.count_nonzero(1).float().mean())
        out[name] = m
    return out


def run(w,rho,phase,frozen):
    a = dictionary(w,rho)
    warm,wz = draws(a,WEIGHT,rng(w,1),N)
    base,bz = draws(a,WEIGHT,rng(w,2),N)
    pool,pz = draws(a,WEIGHT,rng(w,3),POOL)
    active = pz[:,list(RARE)].sum(1)>0
    test = draws(a,WEIGHT,rng(w,4),2048)
    rare = conditional(a,WEIGHT,w*100+5,512)
    perm = torch.randperm(N,generator=rng(w,6))
    if phase == 'confirm':
        x,t = test
        rx,rt = rare
        e,re = oracle(a,x),oracle(a,rx)
        m = measure(a,a,e,t,x,e@a.T,re,rt)
        m['l0'] = float(e.count_nonzero(1).float().mean())
        print(json.dumps(dict(kind='oracle',world=w,rho=rho,metrics=m),allow_nan=False),flush=True)
    for arm in ARMS:
        model = SAE(w+20000)
        opt = optimizer(model,arm)
        moms = [torch.zeros_like(model.enc),torch.zeros_like(model.dec)]
        train(model,opt,moms,warm,arm)
        start = time.perf_counter()
        scores = score(model,pool)
        score_s = time.perf_counter()-start
        state = copy.deepcopy(model.state_dict()),copy.deepcopy(opt.state_dict()),[m.clone() for m in moms]
        for f,mode in itertools.product(FRACTIONS if phase=='dev' else (frozen[arm]['fraction'],),MODES):
            start = time.perf_counter()
            ids = choose(scores,active,f,w,mode)
            select_s = time.perf_counter()-start
            k = len(ids)
            tx,tz = torch.cat((pool[ids],base[k:])),torch.cat((pz[ids],bz[k:]))
            model.load_state_dict(state[0])
            opt.load_state_dict(copy.deepcopy(state[1]))
            train(model,opt,[m.clone() for m in state[2]],tx[perm],arm)
            print(json.dumps(dict(kind='fit',world=w,rho=rho,arm=arm,fraction=f,mode=mode,selected_rare=float(active[ids].float().mean()),pool_rare=float(active.float().mean()),exposure=float((tz[:,list(RARE)].sum(1)>0).float().mean()),candidate_count=POOL,score_s=score_s,select_s=select_s,metrics=assess(model,a,test,rare)),allow_nan=False),flush=True)


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def inventory(rows,worlds,choices):
    rr = [r for r in rows if r['kind']=='fit']
    expected = {(w,r,a,f,m) for w,r,a in itertools.product(worlds,RHOS,ARMS) for f in choices[a] for m in MODES}
    out = {(v['world'],v['rho'],v['arm'],v['fraction'],v['mode']):v for v in rr}
    if len(rr)!=len(expected) or set(out)!=expected:
        raise ValueError('incomplete or duplicate inventory')
    return out


def means(rows,kind):
    return {k:st.mean(v['metrics'][kind][k] for v in rows) for k in KEYS}


def delta(n,c):
    return dict(gain=n['ablation']-c['ablation'],recall_gain=c['conditional_recall']-n['conditional_recall'],nmse_ratio=c['nmse']/n['nmse'],fpr_gain=c['fpr']-n['fpr'])


def select(rows):
    rr=inventory(rows,DEV,dict.fromkeys(ARMS,FRACTIONS))
    out={}
    for a in ARMS:
        scores=[]
        for f in FRACTIONS:
            n,c=(means([rr[w,r,a,f,m] for w,r in itertools.product(DEV,RHOS)],'encoder') for m in ('random','residual'))
            d=delta(n,c)
            scores.append(dict(fraction=f,feasible=d['nmse_ratio']<=1.1 and d['fpr_gain']<=.05,ablation=c['ablation'],**d))
        out[a]=min(scores,key=lambda s:(not s['feasible'],s['ablation'],s['fraction']))|{'scores':scores}
    return out


def summarize(rows,frozen):
    rr=inventory(rows,CONF,{a:(frozen[a]['fraction'],) for a in ARMS})
    o=[v for v in rows if v['kind']=='oracle']
    if len(o)!=len(CONF)*len(RHOS) or {(v['world'],v['rho']) for v in o}!=set(itertools.product(CONF,RHOS)):
        raise ValueError('incomplete oracle inventory')
    out={'oracle':{k:st.mean(v['metrics'][k] for v in o) for k in KEYS},'arms':{},'gates':{}}
    for a in ARMS:
        f=frozen[a]['fraction']
        arm={}
        for m in MODES:
            selected=[rr[w,r,a,f,m] for w,r in itertools.product(CONF,RHOS)]
            arm[m]={e:means(selected,e) for e in ('encoder','pursuit')}
            arm[m].update({k:st.mean(v[k] for v in selected) for k in ('selected_rare','pool_rare','exposure','score_s','select_s')})
            arm[m]['by_rho']={str(r):{e:means([rr[w,r,a,f,m] for w in CONF],e) for e in ('encoder','pursuit')} for r in RHOS}
        out['arms'][a]=arm
        n,c=arm['random']['encoder'],arm['residual']['encoder']
        d=delta(n,c)
        wins=sum(st.mean(rr[w,r,a,f,'random']['metrics']['encoder']['ablation']-rr[w,r,a,f,'residual']['metrics']['encoder']['ablation'] for r in RHOS)>0 for w in CONF)
        gate=frozen[a]['feasible'] and wins>=3 and d['gain']>=.10 and d['recall_gain']>=.10 and d['nmse_ratio']<=1.1 and d['fpr_gain']<=.05 and all(arm['random']['by_rho'][str(r)]['encoder']['ablation']>arm['residual']['by_rho'][str(r)]['encoder']['ablation'] for r in RHOS)
        out['gates'][a]=dict(residual=dict(world_wins=wins,gate=gate,**d),reencode=delta(n,arm['random']['pursuit']))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('dev','select','confirm','summary'),required=True)
    p.add_argument('--world',type=int)
    p.add_argument('--dev-rows')
    p.add_argument('--confirm-rows')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen=select(read(args.dev_rows)) if args.phase!='dev' else None
    if args.phase=='select':
        print(json.dumps(frozen,allow_nan=False,indent=2))
    elif args.phase=='summary':
        print(json.dumps(summarize(read(args.confirm_rows),frozen),allow_nan=False,indent=2))
    else:
        if args.world not in (DEV if args.phase=='dev' else CONF):
            p.error('world outside phase')
        for rho in RHOS:
            run(args.world,rho,args.phase,frozen)


if __name__=='__main__':
    main()
