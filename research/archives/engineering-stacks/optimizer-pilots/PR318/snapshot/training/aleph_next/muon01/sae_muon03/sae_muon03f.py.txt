"""03F: unlabeled residual clustering and matched atom recycling."""
import argparse
import copy
import itertools
import json
import statistics as st
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from sae_muon03b import SAE, TOP, assignment
from sae_muon03c import ARMS, RARE, conditional, dictionary, draws
from sae_muon03d import optimizer, refit, rng, train
from sae_muon03e import Cone, coverage, evaluate

DEV = (8819, 8824)
CONF = (8831, 8840, 8851, 8860)
RHOS = (.6, .9)
GRID = ((.25, 16), (.25, 32), (.5, 16), (.5, 32))
MODES = ('original', 'random', 'sampled', 'cluster', 'planted')
POOL = 16384
KEYS = ('nmse', 'ablation', 'readout', 'pair_fpr', 'pair_recall', 'false_energy', 'l0', 'cone3', 'slot_ablation', 'slot_fpr')


@torch.no_grad()
def greedy(d, x):
    """Positive pursuit independent of the trained encoder support."""
    d, x = d.double(), x.double()
    result = []
    for b in x.split(1024):
        s = torch.empty(len(b), 0, dtype=torch.long)
        r = b.clone()
        for _ in range(TOP):
            dots = r @ d
            dots.scatter_(1, s, -float('inf'))
            s = torch.cat((s, dots.argmax(1, keepdim=True)), dim=1)
            z, _ = refit(d, b, s)
            r = b - z @ d.T
        result.append(z.float())
    return torch.cat(result)


def candidates(res, fraction):
    energy = res.square().sum(1)
    if not torch.isfinite(energy).all():
        raise ValueError('nonfinite residual')
    order = energy.argsort(descending=True, stable=True)[:int(len(res)*fraction)]
    ix = order[energy[order] > 1e-12]
    if len(ix) < 32:
        raise ValueError('insufficient nonzero residuals')
    return ix


@torch.no_grad()
def cluster_atoms(res, ix, k, seed):
    """Spherical k-means; rank clusters by coherent residual energy."""
    x = res[ix]
    unit = F.normalize(x, dim=1)
    g = torch.Generator().manual_seed(seed)
    centers = unit[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(20):
        labels = (unit @ centers.T).argmax(1)
        accum = torch.zeros_like(centers).index_add_(0, labels, unit)
        good = accum.norm(dim=1) > 1e-10
        centers[good] = F.normalize(accum[good], dim=1)
    labels = (unit @ centers.T).argmax(1)
    sums = torch.zeros_like(centers).index_add_(0, labels, x)
    counts = torch.bincount(labels, minlength=k)
    ranked = (sums.square().sum(1)/counts.clamp_min(1)).masked_fill(counts < 4, -float('inf')).argsort(descending=True, stable=True)
    picked = []
    for j in ranked.tolist():
        if counts[j] < 4 or sums[j].norm() <= 1e-10:
            continue
        v = F.normalize(sums[j], dim=0)
        if picked and float(v @ picked[0][1]) > .8:
            continue
        picked.append((j, v))
        if len(picked) == 2:
            break
    if len(picked) != 2:
        raise RuntimeError('no two sufficiently distinct clusters')
    return torch.stack([v for _,v in picked], dim=1), [ix[labels==j] for j,_ in picked]


def atom_pair(res, ix, k, w, mode, a=None):
    if mode == 'cluster':
        return cluster_atoms(res, ix, k, w*100+8)
    if mode == 'sampled':
        selected = ix[torch.randperm(len(ix), generator=rng(w, 9))[:2]]
        return F.normalize(res[selected].T, dim=0), [i.reshape(1) for i in selected]
    if mode == 'random':
        return F.normalize(torch.randn(res.shape[1], 2, generator=rng(w, 10)), dim=0), []
    if mode == 'planted' and a is not None:
        return a[:, list(RARE)].clone(), []
    raise ValueError(mode)


@torch.no_grad()
def replace(model, slots, atoms):
    if atoms is not None:
        model.dec[:, slots] = atoms
        model.enc[slots] = atoms.T
        model.bias[slots] = 0


@torch.no_grad()
def assess(model, a, test, rare, slots):
    d = model.dec.detach()
    x, z = test
    rx, rz = rare
    codes, rcodes = greedy(d,x), greedy(d,rx)
    ix = assignment(a,d)[list(RARE)]
    m = evaluate(d,codes,rcodes,x,z,rz,ix,a)
    errors, _ = coverage(d,a,Cone(d))
    m['cone3'] = st.mean(errors[-1])
    fixed = evaluate(d,codes,rcodes,x,z,rz,slots,a)
    m['slot_ablation'] = fixed['ablation']
    m['slot_fpr'] = fixed['pair_fpr']
    return m


def run(w, rho, arm, phase, frozen):
    a = dictionary(w,rho)
    tx,_ = draws(a,.032,rng(w,1),16384)
    cal,_ = draws(a,.032,rng(w,2),2048)
    pool,pz = draws(a,.032,rng(w,3),POOL)
    test = draws(a,.032,rng(w,4),1024)
    rare = conditional(a,.032,w*100+5,256)
    cont,_ = draws(a,.032,rng(w,6),8192)
    model = SAE(w+40000)
    train(model,optimizer(model,arm),[torch.zeros_like(model.enc),torch.zeros_like(model.dec)],tx,arm)
    with torch.no_grad():
        usage_all = model.encode(cal).count_nonzero(0)
        slots = usage_all.argsort(stable=True)[:2]
        usage = usage_all[slots].tolist()
        start = time.perf_counter()
        res = pool-greedy(model.dec.detach(),pool)@model.dec.detach().T
        score_s = time.perf_counter()-start
    active = pz[:,list(RARE)].sum(1)>0
    configs = [('original',0.,0)] + [('cluster',f,k) for f,k in GRID] if phase=='dev' else [(m,*frozen[arm]['config']) for m in MODES]
    for mode,f,k in configs:
        start = time.perf_counter()
        members=[]
        if mode == 'original':
            atoms = None
            ix = None
        else:
            ix = candidates(res,f)
            atoms,members = atom_pair(res,ix,k,w,mode,a if mode=='planted' else None)
        select_s = time.perf_counter()-start
        candidate_rare = float(active[ix].float().mean()) if ix is not None else None
        member_rare = [float(active[m].float().mean()) for m in members]
        m = copy.deepcopy(model)
        replace(m,slots,atoms)
        now = assess(m,a,test,rare,slots)
        later = None
        if phase=='confirm':
            # Reset optimizer state for all branches, including unchanged control.
            train(m,optimizer(m,arm),[torch.zeros_like(m.enc),torch.zeros_like(m.dec)],cont,arm)
            later = assess(m,a,test,rare,slots)
        print(json.dumps(dict(world=w,rho=rho,arm=arm,mode=mode,f=f,k=k,now=now,later=later,slot_usage=usage,
                              pool_rare=float(active.float().mean()),candidate_rare=candidate_rare,member_rare=member_rare,
                              member_counts=[len(v) for v in members],score_s=score_s,select_s=select_s),allow_nan=False),flush=True)


def index(rows,worlds,configs):
    exp={(w,r,a,m,f,k) for w,r,a in itertools.product(worlds,RHOS,ARMS) for m,f,k in configs[a]}
    out={(r['world'],r['rho'],r['arm'],r['mode'],r['f'],r['k']):r for r in rows}
    if len(rows)!=len(exp) or set(out)!=exp:
        raise ValueError('incomplete or duplicate inventory')
    return out


def avg(rr,when):
    return {k:st.mean(r[when][k] for r in rr) for k in KEYS}


def select(rows):
    d=index(rows,DEV,dict.fromkeys(ARMS,[('original',0.,0)]+[('cluster',*c) for c in GRID]))
    out={}
    for a in ARMS:
        base=avg([d[w,r,a,'original',0.,0] for w,r in itertools.product(DEV,RHOS)],'now')
        choices=[]
        for f,k in GRID:
            v=avg([d[w,r,a,'cluster',f,k] for w,r in itertools.product(DEV,RHOS)],'now')
            choices.append(dict(config=[f,k],ablation=v['ablation'],gain=base['ablation']-v['ablation'],nmse_ratio=v['nmse']/base['nmse'],fpr_change=v['pair_fpr']-base['pair_fpr'],feasible=v['nmse']<=1.1*base['nmse'] and v['pair_fpr']<=base['pair_fpr']+.05))
        out[a]=min(choices,key=lambda c:(not c['feasible'],c['ablation'],c['config']))|{'choices':choices}
    return out


def summarize(rows,frozen):
    d=index(rows,CONF,{a:[(m,*frozen[a]['config']) for m in MODES] for a in ARMS})
    out={}
    for a in ARMS:
        f,k=frozen[a]['config']
        out[a]={}
        for when in ('now','later'):
            metrics={m:avg([d[w,r,a,m,f,k] for w,r in itertools.product(CONF,RHOS)],when) for m in MODES}
            def gain(w,r):
                return d[w,r,a,'original',f,k][when]['ablation']-d[w,r,a,'cluster',f,k][when]['ablation']
            wins=sum(st.mean(gain(w,r) for r in RHOS)>0 for w in CONF)
            by_rho={str(r):st.mean(gain(w,r) for w in CONF) for r in RHOS}
            c,o,ran,s=(metrics[m] for m in ('cluster','original','random','sampled'))
            gate=dict(gain=o['ablation']-c['ablation'],vs_random=ran['ablation']-c['ablation'],vs_sampled=s['ablation']-c['ablation'],wins=wins,by_rho=by_rho,nmse_ratio=c['nmse']/o['nmse'],fpr_change=c['pair_fpr']-o['pair_fpr'])
            gate['pass']=frozen[a]['feasible'] and gate['gain']>=.15 and gate['vs_random']>=.15 and gate['vs_sampled']>=0 and wins>=3 and all(v>0 for v in by_rho.values()) and gate['nmse_ratio']<=1.1 and gate['fpr_change']<=.05
            out[a][when]={'metrics':metrics,'gate':gate}
        selected=[d[w,r,a,'cluster',f,k] for w,r in itertools.product(CONF,RHOS)]
        out[a]['acquisition']={q:st.mean(v[q] for v in selected) for q in ('pool_rare','candidate_rare','score_s','select_s')}
        out[a]['acquisition']['member_rare']=st.mean(v for r in selected for v in r['member_rare'])
        out[a]['acquisition']['member_count']=st.mean(v for r in selected for v in r['member_counts'])
    return out


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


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
        print(json.dumps(frozen,indent=2,allow_nan=False))
    elif args.phase=='summary':
        print(json.dumps(summarize(read(args.confirm_rows),frozen),indent=2,allow_nan=False))
    else:
        if args.world not in (DEV if args.phase=='dev' else CONF):
            p.error('world outside phase')
        for rho,arm in itertools.product(RHOS,ARMS):
            run(args.world,rho,arm,args.phase,frozen)


if __name__=='__main__':
    main()
