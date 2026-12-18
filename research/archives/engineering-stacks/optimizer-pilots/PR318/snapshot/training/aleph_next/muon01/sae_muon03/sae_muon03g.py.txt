"""03G: matched continuation with decoder and full-slot retention controls."""
import argparse
import copy
import itertools
import json
import statistics as st
from pathlib import Path

import torch
from torch.nn import functional as F

from sae_muon03b import SAE, BATCH, assignment, direction
from sae_muon03c import ARMS, RARE, conditional, dictionary, draws
from sae_muon03d import optimizer, rng, train
from sae_muon03e import Cone, coverage, evaluate
from sae_muon03f import greedy, replace

WORLDS = (8903, 8910, 8923, 8930)
RHOS = (.6, .9)
MODES = ('unchanged', 'free', 'decoder_freeze', 'slot_freeze', 'slow')
POINTS = (0, 8, 16, 32, 64)
SCALES = {'unchanged': (1., 1.), 'free': (1., 1.), 'decoder_freeze': (0., 1.),
          'slot_freeze': (0., 0.), 'slow': (.1, .1)}
KEYS = ('nmse', 'ablation', 'readout', 'pair_fpr', 'pair_recall', 'false_energy', 'l0')


@torch.no_grad()
def snapshot(model, slots):
    return (model.dec[:, slots].clone(), model.enc[slots].clone(), model.bias[slots].clone())


@torch.no_grad()
def project(model, slots, old, mode):
    """Scale actual post-optimizer displacement; other coordinates unchanged."""
    ds, es = SCALES[mode]
    d, e, b = old
    if ds != 1.:
        model.dec[:, slots] = d if ds == 0. else d + ds*(model.dec[:, slots]-d)
    if es != 1.:
        model.enc[slots] = e if es == 0. else e + es*(model.enc[slots]-e)
        model.bias[slots] = b if es == 0. else b + es*(model.bias[slots]-b)
    model.dec.copy_(F.normalize(model.dec, dim=0))
    if ds == 0.:
        # Explicit bitwise preservation, independent of renormalization roundoff.
        model.dec[:, slots] = d
    if ds == 0.:
        assert torch.equal(model.dec[:, slots], d)
    if es == 0.:
        assert torch.equal(model.enc[slots], e) and torch.equal(model.bias[slots], b)


def step(model, opt, moms, batch, arm, slots, mode):
    old = snapshot(model, slots)
    model.zero_grad(set_to_none=True)
    F.mse_loss(model(batch), batch).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if arm == 'native':
        with torch.no_grad():
            for p, m in zip((model.enc, model.dec), moms, strict=True):
                m.lerp_(p.grad, .05)
                p.add_(direction(p.grad.lerp(m,.95), arm), alpha=-ARMS[arm]*.2*(max(p.shape)**.5))
    opt.step()
    project(model, slots, old, mode)
    assert all(torch.isfinite(p).all() for p in model.parameters())


@torch.no_grad()
def assess(model, a, test, rare, slots, exact=False):
    d = model.dec.detach()
    x, t = test
    rx, rt = rare
    solver = Cone(d)
    errors, _ = coverage(d, a, solver)
    ix = assignment(a, d)[list(RARE)]
    m = dict(cone3=st.mean(errors[-1]), slot_cosine=float((d[:,slots]*a[:,list(RARE)]).sum(0).mean()),
             slot_cosines=(d[:,slots]*a[:,list(RARE)]).sum(0).tolist(), skipped=solver.skipped)
    codes = {'greedy': (greedy(d,x), greedy(d,rx)), 'encoder': (model.encode(x), model.encode(rx))}
    for name,(z,rz) in codes.items():
        m[name] = evaluate(d,z,rz,x,t,rt,slots,a)
        m[name+'_rematched'] = evaluate(d,z,rz,x,t,rt,ix,a)
    if exact:
        # Same fixed prefixes across every branch and solver; report finite-panel audit.
        x,t,rx,rt = x[:128],t[:128],rx[:64],rt[:64]
        z,rz = solver.solve(torch.cat((x,rx))).split((len(x),len(rx)))
        m['exact'] = evaluate(d,z,rz,x,t,rt,slots,a)
        m['exact_rematched'] = evaluate(d,z,rz,x,t,rt,ix,a)
        g,rg=greedy(d,x),greedy(d,rx)
        m['audit_greedy']=evaluate(d,g,rg,x,t,rt,slots,a)
        for xx,zz,gg in ((x,z,g),(rx,rz,rg)):
            assert ((xx-zz@d.T).square().sum(1)<=(xx-gg@d.T).square().sum(1)+2e-5).all()
    return m


def run(w,rho,arm):
    a = dictionary(w,rho)
    tx,_ = draws(a,.032,rng(w,1),16384)
    cal,_ = draws(a,.032,rng(w,2),2048)
    cont,_ = draws(a,.032,rng(w,3),8192)
    test = draws(a,.032,rng(w,4),512)
    rare = conditional(a,.032,w*100+5,128)
    base = SAE(w+50000)
    train(base,optimizer(base,arm),[torch.zeros_like(base.enc),torch.zeros_like(base.dec)],tx,arm)
    usage=base.encode(cal).count_nonzero(0)
    slots=usage.argsort(stable=True)[:2]
    planted=copy.deepcopy(base)
    replace(planted,slots,a[:,list(RARE)])
    zero_inserted=assess(planted,a,test,rare,slots,exact=True)
    for mode in MODES:
        model=copy.deepcopy(base if mode=='unchanged' else planted)
        opt=optimizer(model,arm)
        moms=[torch.zeros_like(model.enc),torch.zeros_like(model.dec)]
        initial=snapshot(model,slots)
        curve={'0':assess(model,a,test,rare,slots,exact=True) if mode=='unchanged' else zero_inserted}
        for i,b in enumerate(cont.split(BATCH),1):
            step(model,opt,moms,b,arm,slots,mode)
            if i in POINTS:
                curve[str(i)]=assess(model,a,test,rare,slots,exact=i==64)
        if mode in ('decoder_freeze','slot_freeze'):
            assert torch.equal(model.dec[:,slots],initial[0])
        if mode=='slot_freeze':
            assert torch.equal(model.enc[slots],initial[1]) and torch.equal(model.bias[slots],initial[2])
        print(json.dumps(dict(world=w,rho=rho,arm=arm,mode=mode,slot_usage=usage[slots].tolist(),curve=curve),allow_nan=False),flush=True)


def summarize(rows):
    expected=set(itertools.product(WORLDS,RHOS,ARMS,MODES))
    data={(r['world'],r['rho'],r['arm'],r['mode']):r for r in rows}
    if len(rows)!=len(expected) or set(data)!=expected:
        raise ValueError('incomplete or duplicate inventory')
    out={}
    for arm in ARMS:
        out[arm]={'curves':{},'gates':{}}
        for mode in MODES:
            curve={}
            for h in POINTS:
                rr=[data[w,r,arm,mode]['curve'][str(h)] for w,r in itertools.product(WORLDS,RHOS)]
                v={k:st.mean(q[k] for q in rr) for k in ('cone3','slot_cosine')}
                for name in ('greedy','encoder','greedy_rematched','encoder_rematched')+ (('exact','exact_rematched','audit_greedy') if h in (0,64) else ()):
                    v[name]={k:st.mean(q[name][k] for q in rr) for k in KEYS}
                curve[str(h)]=v
            out[arm]['curves'][mode]=curve
        free=out[arm]['curves']['free']['64']
        for mode in ('decoder_freeze','slot_freeze','slow'):
            r=out[arm]['curves'][mode]['64']
            def gain(w,rho):
                return data[w,rho,arm,'free']['curve']['64']['greedy']['ablation']-data[w,rho,arm,mode]['curve']['64']['greedy']['ablation']
            wins=sum(st.mean(gain(w,rho) for rho in RHOS)>0 for w in WORLDS)
            by_rho={str(rho):st.mean(gain(w,rho) for w in WORLDS) for rho in RHOS}
            gate=dict(gain=free['greedy']['ablation']-r['greedy']['ablation'],exact_gain=free['exact']['ablation']-r['exact']['ablation'],nmse_ratio=r['greedy']['nmse']/free['greedy']['nmse'],fpr_change=r['greedy']['pair_fpr']-free['greedy']['pair_fpr'],cone3=r['cone3'],wins=wins,by_rho=by_rho)
            gate['pass']=gate['gain']>=.15 and gate['exact_gain']>=.10 and gate['nmse_ratio']<=1.10 and gate['fpr_change']<=.05 and gate['cone3']<=.10 and wins>=3 and all(v>0 for v in by_rho.values())
            out[arm]['gates'][mode]=gate
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world',type=int,choices=WORLDS)
    p.add_argument('--summary',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        print(json.dumps(summarize([json.loads(l) for l in args.summary.read_text().splitlines()]),indent=2,allow_nan=False))
    elif args.world is not None:
        for rho,arm in itertools.product(RHOS,ARMS):
            run(args.world,rho,arm)
    else:
        p.error('world or summary required')


if __name__=='__main__':
    main()
