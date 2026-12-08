"""03H: freeze the decoder and distill sparse inference on shared samples."""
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
from scipy.optimize import linear_sum_assignment
from sae_muon03b import SAE, BATCH, TOP, direction
from sae_muon03c import ARMS, RARE, dictionary, draws, conditional, measure
from sae_muon03d import optimizer, refit, rng, train
from sae_muon03e import Cone, evaluate
from sae_muon03f import greedy, replace
from sae_muon03g import step

DEV = (9011, 9020)
CONF = (9031, 9040, 9053, 9062)
RHOS = (.6, .9)
GRID = tuple(itertools.product((.05, .25, 1.), (.03, .12)))
POOL, N, TAKE = 32768, 8192, 1024
KEYS = ('nmse', 'ablation', 'readout', 'conditional_recall', 'precision', 'fpr',
        'amplitude_error', 'effect_ratio', 'pair_fpr', 'pair_recall', 'l0')


def acquire(codes, slots, world):
    score = codes[:, slots].square().sum(1)
    return (score.argsort(descending=True, stable=True)[:TAKE],
            torch.randperm(len(codes), generator=rng(world, 9))[:TAKE])


@torch.no_grad()
def privileged_codes(d, x, a, truth, slots):
    ids = [i for i in range(a.shape[1]) if i not in RARE]
    rest = [i for i in range(d.shape[1]) if i not in slots.tolist()]
    rr, cc = linear_sum_assignment(-(a[:, ids].T @ d[:, rest]).numpy())
    mapping = torch.empty(a.shape[1], dtype=torch.long)
    mapping[list(RARE)] = slots
    mapping[torch.tensor(ids)[rr]] = torch.tensor(rest)[cc]
    supports = mapping[truth.topk(TOP, dim=1).indices]
    z, _ = refit(d.double(), x.double(), supports)
    return z.float()


def teacher_loss(logits, codes, slots, threshold):
    pos = codes > threshold
    target = torch.where(pos, codes, 0.)
    err = (logits-target).square()
    inactive = logits.relu().square()
    def balanced(mask, pe, ne):
        return (pe*mask).sum()/mask.sum().clamp_min(1) + (ne*~mask).sum()/(~mask).sum().clamp_min(1)
    return balanced(pos,err,inactive)+balanced(pos[:,slots],err[:,slots],inactive[:,slots])


def student(base, x, codes, arm, mode, weight, threshold, slots):
    model = copy.deepcopy(base)
    d = model.dec.detach().clone()
    model.dec.requires_grad_(False)
    opt = torch.optim.AdamW([{'params':[model.bias], 'lr':.003}] +
                            ([{'params':[model.enc], 'lr':ARMS[arm]}] if arm=='adamw' else []),
                            betas=(.9,.95), weight_decay=0., foreach=False)
    mom = torch.zeros_like(model.enc)
    if mode == 'shuffled':
        codes = codes.roll(3079, dims=0)
    for b,t in zip(x.split(BATCH),codes.split(BATCH),strict=True):
        model.zero_grad(set_to_none=True)
        l = F.mse_loss(model(b),b)
        if mode in ('teacher','shuffled','privileged'):
            l = l+weight*teacher_loss(F.linear(b,model.enc,model.bias),t,slots,threshold)
        l.backward()
        torch.nn.utils.clip_grad_norm_((model.enc,model.bias),1.,error_if_nonfinite=True)
        if arm=='native':
            with torch.no_grad():
                mom.lerp_(model.enc.grad,.05)
                model.enc.add_(direction(model.enc.grad.lerp(mom,.95),arm),alpha=-ARMS[arm]*.2*math.sqrt(max(model.enc.shape)))
        opt.step()
        assert torch.equal(model.dec,d) and model.dec.grad is None
        assert all(torch.isfinite(p).all() for p in model.parameters())
    return model


@torch.no_grad()
def metrics(d,z,rz,x,t,rt,slots,a):
    dec = a.clone()
    dec[:,list(RARE)] = d[:,slots]
    c = torch.zeros_like(t); c[:,list(RARE)] = z[:,slots]
    rc = torch.zeros_like(rt); rc[:,list(RARE)] = rz[:,slots]
    m = measure(a,dec,c,t,x,z@d.T,rc,rt)
    pair = evaluate(d,z,rz,x,t,rt,slots,a)
    m.update({k:pair[k] for k in ('pair_fpr','pair_recall','l0')})
    return {k:m[k] for k in KEYS}


@torch.no_grad()
def assess(model,a,test,rare,slots):
    x,t = test; rx,rt = rare
    return metrics(model.dec,model.encode(x),model.encode(rx),x,t,rt,slots,a)


def run(w,rho,arm,phase,frozen):
    a = dictionary(w,rho)
    tx,_ = draws(a,.032,rng(w,1),16384)
    cal,_ = draws(a,.032,rng(w,2),2048)
    retain,_ = draws(a,.032,rng(w,3),8192)
    natural,nt = draws(a,.032,rng(w,4),N)
    pool,pt = draws(a,.032,rng(w,5),POOL)
    test = draws(a,.032,rng(w,6),1024)
    rare = conditional(a,.032,w*100+7,256)
    perm = torch.randperm(N,generator=rng(w,8))
    base = SAE(w+60000)
    train(base,optimizer(base,arm),[torch.zeros_like(base.enc),torch.zeros_like(base.dec)],tx,arm)
    slots = base.encode(cal).count_nonzero(0).argsort(stable=True)[:2]
    replace(base,slots,a[:,list(RARE)])
    opt = optimizer(base,arm)
    mom = [torch.zeros_like(base.enc),torch.zeros_like(base.dec)]
    for b in retain.split(BATCH):
        step(base,opt,mom,b,arm,slots,'decoder_freeze')
    d=base.dec.detach().clone()
    assert torch.equal(d[:,slots],a[:,list(RARE)])
    start=time.perf_counter()
    pc=greedy(d,pool)
    pick,random=acquire(pc,slots,w)
    nc=greedy(d,natural)
    seconds=time.perf_counter()-start
    def blend(ix):
        return tuple(torch.cat((u[ix],v[TAKE:]))[perm] for u,v in ((pool,natural),(pt,nt),(pc,nc)))
    acquired,at,teacher=blend(pick)
    random_x,random_t,random_c=blend(random)
    if phase=='dev':
        configs=[('acquired_recon',0.,0.)]+[('teacher',*g) for g in GRID]
    else:
        weight,threshold=frozen[arm]['config']
        configs=[('random_recon',0.,0.),('acquired_recon',0.,0.)]+[(m,weight,threshold) for m in ('teacher','shuffled','privileged')]
        x,t=test; rx,rt=rare
        eg,erg=greedy(d,x),greedy(d,rx)
        solver=Cone(d)
        ax,art,arx,arrt=x[:128],t[:128],rx[:64],rt[:64]
        az,arz=solver.solve(torch.cat((ax,arx))).split((len(ax),len(arx)))
        for xx,z,g in ((ax,az,eg[:128]),(arx,arz,erg[:64])):
            assert ((xx-z@d.T).square().sum(1)<=(xx-g@d.T).square().sum(1)+2e-5).all()
        print(json.dumps(dict(kind='reference',world=w,rho=rho,arm=arm,
            before=assess(base,a,test,rare,slots),greedy=metrics(d,eg,erg,x,t,rt,slots,a),
            audit_exact=metrics(d,az,arz,ax,art,arrt,slots,a),
            audit_greedy=metrics(d,eg[:128],erg[:64],ax,art,arrt,slots,a),
            skipped=solver.skipped,acquisition_seconds=seconds,
            pool_rare=float((pt[:,list(RARE)].sum(1)>0).float().mean()),
            selected_rare=float((pt[pick][:,list(RARE)].sum(1)>0).float().mean())),allow_nan=False),flush=True)
    for mode,weight,threshold in configs:
        x,t,c=(random_x,random_t,random_c) if mode=='random_recon' else (acquired,at,teacher)
        if mode=='privileged':
            c=privileged_codes(d,x,a,t,slots)
        m=student(base,x,c,arm,mode,weight,threshold,slots)
        audit=assess(m,a,(test[0][:128],test[1][:128]),(rare[0][:64],rare[1][:64]),slots) if phase=='confirm' else None
        print(json.dumps(dict(kind='fit',world=w,rho=rho,arm=arm,mode=mode,weight=weight,threshold=threshold,
            metrics=assess(m,a,test,rare,slots),audit=audit,exposure=float((t[:,list(RARE)].sum(1)>0).float().mean())),allow_nan=False),flush=True)


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def index(rows,worlds,configs):
    rr=[r for r in rows if r['kind']=='fit']
    exp={(w,r,a,m,v,t) for w,r,a in itertools.product(worlds,RHOS,ARMS) for m,v,t in configs[a]}
    got={(r['world'],r['rho'],r['arm'],r['mode'],r['weight'],r['threshold']):r for r in rr}
    if len(rr)!=len(exp) or set(got)!=exp:
        raise ValueError('incomplete or duplicate fit inventory')
    return got


def means(rr,key='metrics'):
    return {k:st.mean(r[key][k] for r in rr) for k in KEYS}


def select(rows):
    dd=index(rows,DEV,dict.fromkeys(ARMS,[('acquired_recon',0.,0.)]+[('teacher',*g) for g in GRID]))
    out={}
    for a in ARMS:
        b=means([dd[w,r,a,'acquired_recon',0.,0.] for w,r in itertools.product(DEV,RHOS)])
        opts=[]
        for v,t in GRID:
            c=means([dd[w,r,a,'teacher',v,t] for w,r in itertools.product(DEV,RHOS)])
            opts.append(dict(config=[v,t],ablation=c['ablation'],gain=b['ablation']-c['ablation'],nmse_ratio=c['nmse']/b['nmse'],fpr_change=c['pair_fpr']-b['pair_fpr'],feasible=c['nmse']<=1.1*b['nmse'] and c['pair_fpr']<=b['pair_fpr']+.05))
        out[a]=min(opts,key=lambda o:(not o['feasible'],o['ablation'],o['config']))|{'options':opts}
    return out


def summarize(rows,frozen):
    configs={a:[('random_recon',0.,0.),('acquired_recon',0.,0.)]+[(m,*frozen[a]['config']) for m in ('teacher','shuffled','privileged')] for a in ARMS}
    dd=index(rows,CONF,configs)
    rr=[r for r in rows if r['kind']=='reference']
    if len(rr)!=len(CONF)*len(RHOS)*len(ARMS) or {(r['world'],r['rho'],r['arm']) for r in rr}!=set(itertools.product(CONF,RHOS,ARMS)):
        raise ValueError('invalid reference inventory')
    out={}
    for a in ARMS:
        refs=[r for r in rr if r['arm']==a]
        arm={'reference':{k:means(refs,k) for k in ('before','greedy','audit_exact','audit_greedy')},
             'acquisition':{k:st.mean(r[k] for r in refs) for k in ('acquisition_seconds','pool_rare','selected_rare')},'modes':{}}
        for m,v,t in configs[a]:
            chosen=[dd[w,r,a,m,v,t] for w,r in itertools.product(CONF,RHOS)]
            arm['modes'][m]=dict(metrics=means(chosen),audit=means(chosen,'audit'),exposure=st.mean(r['exposure'] for r in chosen))
        m=arm['modes']; b,c,s=(m[k]['metrics'] for k in ('acquired_recon','teacher','shuffled'))
        v,t=frozen[a]['config']
        def gain(w,r):
            return dd[w,r,a,'acquired_recon',0.,0.]['metrics']['ablation']-dd[w,r,a,'teacher',v,t]['metrics']['ablation']
        wins=sum(st.mean(gain(w,r) for r in RHOS)>0 for w in CONF)
        by_rho={str(r):st.mean(gain(w,r) for w in CONF) for r in RHOS}
        gate=dict(gain=b['ablation']-c['ablation'],vs_shuffle=s['ablation']-c['ablation'],recall_gain=c['conditional_recall']-b['conditional_recall'],nmse_ratio=c['nmse']/b['nmse'],fpr_change=c['pair_fpr']-b['pair_fpr'],wins=wins,by_rho=by_rho)
        gate['pass']=frozen[a]['feasible'] and gate['gain']>=.15 and gate['vs_shuffle']>=.15 and gate['recall_gain']>=.10 and gate['nmse_ratio']<=1.10 and gate['fpr_change']<=.05 and wins>=3 and all(v>0 for v in by_rho.values())
        arm['gate']=gate; out[a]=arm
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
