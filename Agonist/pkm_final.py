"""PKM-31..38: bounded CPU mechanism tests, synthetic data."""
import argparse
import collections
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Agonist.pkm01 import Memory
from Agonist.pkm_next import alignment

SEEDS = (307, 311, 313, 317, 331, 337, 347, 349)
CAL = (353, 359, 367, 373, 379, 383, 389, 397)


def abstention():
    def collect(seeds):
        return [alignment(s,n,m,8,True,bad) for s,n,m,bad in itertools.product(
            seeds,(0.,.1,.2),(0.,.2),(False,True))]
    def assess(rows,t):
        keep = [r for r in rows if r['score']/192 >= t]
        err = sum(r['entity'] < .9 or not r['relation'] for r in keep)
        return dict(total=len(rows),accepted=len(keep),errors=err,risk=err/len(keep) if keep else None)
    cal,test = collect(CAL),collect(SEEDS)
    feasible = [t for t in np.linspace(0,1.01,102) if (r:=assess(cal,t))['accepted'] and r['risk']<=.1]
    t = float(min(feasible,default=1.01))
    return dict(threshold=t,calibration=assess(cal,t),test=assess(test,t),unfiltered=assess(test,0),
                calibration_rows=cal,test_rows=test)


def refine(trans, labels, actions):
    labels = np.unique(labels,return_inverse=True)[1]
    work = 0
    while True:
        sig = np.column_stack((labels,labels[trans[:,actions]]))
        nxt = np.unique(sig,axis=0,return_inverse=True)[1]
        work += len(labels)*(len(actions)+1)
        if np.array_equal(nxt,labels):
            return labels,work
        labels = nxt


def incremental(seed):
    g = np.random.default_rng(seed)
    core = g.integers(16,size=(16,4))
    states = np.arange(128)//8
    trans = core[states]*8+g.integers(8,size=(128,4))
    trans[:,3] = (states+np.arange(128)%8)%16*8
    outputs = states%4
    old,base = refine(trans,outputs,[0,1])
    rows = []
    for actions in ([0,1,2],[0,1,2,3]):
        inc,iw = refine(trans,old,actions)
        full,fw = refine(trans,outputs,actions)
        assert np.array_equal(inc[:,None]==inc,full[:,None]==full)
        rows.append(dict(seed=seed,actions=actions,classes=len(np.unique(inc)),incremental=iw,scratch=fw))
        old = inc
    rebuilt,dw = refine(trans,outputs,[0,1])
    return dict(rows=rows,initial_work=base,deletion_classes=len(np.unique(rebuilt)),deletion_work=dw)


def behavior(seed,arm):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+19)
    n,a,c,v = 128,6,8,8
    groups = torch.randperm(n,generator=g)%c
    truth = torch.randint(v,(c,a),generator=g)[groups]
    held = torch.arange(a)[None,:]==torch.randint(a,(n,1),generator=g)
    if arm=='dense':
        bank = nn.Parameter(torch.zeros(n,a,v))
        params = [bank]
        def predict():
            return bank
    else:
        code = nn.Parameter(torch.randn(n,c)*.1)
        bank = nn.Parameter(torch.randn(c,a,v)*.1)
        params = [bank,code] if arm=='learned' else [bank]
        if arm=='oracle':
            code = F.one_hot(groups,c).float()*20
        def predict():
            return torch.einsum('nc,cav->nav',code.softmax(-1),bank)
    opt = torch.optim.AdamW(params,lr=.05)
    for _ in range(250):
        z = predict()
        loss = F.cross_entropy(z[~held],truth[~held])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = predict()
        row = dict(seed=seed,arm=arm,params=sum(p.numel() for p in params),
                   train=float((z[~held].argmax(-1)==truth[~held]).float().mean()),
                   test=float((z[held].argmax(-1)==truth[held]).float().mean()))
        if arm!='dense':
            row.update(hard_test=float((bank[code.argmax(-1)][held].argmax(-1)==truth[held]).float().mean()),
                       occupied=int(code.argmax(-1).unique().numel()),stored=bank.numel()+code.numel())
    return row


def trace(seed):
    g = np.random.default_rng(seed)
    p = np.arange(1,129,dtype=float)**-.9
    p/=p.sum()
    costs = g.integers(1,17,128)
    return np.concatenate([g.choice(128,512,p=np.roll(p,i*32)) for i in range(12)]),costs


def online(seed,arm):
    queries,costs = trace(seed)
    counts = np.zeros(128)
    cache=set()
    saved=changed=total=0
    for i in range(0,len(queries),128):
        q=queries[i:i+128]
        if i>=512 and (arm!='static' or i==512):
            new=set(np.argsort(counts*costs,kind='stable')[-32:])
            changed+=len(new-cache)
            cache=new
        saved+=sum(int(costs[j]) for j in q if j in cache)
        total+=int(costs[q].sum())
        if arm=='decay':
            counts*=.5
        counts+=np.bincount(q,minlength=128)
    return dict(seed=seed,arm=arm,saved=saved/total,net=(saved-4*changed)/total,loads=changed)


def hierarchy(seed,arm):
    q,_=trace(seed)
    hot,warm=collections.OrderedDict(),collections.OrderedDict()
    counts=np.zeros(128)
    hits=[0,0,0]
    for j in q:
        j=int(j)
        counts[j]+=1
        if j in hot:
            hits[0]+=1
            hot.move_to_end(j)
        elif j in warm:
            hits[1]+=1
            warm.pop(j)
            hot[j]=None
        else:
            hits[2]+=1
            hot[j]=None
        if len(hot)>8:
            victim=next(iter(hot)) if arm=='lru' else min(hot,key=lambda x:counts[x])
            hot.pop(victim)
            warm[victim]=None
        if len(warm)>32:
            warm.popitem(last=False)
        if arm=='decay' and sum(hits)%128==0:
            counts*=.5
        assert not (hot.keys() & warm.keys())
    return dict(seed=seed,arm=arm,hits=hits,cost=float(np.dot(hits,[1,4,40])/len(q)),
                backing_bytes=128*68,hot_bytes=8*68,warm_bytes=32*68)


def gradients(seed,arm,budget=24000):
    g=np.random.default_rng(seed)
    target=g.normal(size=(128,8))
    ids=g.integers(128,size=(1024,8))
    weights=g.normal(size=(1024,8))/np.sqrt(8)
    truth=(target[ids]*weights[...,None]).sum(1)
    state=np.zeros_like(target)
    steps=spent=0
    start=time.process_time()
    while True:
        b=g.integers(768,size=32)
        ix,w=ids[b],weights[b]
        unique=np.unique(ix)
        chosen=g.permutation(unique)
        n=len(unique) if arm=='full' else min(len(unique),32 if arm=='sample' else 8)
        candidates=chosen[:n]
        k=min(8,n)
        mask=np.isin(ix,candidates)
        charge=ix.size+int(mask.sum())+k
        if spent+charge>budget:
            break
        residual=(state[ix]*w[...,None]).sum(1)-truth[b]
        grad=np.zeros_like(state)
        np.add.at(grad,ix[mask],(w[mask,None]*np.broadcast_to(residual[:,None,:],(*w.shape,8))[mask])/32)
        selected=candidates[np.argsort(np.linalg.norm(grad[candidates],axis=1))[-k:]]
        state[selected]-=.8*grad[selected]
        spent+=charge
        steps+=1
    pred=(state[ids[768:]]*weights[768:,:,None]).sum(1)
    return dict(seed=seed,arm=arm,spent=spent,steps=steps,updates=steps*8,
                mse=float(np.mean((pred-truth[768:])**2)),cpu=time.process_time()-start)


def distillation(seed,arm):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+1)
    x,r=torch.arange(32).repeat_interleave(8),torch.arange(8).repeat(32)
    teacher=(torch.randn(32,16,generator=g)[x]+torch.randn(8,16,generator=g)[r]).softmax(-1)
    held=(x+3*r)%5==0
    train=torch.where(~held)[0]
    e,rel=nn.Embedding(32,16),nn.Embedding(8,16)
    mem=Memory('pkm',16,8,4)
    head=nn.Linear(16,16)
    opt=torch.optim.AdamW(itertools.chain(e.parameters(),rel.parameters(),mem.parameters(),head.parameters()),lr=.01)
    batches=train[torch.randint(len(train),(200,64),generator=g)]
    draws=torch.multinomial(teacher[batches.flatten()],2,replacement=True,generator=g).reshape(200,64,2)
    maximum,index=teacher.max(-1)
    conf=(maximum*15).round()/15
    approx=((1-conf)/15)[:,None].expand(-1,16).clone()
    approx.scatter_(1,index[:,None],conf[:,None])
    def predict(i):
        h=e(x[i])+rel(r[i])
        return head(h+mem(h,x[i],r[i])[0])
    for i,y in zip(batches,draws,strict=True):
        z=predict(i)
        loss=-z.log_softmax(-1).gather(1,y).mean() if arm=='samples' else -(approx[i]*z.log_softmax(-1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        kl=F.kl_div(predict(torch.where(held)[0]).log_softmax(-1),teacher[held],reduction='batchmean')
    return dict(seed=seed,arm=arm,bits=200*64*8,examples=200*64,kl=float(kl))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error('output exists')
    torch.set_num_threads(1)
    start=time.process_time()
    result=dict(abstention=abstention(),incremental=[incremental(s) for s in SEEDS],
                behavior=[behavior(s,a) for s,a in itertools.product(SEEDS[:3],('dense','random','learned','oracle'))],
                online=[online(s,a) for s,a in itertools.product(SEEDS,('static','cumulative','decay'))],
                hierarchy=[hierarchy(s,a) for s,a in itertools.product(SEEDS,('lru','frequency','decay'))],
                gradients=[gradients(s,a) for s,a in itertools.product(SEEDS,('random','sample','full'))],
                distillation=[distillation(s,a) for s,a in itertools.product(SEEDS[:3],('samples','quantized'))])
    result['cpu_seconds']=time.process_time()-start
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    main()
