"""PKM-41..50 bounded CPU research and local fresh-root checks."""
import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Agonist.pkm01 import Memory
from Agonist.pkm_sequence import Sequence, sequences

DEV = (401, 409, 419)
CONFIRM = (503, 509, 521)


def quotient(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+19)
    n, a, c, v = 128, 6, 8, 8
    groups = torch.randperm(n, generator=g)%c
    truth = torch.randint(v, (c,a), generator=g)[groups]
    held = torch.arange(a)[None,:]==torch.randint(a,(n,1),generator=g)
    codes = nn.Parameter(torch.randn(n,c)*.1)
    bank = nn.Parameter(torch.randn(c,a,v)*.1)
    opt = torch.optim.AdamW([codes,bank],lr=.05)
    for _ in range(250):
        z = torch.einsum('nc,cav->nav',codes.softmax(-1),bank)
        loss = F.cross_entropy(z[~held],truth[~held])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = torch.einsum('nc,cav->nav',codes.softmax(-1),bank).argmax(-1)
        sig, ix = torch.unique(pred,dim=0,return_inverse=True)
        rebuilt = sig[ix]
        hard = bank[codes.argmax(-1)].argmax(-1)
    return dict(seed=seed,classes=len(sig),exact=bool(torch.equal(rebuilt,truth)),
                held=float((rebuilt[held]==truth[held]).float().mean()),
                hard=float((hard[held]==truth[held]).float().mean()),
                logical_bytes=n+sig.numel(),soft_bytes=(codes.numel()+bank.numel())*4,
                dense_scalar_bytes=truth.numel())


def certificate(seed, corrupt=False):
    g = np.random.default_rng(seed)
    c, k, a, gamma = 16, 8, 3, .9
    group = np.arange(c*k)//k
    trans = g.integers(c,size=(c,a))
    reward = g.random((c,a))
    full = trans[group]*k+g.integers(k,size=(c*k,a))
    r = reward[group]+g.uniform(-.05,.05,(c*k,a))
    if corrupt:
        full[0,0]=(full[0,0]+k)%(c*k)
    valid = bool(np.array_equal(group[full],trans[group]))
    eps = float(np.max(np.abs(r-reward[group])))
    bound = eps/(1-gamma)
    policy = g.integers(a,size=c)
    v, q = np.zeros(c*k), np.zeros(c)
    for _ in range(300):
        v = r[np.arange(c*k),policy[group]]+gamma*v[full[np.arange(c*k),policy[group]]]
        q = reward[np.arange(c),policy]+gamma*q[trans[np.arange(c),policy]]
    error=float(np.max(np.abs(v-q[group])))
    return dict(seed=seed,corrupt=corrupt,certified=valid,epsilon=eps,bound=bound,error=error,
                violation=bool(valid and error>bound+1e-10))


class Hop(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.e, self.r = nn.Embedding(16,32), nn.Embedding(4,32)
        self.mem = Memory(arm,32,8,4)
        self.norm, self.head = nn.LayerNorm(32), nn.Linear(32,16)

    def step(self,h,r):
        q=h+self.r(r)
        return self.head(self.norm(q+self.mem(q,torch.zeros_like(r),r)[0]))


def paths(seed):
    g=torch.Generator().manual_seed(seed+10000)
    maps=torch.stack([torch.randperm(16,generator=g) for _ in range(4)])
    r=torch.tensor(list(itertools.product(range(4),repeat=4))).repeat_interleave(16,dim=0)
    y=[torch.arange(16).repeat(len(r)//16)]
    for j in r.T:
        y.append(maps[j,y[-1]])
    return r,torch.stack(y,1)


def rollout(seed,arm,mode):
    torch.manual_seed(seed)
    model=Hop(arm)
    r,y=paths(seed)
    train=r.sum(1)%2==0
    tr,ty,vr,vy=r[train],y[train],r[~train],y[~train]
    g=torch.Generator().manual_seed(seed+23)
    opt=torch.optim.AdamW(model.parameters(),lr=.008)
    start=time.process_time()
    for _ in range(180):
        i=torch.randint(len(tr),(64,),generator=g)
        rr,yy=tr[i],ty[i]
        h=model.e(yy[:,0])
        losses=[]
        for j in range(4):
            z=model.step(h,rr[:,j])
            losses.append(F.cross_entropy(z,yy[:,j+1]))
            if mode in ('soft','final_only'):
                h=z.softmax(-1)@model.e.weight
            elif mode=='scheduled':
                h=model.e(torch.where(torch.rand(len(rr),generator=g)<.5,z.argmax(-1),yy[:,j+1]))
            else:
                h=model.e(yy[:,j+1])
        loss=losses[-1] if mode=='final_only' else torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    cpu=time.process_time()-start
    with torch.no_grad():
        h=model.e(vy[:,0])
        pred=[]
        ce=[]
        for j in range(4):
            z=model.step(h,vr[:,j])
            ce.append(F.cross_entropy(z,vy[:,j+1]))
            pred.append(z.argmax(-1))
            h=model.e(pred[-1])
        ok=torch.stack(pred,1)==vy[:,1:]
    return dict(seed=seed,arm=arm,mode=mode,exact=float(ok.all(1).float().mean()),
                final=float(ok[:,-1].float().mean()),ce=float(torch.stack(ce).mean()),cpu=cpu,
                steps=180,params=sum(p.numel() for p in model.parameters()))


def codec(seed,arm):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+1)
    x,r=torch.arange(32).repeat_interleave(8),torch.arange(8).repeat(32)
    p=(torch.randn(32,16,generator=g)[x]+torch.randn(8,16,generator=g)[r]).softmax(-1)
    held=(x+3*r)%5==0
    train=torch.where(~held)[0]
    e,rel=nn.Embedding(32,16),nn.Embedding(8,16)
    mem,head=Memory('pkm',16,8,4),nn.Linear(16,16)
    opt=torch.optim.AdamW(itertools.chain(e.parameters(),rel.parameters(),mem.parameters(),head.parameters()),lr=.01)
    batches=train[torch.randint(len(train),(200,64),generator=g)]
    draws=torch.multinomial(p[batches.flatten()],2,replacement=True,generator=g).reshape(200,64,2)
    maximum,index=p.max(-1)
    conf=(maximum*15).round()/15
    q=((1-conf)/15)[:,None].expand(-1,16).clone()
    q.scatter_(1,index[:,None],conf[:,None])
    q2=F.one_hot(p.topk(2).indices,16).float().mean(1)
    def predict(i):
        h=e(x[i])+rel(r[i])
        return head(h+mem(h,x[i],r[i])[0])
    for i,y in zip(batches,draws,strict=True):
        z=predict(i).log_softmax(-1)
        loss=-z.gather(1,y).mean() if arm=='samples' else -((q if arm=='top_mass' else q2)[i]*z).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        kl=F.kl_div(predict(torch.where(held)[0]).log_softmax(-1),p[held],reduction='batchmean')
    return dict(seed=seed,arm=arm,kl=float(kl),bits=200*64*8)


def budget_grad(seed,arm,seconds=.075):
    g=np.random.default_rng(seed)
    target=g.normal(size=(128,8))
    ids=g.integers(128,size=(1024,8))
    w=g.normal(size=ids.shape)/np.sqrt(8)
    truth=(target[ids]*w[...,None]).sum(1)
    state=np.zeros_like(target)
    steps=scores=0
    start=time.process_time()
    while time.process_time()-start<seconds:
        b=g.integers(768,size=32)
        ix,wt=ids[b],w[b]
        unique=g.permutation(np.unique(ix))
        cand=unique if arm=='full' else unique[:32 if arm=='sample' else 8]
        mask=np.isin(ix,cand)
        residual=(state[ix]*wt[...,None]).sum(1)-truth[b]
        grad=np.zeros_like(state)
        np.add.at(grad,ix[mask],wt[mask,None]*np.broadcast_to(residual[:,None],(*wt.shape,8))[mask]/32)
        selected=cand[np.argsort(np.linalg.norm(grad[cand],axis=1))[-8:]]
        state[selected]-=.5*grad[selected]
        steps+=1
        scores+=len(cand)
    elapsed=time.process_time()-start
    mse=np.mean(((state[ids[768:]]*w[768:,:,None]).sum(1)-truth[768:])**2)
    return dict(seed=seed,arm=arm,cpu=elapsed,steps=steps,scores=scores,mse=float(mse))


def migration(seed,arm,charge):
    g=np.random.default_rng(seed)
    p=np.arange(1,129,dtype=float)**-.9
    p/=p.sum()
    req=np.concatenate([g.choice(128,512,p=np.roll(p,i*32)) for i in range(12)])
    count=np.zeros(128)
    cache=set()
    loads=misses=0
    for start in range(0,len(req),128):
        q=req[start:start+128]
        if start>=512:
            score=count.copy()
            if arm=='hysteresis':
                score[list(cache)]+=charge/20
            nxt=set(np.argsort(score,kind='stable')[-32:])
            loads+=len(nxt-cache)
            cache=nxt
        misses+=sum(int(j not in cache) for j in q)
        count=count*.5+np.bincount(q,minlength=128)
    return dict(seed=seed,arm=arm,charge=charge,misses=misses,loads=loads,cost=(20*misses+charge*loads)/len(req))


class MatchedAdapter(nn.Module):
    def __init__(self,base,arm):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.arm=arm
        self.mem=(nn.Sequential(nn.Linear(32,52,bias=False),nn.GELU(),nn.Linear(52,32))
                  if arm=='dense' else Memory('pkm',32,8,4))
        self.gate=nn.Parameter(torch.zeros(()))

    def forward(self,x):
        with torch.no_grad():
            h=self.base.hidden(x)
        z=self.mem(h) if self.arm=='dense' else self.mem(h.flatten(0,1),x.flatten(),x.flatten()%8)[0].reshape_as(h)
        return self.base.head(h+self.gate*z)


def adapter_pair(seed):
    torch.manual_seed(seed)
    base=Sequence('dense',32,4,1)
    tr=sequences(seed+30000,512)
    g=torch.Generator().manual_seed(seed+9)
    opt=torch.optim.AdamW(base.parameters(),lr=.003)
    def ce(model,b):
        return F.cross_entropy(model(b[:,:-1])[:,3:].flatten(0,1),b[:,4:].flatten())
    for _ in range(240):
        b=tr[torch.randint(len(tr),(16,),generator=g)]
        loss=ce(base,b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    before={k:v.clone() for k,v in base.state_dict().items()}
    data=sequences(seed+40000,512,1)
    roots={tuple(row) for row in torch.cat((tr,data))[:,:4].tolist()}
    def fresh(b):
        return b[torch.tensor([tuple(row) not in roots for row in b[:,:4].tolist()])]
    old,new=fresh(sequences(seed+50000,128)),fresh(sequences(seed+60000,128,1))
    with torch.no_grad():
        baseline=[float(ce(base,b)) for b in (old,new)]
    rows=[]
    for arm in ('dense','pkm'):
        torch.manual_seed(seed+11)
        model=MatchedAdapter(base,arm)
        params=[p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params)==3361
        opt=torch.optim.AdamW(params,lr=.01)
        g=torch.Generator().manual_seed(seed+12)
        start=time.process_time()
        for _ in range(150):
            b=data[torch.randint(len(data),(16,),generator=g)]
            loss=ce(model,b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        cpu=time.process_time()-start
        assert all(torch.equal(v,before[k]) for k,v in base.state_dict().items())
        with torch.no_grad():
            rows.append(dict(seed=seed,arm=arm,trainable=3361,cpu=cpu,old=float(ce(model,old)),
                                              new=float(ce(model,new)),baseline_old=baseline[0],
                                              baseline_new=baseline[1]))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error('output exists')
    torch.set_num_threads(1)
    start=time.process_time()
    seeds=DEV+CONFIRM
    result=dict(quotient=[quotient(s) for s in seeds],
                certificates=[certificate(s,c) for s,c in itertools.product(seeds,(False,True))],
                rollout=[rollout(s,a,m) for s in seeds for a,m in
                         [('dense','teacher'),('dense','soft'),('pkm','teacher'),
                         ('pkm','final_only'),('pkm','scheduled'),('pkm','soft')]],
                codec=[codec(s,a) for s,a in itertools.product(DEV,('samples','top_mass','top_two'))],
                gradient=[budget_grad(s,a) for s,a in itertools.product(seeds,('random','sample','full'))],
                migration=[migration(s,a,c) for s,a,c in itertools.product(seeds,('decay','hysteresis'),(4,20,80))],
                adapters=[r for s in seeds for r in adapter_pair(s)],
                hardware=dict(platform=platform.platform(),windows_qualified=False,
                              amd_npu_qualified=False,baby_goblin_qualified=False))
    result['cpu_seconds']=time.process_time()-start
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    main()
