"""Passive distributed observability on synthetic signed evidence graphs."""
import json,time
from pathlib import Path
import numpy as np
import torch
from mesh import oracle,brute,gen,train

def mean(a,z): return a@z/a.sum(-1,keepdim=True).clamp_min(1)
def features(a,h):
    z=h[:,2]; u=mean(a[:,0],z); v=mean(a[:,1],z)
    return {'local':z,'history':torch.cat([h[:,i] for i in range(3)],-1),'global':torch.cat([z,z.mean(1,keepdim=True).expand_as(z),z.amax(1,keepdim=True).expand_as(z)],-1),'neighbors':torch.cat([z,u,v],-1),'two_hop':torch.cat([z,u,v,mean(a.sum(1),torch.cat([u,v],-1))],-1)}
@torch.no_grad()
def extract(m,data):
    a,x,y=data; p,h=m(a,x,3); eligible=~y[:,2].bool().all(-1); target=y[:,-1].bool().all(-1)[eligible]
    f=features(a,h); f['logits']=p[:,2]; f.update({'exact_'+k:v for k,v in features(a,y[:,:3]).items()})
    return {k:v[eligible] for k,v in f.items()},target
def fit(z,y):
    mu=z.mean(0); sd=z.std(0).clamp_min(.01); z=(z-mu)/sd; z=torch.cat([z,torch.ones(len(z),1)],1); y=y.float(); w=torch.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    b=torch.linalg.solve(z.T@(z*w[:,None])+torch.eye(z.shape[1])*.03,z.T@(w*y)); return mu,sd,b
def score(z,y,p):
    mu,sd,b=p; pred=((z-mu)/sd)@b[:-1]+b[-1]>.5; tp=int((pred&y).sum()); tn=int((~pred&~y).sum()); pos=int(y.sum()); neg=len(y)-pos
    return dict(bacc=(tp/pos+tn/neg)/2,tp=tp,tn=tn,pos=pos,neg=neg,dimension=z.shape[1])
def gramian(m,data,seed):
    rng=np.random.default_rng(seed+909); rows=[]; k=data[1].shape[1]; h=m.h; n=k*h
    for i in rng.choice(len(data[0]),12,replace=False):
        a=data[0][i:i+1]; x=data[1][i:i+1]; j=int(rng.integers(k)); ids=[j,*rng.choice([l for l in range(k) if l!=j],2,replace=False)]
        with torch.no_grad(): z=m(a,x,1)[1][:,-1].flatten()
        def step(v): return m.step(v.reshape(1,k,h),a,x).flatten()
        J1=torch.func.jacrev(step)(z).detach().double(); J2=torch.func.jacrev(step)(step(z)).detach().double(); phi=[torch.eye(n,dtype=torch.float64),J1,J2@J1]; C=torch.eye(n,dtype=torch.float64).reshape(k,h,n)
        full=torch.cat(phi,0); local=torch.cat([C[j]@p for p in phi],0); spatial=C[ids].reshape(3*h,n)@phi[-1]; distributed=torch.cat([C[ids].reshape(3*h,n)@p for p in phi],0)
        def stat(A):
            s=torch.linalg.svdvals(A).square(); w=s/s.sum().clamp_min(1e-30); return [float(s.sum()/full.square().sum()),float(torch.exp(-(w*w.clamp_min(1e-30).log()).sum()))]
        rows.append({name:stat(mat) for name,mat in [('local_history',local),('three_nodes_final',spatial),('three_nodes_history',distributed),('full_history',full)]})
    return rows
def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); start=time.time(); rng=np.random.default_rng(505)
    for _ in range(256):
        k=int(rng.integers(2,10)); a=rng.random((2,k,k))<.19; x=rng.random((k,2))<.21; assert np.array_equal(oracle(a[None],x[None])[0,-1],brute(a,x))
    seen=set(); tr=gen(1200,6,5051,seen); dv=gen(240,6,5052,seen); sets={'test':gen(500,6,5053,seen),'ring':gen(500,6,5054,seen,True),'wide':gen(500,9,5055,seen)}
    out=dict(experiment='RES-05',scope='synthetic logic only; exact oracle retains authority',steps=400,seeds=[17,29,43],oracle_checks=256,unique_graphs=len(seen),arms=[])
    for seed in out['seeds']:
        for sup in ['endpoint','trajectory']:
            m=train(seed,'edge',sup,tr,dv,out['steps']); f,y=extract(m,tr); co={k:fit(v,y) for k,v in f.items()}; row=dict(seed=seed,supervision=sup,observer={},endpoint={},gramian=gramian(m,sets['test'],seed))
            for name,data in sets.items():
                f,y=extract(m,data); row['observer'][name]={k:score(v,y,co[k]) for k,v in f.items()}
                with torch.no_grad(): row['endpoint'][name]=float(((m(data[0],data[1])[0][:,-1]>=0)==data[2][:,-1].bool()).all(-1).float().mean())
            out['arms'].append(row); out['wall_s']=time.time()-start; Path('results.json').write_text(json.dumps(out,indent=2)); print(seed,sup,round(out['wall_s'],1),flush=True)
if __name__=='__main__': main()
