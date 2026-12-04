import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ARMS=('terminal','stepwise','marginal','static','conditional','shuffled')
SEEDS=(211,223,239); DEPTHS=(1,2,4,6,8,12); CHECKS=(30,90,240)
N=8; P=4; H=16; R=8; K=6; BATCH=12

def worlds(seed,n,cycles=False):
    rng=np.random.default_rng(seed)
    perms=np.empty((n,2,N),dtype=np.int64)
    for i in range(n):
        for j in range(2):
            p=rng.permutation(N)
            if cycles: perms[i,j,p]=np.roll(p,-1)
            else: perms[i,j]=p
    marks=rng.integers(2,size=(n,N),dtype=np.int64)
    starts=rng.integers(N,size=n,dtype=np.int64)
    acts=rng.integers(2,size=(n,P,12),dtype=np.int64)
    ys=np.empty_like(acts); fs=np.empty_like(acts); modes=np.empty_like(acts)
    def advance(i,x,m,a):
        y=int(perms[i,a^m,x]); return y,m^int(marks[i,y])
    for i in range(n):
        for j in range(P):
            x,m=int(starts[i]),0
            for k,a in enumerate(acts[i,j]):
                x,m=advance(i,x,m,int(a)); ys[i,j,k]=x; modes[i,j,k]=m
                f,b=advance(i,x,m,0); f,b=advance(i,f,b,1);fs[i,j,k]=f
    # Separate vectorized verifier.
    ix=np.arange(n)[:,None]; x=np.broadcast_to(starts[:,None],(n,P)).copy(); m=np.zeros_like(x)
    for k in range(12):
        x=perms[ix,acts[:,:,k]^m,x];m=m^marks[ix,x]
        assert np.array_equal(x,ys[:,:,k]) and np.array_equal(m,modes[:,:,k])
        y=perms[ix,m,x]; v=m^marks[ix,y]; y=perms[ix,1^v,y]; assert np.array_equal(y,fs[:,:,k])
    keys={hashlib.sha256(p.tobytes()+b.tobytes()+s.tobytes()).hexdigest() for p,b,s in zip(perms,marks,starts)}
    assert len(keys)==n
    return {**{k:torch.from_numpy(v) for k,v in dict(inv=np.argsort(perms,axis=2),marks=marks,starts=starts,acts=acts,targets=ys,future=fs).items()},'keys':keys}

def grab(h,ix): return h.gather(2,ix[...,None].expand(-1,-1,-1,h.shape[-1]))
def ce(x,y): return F.cross_entropy(x.reshape(-1,N),y.reshape(-1))
def sub(w,ids): return {k:v[ids] for k,v in w.items() if isinstance(v,torch.Tensor)}

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.init=nn.Linear(2,H);self.cell=nn.GRUCell(2*H+2,H);self.out=nn.Linear(H,1)
        # Seven local features: state, both 1-hop and all 4 possible 2-hop messages.
        self.feature=nn.Linear(7*H+1,H);self.base=nn.Linear(H,1)
        self.correct=nn.Sequential(nn.Linear(2*H,R),nn.SiLU(),nn.Linear(R,1))
    def forward(self,w,depth,arm):
        b=len(w['starts']); marks=w['marks'].float(); f=F.one_hot(w['starts'],N).float()
        h=torch.tanh(self.init(torch.stack((f,marks),-1)))[:,None].expand(-1,P+2,-1,-1).contiguous()
        mk=marks[:,None,:,None].expand(-1,P+2,-1,-1)
        i0=w['inv'][:,0,None,:].expand(-1,P+2,-1);i1=w['inv'][:,1,None,:].expand_as(i0)
        outs=[];preds=[]
        for k in range(depth):
            a=torch.cat((torch.full((b,1),.5),torch.zeros((b,1)),w['acts'][:,:,k].float()),1)[:,:,None,None].expand(-1,-1,N,-1)
            m0,m1=grab(h,i0),grab(h,i1)
            msg=torch.cat((m0,m1,a,mk),-1)
            h=self.cell(msg.reshape(-1,2*H+2),h.reshape(-1,H)).reshape(b,P+2,N,H)
            outs.append(self.out(h[:,2:]).squeeze(-1))
            if arm in ('marginal','static','conditional','shuffled') and k<5:
                m0,m1=grab(h,i0),grab(h,i1)
                q=torch.tanh(self.feature(torch.cat((h,m0,m1,grab(m0,i0),grab(m0,i1),grab(m1,i0),grab(m1,i1),mk),-1)))
                base=q[:,:1].expand(-1,P,-1,-1)
                if arm=='marginal': branch=base
                elif arm=='static': branch=q[:,1:2].expand_as(base)
                elif arm=='conditional': branch=q[:,2:]
                else: branch=q[:,2:].roll(1,1)
                preds.append((self.base(base)+self.correct(torch.cat((base,branch),-1))).squeeze(-1))
        return torch.stack(outs,2),torch.stack(preds,2) if preds else None

@torch.no_grad()
def evaluate(m,w,arm):
    m.eval();w=sub(w,slice(None));out,aux=m(w,12,arm)
    return dict(accuracy={str(d):float((out[:,:,d-1].argmax(-1)==w['targets'][:,:,d-1]).float().mean()) for d in DEPTHS},aux_ce=float(ce(aux,w['future'][:,:,:5])) if aux is not None else None)

def main(out):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r={'config':dict(seeds=SEEDS,arms=ARMS,depths=DEPTHS,checks=CHECKS,width=H,rank=R,train_depth=K,batch=BATCH,lr=.006,aux_weight=.5),'runs':[]}
    for seed in SEEDS:
        tr=worlds(seed*100+1,256);iid=worlds(seed*100+2,64);ood=worlds(seed*100+3,64,True)
        assert not (tr['keys']&iid['keys'] or tr['keys']&ood['keys'] or iid['keys']&ood['keys'])
        rng=np.random.default_rng(seed+99); batches=[torch.from_numpy(rng.choice(256,BATCH,replace=False)) for _ in range(CHECKS[-1])]
        for arm in ARMS:
            torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.001);t=0
            for step,ids in enumerate(batches,1):
                m.train();start=time.perf_counter();w=sub(tr,ids);outlog,aux=m(w,K,arm)
                loss=ce(outlog[:,:,-1],w['targets'][:,:,K-1])
                if arm=='stepwise': loss=loss+.5*ce(outlog[:,:,:-1],w['targets'][:,:,:K-1])
                elif aux is not None: loss=loss+.5*ce(aux,w['future'][:,:,:5])
                opt.zero_grad();loss.backward();opt.step();t+=time.perf_counter()-start
                if step in CHECKS:
                    rec=dict(seed=seed,arm=arm,step=step,fit_seconds=t,parameters=sum(p.numel() for p in m.parameters()),iid=evaluate(m,iid,arm),ood=evaluate(m,ood,arm))
                    r['runs'].append(rec);(out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
                    print(seed,arm,step,'ood8',round(rec['ood']['accuracy']['8'],4),'aux',rec['ood']['aux_ce'],flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='run');main(p.parse_args().out)
