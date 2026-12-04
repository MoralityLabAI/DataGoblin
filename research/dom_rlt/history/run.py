import argparse, collections, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ARMS=('terminal','stepwise','marginal','static','conditional','shuffled')
DEPTHS=(1,2,4,6,8,12)
SEEDS=(101,127,157)
N=8; P=4; H=12; R=4; TRAIN_DEPTH=6; STEPS=120; BATCH=12

def make_worlds(seed, size, cycles=False):
    rng=np.random.default_rng(seed)
    perms=[]
    for _ in range(size):
        pair=[]
        for _ in range(2):
            order=rng.permutation(N)
            if cycles:
                perm=np.empty(N,dtype=np.int64); perm[order]=np.roll(order,-1)
            else: perm=order
            pair.append(perm)
        perms.append(pair)
    perms=np.array(perms,dtype=np.int64)
    starts=rng.integers(N,size=size,dtype=np.int64)
    acts=rng.integers(2,size=(size,P,12),dtype=np.int64)
    targets=np.empty_like(acts); future=np.empty_like(acts)
    for b in range(size):
        for p in range(P):
            x=int(starts[b])
            for k,a in enumerate(acts[b,p]):
                x=int(perms[b,a,x]); targets[b,p,k]=x
                future[b,p,k]=perms[b,1,perms[b,0,x]]
    # Independent vectorized oracle replay.
    x=np.broadcast_to(starts[:,None],(size,P)).copy(); i=np.arange(size)[:,None]
    for k in range(12):
        x=perms[i,acts[:,:,k],x]
        assert np.array_equal(x,targets[:,:,k])
        assert np.array_equal(perms[i,1,perms[i,0,x]],future[:,:,k])
    keys={hashlib.sha256(p.tobytes()+s.tobytes()).hexdigest() for p,s in zip(perms,starts)}
    assert len(keys)==size
    return dict(perms=torch.from_numpy(perms),inv=torch.from_numpy(np.argsort(perms,axis=2)),starts=torch.from_numpy(starts),acts=torch.from_numpy(acts),targets=torch.from_numpy(targets),future=torch.from_numpy(future),keys=keys)

def exact_entropy(world):
    ent=[]
    for k in range(1,7):
        values=[]
        for perm,start in zip(world['perms'].numpy(),world['starts'].numpy()):
            counts=collections.Counter()
            for path in itertools.product((0,1),repeat=k):
                x=int(start)
                for a in path:x=int(perm[a,x])
                y=int(perm[1,perm[0,x]])
                counts[y]+=1
            probs=np.array(list(counts.values()))/(2**k)
            values.append(float(-(probs*np.log2(probs)).sum()))
        ent.append(float(np.mean(values)))
    return ent

def grab(h, indices):
    return h.gather(2,indices[...,None].expand(-1,-1,-1,h.shape[-1]))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.init=nn.Linear(1,H)
        self.cell=nn.GRUCell(H,H)
        self.out=nn.Linear(H,1)
        self.base=nn.Linear(H,1)
        self.correct=nn.Sequential(nn.Linear(2*H,R),nn.SiLU(),nn.Linear(R,1))
    def forward(self,w,depth,mode,patch=False):
        inv,starts,acts=w['inv'],w['starts'],w['acts']; B=len(starts)
        h=torch.tanh(self.init(F.one_hot(starts,N).float()[...,None]))[:,None].expand(-1,P+2,-1,-1).contiguous()
        idx0=inv[:,0,None,:].expand(-1,P+2,-1); idx1=inv[:,1,None,:].expand_as(idx0)
        outs=[]; preds=[]
        for k in range(depth):
            m0,m1=grab(h,idx0),grab(h,idx1)
            actual=torch.where(acts[:,:,k,None,None]==0,m0[:,2:],m1[:,2:])
            msg=torch.cat(((m0[:,:1]+m1[:,:1])*0.5,m0[:,1:2],actual),dim=1)
            h=self.cell(msg.reshape(-1,H),h.reshape(-1,H)).reshape(B,P+2,N,H)
            if patch and k==2:
                h=torch.cat((h[:,:2],h[:,2:].roll(1,1)),dim=1)
            outs.append(self.out(h[:,2:]).squeeze(-1))
            if mode in ('marginal','static','conditional','shuffled') and k<5:
                q=grab(grab(h,idx0),idx1)
                base=q[:,:1].expand(-1,P,-1,-1)
                if mode=='marginal': branch=base
                elif mode=='static': branch=q[:,1:2].expand_as(base)
                elif mode=='conditional': branch=q[:,2:]
                else: branch=q[:,2:].roll(1,1)
                pred=self.base(base)+self.correct(torch.cat((base,branch),-1))
                preds.append(pred.squeeze(-1))
        return torch.stack(outs,2),torch.stack(preds,2) if preds else None

def sub(w,ids): return {k:v[ids] for k,v in w.items() if isinstance(v,torch.Tensor)}
def ce(logit,label): return F.cross_entropy(logit.reshape(-1,N),label.reshape(-1))

@torch.no_grad()
def evaluate(model,world,arm):
    model.eval(); w=sub(world,slice(None)); out,aux=model(w,12,arm)
    acc={str(d):float((out[:,:,d-1].argmax(-1)==w['targets'][:,:,d-1]).float().mean()) for d in DEPTHS}
    patched,_=model(w,12,'terminal',patch=True)
    divergent=w['targets'][:,:,2]!=w['targets'][:,:,2].roll(1,1)
    orig=w['targets'][:,:,2].roll(1,1).clone(); pp=w['perms']; ii=torch.arange(len(orig))[:,None]
    for k in range(3,12):orig=pp[ii,w['acts'][:,:,k],orig]
    assert torch.equal(orig!=w['targets'][:,:,11],divergent)
    clean=out[:,:,11].argmax(-1); swapped=patched[:,:,11].argmax(-1)
    return dict(accuracy=acc,aux_ce=float(ce(aux,w['future'][:,:,:5])) if aux is not None else None,
                swap=dict(n=int(divergent.sum()),clean_correct=int(((clean==w['targets'][:,:,11])&divergent).sum()),patched_original_correct=int(((swapped==w['targets'][:,:,11])&divergent).sum()),patched_counterfactual_correct=int(((swapped==orig)&divergent).sum())))

def main(out_dir):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    config=dict(seeds=SEEDS,arms=ARMS,width=H,rank=R,train_depth=TRAIN_DEPTH,steps=STEPS,batch=BATCH,lr=.008,aux_weight=.5,depths=DEPTHS)
    results={'config':config,'exact':{},'runs':[]}
    for seed in SEEDS:
        train=make_worlds(seed*100+1,192); iid=make_worlds(seed*100+2,64); ood=make_worlds(seed*100+3,64,True)
        assert not (train['keys']&iid['keys'] or train['keys']&ood['keys'] or iid['keys']&ood['keys'])
        results['exact'][str(seed)]=dict(marginal_entropy_bits=exact_entropy(iid),conditional_entropy_bits=[0]*6,oracle_graph_count=64,split_overlap=0)
        rng=np.random.default_rng(seed+99); batches=[torch.from_numpy(rng.choice(192,BATCH,replace=False)) for _ in range(STEPS)]
        for arm in ARMS:
            torch.manual_seed(seed); model=Model(); opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.001)
            start=time.perf_counter(); model.train()
            for ids in batches:
                w=sub(train,ids); logits,aux=model(w,TRAIN_DEPTH,arm)
                loss=ce(logits[:,:,-1],w['targets'][:,:,TRAIN_DEPTH-1])
                if arm=='stepwise':loss=loss+.5*ce(logits[:,:,:-1],w['targets'][:,:,:TRAIN_DEPTH-1])
                elif aux is not None:loss=loss+.5*ce(aux,w['future'][:,:,:5])
                opt.zero_grad();loss.backward();opt.step()
            seconds=time.perf_counter()-start
            result=dict(seed=seed,arm=arm,fit_seconds=seconds,parameters=sum(p.numel() for p in model.parameters()),iid=evaluate(model,iid,arm),ood=evaluate(model,ood,arm))
            results['runs'].append(result)
            (out_dir/'results.json').write_text(json.dumps(results,indent=2)+'\n')
            print(seed,arm,'ood8',round(result['ood']['accuracy']['8'],4),'aux',result['ood']['aux_ce'],'sec',round(seconds,2),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='run');args=ap.parse_args();main(args.out)
