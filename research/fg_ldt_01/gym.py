"""CPU synthetic reference for FG-LDT-01; not a production Floodgates port."""
import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import time
from fractions import Fraction as Q
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

V,D,R,K,T=20,32,4,8,32
ACTIONS=[(1,0),(2,0),(4,0),(8,0),(4,1),(8,1),(8,2)]

def worlds(n,seed,used):
    rng=random.Random(seed); rows=[]
    while len(rows)<n:
        f=rng.randrange(4); a=[rng.randrange(16) for _ in range(6)]; key=(f,*a)
        if key in used: continue
        used.add(key)
        while len(a)<T-1:
            z=[a[-6],(a[-1]+a[-3])%16,a[-1]^a[-4],(a[-2]+a[-5]+len(a)%3)%16][f]
            a.append(z)
        rows.append([16+f]+a)
    return torch.tensor(rows)

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.norm=nn.LayerNorm(D); self.qkv=nn.Linear(D,3*D); self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
    def forward(self,h,cache=None):
        q,k,v=self.qkv(self.norm(h)).chunk(3,-1)
        off=0 if cache is None else cache[0].shape[1]
        if cache is not None: k=torch.cat((cache[0],k),1); v=torch.cat((cache[1],v),1)
        mask=torch.arange(k.shape[1])[None,:]<=off+torch.arange(q.shape[1])[:,None]
        h=h+self.out((q@k.transpose(-1,-2)/math.sqrt(D)).masked_fill(~mask,-torch.inf).softmax(-1)@v)
        return h+self.ff(h),(k,v)

class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(V+1,D); self.pos=nn.Embedding(128,D); self.block=Block(); self.norm=nn.LayerNorm(D); self.head=nn.Linear(D,V); self.mtp=nn.Linear(D,(K-1)*V)
    def initial(self,x,off=0): return self.emb(x)+self.pos(torch.arange(off,off+x.shape[1]))
    def forward(self,x,caches=None):
        h=self.initial(x,0 if caches is None else caches[0][0].shape[1]); ls=[]; cs=[]; hs=[]
        for r in range(R):
            h,c=self.block(h,None if caches is None else caches[r]); hn=self.norm(h); ls.append(self.head(hn)); cs.append(c); hs.append(hn)
        return ls,cs,hs

class Draft(nn.Module):
    def __init__(self):
        super().__init__(); self.slots=nn.Parameter(torch.zeros(K,D)); self.down=nn.Linear(D,8,bias=False); self.up=nn.Linear(8,D,bias=False); self.transport=nn.Linear(D,D,bias=False); nn.init.eye_(self.transport.weight); nn.init.zeros_(self.up.weight)
    def forward(self,m,p,c,w=K,e=0,tr=False,ablate=None):
        k,v=c
        if tr: v=self.transport(v)
        if ablate is not None: v=v-(v@ablate)@ablate.T
        h=m.initial(torch.full((len(p),w),V,dtype=torch.long),p.shape[1])+self.slots[:w]
        h,_=m.block(h,(k,v)); h=h+self.up(self.down(h))
        for _ in range(e): h,_=m.block(h,(k,v))
        return m.head(m.norm(h))

def ce(z,y): return F.cross_entropy(z.reshape(-1,V),y.reshape(-1))

def fit(initial,train,steps,mode,seed):
    m=copy.deepcopy(initial); opt=torch.optim.AdamW(m.parameters(),lr=.003); g=torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x=train[torch.randint(len(train),(24,),generator=g)]; ls,_,hs=m(x[:,:-1]); y=x[:,1:]; loss=ce(ls[-1],y)
        if mode!='final': loss=loss+.3*sum(ce(z,y) for z in ls[:-1])/(R-1)
        if mode=='mtp':
            targets=torch.stack([x[:,j:j+T-K] for j in range(2,K+1)],2)
            loss=loss+.1*sum(ce(m.mtp(h[:,:T-K]).reshape(len(x),T-K,K-1,V),targets) for h in hs)/R
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

@torch.no_grad()
def nll(m,x): return [float(ce(z,x[:,1:])) for z in m(x[:,:-1])[0]]

@torch.no_grad()
def teacher_data(m,rows):
    p=rows[:,:12]; seq=p; ys=[]
    for _ in range(K):
        z=m(seq)[0][-1][:,-1].argmax(-1,keepdim=True); ys.append(z); seq=torch.cat((seq,z),1)
    return p,torch.cat(ys,1)

def fit_draft(m,p,y,steps,depth,tr,seed):
    torch.manual_seed(seed); d=Draft(); opt=torch.optim.AdamW(d.parameters(),lr=.008)
    with torch.no_grad(): c=m(p)[1][depth]
    for _ in range(steps):
        ix=torch.randint(len(p),(32,)); loss=ce(d(m,p[ix],tuple(a[ix] for a in c),tr=tr),y[ix]); opt.zero_grad(); loss.backward();opt.step()
    return d.eval()

@torch.no_grad()
def cycle(m,p,prop,c,z):
    ls,pc,_=m(prop,c); target=torch.cat((z,ls[-1]),1).argmax(-1); k=int((prop==target[:,:-1]).cumprod(1).sum())
    out=torch.cat((prop[:,:k],target[:,k:k+1]),1); end=p.shape[1]+k
    ac=[(a[:,:end],b[:,:end]) for a,b in pc]; ls,cc,_=m(out[:,-1:],ac)
    return out,k,cc,ls[-1][:,-1:]

@torch.no_grad()
def ar(m,p,n):
    ls,c,_=m(p);z=ls[-1][:,-1:]
    for _ in range(n):
        a=z.argmax(-1);p=torch.cat((p,a),1);ls,c,_=m(a,c);z=ls[-1][:,-1:]
    return p

def features(z,c):
    prob=z.softmax(-1);v=prob.topk(2,-1).values
    return [1.,float(v[...,0].mean()),float((v[...,0]-v[...,1]).mean()),float(-(prob*prob.clamp_min(1e-12).log()).sum(-1).mean()),float(c[-1][1].square().mean().sqrt())]

def score(n,w,e): return n/(2*R+1+e+.12*w*R)

@torch.no_grad()
def records(m,d,rows):
    xx=[];yy=[]
    for p in rows[:,:12].split(1):
        ls,c,_=m(p);z=ls[-1][:,-1:];xx.append(features(z,c));y=[]
        for w,e in ACTIONS:
            prop=d(m,p,c[-1],w,e,True).argmax(-1);out,_,_,_=cycle(m,p,prop,c,z);y.append(score(out.shape[1],w,e))
        yy.append(y)
    return torch.tensor(xx),torch.tensor(yy)

def fit_policy(x,y):
    mean=x.mean(0);scale=x.std(0).clamp_min(.01);u=(x-mean)/scale;u[:,0]=1
    return mean,scale,torch.linalg.solve(u.T@u+.5*torch.eye(u.shape[1]),u.T@y)

def predict(policy,x):
    mean,scale,coef=policy;u=(x-mean)/scale;u[...,0]=1;return (u@coef).argmax(-1)

@torch.no_grad()
def run(m,d,rows,arm,baseline,policy,basis,sham,n=12):
    tokens=matches=cycles=0; parity=True;elapsed=0.
    for ix,p in enumerate(rows[:,:12].split(1)):
        start=time.perf_counter();seq=p.clone();ls,c,_=m(seq);z=ls[-1][:,-1:]
        while seq.shape[1]<p.shape[1]+n:
            rem=p.shape[1]+n-seq.shape[1];w=min(K,rem);e=0;k=0
            if arm=='AR': out=z.argmax(-1);ls,c,_=m(out,c);z=ls[-1][:,-1:]
            else:
                if arm=='lookup':
                    ids=(seq[0,:-1]==seq[0,-1]).nonzero().flatten();j=int(ids[-1])+1 if len(ids) else seq.shape[1]-1;prop=seq[:,j:j+w]
                elif arm=='shallow_sequential':
                    tmp=seq;ps=[]
                    for _ in range(w):
                        a=m(tmp)[0][0][:,-1].argmax(-1,keepdim=True);ps.append(a);tmp=torch.cat((tmp,a),1)
                    prop=torch.cat(ps,1)
                elif arm=='oracle':
                    candidates=[]
                    for aw,ae in ACTIONS:
                        pr=d(m,seq,c[-1],min(aw,rem),ae,True).argmax(-1);oo,_,_,_=cycle(m,seq,pr,c,z);candidates.append((score(min(oo.shape[1],rem),min(aw,rem),ae),pr))
                    prop=max(candidates,key=lambda a:a[0])[1]
                else:
                    if arm=='policy': w,e=ACTIONS[int(predict(policy,torch.tensor(features(z,c))))];w=min(w,rem)
                    if arm=='elastic': e=2
                    depth=0 if arm=='shallow_cache' else -1;tr=arm not in ('shallow_cache','deep_cache'); ab=basis if arm=='spectral_ablate' else sham if arm=='random_ablate' else None
                    prop=d(m,seq,c[depth],w,e,tr,ab).argmax(-1)
                out,k,c,z=cycle(m,seq,prop,c,z)
            out=out[:,:rem];seq=torch.cat((seq,out),1);tokens+=out.numel();matches+=min(k,rem);cycles+=1
        elapsed+=time.perf_counter()-start;parity &= bool(torch.equal(seq,baseline[ix]))
    return dict(tokens=tokens,accepted_draft=matches,cycles=cycles,committed_per_cycle=tokens/cycles,cpu_wall_seconds=elapsed,tokens_per_second=tokens/elapsed,greedy_parity=parity)

def exact_checks():
    ps=[tuple(Q(x,4) for x in (a,b,4-a-b)) for a in range(5) for b in range(5-a)]; checks=0
    for p,q in itertools.product(ps,repeat=2):
        accepted=[min(a,b) for a,b in zip(p,q)]; reject=1-sum(accepted);residual=[max(a-b,0) for a,b in zip(p,q)]
        assert sum(residual)==reject
        for i in range(3): assert accepted[i]+(Q(0) if reject==0 else reject*residual[i]/reject)==p[i]
        checks+=1
    return checks

def digest(m): return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in m.state_dict().values())).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=100);ap.add_argument('--draft-steps',type=int,default=120);ap.add_argument('--seed',type=int,default=711);ap.add_argument('--out',default='results.json');a=ap.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);used=set()
    train=worlds(384,a.seed,used);dev=worlds(48,a.seed+1,used);test=worlds(32,a.seed+2,used);initial=Model();report={'seed':a.seed,'steps':a.steps,'draft_steps':a.draft_steps,'exact_distribution_cases':exact_checks(),'roots':{'train':len(train),'dev':len(dev),'test':len(test)},'parameters':sum(p.numel() for p in initial.parameters()),'teacher_nll':{}};models={}
    for mode in ('final','all_depth','mtp'):
        m=fit(initial,train,a.steps,mode,a.seed+3);models[mode]=m;report['teacher_nll'][mode]={'dev':nll(m,dev),'test':nll(m,test)};print(mode,report['teacher_nll'][mode],flush=True)
    m=models['all_depth'];m.requires_grad_(False);before=digest(m);p,y=teacher_data(m,train);drafts={}
    for name,depth,tr in [('shallow_cache',0,False),('deep_cache',-1,False),('transport',-1,True)]: drafts[name]=fit_draft(m,p,y,a.draft_steps,depth,tr,a.seed+4)
    dx,dy=records(m,drafts['transport'],dev);policy=fit_policy(dx,dy);xx,yy=records(m,drafts['transport'],test);pred=predict(policy,xx)
    report['controller']={'test_surrogate_reward':float(yy.gather(1,pred[:,None]).mean()),'fixed_dev_choice_reward':float(yy[:,int(dy.mean(0).argmax())].mean()),'oracle_reward':float(yy.max(1).values.mean()),'test_actions':torch.bincount(pred,minlength=len(ACTIONS)).tolist(),'actions':ACTIONS}
    with torch.no_grad():
        v=m(train[:,:12])[1][-1][1].reshape(-1,D);_,_,vh=torch.linalg.svd(v-v.mean(0),full_matrices=False);basis=vh[:4].T;torch.manual_seed(a.seed+5);sham=torch.linalg.qr(torch.randn(D,4)).Q
    baseline=[ar(m,p,12) for p in test[:,:12].split(1)];report['arms']={}
    for arm in ('AR','lookup','shallow_sequential','shallow_cache','deep_cache','transport','elastic','policy','spectral_ablate','random_ablate','oracle'):
        report['arms'][arm]=run(m,drafts.get(arm,drafts['transport']),test,arm,baseline,policy,basis,sham);print(arm,report['arms'][arm],flush=True)
    report['verifier_unchanged']=before==digest(m);report['verifier_sha256']=before;report['torch_version']=str(torch.__version__);Path(a.out).write_text(json.dumps(report,indent=2)+'\n')
    assert all(x['greedy_parity'] for x in report['arms'].values()) and report['verifier_unchanged']

if __name__=='__main__': main()
