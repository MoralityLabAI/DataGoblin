import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def oracle(a,x):
    z=x.copy(); hist=[]
    for _ in range(2*x.shape[1]):
        z=z|((a[:,0].astype('int16')@z.astype('int16'))>0)|((a[:,1].astype('int16')@z[...,::-1].astype('int16'))>0); hist.append(z.copy())
    assert np.array_equal(hist[-1],hist[-2]); return np.stack(hist,1)
def brute(a,x):
    k=len(x); r=np.eye(2*k,dtype=bool)
    for s,i,j in zip(*np.where(a)):
        for b in range(2): r[2*j+b,2*i+(b^s)]=True
    for i in range(2*k): r|=r[:,i,None]&r[None,i,:]
    return (x.reshape(-1,1)&r).any(0).reshape(k,2)
def gen(n,k,seed,seen,ring=False):
    rng=np.random.default_rng(seed); aa=[]; xx=[]
    while len(aa)<n:
        if ring:
            m=rng.random((k,k))<.06; p=rng.permutation(k); m[p,np.roll(p,1)]=True
        else: m=rng.random((k,k))<rng.uniform(.08,.38)
        np.fill_diagonal(m,False); s=rng.random((k,k))<.4; a=np.stack([m&~s,m&s]); x=rng.random((k,2))<rng.uniform(.07,.32)
        if not x.any(): x[rng.integers(k),rng.integers(2)]=True
        key=hashlib.sha256(a.tobytes()).digest()
        if key in seen: continue
        seen.add(key); aa.append(a); xx.append(x)
    a=np.stack(aa); x=np.stack(xx); return tuple(torch.tensor(v,dtype=torch.float32) for v in (a,x,oracle(a,x)))
class Mesh(nn.Module):
    def __init__(self,mode,h=12):
        super().__init__(); self.mode=mode; self.h=h; self.enc=nn.Linear(2,h); self.cell=nn.Sequential(nn.Linear(3*h+2,2*h),nn.Tanh(),nn.Linear(2*h,h)); self.head=nn.Linear(h,2)
    def step(self,z,a,x):
        if self.mode=='local': u=v=torch.zeros_like(z)
        elif self.mode=='pool': u=z.mean(1,keepdim=True).expand_as(z); v=torch.zeros_like(z)
        else: u=a[:,0]@z; v=a[:,1]@z
        return torch.tanh(self.cell(torch.cat([z,u,v,x],-1)))
    def forward(self,a,x,passes=None):
        z=torch.tanh(self.enc(x)); hist=[]
        for _ in range(2*x.shape[1] if passes is None else passes): z=self.step(z,a,x); hist.append(z)
        h=torch.stack(hist,1); return self.head(h),h

def state(b): return b[...,0].long()+2*b[...,1].long()
def bacc(p,y):
    p=p.bool(); y=y.bool(); return float((p[y].float().mean()+(~p[~y]).float().mean())/2) if y.any() and (~y).any() else None

def train(seed,mode,sup,tr,dv,steps):
    torch.manual_seed(seed); m=Mesh(mode); opt=torch.optim.AdamW(m.parameters(),lr=.003); rng=torch.Generator().manual_seed(seed+101); bestv=1e9
    for t in range(steps):
        ix=torch.randint(len(tr[0]),(64,),generator=rng); a,x,y=[v[ix] for v in tr]; p,_=m(a,x); loss=F.binary_cross_entropy_with_logits(p[:,-1],y[:,-1]);
        if sup=='trajectory': loss+=F.binary_cross_entropy_with_logits(p,y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
        if (t+1)%100==0 or t==steps-1:
            with torch.no_grad(): v=F.binary_cross_entropy_with_logits(m(dv[0],dv[1])[0][:,-1],dv[2][:,-1]).item()
            if v<bestv: bestv=v; best={k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(best); return m.eval()
