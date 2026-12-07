"""Experimental opt-in causal lookup and loop-temperature adapters (PyTorch)."""
import math
import torch
from torch import nn

class CausalMemory(nn.Module):
    def __init__(self,width,rows=1024,dim=32,loops=3,orders=(2,3,4)):
        super().__init__()
        if min(width,rows,dim,loops)<1 or not orders or min(orders)<1:raise ValueError('invalid dimensions')
        self.rows,self.orders=rows,tuple(orders)
        self.tables=nn.ModuleList([nn.Embedding(rows,dim) for _ in orders])
        self.proj=nn.Linear(dim*len(orders),width,bias=False)
        self.gates=nn.ModuleList([nn.Linear(width,1) for _ in range(loops)])
        for g in self.gates:nn.init.zeros_(g.weight);nn.init.constant_(g.bias,-4.)
    def addresses(self,ids,mask=None,segments=None):
        if ids.ndim!=2 or ids.dtype!=torch.long:raise ValueError('ids must be int64 [B,L]')
        valid=torch.ones_like(ids,dtype=torch.bool) if mask is None else mask.bool()
        if valid.shape!=ids.shape or (segments is not None and segments.shape!=ids.shape):raise ValueError('mask/segment shape')
        if ids.shape[1]==0:raise ValueError('empty sequence')
        # A window may not cross padding or a segment boundary.
        values=[torch.where(valid,ids+1,0)];alive=valid
        for lag in range(1,max(self.orders)):
            prev=torch.zeros_like(ids);ok=torch.zeros_like(valid)
            if lag<ids.shape[1]:
                prev[:,lag:]=ids[:,:-lag]+1;ok[:,lag:]=valid[:,:-lag]
                if segments is not None:ok[:,lag:]&=segments[:,lag:]==segments[:,:-lag]
            alive=alive&ok;values.append(torch.where(alive,prev,0))
        out=[]
        for n in self.orders:
            h=torch.zeros_like(ids)
            for v in reversed(values[:n]):h=(h*131+v)%2147483647
            out.append(h%self.rows)
        return torch.stack(out,-1),valid
    def read(self,ids,mask=None,segments=None):
        a,valid=self.addresses(ids,mask,segments)
        device=self.proj.weight.device;dtype=self.proj.weight.dtype
        x=torch.cat([t(a[...,j].to(t.weight.device)).to(device=device,dtype=dtype) for j,t in enumerate(self.tables)],-1)
        return self.proj(x)*valid.to(device)[...,None]
    def forward(self,h,memory,loop,enabled=True):
        if not enabled:return h
        if not 0<=loop<len(self.gates):raise ValueError('loop out of range')
        if h.shape!=memory.shape:raise ValueError('memory shape')
        return h+torch.sigmoid(self.gates[loop](h))*memory.to(h)

class ThermoRouter(nn.Module):
    def __init__(self,width,loops,beta_max=4.):
        super().__init__()
        if beta_max<1 or loops<1:raise ValueError('invalid bound')
        self.bound=math.log(beta_max);self.heads=nn.ModuleList([nn.Linear(width,1) for _ in range(loops)])
        for h in self.heads:nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)
    def forward(self,state,logits,loop):
        if not 0<=loop<len(self.heads):raise ValueError('loop out of range')
        beta=torch.exp(self.bound*torch.tanh(self.heads[loop](state)))
        return logits*beta,beta

def smoke():
    torch.manual_seed(1);m=CausalMemory(16,rows=37,dim=4,loops=3);ids=torch.randint(0,30,(2,9));h=torch.randn(2,9,16,requires_grad=True)
    full=m.read(ids);prefix=m.read(ids[:,:5]);torch.testing.assert_close(full[:,:5],prefix)
    changed=ids.clone();changed[:,5:]+=40;torch.testing.assert_close(full[:,:5],m.read(changed)[:,:5])
    assert torch.equal(m(h,full,0,False),h)
    mask=torch.ones_like(ids,dtype=torch.bool);mask[:,0]=False;masked=m.read(ids,mask);assert torch.count_nonzero(masked[:,0])==0
    seg=torch.zeros_like(ids);seg[:,4:]=1;alter=ids.clone();alter[:,:4]+=20;torch.testing.assert_close(m.read(ids,segments=seg)[:,4:],m.read(alter,segments=seg)[:,4:])
    m(h,full,1).square().mean().backward();assert m.tables[0].weight.grad.abs().sum()>0
    t=ThermoRouter(16,3);z=torch.randn(2,9,7);scaled,beta=t(h.detach(),z,0);torch.testing.assert_close(scaled,z);assert torch.all(beta==1)
    print('PASS: causal prefix, future mutation, segment isolation, masked positions, exact bypass, gradients, unit initial temperature')
if __name__=='__main__':smoke()
