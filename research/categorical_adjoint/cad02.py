"""CAD-02: matrix-free VJP for a tied causal attention block (CPU)."""
import json
import math
import time

import torch


def params(seed, d=8, m=12, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    shapes = dict(embed=(16, d), q=(d,d), k=(d,d), v=(d,d), o=(d,d),
                  gate=(d,m), up=(d,m), down=(m,d), read=(d,4))
    p = {k: torch.randn(s, generator=g, dtype=dtype) / math.sqrt(s[0]) for k,s in shapes.items()}
    p.update(n1=torch.ones(d,dtype=dtype), n2=torch.ones(d,dtype=dtype))
    return p


def norm(x, gamma):
    r = (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    return x*r*gamma, (x,r,gamma)


def norm_vjp(c, a):
    x,r,g = c
    u = a*g
    return r*u - x*r**3*(x*u).mean(-1,keepdim=True), (a*x*r).sum((0,1))


def rope(x, inverse=False):
    # x: [batch, heads, sequence, head_dim]; fixed rotary position embedding.
    n,d = x.shape[-2:]
    pos = torch.arange(n,dtype=x.dtype,device=x.device)[:,None]
    freq = 10000**(-torch.arange(0,d,2,dtype=x.dtype,device=x.device)/d)
    a = pos*freq * (-1 if inverse else 1)
    c,s = a.cos(),a.sin()
    u,v = x[...,0::2],x[...,1::2]
    return torch.stack((u*c-v*s,u*s+v*c),-1).flatten(-2)


def heads(x):
    b,n,d = x.shape
    return x.reshape(b,n,2,d//2).transpose(1,2)


def unheads(x):
    b,h,n,d = x.shape
    return x.transpose(1,2).reshape(b,n,h*d)


def wg(x,a):
    return x.flatten(0,1).T @ a.flatten(0,1)


def step(h,p):
    x,n1 = norm(h,p['n1'])
    q,k = (rope(heads(x@p[w])) for w in ('q','k'))
    v = heads(x@p['v'])
    mask = torch.ones(h.shape[1],h.shape[1],dtype=torch.bool,device=h.device).triu(1)
    s = (q @ k.transpose(-1,-2))/math.sqrt(q.shape[-1])
    a = s.masked_fill(mask,-torch.inf).softmax(-1)
    z = unheads(a@v)
    r = h + 0.2*(z@p['o'])
    y,n2 = norm(r,p['n2'])
    g,u = y@p['gate'],y@p['up']
    sig = g.sigmoid()
    m = g*sig*u
    return r+0.2*(m@p['down']), (x,n1,q,k,v,a,z,y,n2,g,u,sig,m)


def pull(c,p,d):
    x,n1,q,k,v,a,z,y,n2,g,u,sig,m = c
    dw = {'down':wg(m,0.2*d)}
    dm = 0.2*d@p['down'].T
    dg,du = dm*u*sig*(1+g*(1-sig)),dm*g*sig
    dw.update(gate=wg(y,dg),up=wg(y,du))
    dy = dg@p['gate'].T+du@p['up'].T
    dr,dw['n2'] = norm_vjp(n2,dy)
    dr = dr+d
    dw['o'] = wg(z,0.2*dr)
    dz = heads(0.2*dr@p['o'].T)
    da,dv = dz@v.transpose(-1,-2),a.transpose(-1,-2)@dz
    ds = a*(da-(da*a).sum(-1,keepdim=True))/math.sqrt(q.shape[-1])
    dq,dk = ds@k,ds.transpose(-1,-2)@q
    dx = torch.zeros_like(x)
    for name,value in (('q',unheads(rope(dq,True))),('k',unheads(rope(dk,True))),('v',unheads(dv))):
        dw[name] = wg(x,value)
        dx += value@p[name].T
    dh,dw['n1'] = norm_vjp(n1,dx)
    return dr+dh,dw


def read_loss(h,p,target):
    # Final-token classifier; include an auxiliary loss at every loop visit.
    logits = h[:,-1]@p['read']
    loss = torch.nn.functional.cross_entropy(logits,target)
    return loss, logits


def read_pull(h,p,target,weight):
    loss,logits = read_loss(h,p,target)
    a = logits.softmax(-1)-torch.nn.functional.one_hot(target,4)
    a *= weight/h.shape[0]
    dh = torch.zeros_like(h)
    dh[:,-1] = a@p['read'].T
    return weight*loss,dh,h[:,-1].T@a


def reference(p,ids,target,depth):
    w = {k:v.detach().clone().requires_grad_() for k,v in p.items()}
    h = w['embed'][ids]
    loss = h.new_zeros(())
    for t in range(depth):
        h,_ = step(h,w)
        visit_loss,_ = read_loss(h,w,target)
        loss = loss+visit_loss*(1.0 if t==depth-1 else 0.1/depth)
    return loss.detach(),dict(zip(w,torch.autograd.grad(loss,tuple(w.values())),strict=True))


@torch.no_grad()
def explicit(p,ids,target,depth,interval):
    """Checkpoint every interval visits; recompute each segment exactly once.

    interval=1 stores every VJP cache; interval>1 retains only boundaries.
    Count unique backing storage bytes of retained forward tensor state;
    excludes parameters, grads, outputs, allocator and temporary workspace.
    """
    if not 1 <= interval <= depth:
        raise ValueError('invalid checkpoint interval')
    h = p['embed'][ids]
    checkpoints = {0:h}
    tape = []
    for t in range(depth):
        h,c = step(h,p)
        if interval==1:
            tape.append((h,c))
        elif (t+1)%interval==0 and t+1<depth:
            checkpoints[t+1]=h
    def tensors(obj):
        if isinstance(obj,torch.Tensor):
            yield obj
        elif isinstance(obj,(tuple,list)):
            for item in obj:
                yield from tensors(item)
    parameter_ptrs = {v.untyped_storage().data_ptr() for v in p.values()}

    def nbytes(obj):
        unique = {x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for x in tensors(obj)}
        return sum(n for ptr,n in unique.items() if ptr not in parameter_ptrs)
    retained = nbytes([*checkpoints.values(),tape,h])
    peak = retained
    del c
    grad = {k:torch.zeros_like(v) for k,v in p.items()}
    adj = torch.zeros_like(h)
    loss = h.new_zeros(())
    for start in reversed(range(0,depth,interval)):
        stop = min(start+interval,depth)
        if interval==1:
            segment = [tape.pop()]
        else:
            h = checkpoints[start]
            segment = []
            for _ in range(start,stop):
                h,c = step(h,p)
                segment.append((h,c))
            peak = max(peak,nbytes([*checkpoints.values(),segment]))
        for t,(h,c) in zip(reversed(range(start,stop)),reversed(segment),strict=True):
            visit_loss,dh,dw = read_pull(h,p,target,1.0 if t==depth-1 else 0.1/depth)
            loss += visit_loss
            grad['read'] += dw
            adj,g = pull(c,p,adj+dh)
            for k,v in g.items():
                grad[k] += v
        del segment,c,h
    grad['embed'].index_add_(0,ids.flatten(),adj.flatten(0,1))
    return loss,grad,retained,peak


def parity():
    rows=[]
    for seed in (11,23,37):
        p=params(seed)
        gen=torch.Generator().manual_seed(seed+100)
        ids=torch.randint(0,16,(2,7),generator=gen)
        y=torch.randint(0,4,(2,),generator=gen)
        for depth in (1,2,4,8,16,32,64):
            ref_loss,g=reference(p,ids,y,depth)
            for interval in sorted({1,min(4,depth),min(8,depth),depth}):
                t=time.perf_counter()
                a,v,retained,peak=explicit(p,ids,y,depth,interval)
                error=max((v[k]-g[k]).abs().max().item() for k in g)
                diff=math.sqrt(sum((v[k]-g[k]).square().sum().item() for k in g))
                rel=diff/math.sqrt(sum(z.square().sum().item() for z in g.values()))
                assert abs((ref_loss-a).item())<1e-10 and error<1e-10,(seed,depth,interval,error)
                rows.append(dict(seed=seed,depth=depth,interval=interval,max_abs=error,relative=rel,
                                 retained_bytes=retained,accounted_peak_bytes=peak,seconds=time.perf_counter()-t))
    return rows


def data(task):
    # Exhaustive distinct worlds/query pairs; split before training.
    codes = torch.arange(1024)
    q = (codes % 4)[:,None]
    f = ((codes[:,None] // (4**torch.arange(1,5))) % 4)
    ids = torch.cat((4*torch.arange(4)[None,:]+f,q),dim=1)
    if task=='pointer':
        target = f.gather(1,f.gather(1,q)).flatten()
    elif task=='xor_repair':
        target = (f.gather(1,(q+1)%4) ^ f.gather(1,(q+2)%4)).flatten()
    else:
        raise ValueError(task)
    order = torch.randperm(len(codes),generator=torch.Generator().manual_seed(9001))
    return ids[order[:512]],target[order[:512]],ids[order[512:768]],target[order[512:768]]


def train(seed,arm,task,steps=160):
    p=params(seed,d=16,m=24,dtype=torch.float64)
    x,y,a,b=data(task)
    # Fixed deterministic shuffled batches for both arms, same objective and updates.
    gen=torch.Generator().manual_seed(seed+5000)
    m={k:torch.zeros_like(v) for k,v in p.items()}
    v={k:torch.zeros_like(t) for k,t in p.items()}
    start=time.perf_counter()
    for t in range(1,steps+1):
        idx=torch.randint(0,len(x),(32,),generator=gen)
        if arm=='autograd':
            _,g=reference(p,x[idx],y[idx],4)
        else:
            _,g,_,_=explicit(p,x[idx],y[idx],4,2)
        for k in p:
            m[k]=0.9*m[k]+0.1*g[k]
            v[k]=0.999*v[k]+0.001*g[k].square()
            p[k]-=0.003*(m[k]/(1-0.9**t))/((v[k]/(1-0.999**t)).sqrt()+1e-8)
    elapsed=time.perf_counter()-start
    with torch.no_grad():
        h=p['embed'][a]
        for _ in range(4):
            h,_=step(h,p)
        loss,logits=read_loss(h,p,b)
        accuracy=(logits.argmax(-1)==b).double().mean().item()
    return p,dict(seed=seed,arm=arm,task=task,seconds=elapsed,loss=loss.item(),accuracy=accuracy)


def main():
    torch.set_num_threads(1)
    start=time.perf_counter()
    rows=parity()
    training=[]
    for task in ('pointer','xor_repair'):
        for seed in (11,23,37):
            p,a=train(seed,'autograd',task)
            q,b=train(seed,'explicit',task)
            delta=max((p[k]-q[k]).abs().max().item() for k in p)
            assert delta<1e-8,(seed,task,delta)
            training.append(dict(reference=a,explicit=b,parameter_max_abs=delta))
    result=dict(torch=torch.__version__,parity=rows,training=training,seconds=time.perf_counter()-start)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
