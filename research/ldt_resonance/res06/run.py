"""RES-06: passive topology-shift observers in synthetic Boolean worlds."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'res05' if (HERE.parent/'res05').exists() else HERE.parent/'ldt-res-05'))
from mesh import oracle,brute,gen,train
def worlds(n,k,seed,seen,family):
    if family in ('random','ring'): return gen(n,k,seed,seen,family=='ring')
    rng=np.random.default_rng(seed); aa=[]; xx=[]
    while len(aa)<n:
        p=rng.permutation(k); m=np.zeros((k,k),bool)
        if family=='chain': m[p[1:],p[:-1]]=True
        elif family=='community':
            group=np.arange(k)//3; m=rng.random((k,k))<np.where(group[:,None]==group[None,:],.65,.025); m=m[p][:,p]
        else: raise ValueError(family)
        np.fill_diagonal(m,False); s=rng.random((k,k))<.4; a=np.stack([m&~s,m&s]); x=rng.random((k,2))<rng.uniform(.07,.32)
        if not x.any(): x[rng.integers(k),rng.integers(2)]=True
        key=hashlib.sha256(a.tobytes()).digest()
        if key in seen: continue
        seen.add(key); aa.append(a); xx.append(x)
    a=np.stack(aa); x=np.stack(xx); return tuple(torch.tensor(v,dtype=torch.float32) for v in (a,x,oracle(a,x)))
def join(*sets): return tuple(torch.cat(v) for v in zip(*sets))
def avg(a,z): return a@z/a.sum(-1,keepdim=True).clamp_min(1)
def twohop(a,z):
    u=avg(a[:,0],z); v=avg(a[:,1],z); return torch.cat([z,u,v,avg(a.sum(1),torch.cat([u,v],-1))],-1)
@torch.no_grad()
def extract(m,data):
    a,x,y=data; p,h=m(a,x,3); eligible=~y[:,2].bool().all(-1); target=y[:,-1].bool().all(-1)
    adjacency=a.sum(1); k=x.shape[1]; din=a.sum(-1).transpose(1,2); dout=a.sum(-2).transpose(1,2)
    degree=torch.cat([din,dout],-1); topo=torch.cat([degree,avg(adjacency,degree),degree.mean(1,keepdim=True).expand_as(degree),degree.std(1,keepdim=True).expand_as(degree)],-1)
    latent=twohop(a,h[:,2]); exact=twohop(a,y[:,2]); f={'latent':latent,'latent_topology':torch.cat([latent,topo],-1),'exact_topology':torch.cat([exact,topo],-1)}
    ids=torch.arange(len(x))[:,None].expand_as(eligible)[eligible].numpy(); return {key:v[eligible].numpy() for key,v in f.items()},target[eligible].numpy().astype(int),ids,len(x),y[:,4].bool().all(-1)[eligible].numpy()
def fit(x,y):
    s=StandardScaler().fit(x); model=LogisticRegression(class_weight='balanced',C=1,max_iter=500,random_state=0).fit(s.transform(x),y); return lambda v:model.predict_proba(s.transform(v))[:,1]
def rootmax(score,ids,n):
    out=np.full(n,-np.inf); np.maximum.at(out,ids,score); return out[np.isfinite(out)]
def calibrate(p,y,ids,n,alpha=.1):
    a=rootmax(np.where(y==1,1-p,p),ids,n); rank=int(np.ceil((len(a)+1)*(1-alpha))); return float(np.sort(a)[rank-1]) if rank<=len(a) else 1.
def metrics(p,y,ids,n,q):
    pred=p>=.5; pos=y==1; neg=~pos
    has0=p<=q; has1=1-p<=q; covered=np.where(pos,has1,has0); singleton=has0^has1; decided=has1
    rootmiss=rootmax((~covered).astype(float),ids,n); chosen=int(singleton.sum()); miss=singleton&pos&~decided; falsealarm=singleton&neg&decided
    return dict(n=len(y),pos=int(pos.sum()),bacc=float((pred[pos].mean()+(~pred[neg]).mean())/2),root_covered=int((rootmiss==0).sum()),roots=len(rootmiss),singleton=chosen,singleton_errors=int((singleton&(decided!=pos)).sum()),misses=int(miss.sum()),falsealarms=int(falsealarm.sum()),empty=int((~has0&~has1).sum()),q=q)
def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); start=time.time(); rng=np.random.default_rng(606)
    for _ in range(256):
        k=int(rng.integers(2,10)); a=rng.random((2,k,k))<.19; x=rng.random((k,2))<.21; assert np.array_equal(oracle(a[None],x[None])[0,-1],brute(a,x))
    seen=set(); tr=worlds(1200,6,6061,seen,'random'); dv=worlds(240,6,6062,seen,'random')
    random=worlds(600,6,6063,seen,'random'); ring=worlds(300,6,6064,seen,'ring'); mixed=join(tuple(v[:300] for v in random),ring)
    calr=worlds(300,6,6065,seen,'random'); call=worlds(150,6,6066,seen,'ring'); calm=join(tuple(v[:150] for v in calr),call)
    tests={name:worlds(400,k,6070+i,seen,fam) for i,(name,k,fam) in enumerate([('random',6,'random'),('ring',6,'ring'),('wide',9,'random'),('chain',9,'chain'),('community',9,'community')])}
    result=dict(experiment='RES-06',scope='synthetic passive prediction only; exact solver sole authority',unique_graphs=len(seen),oracle_checks=256,seeds=[17,29,43],controller_steps=400,arms=[],certificate={})
    for seed in result['seeds']:
        m=train(seed,'edge','trajectory',tr,dv,400); cached={k:extract(m,v) for k,v in tests.items()}
        for name,(f,y,ids,n,cert) in cached.items():
            assert not (cert&(y==0)).any(); result['certificate'][name]={'eligible':len(y),'positives':int(y.sum()),'certified':int(cert.sum())}
        for distribution,ds,cs in [('random',random,calr),('mixed',mixed,calm)]:
            f,y,_,_,_=extract(m,ds); cf,cy,ci,cn,_=extract(m,cs)
            for name,x in f.items():
                pred=fit(x,y); q=calibrate(pred(cf[name]),cy,ci,cn)
                row=dict(seed=seed,training=distribution,feature=name,dimensions=x.shape[1],test={})
                for split,(tf,ty,ti,tn,_) in cached.items(): row['test'][split]=metrics(pred(tf[name]),ty,ti,tn,q)
                if distribution=='mixed':
                    row['family_conditional']={}
                    for split,offset in [('random',0),('ring',150)]:
                        mask=(ci>=offset)&(ci<offset+150); cq=calibrate(pred(cf[name][mask]),cy[mask],ci[mask]-offset,150)
                        tf,ty,ti,tn,_=cached[split]; row['family_conditional'][split]=metrics(pred(tf[name]),ty,ti,tn,cq)
                result['arms'].append(row)
        print(seed,round(time.time()-start,2),flush=True)
    result['wall_s']=time.time()-start; (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
