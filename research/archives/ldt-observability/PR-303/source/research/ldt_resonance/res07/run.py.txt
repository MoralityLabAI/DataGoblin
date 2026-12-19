"""RES-07: passive finite-prefix time and frequency summaries, synthetic only."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
for new,old in [('res05','ldt-res-05'),('res06','ldt-res-06')]:
    sys.path.insert(0,str(HERE.parent/(new if (HERE.parent/new).exists() else old)))
from mesh import oracle,brute,train
# Both studies have run.py; import the RES-06 generator by explicit path.
import importlib.util
p=HERE.parent/('res06' if (HERE.parent/'res06').exists() else 'ldt-res-06')/'run.py'
spec=importlib.util.spec_from_file_location('res06_helpers',p); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
worlds,join,avg,twohop,fit=mod.worlds,mod.join,mod.avg,mod.twohop,mod.fit
H=4

def summaries(v):
    # v: graph, time, node, coordinate. No samples beyond H.
    last=v[:,-1]; mu=v.mean(1); d=v[:,1:]-v[:,:-1]
    fft=torch.fft.rfft(v-v.mean(1,keepdim=True),dim=1,norm='ortho').abs()
    return {'last':last,'time':torch.cat([last,mu,last-v[:,0],d.square().mean(1).sqrt()],-1),
            'spectral':torch.cat([last,mu,fft[:,1],fft[:,2]],-1),
            'history':v.transpose(1,2).flatten(2)}

@torch.no_grad()
def extract(m,data):
    a,x,y=data; _,h=m(a,x,H); _,hh=m(a,x,2*x.shape[1]); assert torch.equal(h,hh[:,:H])
    eligible=~y[:,H-1].bool().all(-1); target=y[:,-1].bool().all(-1)[eligible].numpy()
    adj=a.sum(1); degree=torch.cat([a.sum(-1).transpose(1,2),a.sum(-2).transpose(1,2)],-1)
    topo=torch.cat([degree,avg(adj,degree),degree.mean(1,keepdim=True).expand_as(degree),degree.std(1,keepdim=True).expand_as(degree)],-1)
    latent=torch.stack([twohop(a,h[:,i]) for i in range(H)],1)
    exact=torch.stack([twohop(a,y[:,i]) for i in range(H)],1)
    fs=summaries(latent); fs['exact_history']=summaries(exact)['history']
    features={name:torch.cat([v,topo],-1)[eligible].numpy() for name,v in fs.items()}
    ids=torch.arange(len(x))[:,None].expand_as(eligible)[eligible].numpy()
    cert=y[:,H+1].bool().all(-1)[eligible].numpy(); assert not (cert&~target).any()
    return features,target,ids,len(x),cert

def score(p,y):
    return {'bacc':float((p[y].mean()+(~p[~y]).mean())/2), 'tp':int((p&y).sum()),'tn':int((~p&~y).sum()),'pos':int(y.sum()),'neg':int((~y).sum())}

def paired_bootstrap(preds,y,ids,n,seed):
    # Average across the fixed three training seeds, bootstrap graph lineages only.
    a=np.stack(preds['spectral']); b=np.stack(preds['time']); d=(a==y).mean(0)-(b==y).mean(0)
    pos=np.bincount(ids[y],minlength=n); neg=np.bincount(ids[~y],minlength=n)
    dp=np.bincount(ids[y],weights=d[y],minlength=n); dn=np.bincount(ids[~y],weights=d[~y],minlength=n)
    rng=np.random.default_rng(seed); res=[]
    for _ in range(2000):
        ix=rng.integers(n,size=n); p=pos[ix].sum(); q=neg[ix].sum()
        if p and q: res.append(.5*(dp[ix].sum()/p+dn[ix].sum()/q))
    return {'delta_bacc':float(.5*(dp.sum()/pos.sum()+dn.sum()/neg.sum())), 'graph_bootstrap_95':np.quantile(res,[.025,.975]).tolist(),'replicates':len(res)}

def tail_metrics(h):
    # Fixed-input recurrence after the exact symbolic closure has settled.
    t=h[:,-16:].flatten(2).double()
    lag1=(t[:,1:]-t[:,:-1]).square().mean(-1).sqrt()
    amplitude=lag1.mean(1)
    out={'n':len(t),'median_step_rms':float(amplitude.median()),'max_step_rms':float(amplitude.max()),
         'nonstationary':int((lag1.amax(1)>1e-3).sum()),'persistent_periods':{}}
    for p in (2,3,4):
        residual=(t[:,p:]-t[:,:-p]).square().mean(-1).sqrt().mean(1)
        mask=(lag1.amin(1)>1e-3)&(residual<.1*amplitude)
        out['persistent_periods'][str(p)]=int(mask.sum())
    return out

@torch.no_grad()
def relaxation(m,data):
    a,x,y=data; p,h=m(a,x,64); r=tail_metrics(h)
    pred=p>=0; target=y[:,-1].bool(); end=pred[:,2*x.shape[1]-1]
    r['endpoint_node_accuracy']=float((end==target).all(-1).float().mean())
    r['pass64_node_accuracy']=float((pred[:,-1]==target).all(-1).float().mean())
    r['tail_decision_changes']=int((pred[:,-16:]!=pred[:,-1:]).any((1,2,3)).sum())
    return r

def checks():
    rng=np.random.default_rng(707)
    for _ in range(256):
        k=int(rng.integers(2,10)); a=rng.random((2,k,k))<.19; x=rng.random((k,2))<.21
        assert np.array_equal(oracle(a[None],x[None])[0,-1],brute(a,x))
    # Power/magnitude cannot distinguish time reversal; full complex transform can reconstruct.
    v=torch.tensor([0.,1.,3.,2.]); w=v.flip(0); assert not torch.equal(v,w)
    z=torch.fft.rfft(v); assert torch.allclose(z.abs(),torch.fft.rfft(w).abs()); assert torch.allclose(torch.fft.irfft(z,n=4),v)

    fixed=torch.ones(1,64,1,1); period2=torch.tensor([0.,1.]).repeat(32).reshape(1,64,1,1)
    assert tail_metrics(fixed)['persistent_periods']['2']==0
    assert tail_metrics(period2)['persistent_periods']['2']==1

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); start=time.time(); checks(); seen=set()
    tr=worlds(1200,6,7071,seen,'random'); dv=worlds(240,6,7072,seen,'random')
    obs=join(worlds(600,6,7073,seen,'random'),worlds(600,6,7074,seen,'ring'))
    tests={name:worlds(400,k,7080+i,seen,fam) for i,(name,k,fam) in enumerate([('random',6,'random'),('ring',6,'ring'),('wide',9,'random'),('chain',9,'chain'),('community',9,'community')])}
    result=dict(experiment='RES-07',scope='passive synthetic logic; no decision authority',unique_graphs=len(seen),oracle_checks=256,passes=H,seeds=[17,29,43],steps=400,arms=[],certificate={},paired={})
    allpred={s:{k:[] for k in ['spectral','time']} for s in tests}; labels={}
    for seed in result['seeds']:
        m=train(seed,'edge','trajectory',tr,dv,result['steps']); f,y,_,_,_=extract(m,obs); models={k:fit(v,y.astype(int)) for k,v in f.items()}
        row={'seed':seed,'dimensions':{k:v.shape[1] for k,v in f.items()},'test':{},'relaxation':{}}
        for split,data in tests.items():
            tf,ty,ti,tn,cert=extract(m,data); labels[split]=(ty,ti,tn)
            result['certificate'][split]={'eligible':len(ty),'positives':int(ty.sum()),'pass6_positive_certificates':int(cert.sum())}
            row['test'][split]={}; row['relaxation'][split]=relaxation(m,data)
            for name,model in models.items():
                p=model(tf[name])>=.5; row['test'][split][name]=score(p,ty)
                if name in allpred[split]: allpred[split][name].append(p)
        result['arms'].append(row); print(seed,round(time.time()-start,2),flush=True)
    for i,split in enumerate(tests): result['paired'][split]=paired_bootstrap(allpred[split],*labels[split],seed=7090+i)
    result['wall_s']=time.time()-start; (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
