"""RES-08: passive arrival/settling analysis on synthetic evidence graphs."""
import json, sys, time, importlib.util
from collections import deque
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent
for new,old in [('res05','ldt-res-05'),('res06','ldt-res-06')]:
    sys.path.insert(0,str(HERE.parent/(new if (HERE.parent/new).exists() else old)))
from mesh import oracle,brute,train
p=HERE.parent/('res06' if (HERE.parent/'res06').exists() else 'ldt-res-06')/'run.py'
spec=importlib.util.spec_from_file_location('res06_helpers',p); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
worlds=mod.worlds
H=64
T=4
EPS=[.01,.001,.0001]

def arrival(a,x):
    """Independent multi-source BFS on the signed two-channel lift. -1 = unreachable."""
    k=len(x); adj=[[] for _ in range(2*k)]
    for s,i,j in zip(*np.where(a)):
        for b in range(2): adj[2*j+b].append(2*i+(b^s))
    d=np.full(2*k,-1,dtype=int); q=deque(np.flatnonzero(x.reshape(-1)).tolist()); d[list(q)]=0
    while q:
        u=q.popleft()
        for v in adj[u]:
            if d[v]<0: d[v]=d[u]+1; q.append(v)
    return d.reshape(k,2)

def distances(a,x,y):
    d=np.stack([arrival(v,w) for v,w in zip(a,x)])
    expected=(d[:,None]>=0)&(d[:,None]<=np.arange(1,y.shape[1]+1)[None,:,None,None]); assert np.array_equal(expected,y)
    return d

def auc(score,label):
    return float(roc_auc_score(label.reshape(-1),score.reshape(-1))) if label.any() and (~label).any() else None

def med(x): return float(np.median(x)) if x.size else None

def exact_stats(d):
    tau=np.where((d>=0).all(-1),d.max(-1),-1); last=d.max(-1); closure=d.max((1,2))
    late=tau>T; late_any=last>T
    local_changed=(d==T).any(-1); graph_changed=local_changed.any(1)
    assert not ((closure>T)&~graph_changed).any()
    return dict(nodes=last.size,graphs=len(last),eventual_contradictions=int((tau>=0).sum()),late_contradictions=int(late.sum()),late_evidence_nodes=int(late_any.sum()),local_quiet_late_evidence=int((late_any&~local_changed).sum()),local_quiet_late_contradictions=int((late&~local_changed).sum()),graph_quiet_count=int((~graph_changed).sum()),graph_quiet_late_count=int(((closure>T)&~graph_changed).sum()),median_closure_pass=med(closure),max_closure_pass=int(closure.max()),median_contradiction_arrival=med(tau[tau>=0]),median_late_contradiction_arrival=med(tau[late]))

@torch.no_grad()
def evaluate(m,data,d):
    a,x,y=data; p,h=m(a,x,H); h0=torch.tanh(m.enc(x))[:,None]; h=torch.cat([h0,h],1)
    drift=(h[:,1:]-h[:,:-1]).square().mean(-1).sqrt().numpy() # index t-1 = change into pass t
    state=(p>=0).numpy(); exact=y.numpy().astype(bool); tau=np.where((d>=0).all(-1),d.max(-1),-1); last=d.max(-1)
    late=tau>T; future=last>T; eligible=(tau<0)|(tau>T)
    curr=state[:,T-1].all(-1); final=state[:,2*x.shape[1]-1].all(-1); terminal=exact[:,-1]
    early=state[:,T-1]; changed=np.any(state[:,1:]!=state[:,:-1],-1); times=np.arange(2,H+1)[None,:,None]
    output_last=np.where(changed,times,1).max(1)
    stable_wrong=late&~curr&(output_last<=T)&~state[:,-1].all(-1)
    result=dict(endpoint_node_accuracy=float((state[:,2*x.shape[1]-1]==terminal).all(-1).mean()),pass64_node_accuracy=float((state[:,-1]==terminal).all(-1).mean()),late_contradictions=int(late.sum()),late_predicted_at_pass4=int((late&curr).sum()),late_predicted_at_endpoint=int((late&final).sum()),late_stable_wrong=int(stable_wrong.sum()),median_output_last_change_late=med(output_last[late]),drift_auc_future_evidence=auc(drift[:,T-1],future),drift_auc_future_contradiction=auc(drift[:,T-1][eligible],late[eligible]),exact_local_change_auc_future_evidence=auc((d==T).any(-1),future),thresholds={})
    for eps in EPS:
        # Retrospective last above-threshold movement, finite horizon only.
        active=drift>eps; last_active=np.where(active,np.arange(1,H+1)[None,:,None],0).max(1)
        quiet=~active[:,T-1]; sustained=last_active<=T; late_quiet=quiet&late
        result['thresholds'][str(eps)]=dict(quiet_nodes=int(quiet.sum()),quiet_late=int(late_quiet.sum()),quiet_then_reactivate_late=int((late_quiet&~sustained).sum()),settled_late=int((late&sustained).sum()),settled_before_exact_arrival=int((late&(last_active<tau)).sum()),median_last_active_late=med(last_active[late]),median_last_active_all=med(last_active),tail_active_nodes=int(active[:,-16:].any(1).sum()))
    return result

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); start=time.time(); rng=np.random.default_rng(808)
    for _ in range(256):
        k=int(rng.integers(2,10)); a=rng.random((2,k,k))<.19; x=rng.random((k,2))<.21; y=oracle(a[None],x[None]); d=distances(a[None],x[None],y); assert np.array_equal(y[0,-1],brute(a,x)); assert (d.max()<=2*k-1)
    seen=set(); tr=worlds(1200,6,8081,seen,'random'); dv=worlds(240,6,8082,seen,'random')
    tests={name:worlds(400,k,8090+i,seen,fam) for i,(name,k,fam) in enumerate([('random',6,'random'),('ring',6,'ring'),('wide',9,'random'),('chain',9,'chain'),('community',9,'community'),('wide_ring',12,'ring')])}
    ds={k:distances(*(v.numpy().astype(bool) for v in data)) for k,data in tests.items()}
    out=dict(experiment='RES-08',scope='synthetic passive descriptive analysis; exact solver sole authority',seeds=[17,29,43],steps=400,passes=H,prefix=T,thresholds=EPS,unique_graphs=len(seen),oracle_checks=256,exact={k:exact_stats(v) for k,v in ds.items()},arms=[])
    for seed in out['seeds']:
        for sup in ['endpoint','trajectory']:
            m=train(seed,'edge',sup,tr,dv,out['steps']); row=dict(seed=seed,supervision=sup,test={k:evaluate(m,v,ds[k]) for k,v in tests.items()}); out['arms'].append(row); print(seed,sup,round(time.time()-start,2),flush=True)
    out['wall_s']=time.time()-start; (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': main()
