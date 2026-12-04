"""Forced rollback and causal adapter controls on fresh procedural roots."""
import argparse
import copy
import json
from pathlib import Path
import torch
from gym import Model, R, V, ar, cycle, digest, fit, fit_draft, nll, teacher_data, worlds, ce
from contracts import exhaustive

@torch.no_grad()
def rollback(m,rows):
    total=0;max_error=0.;max_logit=0.
    for p in rows[:8,:12].split(1):
        ls,c,_=m(p);z=ls[-1][:,-1:];target=ar(m,p,9)[:,p.shape[1]:]
        for width in (1,2,4,8):
            for mismatch in range(width+1):
                pr=target[:,:width].clone()
                if mismatch<width: pr[:,mismatch]=(pr[:,mismatch]+1)%V
                out,k,cc,zz=cycle(m,p,pr,c,z)
                assert k==mismatch and torch.equal(out,target[:,:k+1])
                fl,fc,_=m(torch.cat((p,out),1))
                max_logit=max(max_logit,float((zz-fl[-1][:,-1:]).abs().max()))
                for ca,cb in zip(cc,fc):
                    for a,b in zip(ca,cb):
                        assert a.shape==b.shape
                        max_error=max(max_error,float((a-b).abs().max()))
                        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
                total+=1
    return {'forced_cases':total,'max_kv_abs_error':max_error,'max_logit_abs_error':max_logit}

@torch.no_grad()
def draft_metrics(m,d,p,y,tr=True):
    z=d(m,p,m(p)[1][-1],tr=tr);pred=z.argmax(-1);match=(pred==y).cumprod(1)
    return {'prefix_accept':float(match.sum(1).float().mean()),'per_horizon_agreement':(pred==y).float().mean(0).tolist(),'draft_nll':float(ce(z,y))}

@torch.no_grad()
def mask_component(d,indices):
    clone=copy.deepcopy(d);clone.up.weight[:,indices]=0;return clone

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=160);ap.add_argument('--draft-steps',type=int,default=160);ap.add_argument('--seed',type=int,default=712);ap.add_argument('--out',default='qualification.json');a=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(a.seed);used=set();train=worlds(384,a.seed,used);dev=worlds(64,a.seed+1,used);test=worlds(64,a.seed+2,used);initial=Model();res={'seed':a.seed,'roots':{'train':len(train),'dev':len(dev),'test':len(test)},'steps':a.steps,'draft_steps':a.draft_steps,'modes':{}}
    for mode in ('final','all_depth','mtp'):
        m=fit(initial,train,a.steps,mode,a.seed+3);m.requires_grad_(False);before=digest(m);p,y=teacher_data(m,train);dp,dy=teacher_data(m,dev);tp,ty=teacher_data(m,test);d=fit_draft(m,p,y,a.draft_steps,-1,True,a.seed+4)
        base=draft_metrics(m,d,dp,dy);effects=[]
        for i in range(8):
            masked=mask_component(d,[i]);effects.append(draft_metrics(m,masked,dp,dy)['draft_nll']-base['draft_nll'])
        ranked=sorted(range(8),key=lambda i:effects[i],reverse=True);best=ranked[:2]
        # Choose a norm-matched rank-two sham from the other components, on dev only.
        import itertools
        norms=(d.up.weight.norm(dim=0)*d.down.weight.norm(dim=1)).detach();target=float(norms[best].square().sum())
        pairs=list(itertools.combinations([i for i in range(8) if i not in best],2));sham=min(pairs,key=lambda x:abs(float(norms[list(x)].square().sum())-target))
        entry={'nll':nll(m,test),'intact':draft_metrics(m,d,tp,ty),'dev_component_effects':effects,'ranked_components':best,'sham_components':sham,'selected_norm2':target,'sham_norm2':float(norms[list(sham)].square().sum()),'selected_ablation':draft_metrics(m,mask_component(d,best),tp,ty),'sham_ablation':draft_metrics(m,mask_component(d,list(sham)),tp,ty),'teacher_greedy_first_token_accuracy':float((ty[:,0]==test[:,12]).float().mean()),'teacher_unchanged':before==digest(m)}
        if mode=='all_depth':entry['rollback']=rollback(m,test)
        res['modes'][mode]=entry;print(mode,json.dumps(entry),flush=True)
    res['sampling']=exhaustive();Path(a.out).write_text(json.dumps(res,indent=2)+'\n');print(res['sampling'])

if __name__=='__main__': main()
