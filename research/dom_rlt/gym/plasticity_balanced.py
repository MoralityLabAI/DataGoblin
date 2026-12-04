"""DOM-RLT-08 new readout acquisition with old-mechanism retention."""
import argparse,copy,json,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import gym
D=gym.D
ARMS=('full','anchor','frozen','guard','random_guard')
SEEDS=(701,709,719)
class Head(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(9,16),nn.ReLU(),nn.Linear(16,2))
    def forward(self,h,a):return self.net(torch.cat((h.sum(-2),a.float().unsqueeze(-1)),-1))
def new_target(w,d):return w['joint'][:,:,d-1]%2 ^ w['actions'][:,:,d]
@torch.no_grad()
def evaluate(m,head,m5,suite):
    out={}
    for d,w in suite.items():
        h=m.roll(w);a=w['actions'][:,:,d];new=head(h[:,:,d-1],a).argmax(-1)==new_target(w,d);old=m5.node(h[:,:,-1]).argmax(-1)==w['joint'][:,:,-1]//2
        out[str(d)]={'old_pair':int(old.all(1).sum()),'new_pair':int(new.all(1).sum()),'both_pair':int((old&new).all(1).sum()),'old_hits':old.tolist(),'new_hits':new.tolist()}
    return out

def fit(m,h,m5,arm,batches,tr,cal,dev,mask=None):
    o=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001);p=torch.optim.AdamW(h.parameters(),lr=.01,weight_decay=.001);ck={'0':evaluate(m,h,m5,dev)};rows=[];st=time.perf_counter()
    for i,(d,ids) in enumerate(batches):
        before=gym.guard_score(m,m5,cal);sd=copy.deepcopy(m.state_dict());od=copy.deepcopy(o.state_dict());w=m5.sub(tr[d],ids);z=m.roll(w,end=d);a=(torch.arange(len(ids))%2)[:,None].expand(-1,2);y=w['joint'][:,:,d-1]%2 ^ a;l=F.cross_entropy(h(z[:,:,-1],a).flatten(0,1),y.flatten());l+=(8 if arm=='anchor' else 0)*F.mse_loss(z,m5.truth(w)[:,:,:d]);o.zero_grad();p.zero_grad();l.backward();o.step();p.step();after=gym.guard_score(m,m5,cal)
        accept=after[0]>=before[0] and after[1]<=before[1]+.0005 if arm=='guard' else mask[i] if arm=='random_guard' else arm!='frozen'
        if not accept:m.load_state_dict(sd);o.load_state_dict(od)
        rows.append({'before':before,'proposed':after,'accepted':bool(accept)})
        if i+1 in (32,64):ck[str(i+1)]=evaluate(m,h,m5,dev)
    return {'checkpoints':ck,'trace':rows,'accepted':sum(x['accepted'] for x in rows),'proposals':64,'head_updates':64,'calibration_rollouts':256,'seconds':time.perf_counter()-st}

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);old=gym.load('dom04',a.prior04/'run.py');m5=gym.load('dom05',a.prior05/'run.py');raw=[json.loads(l) for l in a.corpus.read_text().splitlines()];assert gym.sha(a.corpus)==old.SHA
    tr={d:old.tensorize([(r['world'],[b['actions'] for b in r['branches']],r['query_actions']) for r in raw if r['depth']==d],d) for d in (4,6)};s=json.loads(a.suites.read_text());cal,dev=({d:old.tensorize(s[split][str(d)],d) for d in D} for split in ('cal','dev'));r4=json.loads((a.prior04/'results.json').read_text());t=next(x['tables'] for x in r4['fits'] if x['architecture']=='factor');assert t['relation']==t['toggle']==[[0,1],[1,0]];r={'source_sha256':gym.sha(Path(__file__)),'protocol_sha256':gym.sha(Path(__file__).with_name('BALANCED_PROTOCOL.md')),'suite_sha256':gym.sha(a.suites),'corpus_sha256':gym.sha(a.corpus),'fits':[],'paid_calls':0,'torch':torch.__version__};start=time.perf_counter()
    for seed in SEEDS:
        g=torch.Generator().manual_seed(seed+99);batches=[(d,torch.randperm(len(tr[d]['start']),generator=g)[:24]) for d in [4,6]*32];mask=None
        for arm in ARMS:
            torch.manual_seed(seed);m=m5.Cell().compile(t['relation'],t['toggle']);
            with torch.no_grad():
                for v in m.parameters():v.add_(torch.randn_like(v)*.002)
            h=Head();x=fit(m,h,m5,arm,batches,tr,cal,dev,mask)
            if arm=='guard':mask=[True]*x['accepted']+[False]*(64-x['accepted']);random.Random(seed+1000).shuffle(mask)
            x.update(seed=seed,arm=arm);r['fits'].append(x);print(seed,arm,x['accepted'],[(x['checkpoints']['64'][str(d)]['old_pair'],x['checkpoints']['64'][str(d)]['new_pair']) for d in D],flush=True);a.out.write_text(json.dumps(r,separators=(',',':'))+'\n')
    r['wall_seconds']=time.perf_counter()-start;a.out.write_text(json.dumps(r,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior04',type=Path,required=True);p.add_argument('--prior05',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--suites',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
