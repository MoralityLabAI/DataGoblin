"""DOM-RLT-06/07 CPU finite-world gym."""
import argparse, copy, hashlib, importlib.util, itertools, json, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
D=(6,10,16,32,64)
SEEDS=(601,607,613)
ARMS=('local_teacher','local_shuffled','compiled_terminal','compiled_anneal','compiled_guard','compiled_random_guard')
PARTS=((1,1,2,2,2),(2,2,2,2),(2,2,4),(2,3,3),(2,6),(3,5),(4,4),(8,))
OLD={((2,2,2,2),(2,2,2,2)),((2,2,2,2),(2,2,4)),((2,2,2,2),(8,)),((1,1,2,2,2),(2,2,2,2)),((2,3,3),(2,3,3)),((2,2,2,2),(2,3,3))}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def history(w,d,q):
    p,b=w['permutations'],w['switch_marks'];states={(w['start'],0):()}
    for _ in range(d):
        nxt={}
        for (n,m),h in states.items():
            for a in (0,1):
                j=p[a^m][n];nxt.setdefault((j,m^b[j]),h+(a,))
        states=nxt
    def end(n,m):
        for a in q:n=p[a^m][n];m^=b[n]
        return n
    for n in range(8):
        if (n,0) in states and (n,1) in states and end(n,0)!=end(n,1):return (states[n,0],states[n,1])
    return None

def suites(old,raw):
    forbidden={old.family(r['world']) for r in raw}|OLD;seen={digest(r['world']) for r in raw};out={};meta={};records={}
    for split,n,seed in [('cal',32,61001),('dev',64,61002)]:
        rows={d:[] for d in D};families=[];roots=[];rng=random.Random(seed)
        for fam in itertools.combinations_with_replacement(PARTS,2):
            if fam in forbidden:continue
            tmp=[];local=set()
            for _ in range(2048):
                w={'permutations':[old.perm(x,rng) for x in fam],'switch_marks':rng.choices([0,1],k=8),'start':rng.randrange(8)};key=digest(w)
                if key in seen or key in local:continue
                q=tuple(rng.choices([0,1],k=2));hs={d:history(w,d,q) for d in D}
                if not all(hs.values()):continue
                local.add(key);tmp.append((w,q,hs,key))
                if len(tmp)==n//2:break
            if len(tmp)!=n//2:continue
            forbidden.add(fam);families.append(fam);seen.update(local);roots.extend(x[3] for x in tmp)
            for w,q,hs,key in tmp:
                for d,h in hs.items():
                    t=[old.walk(w,a+q) for a in h];assert all(x==old.independent(w,a+q) for a,x in zip(h,t));assert t[0][d-1][0]==t[1][d-1][0] and t[0][d-1][1]!=t[1][d-1][1] and t[0][-1][0]!=t[1][-1][0]
                    rows[d].append((w,h,q))
            if len(families)==2:break
        assert len(roots)==n
        records[split]={str(d):r for d,r in rows.items()};out[split]={d:old.tensorize(rows[d],d) for d in D};meta[split]={'families':families,'roots':roots,'sha256':digest(records[split])}
    return out,meta,records

def pretrain(m5,seed,shuffled,R,T):
    torch.manual_seed(seed);m=m5.Cell();o=torch.optim.AdamW(m.parameters(),lr=.01);g=torch.Generator().manual_seed(seed+800);sh=torch.Generator().manual_seed(seed+801);st=time.perf_counter()
    for _ in range(256):
        x=torch.zeros(128,26);idx=torch.randint(0,2,(128,3),generator=g);amp=torch.rand(128,3,generator=g)
        for j in range(3):x[torch.arange(128),j*8+idx[:,j]]=amp[:,j]
        x[:,-2:]=torch.randint(0,2,(128,2),generator=g).float();y=torch.zeros(128,8)
        for a,b,k in itertools.product(range(2),repeat=3):
            z=(x[:,-2]==a)&(x[:,-1]==b);y[z,T[k][b]]+=x[z,R[a][k]*8+k]
        perm=torch.randperm(128,generator=sh);target=y[perm] if shuffled else y
        l=8*F.mse_loss(m(x),target);o.zero_grad();l.backward();o.step()
    return m,time.perf_counter()-st

@torch.no_grad()
def evals(m,m5,suite,depths=D,raw=False):
    res={}
    for d in depths:
        w=suite[d];h=m.roll(w);y=w['joint'];p=m5.node(h[:,:,-1]).argmax(-1);hit=p==y[:,:,-1]//2
        mode=h[:,:,d-1,:,:2].sum(-2).argmax(-1)==y[:,:,d-1]%2
        res[str(d)]={'pair':int(hit.all(1).sum()),'branch':int(hit.sum()),'mode':int(mode.sum()),'mse':float(F.mse_loss(h,m5.truth(w))),'roots':len(hit)}
        if raw:res[str(d)]['hits']=hit.tolist()
    return res

def guard_score(m,m5,suite):
    z=evals(m,m5,suite,(16,32));return sum(r['pair'] for r in z.values()),sum(r['mse'] for r in z.values())/2

def fit(m,m5,arm,batches,tr,cal,dev,random_mask=None):
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001);start=time.perf_counter();ck={'0':evals(m,m5,dev,raw=True)};trace=[]
    for step,(d,ids) in enumerate(batches):
        before=guard_score(m,m5,cal);sd=copy.deepcopy(m.state_dict());od=copy.deepcopy(opt.state_dict())
        w=m5.sub(tr[d],ids);h=m.roll(w);y=w['joint'];l=F.cross_entropy(m5.node(h[:,:,-1]).flatten(0,1),(y[:,:,-1]//2).flatten());weight=max(0.,1-step/96) if arm=='compiled_anneal' else 0.
        l+=weight*8*F.mse_loss(h,m5.truth(w));opt.zero_grad();l.backward();opt.step();after=guard_score(m,m5,cal)
        accept=after[0]>=before[0] and after[1]<=before[1]+.0005 if arm=='compiled_guard' else random_mask[step] if arm=='compiled_random_guard' else True
        if not accept:m.load_state_dict(sd);opt.load_state_dict(od)
        trace.append({'step':step+1,'before':before,'proposed':after,'accepted':bool(accept)})
        if step+1 in (32,64,96,128):ck[str(step+1)]=evals(m,m5,dev,raw=True)
    return {'checkpoints':ck,'guard_trace':trace,'accepted':sum(t['accepted'] for t in trace),'proposals':len(trace),'calibration_rollouts':4*len(trace),'seconds':time.perf_counter()-start}

def directions(m,m5,w):
    st=time.perf_counter();d=6
    with torch.no_grad():h=m.roll(w,end=d)[:,:,-1].detach();delta=h.flip(1)-h
    y=w['joint'][:,:,-1]//2;donor=y.flip(1)
    def margin(x):
        z=m5.node(m.roll(w,x,d)[:,:,-1]);return z.gather(-1,donor[...,None]).squeeze(-1)-z.gather(-1,y[...,None]).squeeze(-1)
    def grad(t):
        x=(h+t*delta).detach().requires_grad_();return torch.autograd.grad(margin(x).sum(),x)[0].reshape(-1,8)
    g=grad(0);gg=[grad((i+.5)/8) for i in range(8)];covs={'gradient':g.T@g,'path_covariance':sum(v.T@v for v in gg)/8};avg=sum(gg)/8;covs['integrated_gradient']=avg.T@avg
    with torch.no_grad():
        mid=h+.5*delta;cols=[]
        for v in torch.eye(8):cols.append(((margin(mid+.1*v)-margin(mid-.1*v))/.2).flatten())
        f=torch.stack(cols,-1);covs['finite_difference']=f.T@f
    out={}
    for name,cov in covs.items():
        if float(cov.trace())<1e-12:out[name]=None;continue
        _,v=torch.linalg.eigh(cov);out[name]=v.flip(1)
    return out,time.perf_counter()-st

@torch.no_grad()
def interventions(m,m5,suite,dirs,seed):
    st=time.perf_counter();g=torch.Generator().manual_seed(seed+991);out={};u=torch.tensor([1.,-1.,0.,0.,0.,0.,0.,0.])/2**.5
    for d,w in suite.items():
        h=m.roll(w,end=d)[:,:,-1];delta=h.flip(1)-h;y=w['joint'][:,:,-1]//2;donor=y.flip(1)
        def hit(s):
            pred=m5.node(m.roll(w,s,d)[:,:,-1]).argmax(-1);return [int((pred==donor).sum()),int((pred==y).sum())]
        row={'clean':hit(h),'full':hit(h+delta),'mode':hit(h+(delta@u)[...,None]*u),'methods':{}}
        for name,V in dirs.items():
            if V is None:row['methods'][name]=None;continue
            row['methods'][name]={}
            for rank in (1,2,4):
                v=V[:,:rank];p=(delta@v)@v.T;dose=p.norm(dim=-1,keepdim=True);shams=[];errs=[]
                for _ in range(4):
                    r=torch.randn(8,generator=g);r-=v@(v.T@r);r/=r.norm();q=dose*r;shams.append(hit(h+q));errs.append(float((q.norm(dim=-1,keepdim=True)-dose).abs().max()))
                row['methods'][name][str(rank)]={'hits':hit(h+p),'shams':shams,'dose':float(p.norm()),'max_dose_error':max(errs),'mode_overlap':float((v.T@u).square().sum())}
        out[str(d)]=row
    return out,time.perf_counter()-st

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);a.out.mkdir(parents=True,exist_ok=False);old=load('dom04',a.prior04/'run.py');m5=load('dom05',a.prior05/'run.py');assert sha(a.corpus)==old.SHA;raw=[json.loads(l) for l in a.corpus.read_text().splitlines()];assert len(raw)==1314 and len({r['root_sha256'] for r in raw})==714
    r4=json.loads((a.prior04/'results.json').read_text());tabs=[x['tables'] for x in r4['fits'] if x['architecture']=='factor'];assert len(tabs)==9 and all(x['correct']==8 for x in tabs);R,T=tabs[0]['relation'],tabs[0]['toggle'];assert R==T==[[0,1],[1,0]]
    tr={d:old.tensorize([(r['world'],[b['actions'] for b in r['branches']],r['query_actions']) for r in raw if r['depth']==d],d) for d in (4,6)};ss,meta,records=suites(old,raw);cal,dev=ss['cal'],ss['dev'];oracle=evals(m5.Cell().compile(R,T),m5,dev,raw=True);assert all(x['pair']==64 and x['mode']==128 for x in oracle.values())
    (a.out/'suites.json').write_text(json.dumps(records,separators=(',',':'))+'\n');res={'protocol_sha256':sha(HERE/'PROTOCOL.md'),'source_sha256':sha(HERE/'gym.py'),'corpus_sha256':sha(a.corpus),'prior04_sha256':sha(a.prior04/'run.py'),'prior05_sha256':sha(a.prior05/'run.py'),'prior04_results_sha256':sha(a.prior04/'results.json'),'torch':torch.__version__,'suite_meta':meta,'oracle':oracle,'fits':[],'paid_calls':0};st=time.perf_counter()
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+99);batches=[(d,torch.randperm(len(tr[d]['start']),generator=gen)[:24]) for d in [4,6]*64];mask=None
        for arm in ARMS:
            torch.manual_seed(seed);pre=0.
            if arm.startswith('local'):m,pre=pretrain(m5,seed,arm=='local_shuffled',R,T)
            else:
                m=m5.Cell().compile(R,T)
                with torch.no_grad():
                    for p in m.parameters():p.add_(torch.randn_like(p)*.002)
            f=fit(m,m5,arm,batches,tr,cal,dev,mask)
            if arm=='compiled_guard':
                accepted=f['accepted'];mask=[True]*accepted+[False]*(128-accepted);random.Random(seed+999).shuffle(mask)
            if arm in ('local_teacher','local_shuffled','compiled_terminal','compiled_anneal'):
                ds,sec=directions(m,m5,cal[6]);f['directions_seconds']=sec;f['edits'],f['edits_seconds']=interventions(m,m5,dev,ds,seed)
            f.update(seed=seed,arm=arm,pretrain_seconds=pre,pretrain_updates=256 if arm.startswith('local') else 0,parameters=sum(p.numel() for p in m.parameters()));res['fits'].append(f);print(seed,arm,f['accepted'],[f['checkpoints']['128'][str(d)]['pair'] for d in D],flush=True);(a.out/'results.json').write_text(json.dumps(res,separators=(',',':'))+'\n')
    res['wall_seconds']=time.perf_counter()-st;(a.out/'results.json').write_text(json.dumps(res,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior04',type=Path,required=True);p.add_argument('--prior05',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
