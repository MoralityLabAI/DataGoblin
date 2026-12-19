import argparse, hashlib, itertools, json, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
N=8
SHA='c8fa4bdf5904fb91f867b202516ec46d9f15f2a84d0c89f6d3bc4bfd92c4b898'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def walk(w,acts):
    p,b,n=w['permutations'],w['switch_marks'],w['start'];m=0;out=[]
    for a in acts:
        n=p[a^m][n];m^=b[n];out.append((n,m))
    return out
def independent(w,acts):
    inv=[[p.index(j) for j in range(N)] for p in w['permutations']];n=w['start'];m=0;out=[]
    for a in acts:
        n=next(j for j in range(N) if inv[int(a!=m)][j]==n);m=int(m!=w['switch_marks'][n]);out.append((n,m))
    return out
def cycles(p):
    unseen=set(range(N));parts=[]
    while unseen:
        j,n=min(unseen),0
        while j in unseen:unseen.remove(j);j,n=p[j],n+1
        parts.append(n)
    return tuple(sorted(parts))
def family(w):return tuple(sorted(cycles(p) for p in w['permutations']))
def perm(parts,rng):
    order=list(range(N));rng.shuffle(order);p=[0]*N
    for n in parts:
        a,order=order[:n],order[n:]
        for i,j in zip(a,a[1:]+a[:1]):p[i]=j
    return p
def tensorize(rows,d):
    out={k:[] for k in ('inv','marks','start','actions','joint')}
    for w,hs,q in rows:
        acts=[list(h)+list(q) for h in hs];tr=[walk(w,a) for a in acts]
        assert all(t==independent(w,a) for t,a in zip(tr,acts));assert tr[0][d-1][0]==tr[1][d-1][0] and tr[0][d-1][1]!=tr[1][d-1][1]
        out['inv'].append([[p.index(i) for i in range(N)] for p in w['permutations']]);out['marks'].append(w['switch_marks']);out['start'].append(w['start']);out['actions'].append(acts);out['joint'].append([[2*n+m for n,m in t] for t in tr])
    return {k:torch.tensor(v) for k,v in out.items()}
def heldout(d,f,seed):
    rng=random.Random(seed);rows=[];roots=set();hs=list(itertools.product((0,1),repeat=d))
    for _ in range(512):
        w={'permutations':[perm(p,rng) for p in f],'switch_marks':rng.choices([0,1],k=N),'start':rng.randrange(N)};key=json.dumps(w,sort_keys=True)
        if key in roots:continue
        states={}
        for h in hs:
            n,m=walk(w,h)[-1];states.setdefault(n,{}).setdefault(m,h)
        cand=[(s[0],s[1]) for s in states.values() if len(s)==2 and walk(w,s[0]+(0,1))[-1][0]!=walk(w,s[1]+(0,1))[-1][0]]
        if cand:rows.append((w,rng.choice(cand),(0,1)));roots.add(key)
        if len(rows)==64:return tensorize(rows,d),hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    return None
def data(corpus):
    assert digest(corpus)==SHA;raw=[json.loads(l) for l in corpus.read_text().splitlines()];assert len(raw)==1314 and len({r['root_sha256'] for r in raw})==714;tr={}
    for d in (4,6):
        rows=[]
        for r in raw:
            if r['depth']!=d:continue
            w=r['world'];hs=[b['actions'] for b in r['branches']];q=r['query_actions']
            for h,b in zip(hs,r['branches']):
                t=walk(w,h+q);assert t[d-1]==(r['current_node'],b['mode']) and t[-1][0]==b['future_node']
            rows.append((w,hs,q))
        tr[d]=tensorize(rows,d)
    parts=((2,2,2,2),(2,2,4),(2,3,3),(2,6),(3,5),(4,4),(8,));forbidden={family(r['world']) for r in raw};te={};meta={}
    for d in (6,10):
        for f in itertools.combinations_with_replacement(parts,2):
            if f in forbidden:continue
            v=heldout(d,f,42000+d)
            if v is not None:te[d],h=v;meta[str(d)]={'family':f,'suite_sha256':h,'roots':64};forbidden.add(f);break
        assert d in te
    return tr,te,meta
def sub(w,i):return {k:v[i] for k,v in w.items()}
def nll(z,y):return -z.gather(-1,y.unsqueeze(-1)).mean()
def node(z):return z.reshape(*z.shape[:-1],N,2).logsumexp(-1)
class Factor(nn.Module):
    def __init__(self):
        super().__init__();self.rel=nn.Parameter(torch.randn(2,2,2)*.1);self.toggle=nn.Parameter(torch.randn(2,2,2)*.1)
    def forward(self,w,swap=None):
        p=F.one_hot(w['start'],N).float()[:,None,:,None]*torch.tensor([1.,0.]);p=p.expand(-1,2,-1,-1);r=self.rel.softmax(-1);tm=self.toggle.softmax(-1).permute(1,0,2)[w['marks']][:,None];out=[]
        for t in range(w['actions'].shape[-1]):
            weights=r[w['actions'][:,:,t]];moved=[(p*weights[:,:,None,:,j]).gather(2,w['inv'][:,j,None,:,None].expand(-1,2,-1,2)) for j in range(2)];p=((moved[0]+moved[1]).unsqueeze(-1)*tm).sum(-2)
            if t==swap:p=p.flip(1)
            out.append(p.flatten(-2).clamp_min(1e-12).log())
        return torch.stack(out,2)
    def local(self,w):
        modes=w['joint']%2;old=torch.cat((torch.zeros_like(modes[:,:,:1]),modes[:,:,:-1]),2);a=w['actions'];mark=w['marks'][:,None,:].expand(-1,2,-1).gather(-1,w['joint']//2)
        return F.cross_entropy(self.rel[a,old].reshape(-1,2),(a^old).flatten())+F.cross_entropy(self.toggle[old,mark].reshape(-1,2),modes.flatten())
    def tables(self):
        x=torch.tensor([[0,1],[1,0]]);r=self.rel.argmax(-1);m=self.toggle.argmax(-1);return {'relation':r.tolist(),'toggle':m.tolist(),'correct':int((r==x).sum()+(m==x).sum())}
class Student(nn.Module):
    def __init__(self,h=24):
        super().__init__();self.h=h;self.init=nn.Linear(2,h);self.gru=nn.GRUCell(2*h+2,h);self.head=nn.Linear(h,2)
    def forward(self,w,swap=None):
        b=len(w['start']);start=F.one_hot(w['start'],N).float();marks=w['marks'].float();h=self.init(torch.stack((start,marks),-1)).tanh()[:,None].expand(-1,2,-1,-1);mark=marks[:,None,:,None].expand(-1,2,-1,-1);out=[]
        for t in range(w['actions'].shape[-1]):
            a=w['actions'][:,:,t,None,None].float().expand_as(mark);msgs=[h.gather(2,w['inv'][:,r,None,:,None].expand(-1,2,-1,self.h)) for r in range(2)];inp=torch.cat((*msgs,a,mark),-1);h=self.gru(inp.reshape(-1,2*self.h+2),h.reshape(-1,self.h)).reshape(b,2,N,self.h)
            if t==swap:h=h.flip(1)
            out.append(self.head(h).flatten(-2).log_softmax(-1))
        return torch.stack(out,2)
@torch.no_grad()
def evaluate(m,tests):
    out={}
    for d,w in tests.items():
        z=m(w);y=w['joint'];p=node(z).argmax(-1);target=y//2;joint=z.argmax(-1);mode=z.reshape(*z.shape[:-1],N,2).logsumexp(-2).argmax(-1);swapped=node(m(w,swap=d-1)).argmax(-1)[:,:,-1]
        out[str(d)]={'branches':128,'node_correct':int((p[:,:,-1]==target[:,:,-1]).sum()),'pair_correct':int((p[:,:,-1]==target[:,:,-1]).all(1).sum()),'prefix_joint_correct':int((joint[:,:,d-1]==y[:,:,d-1]).sum()),'prefix_mode_correct':int((mode[:,:,d-1]==(y[:,:,d-1]%2)).sum()),'swap_donor_correct':int((swapped==target[:,:,-1].flip(1)).sum()),'swap_original_correct':int((swapped==target[:,:,-1]).sum())}
    return out
def fit(m,obj,tr,te,batches,steps,lr,teacher):
    start=time.perf_counter();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.001);initial=evaluate(m,te)
    for d,ids in batches[:steps]:
        w=sub(tr[d],ids);z=m(w);y=w['joint'];n=node(z);loss=nll(n[:,:,-1],y[:,:,-1]//2)
        if obj=='node':loss+=nll(n,y//2)
        if obj=='joint':loss+=nll(z,y)
        if obj=='local':loss+=m.local(w)
        if obj=='distill':
            with torch.no_grad():target=teacher(w).exp()
            loss-=(target*z).sum(-1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return {'initial':initial,'final':evaluate(m,te),'steps':steps,'seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in m.parameters()),**({'tables':m.tables()} if isinstance(m,Factor) else {})}
def main(corpus,out,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr,te,meta=data(corpus);out.mkdir(exist_ok=False,parents=True);r={'source_sha256':digest(Path(__file__)),'protocol_sha256':digest(Path(__file__).with_name('PROTOCOL.md')),'corpus_sha256':digest(corpus),'torch':torch.__version__,'heldout':meta,'fits':[],'paid_calls':0}
    gen=torch.Generator().manual_seed(seed+99);batches=[(d,torch.randperm(len(tr[d]['start']),generator=gen)[:24]) for d in [4,6]*128];teacher=None
    for arch,objs,steps,lr in [('factor',('terminal','joint','local'),128,.06),('gru',('terminal','node','joint','distill'),256,.006)]:
        for obj in objs:
            torch.manual_seed(seed);m=Factor() if arch=='factor' else Student();res=fit(m,obj,tr,te,batches,steps,lr,teacher)
            if obj=='local':teacher=m
            r['fits'].append({'seed':seed,'architecture':arch,'objective':obj,**res});(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(seed,arch,obj,res['final']['6']['pair_correct'],res['final']['10']['pair_correct'],res.get('tables'),round(res['seconds'],2),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=[307,311,313],required=True);a=p.parse_args();main(a.corpus,a.out,a.seed)
