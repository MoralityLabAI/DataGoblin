import argparse, hashlib, importlib.util, itertools, json, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
N,H,W=8,8,24
D=(6,10,16)
ARMS=('random_terminal','random_joint','local_terminal','local_anneal','compiled_terminal','compiled_anneal')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prior(p):
 s=importlib.util.spec_from_file_location('dom04',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def pair(w,d,m):
 p,b=w['permutations'],w['switch_marks'];s={(w['start'],0):()}
 for _ in range(d):
  z={}
  for (n,k),h in s.items():
   for a in (0,1):
    j=p[a^k][n];z.setdefault((j,k^b[j]),h+(a,))
  s=z
 for n in range(N):
  if (n,0) in s and (n,1) in s:
   h=(s[n,0],s[n,1]);q=(0,1)
   if m.walk(w,h[0]+q)[-1][0]!=m.walk(w,h[1]+q)[-1][0]:return h
 return None
def data(m,p):
 raw=[json.loads(x) for x in p.read_text().splitlines()];assert sha(p)==m.SHA and len(raw)==1314
 tr={d:m.tensorize([(r['world'],[b['actions'] for b in r['branches']],r['query_actions']) for r in raw if r['depth']==d],d) for d in (4,6)}
 forbidden={m.family(r['world']) for r in raw}|{((2,2,2,2),(2,2,2,2)),((2,2,2,2),(2,2,4)),((2,2,2,2),(8,)),((1,1,2,2,2),(2,2,2,2)),((2,3,3),(2,3,3))}
 parts=((2,2,2,2),(2,2,4),(2,3,3),(2,6),(3,5),(4,4),(8,))
 for f in itertools.combinations_with_replacement(parts,2):
  if f in forbidden:continue
  rng=random.Random(53017);rows={d:[] for d in D};roots=set()
  for _ in range(2048):
   w={'permutations':[m.perm(x,rng) for x in f],'switch_marks':rng.choices([0,1],k=N),'start':rng.randrange(N)};key=json.dumps(w,sort_keys=True)
   if key in roots:continue
   hs={d:pair(w,d,m) for d in D}
   if not all(hs.values()):continue
   roots.add(key)
   for d,h in hs.items():rows[d].append((w,h,(0,1)))
   if len(roots)==64:return tr,{d:m.tensorize(rows[d],d) for d in D},{'family':f,'roots':64,'sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
 raise RuntimeError('no family')
class Cell(nn.Module):
 def __init__(self):
  super().__init__();self.a=nn.Linear(3*H+2,W);self.b=nn.Linear(W,H)
 def forward(self,x):return self.b(self.a(x).relu()).clamp(-1,1)
 def compile(self,R,T):
  with torch.no_grad():
   for p in self.parameters():p.zero_()
   for i,(a,k,b) in enumerate(itertools.product(range(2),repeat=3)):
    self.a.weight[i,R[a][k]*H+k]=1;self.a.weight[i,-2]=2*a-1;self.a.weight[i,-1]=2*b-1;self.a.bias[i]=-a-b;self.b.weight[T[k][b],i]=1
  return self
 def roll(self,w,h=None,start=0,end=None):
  if h is None:h=F.pad(F.one_hot(w['start']*2,N*2).float().reshape(-1,1,N,2),(0,H-2)).expand(-1,2,-1,-1)
  out=[]
  for t in range(start,w['actions'].shape[-1] if end is None else end):
   msg=[h.gather(2,w['inv'][:,r,None,:,None].expand(-1,2,-1,H)) for r in range(2)];a=w['actions'][:,:,t,None,None].float().expand(-1,-1,N,1);b=w['marks'][:,None,:,None].float().expand(-1,2,-1,-1)
   h=self(torch.cat((*msg,h,a,b),-1));out.append(h)
  return torch.stack(out,2)
def logits(h):return 8*h[...,:2].flatten(-2)
def node(h):return logits(h).reshape(*h.shape[:-2],N,2).logsumexp(-1)
def truth(w):return F.pad(F.one_hot(w['joint'],N*2).float().reshape(*w['joint'].shape,N,2),(0,H-2))
def sub(w,i):return {k:v[i] for k,v in w.items()}
def local(seed,R,T):
 torch.manual_seed(seed);m=Cell();o=torch.optim.AdamW(m.parameters(),lr=.01);g=torch.Generator().manual_seed(seed+800);st=time.perf_counter()
 for _ in range(256):
  x=torch.zeros(128,3*H+2);idx=torch.randint(0,2,(128,3),generator=g);amp=torch.rand(128,3,generator=g)
  for j in range(3):x[torch.arange(128),j*H+idx[:,j]]=amp[:,j]
  x[:,-2:]=torch.randint(0,2,(128,2),generator=g).float();y=torch.zeros(128,H)
  for a,b,k in itertools.product(range(2),repeat=3):
   mask=(x[:,-2]==a)&(x[:,-1]==b);y[mask,T[k][b]]+=x[mask,R[a][k]*H+k]
  l=H*F.mse_loss(m(x),y);o.zero_grad();l.backward();o.step()
 return m.state_dict(),time.perf_counter()-st
@torch.no_grad()
def score(m,te):
 out={}
 for d,w in te.items():
  h=m.roll(w);y=w['joint'];p=node(h).argmax(-1);mode=logits(h[:,:,d-1]).reshape(-1,2,N,2).logsumexp(-2).argmax(-1)
  out[str(d)]={'pair':int((p[:,:,-1]==y[:,:,-1]//2).all(1).sum()),'branch':int((p[:,:,-1]==y[:,:,-1]//2).sum()),'mode':int((mode==y[:,:,d-1]%2).sum())}
 return out
def direction(m,w):
 with torch.no_grad():h=m.roll(w,end=6)[:,:,-1].detach()
 h.requires_grad_();z=logits(m.roll(w,h,6)[:,:,-1]);y=w['joint'][:,:,-1];mask=F.one_hot(y,N*2).bool();margin=z.gather(-1,y[...,None]).squeeze(-1)-z.masked_fill(mask,-1e6).max(-1).values
 g=torch.autograd.grad(margin.sum(),h)[0].reshape(-1,H);cov=g.T@g
 if cov.trace()<1e-12:return None,0.
 e,v=torch.linalg.eigh(cov);return v[:,-1],float(e[-1]/e.sum())
@torch.no_grad()
def edits(m,te,v,seed):
 out={};g=torch.Generator().manual_seed(seed+981);u=torch.tensor([1.,-1.]+[0.]*(H-2))/2**.5
 for d,w in te.items():
  h=m.roll(w,end=d)[:,:,-1];delta=h.flip(1)-h;target=w['joint'][:,:,-1].flip(1)//2
  def hit(s):return int((node(m.roll(w,s,d)[:,:,-1]).argmax(-1)==target).sum())
  def proj(v):return (delta@v)[...,None]*v
  p=proj(u);row={'clean_donor':hit(h),'full_swap':hit(h+delta),'mode_edit':hit(h+p),'mode_dose':float(p.norm()),'bpd':None}
  if v is not None:
   p=proj(v);dose=p.norm(dim=-1,keepdim=True);hits=[];errs=[]
   for _ in range(8):
    r=torch.randn(H,generator=g);r-=r.dot(v)*v;r/=r.norm();q=dose*r;hits.append(hit(h+q));errs.append(float((q.norm(dim=-1,keepdim=True)-dose).abs().max()))
   row.update(bpd=hit(h+p),shams=hits,max_dose_error=max(errs),bpd_dose=float(p.norm()),mode_alignment=float(v.dot(u).square()))
  out[str(d)]=row
 return out
def main(a):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);m=prior(a.prior/'run.py');old=json.loads((a.prior/'results.json').read_text());t=next(x['tables'] for x in old['fits'] if x['architecture']=='factor' and x['objective']=='local');R,T=t['relation'],t['toggle'];assert R==T==[[0,1],[1,0]]
 tr,te,meta=data(m,a.corpus);exact=Cell().compile(R,T);oracle=score(exact,te);assert all(x=={'pair':64,'branch':128,'mode':128} for x in oracle.values());cal=sub(tr[6],torch.randperm(len(tr[6]['start']),generator=torch.Generator().manual_seed(53019))[:64]);res={'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(Path(__file__).with_name('PROTOCOL.md')),'corpus_sha256':sha(a.corpus),'prior_results_sha256':sha(a.prior/'results.json'),'torch':torch.__version__,'test':meta,'oracle':oracle,'oracle_edits':edits(exact,te,None,401),'fits':[],'paid_calls':0};st=time.perf_counter()
 for seed in (401,409,419):
  warm,wt=local(seed,R,T);gen=torch.Generator().manual_seed(seed+99);batches=[(d,torch.randperm(len(tr[d]['start']),generator=gen)[:24]) for d in [4,6]*64]
  for arm in ARMS:
   start=time.perf_counter();torch.manual_seed(seed);cell=Cell()
   if arm.startswith('local'):cell.load_state_dict(warm)
   if arm.startswith('compiled'):
    cell.compile(R,T)
    with torch.no_grad():
     for p in cell.parameters():p.add_(torch.randn_like(p)*.002)
   o=torch.optim.AdamW(cell.parameters(),lr=.002,weight_decay=.001);ck={'0':score(cell,te)}
   for step,(d,ids) in enumerate(batches):
    w=sub(tr[d],ids);h=cell.roll(w);y=w['joint'];l=F.cross_entropy(node(h[:,:,-1]).flatten(0,1),(y[:,:,-1]//2).flatten());weight=1. if arm=='random_joint' else max(0.,1-step/96) if arm.endswith('anneal') else 0.
    l+=weight*H*F.mse_loss(h,truth(w));o.zero_grad();l.backward();o.step()
    if step+1 in (32,64,96,128):ck[str(step+1)]=score(cell,te)
   v,e=direction(cell,cal);res['fits'].append({'seed':seed,'arm':arm,'parameters':sum(p.numel() for p in cell.parameters()),'checkpoints':ck,'edits':edits(cell,te,v,seed),'bpd_top_fraction':e,'local_pretrain_seconds':wt if arm.startswith('local') else 0.,'fit_seconds':time.perf_counter()-start});print(seed,arm,[ck['0'][str(d)]['pair'] for d in D],[ck['128'][str(d)]['pair'] for d in D],flush=True);a.out.write_text(json.dumps(res,indent=2)+'\n')
 res['wall_seconds']=time.perf_counter()-st;a.out.write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
