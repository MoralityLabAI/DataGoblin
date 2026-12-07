"""Verifier-gated two-model routing; offline fixture or explicit inference endpoints."""
import argparse,hashlib,json,math,os,random,time,urllib.request
from pathlib import Path

def roster(seed,n):
    rng=random.Random(seed)
    for i in range(n):
        a,b=rng.randrange(100),rng.randrange(100);kind=i%3
        if kind==0:q=f'Compute ({a} * {b} + 7) modulo 97.';y=(a*b+7)%97
        elif kind==1:
            p=list(range(12));rng.shuffle(p);k=rng.randrange(2,9);j=a%12;y=j
            for _ in range(k):y=p[y]
            q=f'Given zero-indexed successor list {p}, start at {j}. Follow exactly {k} edges. Return final index.'
        else:q=f'Compute bitwise XOR of {a} and {b}, then mask with 31.';y=(a^b)&31
        yield dict(id=f'{seed}-{i}',domain=kind,prompt=q,answer=y)
def fixture(row,model,attempt=0):
    rng=random.Random(f'{row["id"]}:{model}:{attempt}');rate=([.83,.42,.77] if model=='goblin' else [.63,.83,.71])[row['domain']];ok=rng.random()<rate
    return dict(text=str(row['answer'] if ok else row['answer']+1),tokens=24 if model=='goblin' else 40,seconds=0.,fixture=True)
def endpoint(row,model,attempt=0):
    url=os.environ[model.upper()+'_URL'];name=os.environ[model.upper()+'_MODEL'];payload=dict(model=name,messages=[dict(role='user',content=row['prompt']+' Return only one integer.')],temperature=0. if attempt==0 else .7,max_tokens=128)
    headers={'Content-Type':'application/json'};key=os.environ.get(model.upper()+'_API_KEY')
    if key:headers['Authorization']='Bearer '+key
    t=time.perf_counter()
    try:
        req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers=headers)
        with urllib.request.urlopen(req,timeout=90) as r:data=json.load(r)
        return dict(text=data['choices'][0]['message']['content'],tokens=data.get('usage',{}).get('completion_tokens'),seconds=time.perf_counter()-t,fixture=False)
    except Exception as e:return dict(text='',tokens=None,seconds=time.perf_counter()-t,error=type(e).__name__,fixture=False)
def verify(row,result):
    try:return int(result['text'].strip())==row['answer']
    except (ValueError,TypeError,AttributeError):return False
def trial(rows,call):
    receipts=[]
    for row in rows:
        g=call(row,'goblin');v=call(row,'voltron');g2=call(row,'goblin',1);gc,vc,gc2=(verify(row,z) for z in (g,v,g2))
        receipts.append(dict(id=row['id'],domain=row['domain'],g=g,v=v,g2=g2,g_ok=gc,v_ok=vc,g2_ok=gc2))
    return receipts
def score(rows):
    n=len(rows);both=sum(x['g_ok'] and x['v_ok'] for x in rows);pg=sum(x['g_ok'] for x in rows)/n;pv=sum(x['v_ok'] for x in rows)/n;den=math.sqrt(pg*(1-pg)*pv*(1-pv));corr=(both/n-pg*pv)/den if den else None;arms={}
    for name in ('goblin','voltron','both_verified','selective_verified','extra_goblin_verified'):
        correct=tokens=missing=calls=0;elapsed=0.
        for x in rows:
            if name=='goblin':chosen=['g'];ok=x['g_ok']
            elif name=='voltron':chosen=['v'];ok=x['v_ok']
            elif name=='both_verified':chosen=['g','v'];ok=x['g_ok'] or x['v_ok']
            elif name=='selective_verified':chosen=['g'] if x['g_ok'] else ['g','v'];ok=x['g_ok'] or x['v_ok']
            else:chosen=['g'] if x['g_ok'] else ['g','g2'];ok=x['g_ok'] or x['g2_ok']
            correct+=ok;calls+=len(chosen)
            for k in chosen:
                t=x[k]['tokens'];missing+=t is None;tokens+=t or 0;elapsed+=x[k]['seconds']
        arms[name]=dict(correct=correct,n=n,accuracy=correct/n,calls=calls,tokens=None if missing else tokens,missing_usage=missing,seconds=elapsed)
    return dict(arms=arms,error_phi=corr,goblin_only=sum(x['g_ok'] and not x['v_ok'] for x in rows),voltron_only=sum(x['v_ok'] and not x['g_ok'] for x in rows),both_wrong=sum(not x['g_ok'] and not x['v_ok'] for x in rows))
def main():
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--n',type=int,default=96);p.add_argument('--out',type=Path,default=Path('ensemble01_results.json'));a=p.parse_args();assert a.n>0
    rows=trial(roster(5701,a.n),endpoint if a.live else fixture);summary=score(rows);result=dict(scope='live endpoint replay' if a.live else 'synthetic fixture; no model claims',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),summary=summary,by_domain={str(i):score([x for x in rows if x['domain']==i]) for i in range(3) if any(x['domain']==i for x in rows)},rows=rows)
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
