"""Generate a new structurally disjoint challenge suite for an independent evaluator."""
import argparse,itertools,json,random
from pathlib import Path
import gym
from audit import trace,digest,family
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--prior04',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--roots',type=int,default=64);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert a.roots>0 and a.roots%2==0;old=gym.load('dom04',a.prior04/'run.py');assert gym.sha(a.corpus)==old.SHA;raw=[json.loads(l) for l in a.corpus.read_text().splitlines()];prior=json.loads(a.previous.read_text());forbidden={family(r['world']) for r in raw}|gym.OLD|{((2,2,2,2),(3,5)),((2,2,4),(2,3,3))};seen={digest(r['world']) for r in raw}
    for split in prior.values():
        for rows in split.values():
            for w,_,_ in rows:forbidden.add(family(w));seen.add(digest(w))
    rng=random.Random(a.seed);out={str(d):[] for d in gym.D};families=[]
    for f in itertools.combinations_with_replacement(gym.PARTS,2):
        if f in forbidden:continue
        tmp=[];local=set()
        for _ in range(2048):
            w={'permutations':[old.perm(x,rng) for x in f],'switch_marks':rng.choices([0,1],k=8),'start':rng.randrange(8)};key=digest(w)
            if key in seen or key in local:continue
            q=tuple(rng.choices([0,1],k=2));hs={d:gym.history(w,d,q) for d in gym.D}
            if not all(hs.values()):continue
            for d,h in hs.items():
                t=[trace(w,list(x+q)) for x in h];assert t[0][d-1][0]==t[1][d-1][0] and t[0][d-1][1]!=t[1][d-1][1] and t[0][-1][0]!=t[1][-1][0]
                assert all([list(z) for z in old.walk(w,x+q)]==y for x,y in zip(h,t))
            tmp.append((w,hs,q));local.add(key)
            if len(tmp)==a.roots//2:break
        if len(tmp)!=a.roots//2:continue
        families.append(f);seen.update(local);forbidden.add(f)
        for w,hs,q in tmp:
            for d,h in hs.items():out[str(d)].append((w,h,q))
        if len(families)==2:break
    assert len(families)==2 and all(len(x)==a.roots for x in out.values());a.out.mkdir(parents=True,exist_ok=False);(a.out/'suites.json').write_text(json.dumps({'dev':out},separators=(',',':'))+'\n');(a.out/'manifest.json').write_text(json.dumps({'seed':a.seed,'families':families,'roots':a.roots,'suite_sha256':gym.sha(a.out/'suites.json'),'prior_suite_sha256':gym.sha(a.previous),'scope':'evaluator-only; preserve seed and gold custody'},indent=2)+'\n')
