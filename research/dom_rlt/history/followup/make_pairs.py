"""Training-only branch-disambiguation pairs. No held-out roots enter this export."""
import argparse,collections,hashlib,itertools,json
from pathlib import Path
import numpy as np
from run import worlds,SEEDS

def walk(perms,marks,start,actions):
    x,m=int(start),0
    for a in actions:
        x=int(perms[int(a)^m,x]);m^=int(marks[x])
    return x,m

def main(out):
    out=Path(out); rows=[]; seen=set(); stats=collections.Counter()
    for seed in SEEDS:
        w=worlds(seed*100+1,256);perms=np.argsort(w['inv'].numpy(),axis=2)
        for p,marks,start in zip(perms,w['marks'].numpy(),w['starts'].numpy()):
            root=hashlib.sha256(p.tobytes()+marks.tobytes()+start.tobytes()).hexdigest()
            assert root not in seen;seen.add(root)
            for d in (4,6):
                hist=collections.defaultdict(list)
                for path in itertools.product((0,1),repeat=d):
                    x,m=walk(p,marks,start,path);y,v=walk(p,marks,start,path+(0,1))
                    hist[x].append((path,m,y))
                eligible=[(x,a,b) for x,group in hist.items() for a,b in itertools.combinations(group,2) if a[1]!=b[1] and a[2]!=b[2]]
                if not eligible:continue
                # Fixed selection, independent of trained models or heldout outcomes.
                j=int(hashlib.sha256(f'{root}:{d}'.encode()).hexdigest(),16)%len(eligible);x,a,b=eligible[j]
                # Independent replay using inverse relation arrays and searches.
                inv=np.argsort(p,axis=1)
                def check(path):
                    q,mode=int(start),0
                    for action in path:
                        q=int(np.flatnonzero(inv[int(action)^mode]==q)[0]);mode=int(mode!=marks[q])
                    return q,mode
                for path,mode,y in (a,b):
                    assert check(path)==(x,mode) and check(path+(0,1))[0]==y
                row={'id':f'{root}:{d}','split':'train','source':'DOM-RLT-02','root_sha256':root,'data_seed':seed*100+1,'depth':d,'world':{'permutations':p.tolist(),'switch_marks':marks.tolist(),'start':int(start)},'query_actions':[0,1],'current_node':int(x),'branches':[{'actions':list(path),'mode':int(mode),'future_node':int(y)} for path,mode,y in (a,b)]}
                rows.append(row);stats[d]+=1
    out.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
    print(json.dumps({'rows':len(rows),'roots':len({r['root_sha256'] for r in rows}),'by_depth':stats,'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='train_pairs.jsonl');main(p.parse_args().out)
