"""Post-result exact diagnostic; no fitting or tuning."""
import collections,itertools,json,math
from pathlib import Path
import numpy as np
from run import worlds,SEEDS

def oracle_report():
    report={}
    for scope in ('iid','ood'):
        records=[]
        for depth in (2,4,6,8):
            total=correct=ambiguous=hist_entropy=worlds_with_collision=0
            for seed in SEEDS:
                w=worlds(seed*100+(2 if scope=='iid' else 3),64,scope=='ood')
                perms=np.argsort(w['inv'].numpy(),axis=2)
                for p,marks,start in zip(perms,w['marks'].numpy(),w['starts'].numpy()):
                    by_node=collections.defaultdict(collections.Counter)
                    def step(x,m,a):
                        y=int(p[a^m,x]);return y,m^int(marks[y])
                    for path in itertools.product((0,1),repeat=depth):
                        x,m=int(start),0
                        for a in path:x,m=step(x,m,a)
                        y,t=step(x,m,0);y,t=step(y,t,1)
                        by_node[x][y]+=1
                    world_collision=False
                    for counts in by_node.values():
                        n=sum(counts.values());total+=n;correct+=max(counts.values())
                        if len(counts)>1: ambiguous+=n;world_collision=True
                        hist_entropy-=sum(c*math.log2(c/n) for c in counts.values())
                    worlds_with_collision+=int(world_collision)
            records.append(dict(depth=depth,histories=total,node_only_bayes_accuracy=correct/total,ambiguous_history_fraction=ambiguous/total,conditional_entropy_bits=hist_entropy/total,worlds_with_collision=worlds_with_collision,world_count=192,full_state_accuracy=1.0))
        report[scope]=records
    return report
if __name__=='__main__':
    report=oracle_report();Path('diagnostic.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
