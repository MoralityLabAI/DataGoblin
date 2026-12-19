"""Audit the entire development campaign, including plasticity and scorer controls."""
import argparse,itertools,json
from pathlib import Path
from audit import audit,sha,load
ARMS=('full','anchor','frozen','guard','random_guard')
SEEDS=(701,709,719)
D=('6','10','16','32','64')
def check_plasticity(path,source,protocol,suites):
    r=load(path);assert r['source_sha256']==sha(source) and r['protocol_sha256']==sha(protocol) and r['suite_sha256']==sha(suites);assert r['paid_calls']==0 and len(r['fits'])==15 and {(x['seed'],x['arm']) for x in r['fits']}==set(itertools.product(SEEDS,ARMS));n=0
    for seed in SEEDS:
        a={x['arm']:x for x in r['fits'] if x['seed']==seed};assert a['guard']['accepted']==a['random_guard']['accepted'] and a['frozen']['accepted']==0;assert all(x['checkpoints']['0']==a['full']['checkpoints']['0'] for x in a.values())
    for f in r['fits']:
        assert f['proposals']==f['head_updates']==64 and f['calibration_rollouts']==256 and len(f['trace'])==64 and sum(t['accepted'] for t in f['trace'])==f['accepted']
        for t in f['trace']:
            if f['arm']=='guard':assert t['accepted']==(t['proposed'][0]>=t['before'][0] and t['proposed'][1]<=t['before'][1]+.0005)
        for ck in f['checkpoints'].values():
            for d in D:
                z=ck[d];o=z['old_hits'];q=z['new_hits'];assert len(o)==len(q)==64 and all(len(h)==2 for h in o+q);assert z['old_pair']==sum(map(all,o)) and z['new_pair']==sum(map(all,q));assert z['both_pair']==sum(all(a) and all(b) for a,b in zip(o,q));n+=128
    return {'fits':15,'readouts':n,'sha256':sha(path)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,default=Path(__file__).parent);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--prior04',type=Path,required=True);p.add_argument('--prior05',type=Path,required=True);a=p.parse_args();d=a.dir;s=d/'suites.json';r=audit(d,a.corpus,a.prior04,a.prior05);z=check_plasticity(d/'plasticity.json',d/'plasticity.py',d/'PLASTICITY_PROTOCOL.md',s);b=check_plasticity(d/'plasticity_balanced.json',d/'plasticity_balanced.py',d/'BALANCED_PROTOCOL.md',s);c=load(d/'smoke/receipt.json');assert all(v['final_node']['pair_correct']==v['pairs'] and v['trace']['pair_correct']==v['pairs'] for v in c['oracle']['by_depth'].values());assert all(v['final_node']['pair_correct']==0 for v in c['node_only_reset']['by_depth'].values());print(json.dumps({'status':'pass','dom06_07':r,'dom08':z,'dom08b':b,'total_fits':48,'scorer_oracle_pairs':320,'scorer_reset_pairs':0,'scope':'independent world and receipt audit; no independent neural replay beyond repeated seed subset'},indent=2))
