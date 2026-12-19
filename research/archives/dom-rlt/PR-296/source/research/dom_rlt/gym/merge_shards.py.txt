"""Merge complete single-seed DOM06/07 shards; reject duplicate or mismatched receipts."""
import argparse,json
from pathlib import Path
from audit import SEEDS,ARMS
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--shards',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs=[json.loads((d/'results.json').read_text()) for d in a.shards];ref=rs[0];fit=[]
    for r,d in zip(rs,a.shards):
        for k in ('protocol_sha256','source_sha256','corpus_sha256','prior04_sha256','prior05_sha256','prior04_results_sha256','suite_meta','oracle','torch'):assert r[k]==ref[k],k
        assert (d/'suites.json').read_bytes()==(a.shards[0]/'suites.json').read_bytes();assert 'wall_seconds' in r
        fit+=r['fits']
    assert len(fit)==len(SEEDS)*len(ARMS) and {(x['seed'],x['arm']) for x in fit}=={(s,a) for s in SEEDS for a in ARMS};ref['fits']=sorted(fit,key=lambda x:(x['seed'],ARMS.index(x['arm'])));ref['wall_seconds']=sum(r['wall_seconds'] for r in rs);a.out.mkdir(parents=True,exist_ok=False);(a.out/'results.json').write_text(json.dumps(ref,separators=(',',':'))+'\n');(a.out/'suites.json').write_bytes((a.shards[0]/'suites.json').read_bytes())
