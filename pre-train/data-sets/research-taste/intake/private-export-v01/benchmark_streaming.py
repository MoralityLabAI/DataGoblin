#!/usr/bin/env python3
"""Reproducible synthetic parser and checkpoint benchmark. No source payloads."""
import argparse, json, resource, tempfile, time
from pathlib import Path as P
from planned_intake import plan,run
from stream_records import records
from test_prune import conv,ANSWER

def tree_bytes(path): return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())

def benchmark():
    with tempfile.TemporaryDirectory() as d:
        root=P(d); large=root/'large.json'; n=10000
        row=json.dumps({'fixture':'x'*8192},separators=(',',':'))
        with large.open('w') as f:
            f.write('[')
            for i in range(n):
                if i: f.write(',')
                f.write(row)
            f.write(']')
        start=time.perf_counter()
        with large.open('rb') as f: parsed=sum(1 for _ in records(f,large.name))
        elapsed=time.perf_counter()-start
        assert parsed==n
        parser={'rows':parsed,'source_bytes':large.stat().st_size,'seconds':round(elapsed,4),'mib_per_second':round(large.stat().st_size/(1024**2)/elapsed,2)}
        large.unlink()
        src=root/'generic.json'; rows=[]
        for i in range(2048):
            k=i%8
            if k==0: rows.append(conv())
            elif k==1: rows.append(conv('Hello','Hello'))
            elif k==2: rows.append(conv(a=ANSWER+' Contact person@example.com'))
            else: rows.append(conv(a=ANSWER+f' Distinct experiment number {i} reports a unique observation.'))
        src.write_text(json.dumps(rows)); plan(src,root/'plan','synthetic-v06'); pp=root/'plan/plan.json'; p=json.loads(pp.read_text());p['entries'][0].update(decision='include',reason='synthetic reviewed fixture');pp.write_text(json.dumps(p)); stats={}; manifests=[]
        for codec in ('plain','zlib'):
            out=root/codec; start=time.perf_counter(); m=run(src,pp,out,codec=codec); elapsed=time.perf_counter()-start; manifests.append(m)
            stats[codec]={'seconds':round(elapsed,4),'rows_per_second':round(len(rows)/elapsed,2),'workspace_bytes':tree_bytes(out),'sqlite_bytes':(out/'state.sqlite').stat().st_size,'review_bytes':tree_bytes(out/'review')}
        assert manifests[0]==manifests[1]
        return {'fixture':'synthetic only; no actual tokenizer','stream_parser':parser,'intake':{'rows':len(rows),'source_bytes':src.stat().st_size,'candidate_rows':manifests[0]['counts']['candidate'],'identical_manifests':True,'codecs':stats,'workspace_reduction_fraction':round(1-stats['zlib']['workspace_bytes']/stats['plain']['workspace_bytes'],6),'sqlite_reduction_fraction':round(1-stats['zlib']['sqlite_bytes']/stats['plain']['sqlite_bytes'],6)},'peak_rss_kib_process':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'admitted_tokens':0}

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=P);args=a.parse_args();s=json.dumps(benchmark(),indent=2)+'\n'
    if args.output: args.output.write_text(s)
    print(s,end='')
