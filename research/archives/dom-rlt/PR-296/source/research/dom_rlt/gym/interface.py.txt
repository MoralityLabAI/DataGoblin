"""Public task packets, private gold, independent response scoring and train export."""
import argparse, collections, hashlib, json
from pathlib import Path
from audit import trace, digest, sha

def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def write(p,rows):
    with p.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
def packets(suites,split,depths):
    for d in depths:
        for w,hs,q in suites[split][str(d)]:
            lineage=digest(w);pair=digest([w,hs,q]);
            for j,h in enumerate(hs):
                t=trace(w,h+q);assert len(t)==d+2
                request={'world':w,'history':h,'query':q,'answer_schema':{'final_node':'integer 0..7','prefix_mode':'integer 0..1','next_relation':'integer 0..1','trace':'optional list of [node,mode] after every action'}}
                uid=digest([pair,j,request]);request['request_id']=uid
                key={'request_id':uid,'root':lineage,'pair_id':pair,'depth':d,'branch':j,'final_node':t[-1][0],'prefix_mode':t[d-1][1],'next_relation':q[0]^t[d-1][1],'trace':t}
                yield request,key

def export(suites,split,depths,out):
    out.mkdir(parents=True,exist_ok=False);data=list(packets(suites,split,depths));write(out/'requests.jsonl',[x for x,_ in data]);write(out/'gold.jsonl',[y for _,y in data]);(out/'manifest.json').write_text(json.dumps({'split':split,'depths':depths,'requests':len(data),'requests_sha256':sha(out/'requests.jsonl'),'gold_sha256':sha(out/'gold.jsonl'),'note':'Keep gold and lineage private from the model; this development suite is not sealed confirmation.'},indent=2)+'\n')

def score(gold,responses):
    keys=lines(gold);known={x['request_id'] for x in keys};assert len(known)==len(keys);by={};dupes=set();unknown=malformed=0
    for l in responses.read_text().splitlines():
        try:r=json.loads(l);uid=r['request_id'];assert isinstance(uid,str)
        except (ValueError,KeyError,TypeError,AssertionError):malformed+=1;continue
        if uid not in known:unknown+=1;continue
        if uid in by:dupes.add(uid)
        else:by[uid]=r
    rows=[]
    for k in keys:
        uid=k['request_id'];r=by.get(uid,{});valid=uid not in dupes and uid in by
        fields={f:valid and type(r.get(f)) is int and r[f]==k[f] for f in ('final_node','prefix_mode','next_relation')};fields['trace']=valid and r.get('trace')==k['trace']
        rows.append({'request_id':uid,'pair_id':k['pair_id'],'depth':k['depth'],'valid':valid,**fields})
    report={}
    for d in sorted({x['depth'] for x in rows}):
        rs=[x for x in rows if x['depth']==d];groups=collections.defaultdict(list)
        for x in rs:groups[x['pair_id']].append(x)
        assert all(len(g)==2 for g in groups.values());report[str(d)]={'branches':len(rs),'pairs':len(groups),'missing_or_duplicate':sum(not x['valid'] for x in rs)}
        for f in ('final_node','prefix_mode','next_relation','trace'):
            report[str(d)][f]={'branch_correct':sum(x[f] for x in rs),'pair_correct':sum(all(x[f] for x in g) for g in groups.values())}
    return {'by_depth':report,'unknown_rows':unknown,'malformed_rows':malformed,'duplicate_ids':len(dupes),'usage_attestation':'none; external responses do not establish internal state fidelity'}

def train_export(corpus,out):
    assert sha(corpus)=='c8fa4bdf5904fb91f867b202516ec46d9f15f2a84d0c89f6d3bc4bfd92c4b898';rows=[]
    for r in lines(corpus):
        w=r['world'];q=r['query_actions'];d=r['depth']
        for j,b in enumerate(r['branches']):
            h=b['actions'];t=trace(w,h+q);assert t[d-1]==[r['current_node'],b['mode']] and t[-1][0]==b['future_node'];rows.append({'id':digest([r['id'],j]),'lineage':r['root_sha256'],'split':'train','source':'DOM-RLT-02 exact finite-world verifier','world':w,'history':h,'query':q,'labels':{'trace':t,'final_node':t[-1][0],'prefix_mode':t[d-1][1],'next_relation':q[0]^t[d-1][1]}})
    assert len(rows)==2628;write(out,rows)

def smoke(suites,out):
    out.mkdir(parents=True,exist_ok=False);data=list(packets(suites,'dev',[6,10,16,32,64]));write(out/'requests.jsonl',[x for x,_ in data]);write(out/'gold.jsonl',[y for _,y in data]);oracle=[];reset=[]
    for req,k in data:
        oracle.append({f:k[f] for f in ('request_id','final_node','prefix_mode','next_relation','trace')});w=req['world'];n=k['trace'][k['depth']-1][0];w={**w,'start':n};t=trace(w,req['query']);reset.append({'request_id':k['request_id'],'final_node':t[-1][0],'prefix_mode':0,'next_relation':req['query'][0]})
    write(out/'oracle.jsonl',oracle);write(out/'reset.jsonl',reset);a=score(out/'gold.jsonl',out/'oracle.jsonl');b=score(out/'gold.jsonl',out/'reset.jsonl');assert all(x['final_node']['pair_correct']==x['pairs'] and x['trace']['pair_correct']==x['pairs'] for x in a['by_depth'].values());assert all(x['final_node']['pair_correct']==0 for x in b['by_depth'].values());(out/'receipt.json').write_text(json.dumps({'oracle':a,'node_only_reset':b},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('export');a.add_argument('--suites',type=Path,required=True);a.add_argument('--split',choices=['cal','dev'],required=True);a.add_argument('--depths',type=int,nargs='+',default=[6,10,16,32,64]);a.add_argument('--out',type=Path,required=True)
    a=s.add_parser('score');a.add_argument('--gold',type=Path,required=True);a.add_argument('--responses',type=Path,required=True)
    a=s.add_parser('train-export');a.add_argument('--corpus',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=s.add_parser('smoke');a.add_argument('--suites',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.cmd=='export':export(json.loads(args.suites.read_text()),args.split,args.depths,args.out)
    elif args.cmd=='score':print(json.dumps(score(args.gold,args.responses),indent=2))
    elif args.cmd=='train-export':train_export(args.corpus,args.out)
    else:smoke(json.loads(args.suites.read_text()),args.out)
