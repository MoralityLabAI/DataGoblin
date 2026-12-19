"""Export all four suffixes; keep original lineage and record pair eligibility."""
import argparse,itertools,json
from pathlib import Path
from audit import trace,digest,sha
from interface import lines,write
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert sha(a.corpus)=='c8fa4bdf5904fb91f867b202516ec46d9f15f2a84d0c89f6d3bc4bfd92c4b898';rows=[]
    for r in lines(a.corpus):
        w=r['world'];d=r['depth'];hs=[b['actions'] for b in r['branches']]
        for q0 in itertools.product((0,1),repeat=2):
            q=list(q0);ts=[trace(w,h+q) for h in hs];eligible=ts[0][-1][0]!=ts[1][-1][0];pair=digest([r['id'],q]);
            for j,(h,t) in enumerate(zip(hs,ts)):
                # Independent forward traversal, then compare with archived prefix.
                n=w['start'];m=0;direct=[]
                for act in h+q:n=w['permutations'][act^m][n];m^=w['switch_marks'][n];direct.append([n,m])
                assert direct==t and t[d-1]==[r['current_node'],r['branches'][j]['mode']];rows.append({'id':digest([pair,j]),'pair_id':pair,'lineage':r['root_sha256'],'split':'train','source':'DOM-RLT-02 exact finite-world verifier / all queries','world':w,'history':h,'query':q,'disambiguating':eligible,'labels':{'trace':t,'final_node':t[-1][0],'prefix_mode':t[d-1][1],'next_relation':q[0]^t[d-1][1]}})
    assert len(rows)==10512 and len({x['id'] for x in rows})==10512;write(a.out,rows);print(json.dumps({'rows':len(rows),'roots':len({x['lineage'] for x in rows}),'disambiguating_pairs':sum(x['disambiguating'] for x in rows)//2,'sha256':sha(a.out),'scope':'same underlying 714 lineages as DOM03 export; no incremental unique-root claim'}))
