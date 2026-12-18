"""Public qualification of split-local bounds and Boolean sharing."""
import argparse
import itertools
import json
import resource
import time

from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_03.learn import table
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import mini_bucket, order_for, problem
from research.spectral_algebra_08.dual import rebalance
from research.spectral_algebra_09.r1cs import Circuit, measure
from research.spectral_algebra_10 import split
from research.spectral_algebra_10.synthesis import SharedCircuit, graph_circuit, isolated


def run():
    for weight in (1,4,16):
        table(weight)
    bounds=[]
    for i,(family,size) in enumerate([('grid',7),('grid',8),('grid',9),('grid',10),('dense',10),('dense',13),('sparse',15)]*2):
        p=problem(family,size,101000+i)
        factors=Relaxation(p).factors
        _,_,order=order_for(factors,tuple(range(p.n)))
        t=time.process_time()
        base=mini_bucket(factors,order,7)[0]
        base_cpu=time.process_time()-t
        t=time.process_time()
        shifted,_=rebalance(factors,order,1)
        root=mini_bucket(shifted,order,7)[0]
        root_cpu=time.process_time()-t
        t=time.process_time()
        value,moves,entries=split.evaluate(factors,order,7)
        local_cpu=time.process_time()-t
        assert split.evaluate(factors,order,7,moves)[0]==value
        bounds.append(dict(root=101000+i,family=family,size=size,base=base,root_shift=root,local=value,
                           base_cpu=base_cpu,root_cpu=root_cpu,local_cpu=local_cpu,splits=len(moves),entries=entries))
    rows=[]
    builders=[('isolated',m,lambda a,c,m=m:isolated(m,a,c)) for m in range(4,16)]
    builders += [(name,m,lambda a,c,m=m,graph=graph:graph_circuit(graph,m,a,c))
                 for name,graph in s.GRAPHS.items() for m in range(4,8)]
    for name,m,builder in builders:
        for arm,cls in itertools.product(('schoolbook','rank','r1cs'),(Circuit,SharedCircuit)):
            c,cases=builder(arm,cls)
            rows.append(dict(family=name,modulus=m,arm=arm,compiler=cls.__name__,**measure(c,cases)))
    return dict(bounds=bounds,rows=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    with open(p.parse_args().out,'w',encoding='utf-8') as f:
        json.dump(run(),f,indent=2)
