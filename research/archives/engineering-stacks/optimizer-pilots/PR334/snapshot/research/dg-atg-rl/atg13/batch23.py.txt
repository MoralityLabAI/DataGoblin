"""ATG-23: checked precomputed batch kernel and matched FP64 CPU comparison."""
import ctypes as C
import json
import subprocess
import tempfile
import time
from dataclasses import replace
from fractions import Fraction as F
from math import prod
from pathlib import Path
from random import Random
from statistics import median

from two_odds22 import Rule, fixtures, oracle, rule, signed_bits


def precompute(r):
    if signed_bits(r)>64:
        raise OverflowError('rule exceeds conservative signed width')
    d=len(r.weights[0])-1
    maxe=tuple(map(max,zip(*r.exponents,strict=True)))
    H=1<<r.sb
    den=tuple(1<<b for b in r.ob)
    return tuple(c*H**(d-k)*prod(n**e*b**(m-e) for n,b,m,e in zip(r.nums,den,maxe,ex,strict=True))
                 for row,ex in zip(r.weights,r.exponents,strict=True) for k,c in enumerate(row))


def library(path):
    root=Path(__file__).parent
    subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',
                    str(root/'runtime22.c'),str(root/'batch23.c'),'-o',str(path)],check=True)
    lib=C.CDLL(str(path)); i=C.c_int; l=C.c_int64; lp=C.POINTER(l)
    lib.batch_old.argtypes=[i,i,i,i,lp,C.POINTER(i),lp,C.POINTER(i),lp,C.c_size_t,lp]
    lib.batch_fixed.argtypes=[i,i,i,i,lp,lp,C.c_size_t,lp]
    lib.batch_double.argtypes=[i,i,i,i,C.POINTER(C.c_double),lp,C.c_size_t,lp]
    for name in ('batch_old','batch_fixed','batch_double'):
        getattr(lib,name).restype=i
    return lib


def prepare(lib,r,states):
    """One-time plan and buffers. Warm call measures dispatch + native computation."""
    n=len(r.weights); d=len(r.weights[0])-1; count=len(states)
    if not count or any(type(v) is not int or not 0<=v<=1<<r.sb for v in states):
        raise ValueError('invalid states')
    plan=precompute(r)
    if any(not -(1<<63)<=v<(1<<63) for v in (*plan,*(v for w in r.weights for v in w),*r.nums)):
        raise OverflowError('argument width')
    l=C.c_int64; i=C.c_int
    xs=(l*count)(*states); out=(l*(count*n))()
    fixed=(l*len(plan))(*plan); double=(C.c_double*len(plan))(*plan)
    old=(l*(n*(d+1)))(*(v for row in r.weights for v in row)); exp=(i*(2*n))(*(v for row in r.exponents for v in row))
    nums=(l*2)(*r.nums); ob=(i*2)(*r.ob); common=(n,d,r.sb,r.pb)
    args={'old':(lib.batch_old,(*common,old,exp,nums,ob,xs,count,out)),
          'fixed':(lib.batch_fixed,(*common,fixed,xs,count,out)),
          'double':(lib.batch_double,(*common,double,xs,count,out))}

    def run(mode,read=False):
        f,a=args[mode]; rc=f(*a)
        if rc:
            raise OverflowError('native checked intermediate') if rc==-2 else ValueError('native rejected input')
        return tuple(tuple(out[j*n+i] for i in range(n)) for j in range(count)) if read else None
    return run


def panel_rules():
    for name,p in fixtures():
        if name=='equality':
            continue
        bits,pb=(8,16) if name=='narrow' else (2,12) if name=='complementary' else (2,8)
        yield name,rule(p,(2<<bits,2<<bits),(bits,bits),pb,12)
    # A wider positive synthetic runtime-only rule, not certified for a reward objective.
    rng=Random(2300)
    yield 'runtime16',Rule(tuple((40,rng.randint(-5,5),rng.randint(-5,5)) for _ in range(16)),
                           tuple((rng.randrange(3),rng.randrange(3)) for _ in range(16)),(7,9),(2,2),8,10)


def experiment():
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        lib=library(Path(td)/'kernel.so')
        for name,r in panel_rules():
            states=list(range((1<<r.sb)+1))
            run=prepare(lib,r,states)
            old=run('old',True); exact=run('fixed',True); fp=run('double',True)
            assert old==exact==tuple(oracle(r,s) for s in states)
            mismatch=sum(a!=b for a,b in zip(exact,fp,strict=True))
            max_error=max(abs(x-y) for a,b in zip(exact,fp,strict=True) for x,y in zip(a,b,strict=True))
            for count in (1,32,256,len(states)):
                t=time.perf_counter(); fn=prepare(lib,r,states[:count]); setup=1e6*(time.perf_counter()-t)
                for mode in ('old','fixed','double'):
                    fn(mode)
                times={m:[] for m in ('old','fixed','double')}
                repeat=max(10,min(2000,16384//count))
                for j in range(9):
                    order=list(times) if j%2==0 else list(times)[::-1]
                    for mode in order:
                        t=time.perf_counter()
                        for _ in range(repeat):
                            fn(mode)
                        times[mode].append(1e6*(time.perf_counter()-t)/repeat)
                rows.append(dict(name=name,count=count,setup_us=setup,us={m:median(v) for m,v in times.items()},
                                 full_grid=len(states),fp_mismatch=mismatch,max_count_diff=max_error))
    return rows


def test_batch():
    with tempfile.TemporaryDirectory() as td:
        lib=library(Path(td)/'kernel.so')
        for _,r in panel_rules():
            states=[0,1,1<<(r.sb-1),(1<<r.sb)-1,1<<r.sb]
            run=prepare(lib,r,states)
            assert run('fixed',True)==run('old',True)==tuple(oracle(r,s) for s in states)
        r=Rule(((1,),(1,),(1,)),((0,0),)*3,(1,1),(0,0),8,12)
        assert prepare(lib,r,[0,4096])('fixed',True)==((86,85,85),)*2
        try:
            prepare(lib,replace(r,weights=((1<<62,),(1,),(1,))),[0])
        except OverflowError:
            pass
        else:
            raise AssertionError('overflowing plan accepted')
        try:
            prepare(lib,r,[-1])
        except ValueError:
            pass
        else:
            raise AssertionError('invalid state accepted')
        # Exact near-tie fits int64, but converting the masses to double loses the distinction.
        k=2**45+2**40
        near=Rule(((255*k-1,),(257*k+1,)),((0,0),(0,0)),(1,1),(0,0),8,12)
        run=prepare(lib,near,[0])
        assert run('fixed',True)==run('old',True)==((127,129),)
        assert run('double',True)==((128,128),)
        # Exercise native overflow and invalid state directly, bypassing plan checks.
        out=(C.c_int64*2)(-999,-999); xs=(C.c_int64*1)(0)
        bad=(C.c_int64*2)(1<<62,1)
        assert lib.batch_fixed(2,0,12,8,bad,xs,1,out)==-2 and tuple(out)==(-999,-999)
        xs[0]=-1
        assert lib.batch_fixed(2,0,12,8,bad,xs,1,out)==-1 and tuple(out)==(-999,-999)


if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
