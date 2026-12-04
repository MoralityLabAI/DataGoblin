"""PKM-37: interleaved warm-cache AVX2 gather plus residual benchmark."""
import argparse
import ctypes as ct
import itertools
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from Agonist.pkm_native import packed
from Agonist.pkm_simd import supported


def build(folder):
    if not supported():
        raise RuntimeError('AVX2 capability unverified')
    path = Path(folder)/'fused.so'
    src = Path(__file__).parent
    subprocess.run(['cc','-O3','-mavx2','-ffp-contract=off','-fPIC','-shared',
                    str(src/'pkm_simd.c'),str(src/'pkm_fused.c'),'-o',str(path)],check=True)
    lib = ct.CDLL(str(path))
    for name,pointers,sizes in [('gather_i8',5,3),('residual',4,2),('fused_i8',7,3)]:
        fn = getattr(lib,name)
        fn.argtypes = [ct.c_void_p]*pointers+[ct.c_size_t]*sizes
        fn.restype = None
    return lib


def measure(lib,seed,width,top,locality):
    g = np.random.default_rng(seed)
    fp = g.standard_normal((32768,width),dtype=np.float32)
    bank,scale = packed(fp)
    batch = 256
    ids = g.integers(len(bank),size=(batch,top),dtype=np.int32) if locality=='uniform' else (
        g.integers(len(bank)-128,size=(batch,1),dtype=np.int32)+g.integers(128,size=(batch,top),dtype=np.int32))
    weights = g.random(ids.shape,dtype=np.float32)
    weights /= weights.sum(1,keepdims=True)
    hidden = g.standard_normal((batch,width),dtype=np.float32)
    gate = g.random(batch,dtype=np.float32)
    temp, separate, fused = [np.empty_like(hidden) for _ in range(3)]
    arrays = [bank,scale,ids,weights,hidden,gate,temp,separate,fused]
    assert all(a.flags.c_contiguous for a in arrays) and ids.min()>=0 and ids.max()<len(bank)
    assert bank.dtype==np.int8 and ids.dtype==np.int32 and all(a.dtype==np.float32 for a in arrays[1:2]+arrays[3:])
    ptr = [a.ctypes.data for a in arrays]
    def unfused():
        lib.gather_i8(*ptr[:4],ptr[6],batch,top,width)
        lib.residual(ptr[6],ptr[4],ptr[5],ptr[7],batch,width)
    def single():
        lib.fused_i8(*ptr[:6],ptr[8],batch,top,width)
    unfused()
    single()
    ref = hidden+gate[:,None]*(bank[ids].astype(np.float32)*scale[ids,None]*weights[...,None]).sum(1)
    assert np.allclose(separate,ref,atol=3e-6) and np.allclose(fused,ref,atol=3e-6)
    timing = [[],[]]
    for _ in range(50):
        for i in g.permutation(2):
            t=time.perf_counter_ns()
            (unfused,single)[i]()
            timing[i].append((time.perf_counter_ns()-t)/1000)
    return dict(seed=seed,width=width,top=top,locality=locality,
                separate_us=float(np.median(timing[0])),fused_us=float(np.median(timing[1])),
                separate_p95=float(np.quantile(timing[0],.95)),fused_p95=float(np.quantile(timing[1],.95)),
                oracle_error=float(np.max(np.abs(fused-ref))),pair_error=float(np.max(np.abs(fused-separate))),
                avoided_temporary_bytes=temp.nbytes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error('output exists')
    with tempfile.TemporaryDirectory() as folder:
        lib=build(folder)
        rows=[measure(lib,*q) for q in itertools.product((307,311,313),(64,67,256),(4,16),('uniform','clustered'))]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:
        json.dump(dict(scope='warm resident bank; buffer prevalidated; no cold cache claim',
                       rows=rows),f,indent=2)


if __name__=='__main__':
    main()
