"""PKM-28: interleaved scalar/AVX2 mmap gather, warm-cache qualification."""
import argparse
import ctypes as ct
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from Agonist.pkm_native import gather, packed


def supported():
    return (platform.machine() in ('x86_64', 'AMD64') and Path('/proc/cpuinfo').exists()
            and 'avx2' in Path('/proc/cpuinfo').read_text().split())


def compile_pair(folder):
    if not supported():
        raise RuntimeError('AVX2 CPU capability not verified')
    result = {}
    for mode, name, flags in [('baseline', 'pkm_gather.c', []), ('avx2', 'pkm_simd.c', ['-mavx2'])]:
        path = Path(folder)/(mode+'.so')
        subprocess.run(['cc', '-O3', '-ffp-contract=off', '-fPIC', '-shared', *flags,
                        str(Path(__file__).with_name(name)), '-o', str(path)], check=True)
        dll = ct.CDLL(str(path))
        dll.gather_f32.argtypes = [ct.c_void_p]*4+[ct.c_size_t]*3
        dll.gather_i8.argtypes = [ct.c_void_p]*5+[ct.c_size_t]*3
        dll.gather_f32.restype = dll.gather_i8.restype = None
        result[mode] = dll
    return result


def measure(seed, width, folder, libs):
    rng = np.random.default_rng(seed)
    fp = rng.standard_normal((65536, width), dtype=np.float32)
    q, scale = packed(fp)
    banks = []
    for name, arr in [('fp', fp), ('q', q), ('s', scale)]:
        path = Path(folder)/name
        arr.tofile(path)
        banks.append(np.memmap(path, mode='r', dtype=arr.dtype, shape=arr.shape))
    f, v, s = banks
    results = []
    for locality in ('uniform', 'clustered'):
        ids = rng.integers(0, len(f), (256, 16), dtype=np.int32) if locality == 'uniform' else (
            rng.integers(0, len(f)-128, (256, 1), dtype=np.int32)+rng.integers(0, 128, (256, 16), dtype=np.int32))
        w = rng.random(ids.shape, dtype=np.float32)
        w /= w.sum(axis=1, keepdims=True)
        ref = (f[ids]*w[..., None]).sum(1)
        qref = (v[ids].astype(np.float32)*s[ids, None]*w[..., None]).sum(1)
        jobs = [(mode, fmt) for mode in libs for fmt in ('fp32', 'int8')]
        timings = {job: [] for job in jobs}
        outputs = {job: np.empty_like(ref) for job in jobs}
        for job in jobs:
            mode, fmt = job
            gather(libs[mode], f if fmt == 'fp32' else v, ids, w, outputs[job], None if fmt == 'fp32' else s)
            assert np.allclose(outputs[job], ref if fmt == 'fp32' else qref, atol=3e-6)
        for _ in range(60):
            for j in rng.permutation(len(jobs)):
                mode, fmt = jobs[j]
                t = time.perf_counter_ns()
                gather(libs[mode], f if fmt == 'fp32' else v, ids, w, outputs[(mode, fmt)],
                       None if fmt == 'fp32' else s)
                timings[(mode, fmt)].append((time.perf_counter_ns()-t)/1000)
        for mode, fmt in jobs:
            times = timings[(mode, fmt)]
            out = outputs[(mode, fmt)]
            results.append(dict(seed=seed, width=width, locality=locality, implementation=mode, format=fmt,
                                p50_us=float(np.median(times)), p95_us=float(np.quantile(times,.95)),
                                oracle_error=float(np.max(np.abs(out-(ref if fmt=='fp32' else qref)))),
                                agreement=float(np.mean(out.argmax(1)==ref.argmax(1))),
                                bytes=int(f.nbytes if fmt=='fp32' else v.nbytes+s.nbytes)))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output exists')
    with tempfile.TemporaryDirectory() as folder:
        libs = compile_pair(folder)
        rows = [row for seed in (211,223,227) for width in (64,67,256) for row in measure(seed,width,folder,libs)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(dict(scope='warm mmap; validation included', platform=platform.platform(), rows=rows,
                       compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0]),f,indent=2)


if __name__ == '__main__':
    main()
