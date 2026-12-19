"""PKM-19: native C FP32/INT8 mmap gather benchmark; warm reads only."""
import argparse
import ctypes as ct
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


def compile_kernel(folder):
    source = Path(__file__).with_name('pkm_gather.c')
    lib = Path(folder)/'pkm_gather.so'
    subprocess.run(['cc', '-O3', '-fPIC', '-shared', str(source), '-o', str(lib)], check=True)
    dll = ct.CDLL(str(lib))
    dll.gather_f32.argtypes = [ct.c_void_p]*4 + [ct.c_size_t]*3
    dll.gather_i8.argtypes = [ct.c_void_p]*5 + [ct.c_size_t]*3
    dll.gather_f32.restype = dll.gather_i8.restype = None
    return dll


def packed(bank):
    scale = np.maximum(np.max(np.abs(bank), axis=1)/127, np.finfo(np.float32).tiny).astype(np.float32)
    return np.rint(bank/scale[:, None]).clip(-127, 127).astype(np.int8), scale


def gather(dll, bank, ids, weights, out, scale=None):
    if (bank.ndim != 2 or ids.ndim != 2 or ids.shape != weights.shape or
            out.shape != (ids.shape[0], bank.shape[1]) or ids.dtype != np.int32 or
            weights.dtype != np.float32 or out.dtype != np.float32 or not out.flags.writeable or
            any(not a.flags.c_contiguous for a in (bank, ids, weights, out)) or
            ids.size == 0 or ids.min() < 0 or ids.max() >= len(bank) or
            any(np.shares_memory(out, a) for a in (bank, ids, weights))):
        raise ValueError('invalid gather buffers')
    args = [ids.ctypes.data, weights.ctypes.data, out.ctypes.data, *ids.shape, bank.shape[1]]
    if scale is None and bank.dtype == np.float32:
        dll.gather_f32(bank.ctypes.data, *args)
    elif (bank.dtype == np.int8 and scale is not None and scale.dtype == np.float32 and
          scale.shape == (len(bank),) and scale.flags.c_contiguous and not np.shares_memory(out, scale)):
        dll.gather_i8(bank.ctypes.data, scale.ctypes.data, *args)
    else:
        raise ValueError('invalid packed format')


def measure(seed, dll, folder):
    rng = np.random.default_rng(seed)
    fp = rng.standard_normal((65536, 64), dtype=np.float32)
    q, s = packed(fp)
    banks = []
    for name, arr in [('fp', fp), ('q', q), ('s', s)]:
        path = Path(folder)/name
        arr.tofile(path)
        banks.append(np.memmap(path, mode='r', dtype=arr.dtype, shape=arr.shape))
    f, v, scale = banks
    rows = []
    for locality in ('uniform', 'clustered'):
        if locality == 'uniform':
            ids = rng.integers(0, len(f), (256, 16), dtype=np.int32)
        else:
            base = rng.integers(0, len(f)-128, (256, 1), dtype=np.int32)
            ids = base + rng.integers(0, 128, (256, 16), dtype=np.int32)
        w = rng.random(ids.shape, dtype=np.float32)
        w /= w.sum(axis=1, keepdims=True)
        ref = (f[ids]*w[..., None]).sum(axis=1)
        quant_ref = (v[ids].astype(np.float32)*scale[ids, None]*w[..., None]).sum(axis=1)
        a, b = np.empty_like(ref), np.empty_like(ref)
        gather(dll, f, ids, w, a)
        gather(dll, v, ids, w, b, scale)
        assert np.allclose(a, ref, atol=2e-6) and np.allclose(b, quant_ref, atol=2e-6)
        times = {'fp32': [], 'int8': []}
        for i in range(40):
            order = ('fp32', 'int8') if i % 2 else ('int8', 'fp32')
            for mode in order:
                t = time.perf_counter_ns()
                if mode == 'fp32':
                    gather(dll, f, ids, w, a)
                else:
                    gather(dll, v, ids, w, b, scale)
                times[mode].append((time.perf_counter_ns()-t)/1e6)
        rows.append(dict(seed=seed, locality=locality, fp_bytes=f.nbytes, int8_bytes=v.nbytes+scale.nbytes,
                         fp32_p50_ms=float(np.median(times['fp32'])), int8_p50_ms=float(np.median(times['int8'])),
                         fp32_p95_ms=float(np.quantile(times['fp32'], .95)),
                         int8_p95_ms=float(np.quantile(times['int8'], .95)),
                         fp_oracle_error=float(np.max(np.abs(a-ref))),
                         packed_oracle_error=float(np.max(np.abs(b-quant_ref))),
                         quant_max_error=float(np.max(np.abs(a-b))),
                         argmax_agreement=float(np.mean(a.argmax(1)==b.argmax(1)))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output exists')
    with tempfile.TemporaryDirectory() as folder:
        dll = compile_kernel(folder)
        rows = [row for seed in (149, 151, 157) for row in measure(seed, dll, folder)]
    result = dict(platform=platform.platform(), cpu_count=os.cpu_count(), numpy=np.__version__,
                  compiler=subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
                  scope='warm mmap, validation included; no certified cold cache or hardware counters', rows=rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
