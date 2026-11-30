"""PKM-52: guarded native CPU qualification on Linux or Windows x64."""
import argparse
import ctypes as ct
import hashlib
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np


def supported():
    if platform.machine().lower() not in ('amd64', 'x86_64') or ct.sizeof(ct.c_size_t) != 8:
        return False
    if platform.system() == 'Windows':
        # PF_AVX2_INSTRUCTIONS_AVAILABLE, Windows 10 version 2004 or newer.
        fn = ct.WinDLL('kernel32', use_last_error=True).IsProcessorFeaturePresent
        fn.argtypes = [ct.c_uint32]
        fn.restype = ct.c_int
        return bool(fn(40))
    if platform.system() == 'Linux':
        try:
            lines = Path('/proc/cpuinfo').read_text().splitlines()
        except OSError:
            return False
        flags = [line.split(':', 1)[1].split() for line in lines if line.startswith('flags') and ':' in line]
        return bool(flags) and all('avx2' in flag for flag in flags)
    return False


def build(folder, compiler=None):
    if not supported():
        raise RuntimeError('AVX2 availability not verified on this OS and architecture')
    windows = platform.system() == 'Windows'
    exe = shutil.which(compiler or ('gcc' if windows else 'cc'))
    if exe is None:
        raise RuntimeError('required local compiler unavailable')
    if windows:
        target = subprocess.check_output([exe, '-dumpmachine'], text=True).strip()
        if not target.startswith('x86_64') or 'mingw' not in target:
            raise RuntimeError('require an x86-64 MinGW-compatible compiler')
    flags = ['-O3', '-mavx2', '-ffp-contract=off', '-shared']
    flags += ['-Wl,--export-all-symbols'] if windows else ['-fPIC']
    src = Path(__file__).parent
    path = folder / ('pkm_target.dll' if windows else 'pkm_target.so')
    if path.exists():
        raise FileExistsError(path)
    sources = [src / 'pkm_simd.c', src / 'pkm_fused.c']
    command = [exe, *flags, *map(str, sources), '-o', str(path)]
    subprocess.run(command, check=True, timeout=60)
    lib = ct.CDLL(str(path.resolve()))
    for name, pointers, sizes in [('gather_i8', 5, 3), ('residual', 4, 2), ('fused_i8', 7, 3)]:
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_void_p] * pointers + [ct.c_size_t] * sizes
        fn.restype = None
    info = dict(command=command, compiler=subprocess.check_output([exe, '--version'], text=True).splitlines()[0],
                binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    return lib, info


def validate(bank, scale, ids, weights, hidden, gate):
    arrays = (bank, scale, ids, weights, hidden, gate)
    types = (np.int8, np.float32, np.int32, np.float32, np.float32, np.float32)
    if any(not isinstance(a, np.ndarray) or a.dtype != t or not a.flags.c_contiguous or not a.flags.aligned
           for a, t in zip(arrays, types, strict=True)):
        raise ValueError('dtype, alignment or layout mismatch')
    if bank.ndim != 2 or ids.ndim != 2 or min(*bank.shape, *ids.shape) < 1:
        raise ValueError('empty or invalid bank/query dimensions')
    batch, top = ids.shape
    rows, width = bank.shape
    if (scale.shape != (rows,) or weights.shape != (batch, top) or hidden.shape != (batch, width)
            or gate.shape != (batch,) or ids.min() < 0 or ids.max() >= rows):
        raise ValueError('shape or index mismatch')
    if np.any(scale <= 0) or any(not np.isfinite(a).all() for a in (scale, weights, hidden, gate)):
        raise ValueError('nonfinite input or nonpositive scale')
    return batch, top, width


def execute(lib, bank, scale, ids, weights, hidden, gate):
    dims = validate(bank, scale, ids, weights, hidden, gate)
    temp, separate, fused = [np.empty_like(hidden) for _ in range(3)]
    ptr = [a.ctypes.data for a in (bank, scale, ids, weights, hidden, gate, temp, separate, fused)]
    lib.gather_i8(*ptr[:4], ptr[6], *dims)
    lib.residual(ptr[6], ptr[4], ptr[5], ptr[7], dims[0], dims[2])
    lib.fused_i8(*ptr[:6], ptr[8], *dims)
    return separate, fused


def fixture(seed, width, top):
    rng = np.random.default_rng(seed)
    bank = rng.integers(-127, 128, (257, width), dtype=np.int8)
    scale = rng.uniform(.001, .02, len(bank)).astype(np.float32)
    ids = rng.integers(0, len(bank), (8, top), dtype=np.int32)
    ids[0, :] = len(bank) - 1
    weights = rng.uniform(-.5, .5, ids.shape).astype(np.float32)
    hidden = rng.standard_normal((len(ids), width), dtype=np.float32)
    gate = rng.uniform(-1, 1, len(ids)).astype(np.float32)
    gate[0] = 0
    return bank, scale, ids, weights, hidden, gate


def qualify(lib):
    rows = []
    for seed in (601, 607, 613):
        for width in (1, 7, 8, 9, 64, 67, 256):
            for top in (1, 4, 16):
                bank, scale, ids, weights, hidden, gate = args = fixture(seed, width, top)
                separate, fused = execute(lib, *args)
                ref = hidden + gate[:, None] * (
                    bank[ids].astype(np.float32) * (weights * scale[ids])[..., None]).sum(1)
                error = float(np.max(np.abs(fused - ref)))
                pair = float(np.max(np.abs(fused - separate)))
                if error > 3e-6 or pair != 0 or not np.array_equal(fused[0], hidden[0]):
                    raise RuntimeError('native parity gate failed')
                times = []
                for _ in range(20):
                    start = time.perf_counter_ns()
                    execute(lib, *args)
                    times.append((time.perf_counter_ns() - start) / 1000)
                rows.append(dict(seed=seed, width=width, top=top, oracle_error=error, pair_error=pair,
                                 checked_pair_p50_us=float(np.median(times))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='fresh run directory, outside checkpoint')
    parser.add_argument('--compiler', help='installed, trusted GNU-compatible compiler executable')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    lib, build_info = build(args.out, args.compiler)
    result = dict(status='cpu_parity_passed', platform=platform.platform(), numpy=np.__version__,
                  build=build_info, rows=qualify(lib), scope='small resident fixtures; checked paired calls',
                  npu_execution=False, checkpoint_evaluation=False)
    with (args.out / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
