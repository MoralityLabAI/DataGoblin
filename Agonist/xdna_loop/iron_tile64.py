"""Explicitly opt in to hardware; the CPU library mode qualifies the harness."""
import argparse
import ctypes
import json
import random
import time
from pathlib import Path

N = 64
WORDS = 128
PAYLOAD = N * N + 2 * WORDS * 4
SOURCE = Path(__file__).with_name("tile64.cc")


def oracle(w, packet):
    a = list(packet[:N])
    lo, hi, tol = packet[N:N + 3]
    out = [0] * WORDS
    out[67] = -1
    if not (1 <= lo <= hi <= 64 and 0 <= tol <= 65535):
        return out
    if any(not -32768 <= v <= 32767 for v in a):
        return out
    for k in range(1, hi + 1):
        b = []
        for i in range(N):
            s = sum(w[i * N + j] * a[j] for j in range(N))
            q = abs(s) // 256 * (-1 if s < 0 else 1)
            b.append(max(-32768, min(32767, a[i] + q)))
        delta = max(abs(x - y) for x, y in zip(a, b, strict=True))
        a = b
        out[64:67] = [k, delta, int(k >= lo and delta <= tol)]
        if out[66]:
            break
    out[:N] = a
    out[67] = 0
    return out


def packet(state, lo, hi, tol=0):
    out = [0] * WORDS
    out[:N] = state
    out[N:N + 3] = [lo, hi, tol]
    return out


def cpu_runner(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    fn = lib.dg_tile64
    fn.argtypes = [ctypes.POINTER(ctypes.c_int8),
                   ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    fn.restype = None

    def run(w, p):
        out = (ctypes.c_int32 * WORDS)()
        fn((ctypes.c_int8 * (N * N))(*w), (ctypes.c_int32 * WORDS)(*p), out)
        return list(out)

    return run


def design():
    import aie.iron as iron
    import numpy as np
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker

    @iron.jit
    def graph(weights: In, controls: In, result: Out):
        wt = np.ndarray[(N * N,), np.dtype[np.int8]]
        pt = np.ndarray[(WORDS,), np.dtype[np.int32]]
        fw = ObjectFifo(wt, name='weights')
        fx = ObjectFifo(pt, name='controls')
        fy = ObjectFifo(pt, name='result')
        kernel = ExternalFunction('dg_tile64', source_file=str(SOURCE), arg_types=[wt, pt, pt])

        def core(w_h, x_h, y_h, fn):
            w = w_h.acquire(1)
            x = x_h.acquire(1)
            y = y_h.acquire(1)
            fn(w, x, y)
            w_h.release(1)
            x_h.release(1)
            y_h.release(1)

        worker = Worker(core, [fw.cons(), fx.cons(), fy.prod(), kernel])

        def sequence(w, x, y, w_h, x_h, y_h):
            w_h.fill(w)
            x_h.fill(x)
            y_h.drain(y, wait=True)

        rt = Runtime(sequence, [wt, pt, pt, fw.prod(), fx.prod(), fy.cons()])
        return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()
    return graph


def npu_runner():
    # No device setup or model downloads on import, and no implicit CPU fallback.
    devices = []
    for node in Path('/sys/class/accel').glob('accel[0-9]*'):
        if (node / 'device/driver').resolve().name == 'amdxdna':
            devices.append(node)
    if len(devices) != 1:
        raise RuntimeError('expected exactly one Linux amdxdna accelerator')
    import aie.iron as iron
    import numpy as np

    graph = design()

    def run(w, p):
        weights = iron.tensor(w, dtype=np.int8, device='npu')
        controls = iron.tensor(p, dtype=np.int32, device='npu')
        out = iron.zeros(WORDS, dtype=np.int32, device='npu')
        graph(weights, controls, out)
        return out.numpy().tolist()

    return run, str(devices[0].resolve())


def require_equal(got, expected):
    if got != expected:
        raise RuntimeError('kernel result differs from integer oracle')


def suite(run, repeats):
    rng = random.Random(482032)
    x = [rng.randrange(-32768, 32768) for _ in range(N)]
    diag = [-128 if i // N == i % N else 0 for i in range(N * N)]
    dense = [rng.randrange(-128, 128) for _ in range(N * N)]
    cases = [([0] * (N * N), x), (diag, x), ([-128] * (N * N), [-32768] * N), (dense, x)]
    policies = [(k, k, 0) for k in (1, 2, 3, 4, 8, 16, 32, 64)] + [(2, 8, 8), (3, 64, 65535)]
    checked = 0
    for w, state in cases:
        for policy in policies:
            p = packet(state, *policy)
            require_equal(run(w, p), oracle(w, p))
            checked += 1
    for p in (packet(x, 0, 1), packet(x, 1, 65), packet(x, 1, 1, -1), packet([32768, *x[1:]], 1, 1)):
        require_equal(run(dense, p), oracle(dense, p))
        checked += 1
    rows = []
    for k in (1, 2, 4, 8, 16):
        p = packet(x, k, k)
        expected = oracle(dense, p)
        fused_times, host_times = [], []
        for _ in range(repeats):
            t = time.perf_counter_ns()
            fused = run(dense, p)
            fused_times.append(time.perf_counter_ns() - t)
            require_equal(fused, expected)
            state = x
            t = time.perf_counter_ns()
            for _ in range(k):
                host = run(dense, packet(state, 1, 1))
                if host[67] != 0 or host[64] != 1:
                    raise RuntimeError('invalid host-dispatch result')
                state = host[:N]
            host_times.append(time.perf_counter_ns() - t)
            host[64] = k
            require_equal(host, expected)
        rows.append(dict(depth=k, fused_calls=1, host_calls=k,
                         fused_payload_bytes=PAYLOAD, host_payload_bytes=k * PAYLOAD,
                         fused_wall_ns=fused_times, host_wall_ns=host_times))
    return dict(qualification_cases=checked, benchmark_rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--cpu-lib', type=Path)
    modes.add_argument('--run-npu', action='store_true')
    p.add_argument('--repeats', type=int, choices=range(1, 11), default=3)
    p.add_argument('--toolchain-id')
    args = p.parse_args()
    if args.run_npu:
        if not args.toolchain_id:
            p.error('--run-npu requires --toolchain-id (installed compiler/runtime revision)')
        run, device = npu_runner()
        meta = dict(backend='iron_npu_requested', device=device, toolchain_id=args.toolchain_id)
    else:
        run = cpu_runner(args.cpu_lib)
        meta = dict(backend='cpu_ctypes', device=None, toolchain_id=None)
    print(json.dumps(dict(meta, **suite(run, args.repeats)), indent=2))


if __name__ == '__main__':
    main()
