"""Finite four-job, four-shard recurrent session. Hardware execution is opt-in."""
import argparse
import ctypes
import json
import random
import time
from pathlib import Path

N, ROWS, SHARDS, LANES = 256, 64, 4, 8
WORDS, JOBS, ROUNDS = 272, 4, 8
BATCH = WORDS * JOBS
WEIGHT = N * N
HERE = Path(__file__).resolve().parent


def pack(w):
    return [w[(r + lane) * N + j] for r in range(0, N, LANES) for j in range(N) for lane in range(LANES)]


def oracle(w, batch):
    result = []
    for j in range(JOBS):
        p = batch[j * WORDS:(j + 1) * WORDS]
        x = p[:N]
        lo, hi, tol = p[N:N + 3]
        out = [0] * WORDS
        out[N + 3] = -1
        if 1 <= lo <= hi <= ROUNDS and 0 <= tol <= 65535 and all(-32768 <= v <= 32767 for v in x):
            for k in range(1, hi + 1):
                y = []
                for i in range(N):
                    dot = sum(w[i * N + c] * x[c] for c in range(N))
                    residual = abs(dot) // 256 * (-1 if dot < 0 else 1)
                    y.append(max(-32768, min(32767, x[i] + residual)))
                delta = max(abs(a - b) for a, b in zip(x, y, strict=True))
                x = y
                out[N:N + 3] = [k, delta, int(k >= lo and delta <= tol)]
                if out[N + 2]:
                    break
            out[:N] = x
            out[N + 3] = 0
        result.extend(out)
    return result


def cpu_runner(path):
    lib = ctypes.CDLL(str(path.resolve()))
    fn = lib.dg_session256_cpu
    fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    fn.restype = None

    def run(w, batch):
        out = (ctypes.c_int32 * BATCH)()
        fn((ctypes.c_int8 * WEIGHT)(*w), (ctypes.c_int32 * BATCH)(*batch), out)
        return list(out)

    return run


def design():
    import aie.iron as iron
    import numpy as np
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
    from aie.iron.controlflow import range_

    @iron.jit
    def graph(weights: In, inputs: In, results: Out):
        wt = np.ndarray[(WEIGHT,), np.dtype[np.int8]]
        sw = np.ndarray[(N * ROWS,), np.dtype[np.int8]]
        bt = np.ndarray[(BATCH,), np.dtype[np.int32]]
        st = np.ndarray[(WORDS,), np.dtype[np.int32]]
        dt = np.ndarray[(ROWS,), np.dtype[np.int32]]
        fw = ObjectFifo(wt, name='weights', depth=1)
        shards = fw.cons().split([s * N * ROWS for s in range(SHARDS)], obj_types=[sw] * SHARDS,
                                 depths=[1] * SHARDS, names=[f'w{s}' for s in range(SHARDS)])
        fi = ObjectFifo(bt, name='batch_in', depth=1)
        fo = ObjectFifo(bt, name='batch_out', depth=1)
        fs = ObjectFifo(st, name='state_broadcast', depth=2)
        jt = np.ndarray[(N,), np.dtype[np.int32]]
        gathered = ObjectFifo(jt, name='joined_dots', depth=2)
        fd = gathered.prod().join([s * ROWS for s in range(SHARDS)], obj_types=[dt] * SHARDS,
                                  depths=[2] * SHARDS, names=[f'dot{s}' for s in range(SHARDS)])
        row = ExternalFunction('dg_row256', source_file=str(HERE / 'row256.cc'), arg_types=[sw, st, dt],
                               include_dirs=[str(HERE)])
        init = ExternalFunction('dg_session_init', source_file=str(HERE / 'session256.cc'), arg_types=[bt, bt],
                                include_dirs=[str(HERE)])
        emit = init.object_file.bind('dg_session_emit', [bt, bt, st])
        advance = init.object_file.bind('dg_session_advance_joined', [bt, bt, jt])
        finish = init.object_file.bind('dg_session_finish', [bt])

        def shard_core(wh, sh, dh, fn):
            w = wh.acquire(1)
            for _ in range_(JOBS * ROUNDS):
                state = sh.acquire(1)
                dot = dh.acquire(1)
                fn(w, state, dot)
                sh.release(1)
                dh.release(1)
            wh.release(1)

        def coordinator(ih, oh, sh, dh, init_fn, emit_fn, advance_fn, finish_fn):
            inp = ih.acquire(1)
            out = oh.acquire(1)
            init_fn(inp, out)
            for _ in range_(JOBS * ROUNDS):
                state = sh.acquire(1)
                emit_fn(inp, out, state)
                sh.release(1)
                dots = dh.acquire(1)
                advance_fn(inp, out, dots)
                dh.release(1)
            finish_fn(out)
            ih.release(1)
            oh.release(1)

        workers = [Worker(shard_core, [shards[s].cons(), fs.cons(), fd[s].prod(), row], name=f'shard{s}')
                   for s in range(SHARDS)]
        workers.append(Worker(coordinator, [fi.cons(), fo.prod(), fs.prod(), gathered.cons(),
                                            init, emit, advance, finish], name='coordinator'))

        def sequence(w, i, o, wh, ih, oh):
            wh.fill(w)
            ih.fill(i)
            oh.drain(o, wait=True)

        rt = Runtime(sequence, [wt, bt, bt, fw.prod(), fi.prod(), fo.cons()])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
    return graph


def npu_runner():
    devices = [p for p in Path('/sys/class/accel').glob('accel[0-9]*')
               if (p / 'device/driver').resolve().name == 'amdxdna']
    if len(devices) != 1:
        raise RuntimeError('expected exactly one Linux amdxdna accelerator')
    import aie.iron as iron
    import numpy as np

    graph = design()

    def run(w, batch):
        weights = iron.tensor(w, dtype=np.int8, device='npu')
        inputs = iron.tensor(batch, dtype=np.int32, device='npu')
        results = iron.zeros(BATCH, dtype=np.int32, device='npu')
        graph(weights, inputs, results)
        return results.numpy().tolist()

    return run, str(devices[0].resolve())


def suite(run):
    rng = random.Random(256048)
    diagonal = [-128 if i // N == i % N else 0 for i in range(WEIGHT)]
    matrices = [[0] * WEIGHT, diagonal, [-128] * WEIGHT, [127] * WEIGHT,
                [rng.randrange(-128, 128) for _ in range(WEIGHT)]]
    active, invalid, rows = 0, 0, []
    for n, w in enumerate(matrices):
        x = [rng.randrange(-32768, 32768) for _ in range(N)]
        if n == 2:
            x = [-32768] * N
        elif n == 3:
            x = [32767] * N
        batch = []
        for j, policy in enumerate(((1, 1, 0), (8, 8, 0), (2, 8, 8), (1, 9, 0))):
            state = x if j % 2 == 0 else [-v if v != -32768 else 32767 for v in x]
            batch.extend([*state, *policy, *([0] * (WORDS - N - 3))])
        expected = oracle(w, batch)
        packed = pack(w)
        start = time.perf_counter_ns()
        got = run(packed, batch)
        elapsed = time.perf_counter_ns() - start
        if got != expected:
            raise RuntimeError(f'session {n}: state/status/padding parity failed')
        for j in range(JOBS):
            p = got[j * WORDS:(j + 1) * WORDS]
            active += p[N]
            invalid += int(p[N + 3] != 0)
        rows.append({'session': n, 'wall_ns_including_allocation_and_first_compile': elapsed})
    slots = len(matrices) * JOBS * ROUNDS
    return {'sessions': len(matrices), 'jobs': len(matrices) * JOBS, 'invalid_jobs': invalid,
            'active_rounds': active, 'scheduled_rounds': slots, 'rows': rows,
            'logical_bytes_per_session': {'host_batch': WEIGHT + 2 * BATCH * 4,
                                          'host_per_job_reload': JOBS * (WEIGHT + 2 * WORDS * 4),
                                          'host_every_round_reload': JOBS * ROUNDS * (WEIGHT + 2 * WORDS * 4),
                                          'internal_consumer_bytes': JOBS * ROUNDS * SHARDS * (WORDS + ROWS) * 4}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu-lib', type=Path)
    mode.add_argument('--run-npu', action='store_true')
    parser.add_argument('--toolchain-id')
    args = parser.parse_args()
    if args.run_npu:
        if not args.toolchain_id:
            parser.error('--run-npu requires --toolchain-id')
        run, device = npu_runner()
        meta = {'backend': 'iron_npu_requested', 'device': device, 'toolchain_id': args.toolchain_id}
    else:
        run = cpu_runner(args.cpu_lib)
        meta = {'backend': 'cpu_ctypes', 'device': None, 'toolchain_id': None}
    print(json.dumps({**meta, **suite(run)}, indent=2))


if __name__ == '__main__':
    main()
