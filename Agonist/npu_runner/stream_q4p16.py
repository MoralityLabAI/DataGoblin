"""Four-worker Q4P16 stream with one activation upload per K chunk and row batch."""
import argparse
import ctypes
import json
from pathlib import Path

from q4p16 import DOTS, GROUP, HERE, ROWS, TARGETS, WEIGHT_BYTES, K, sha

WORKERS = 4
ROUNDS = (8, 32, 280)


def design(rounds):
    if rounds not in ROUNDS:
        raise ValueError('unsupported stream length')
    import aie.iron as iron
    import numpy as np
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
    from aie.iron.controlflow import range_

    slots = WORKERS * rounds

    @iron.jit
    def graph(weights: In, activation: In, result: Out):
        wt = np.ndarray[(WEIGHT_BYTES,), np.dtype[np.uint8]]
        xt = np.ndarray[(K,), np.dtype[np.int8]]
        dt = np.ndarray[(DOTS,), np.dtype[np.int32]]
        sw = np.ndarray[(WORKERS * WEIGHT_BYTES,), np.dtype[np.uint8]]
        sd = np.ndarray[(WORKERS * DOTS,), np.dtype[np.int32]]
        all_w = np.ndarray[(slots * WEIGHT_BYTES,), np.dtype[np.uint8]]
        all_d = np.ndarray[(slots * DOTS,), np.dtype[np.int32]]
        fw = ObjectFifo(sw, name='packed_stream', depth=2)
        ws = fw.cons().split([i * WEIGHT_BYTES for i in range(WORKERS)], obj_types=[wt] * WORKERS,
                             depths=[2] * WORKERS, names=[f'w{i}' for i in range(WORKERS)])
        fx = ObjectFifo(xt, name='activation_broadcast', depth=1)
        fy = ObjectFifo(sd, name='dot_stream', depth=2)
        ds = fy.prod().join([i * DOTS for i in range(WORKERS)], obj_types=[dt] * WORKERS,
                            depths=[2] * WORKERS, names=[f'd{i}' for i in range(WORKERS)])
        fn = ExternalFunction('dg_q4p16_dots', source_file=str(HERE / 'q4p16_dot.cc'), arg_types=[wt, xt, dt])

        def core(wh, xh, yh, kernel):
            x = xh.acquire(1)
            for _ in range_(rounds):
                w = wh.acquire(1)
                y = yh.acquire(1)
                kernel(w, x, y)
                wh.release(1)
                yh.release(1)
            xh.release(1)

        workers = [Worker(core, [ws[i].cons(), fx.cons(), ds[i].prod(), fn], name=f'row{i}')
                   for i in range(WORKERS)]

        def sequence(w, x, y, wh, xh, yh):
            xh.fill(x)
            wh.fill(w)
            yh.drain(y, wait=True)

        rt = Runtime(sequence, [all_w, xt, all_d, fw.prod(), fx.prod(), fy.cons()])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return graph


def iter_batches(packed, qx, rows, rounds):
    """Yield K-major, row-batch-major packets from upstream tile-major packed weights."""
    if rounds not in ROUNDS or rows < 1 or not len(qx) or len(qx) % GROUP:
        raise ValueError('invalid stream geometry')
    tiles = (rows + ROWS - 1) // ROWS
    stride = len(qx) * ROWS // 2
    if len(packed) != tiles * stride or any(v < -128 or v > 127 for v in qx):
        raise ValueError('invalid packed matrix or activations')
    slots = WORKERS * rounds
    for start in range(0, len(qx), K):
        x = list(qx[start:start+K])
        groups = len(x) // GROUP
        x += [0] * (K - len(x))
        take = groups * GROUP * ROWS // 2
        offset = start * ROWS // 2
        for first in range(0, tiles, slots):
            count = min(slots, tiles-first)
            if len(qx) == K and count == slots:
                # Already contiguous in upstream P16 order: no re-packing.
                yield first, count, groups, packed[first*stride:(first+count)*stride], x
                continue
            packet = bytearray(slots * WEIGHT_BYTES)
            for slot in range(count):
                src = (first + slot) * stride + offset
                dst = slot * WEIGHT_BYTES
                packet[dst:dst+take] = packed[src:src+take]
                packet[dst+take:dst+WEIGHT_BYTES] = b'\x88' * (WEIGHT_BYTES-take)
            # Inactive row slots contain raw nibble zero, hence raw dot zero.
            yield first, count, groups, bytes(packet), x


def stream_dots(run, packed, qx, rows, rounds):
    """Reconstruct each output row tile's group-major raw dot sums in original K order."""
    slots = WORKERS * rounds
    tiles = (rows + ROWS - 1) // ROWS
    result = [[] for _ in range(tiles)]
    calls = 0
    for first, count, groups, w, x in iter_batches(packed, qx, rows, rounds):
        out = run(w, x)
        if len(out) != slots * DOTS or any(abs(v) > 64 * 15 * 128 for v in out):
            raise ValueError('invalid stream dot result')
        if any(out[count*DOTS:]):
            raise ValueError('inactive row slot returned nonzero data')
        for slot in range(count):
            begin = slot * DOTS
            end = begin + groups * ROWS
            if any(out[end:begin+DOTS]):
                raise ValueError('inactive K group returned nonzero data')
            result[first+slot].extend(out[begin:end])
        calls += 1
    return result, calls


def cpu_stream_runner(path, rounds):
    if rounds not in ROUNDS:
        raise ValueError('unsupported stream length')
    lib = ctypes.CDLL(str(path.resolve()))
    fn = lib.dg_q4p16_stream_cpu
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8),
                   ctypes.POINTER(ctypes.c_int32), ctypes.c_uint]
    fn.restype = ctypes.c_int
    slots = WORKERS * rounds

    def run(w, x):
        if len(w) != slots * WEIGHT_BYTES or len(x) != K:
            raise ValueError('invalid stream packet')
        out = (ctypes.c_int32 * (slots * DOTS))()
        if fn((ctypes.c_uint8 * len(w)).from_buffer_copy(w), (ctypes.c_int8 * K)(*x), out, rounds):
            raise RuntimeError('CPU stream simulation failed')
        return list(out)

    return run


def compile_graph(target, rounds, out, folded):
    out.mkdir(parents=True, exist_ok=False)
    receipt = {'status': 'started', 'target': target, 'rounds': rounds, 'workers': WORKERS,
               'sources': {n: sha(HERE / n) for n in ('q4p16.py', 'stream_q4p16.py', 'q4p16_dot.cc')}}
    path = out / 'compile.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        import aie.iron as iron
        from aie.iron import device
        from aie.utils import npu_runtime_folds_ddr_addr_offset

        actual = npu_runtime_folds_ddr_addr_offset()
        if actual is not folded:
            raise ValueError('unexpected DDR patch ABI')
        receipt['ddr_addr_folded'] = actual
        with iron.set_current_device(getattr(device, TARGETS[target])()):
            graph = design(rounds)
            (out / 'design.mlir').write_text(str(graph.as_mlir()))
            graph.compile(xclbin_path=str(out / 'design.xclbin'), inst_path=str(out / 'design.insts.bin'))
        names = ('design.mlir', 'design.xclbin', 'design.insts.bin')
        if any(not (out / n).stat().st_size for n in names):
            raise ValueError('empty compiled artifact')
        receipt['artifacts'] = {n: sha(out / n) for n in names}
        receipt['status'] = 'passed'
    except Exception as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return int(receipt['status'] != 'passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', choices=TARGETS, required=True)
    p.add_argument('--rounds', type=int, choices=ROUNDS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--abi', choices=('folded', 'unfolded'), required=True)
    a = p.parse_args()
    return compile_graph(a.target, a.rounds, a.out, a.abi == 'folded')


if __name__ == '__main__':
    raise SystemExit(main())
