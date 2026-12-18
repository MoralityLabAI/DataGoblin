"""Architecture-faithful packed Q4P16 dot tile; compile-only on explicit targets."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS, GROUP, GROUPS = 16, 64, 32
K = GROUP * GROUPS
WEIGHT_BYTES = ROWS * K // 2
DOTS = ROWS * GROUPS
TARGETS = {'npu1': 'NPU1', 'npu2': 'NPU2', 'npu2_4col': 'NPU2Col4'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design():
    import aie.iron as iron
    import numpy as np
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker

    @iron.jit
    def graph(weights: In, activation: In, result: Out):
        wt = np.ndarray[(WEIGHT_BYTES,), np.dtype[np.uint8]]
        xt = np.ndarray[(K,), np.dtype[np.int8]]
        dt = np.ndarray[(DOTS,), np.dtype[np.int32]]
        fw = ObjectFifo(wt, name='packed', depth=1)
        fx = ObjectFifo(xt, name='activation', depth=1)
        fy = ObjectFifo(dt, name='dots', depth=1)
        fn = ExternalFunction('dg_q4p16_dots', source_file=str(HERE / 'q4p16_dot.cc'), arg_types=[wt, xt, dt])

        def core(wh, xh, yh, kernel):
            w = wh.acquire(1)
            x = xh.acquire(1)
            y = yh.acquire(1)
            kernel(w, x, y)
            wh.release(1)
            xh.release(1)
            yh.release(1)

        worker = Worker(core, [fw.cons(), fx.cons(), fy.prod(), fn])

        def sequence(w, x, y, wh, xh, yh):
            wh.fill(w)
            xh.fill(x)
            yh.drain(y, wait=True)

        rt = Runtime(sequence, [wt, xt, dt, fw.prod(), fx.prod(), fy.cons()])
        return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()

    return graph


def cpu_runner(path):
    lib = ctypes.CDLL(str(path.resolve()))
    fn = lib.dg_q4p16_dots
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32)]
    fn.restype = None

    def run(w, x):
        if len(w) != WEIGHT_BYTES or len(x) != K:
            raise ValueError('wrong tile size')
        out = (ctypes.c_int32 * DOTS)()
        fn((ctypes.c_uint8 * WEIGHT_BYTES).from_buffer_copy(w), (ctypes.c_int8 * K)(*x), out)
        return list(out)

    return run


def dot_chunks(run, packed, qx):
    """One packed row tile, any group-padded K. Preserve group order across chunks."""
    if not qx or len(qx) % GROUP or len(packed) != len(qx) * ROWS // 2:
        raise ValueError('invalid packed tile geometry')
    if any(v < -128 or v > 127 for v in qx):
        raise ValueError('invalid signed activation byte')
    out = []
    for i in range(0, len(qx), K):
        x = list(qx[i:i+K])
        w = packed[i*8:(i+len(x))*8]
        groups = len(x) // GROUP
        w += bytes([0x88]) * (WEIGHT_BYTES - len(w))
        x += [0] * (K - len(x))
        partial = run(w, x)
        if len(partial) != DOTS or any(abs(v) > 64*15*128 for v in partial):
            raise ValueError('invalid dot result')
        if any(partial[groups*ROWS:]):
            raise ValueError('nonzero padded group result')
        out.extend(partial[:groups*ROWS])
    return out


def compile_graph(target, out, expected_folded):
    out.mkdir(parents=True, exist_ok=False)
    receipt = {'status': 'started', 'target': target, 'design': 'dg_q4p16_16x2048',
               'sources': {n: sha(HERE / n) for n in ('q4p16.py', 'q4p16_dot.cc')}}
    path = out / 'compile.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        import aie.iron as iron
        from aie.iron import device
        from aie.utils import npu_runtime_folds_ddr_addr_offset

        folded = npu_runtime_folds_ddr_addr_offset()
        if folded is not expected_folded:
            raise ValueError('unexpected DDR patch ABI')
        receipt['ddr_addr_folded'] = folded
        with iron.set_current_device(getattr(device, TARGETS[target])()):
            graph = design()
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=TARGETS, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--abi', choices=('folded', 'unfolded'), required=True)
    args = parser.parse_args()
    return compile_graph(args.target, args.out, args.abi == 'folded')


if __name__ == '__main__':
    raise SystemExit(main())
