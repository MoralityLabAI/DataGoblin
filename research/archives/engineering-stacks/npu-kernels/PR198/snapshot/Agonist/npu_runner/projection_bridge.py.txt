"""Stream native Q4P16 projections, keeping CPU quantizer outputs and accumulation order."""
import ctypes
import json
import math
import os
import struct
from pathlib import Path

from q4p16 import DOTS, GROUP, HERE, ROWS, TARGETS, WEIGHT_BYTES, K, sha
from stream_q4p16 import ROUNDS, WORKERS, iter_batches

ARTIFACTS = ('design.mlir', 'design.xclbin', 'design.insts.bin')
SOURCES = ('q4p16.py', 'stream_q4p16.py', 'q4p16_dot.cc')


def verify_stream_bundle(folder, target, rounds):
    receipt = json.loads((folder / 'compile.json').read_text())
    expected = {'status': 'passed', 'target': target, 'rounds': rounds, 'workers': WORKERS,
                'sources': {n: sha(HERE / n) for n in SOURCES}}
    if target not in TARGETS or rounds not in ROUNDS or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError('stream compile receipt mismatch')
    if receipt.get('ddr_addr_folded') is not False:
        raise ValueError('HRX requires unfolded DDR patch ABI')
    artifacts = {n: sha(folder / n) for n in ARTIFACTS}
    if artifacts != receipt.get('artifacts'):
        raise ValueError('artifact hash mismatch')
    return artifacts


def detect_device(target, root=Path('/sys/class/accel')):
    nodes = [n / 'device' for n in root.glob('accel[0-9]*')
             if (n / 'device' / 'driver').resolve().name == 'amdxdna']
    if len(nodes) != 1 or (nodes[0] / 'vendor').read_text().strip() != '0x1022':
        raise RuntimeError('expected exactly one AMD amdxdna accelerator')
    ids = {'0x1502'} if target == 'npu1' else {'0x17f0', '0x17f1', '0x1640', '0x1641'}
    if (nodes[0] / 'device').read_text().strip() not in ids:
        raise RuntimeError('unknown or mismatched device generation')
    return nodes[0]


def hrx_runner(folder, target, rounds, *, allow_device_execution=False):
    """Explicit HRX Python host API for shadow qualification, no implicit fallback."""
    if not allow_device_execution:
        raise ValueError('explicit hardware opt-in required')
    verify_stream_bundle(folder, target, rounds)
    detect_device(target)
    if os.environ.get('NPU_RUNTIME') != 'hrx' or os.environ.get('IRON_HRX_DEVICE'):
        raise RuntimeError('require NPU_RUNTIME=hrx without device-generation override')
    import aie.iron as iron
    import numpy as np
    from aie.utils import NPUKernel, npu_runtime_folds_ddr_addr_offset

    if npu_runtime_folds_ddr_addr_offset() is not False:
        raise RuntimeError('active runtime ABI is not HRX unfolded')
    dev = iron.get_current_device()
    if dev is None or dev.name != target:
        raise RuntimeError('runtime target differs from compiled target; no implicit partition override')
    kernel = NPUKernel(str(folder / 'design.xclbin'), str(folder / 'design.insts.bin'))
    slots = WORKERS*rounds
    poisoned = False

    def run(w, x):
        nonlocal poisoned
        if poisoned:
            raise RuntimeError('HRX context poisoned: terminate process and inspect device')
        if len(w) != slots*WEIGHT_BYTES or len(x) != K:
            raise ValueError('invalid packet geometry')
        try:
            # Actual host runtime handles buffer coherence. Fresh BOs for this initial bridge.
            wt = iron.tensor(np.frombuffer(w, dtype=np.uint8).copy(), device='npu')
            xt = iron.tensor(np.asarray(x, dtype=np.int8), device='npu')
            out = iron.tensor(np.full(slots*DOTS, 0x5a5a5a5a, dtype=np.int32), device='npu')
            result = kernel(wt, xt, out)
            if not result.is_success():
                raise RuntimeError('HRX dispatch failed')
            return out.numpy().tolist()
        except Exception:
            poisoned = True
            raise

    return run


def project_packed(run, host_library, packed, d_f16, qx, sx, bx, *, rows, cols, rounds, fused):
    """B=1 dense LinearOp boundary. Input scales/activation bytes come from native CPU packer.

    Returns a new output vector only after all chunks pass checks. This is a shadow
    bridge, not an in-place session update. The caller must terminate on device error.
    """
    if rows < 1 or cols < 1 or rounds not in ROUNDS or type(fused) is not bool:
        raise ValueError('invalid projection geometry or float policy')
    tiles = (rows+ROWS-1)//ROWS
    groups = (cols+GROUP-1)//GROUP
    kp = groups*GROUP
    if len(qx) != kp or any(qx[cols:]) or len(packed) != tiles*kp*ROWS//2:
        raise ValueError('activation padding or packed weights mismatch')
    if len(d_f16) != tiles*groups*ROWS*2 or len(sx) != groups or len(bx) != groups:
        raise ValueError('scale/bias shape mismatch')
    if any(not isinstance(x, int) or not -127 <= x <= 127 for x in qx):
        raise ValueError('invalid native Q4 activation')
    d = [v[0] for v in struct.iter_unpack('<e', d_f16)]
    if any(not math.isfinite(v) or v < 0 for v in (*d, *sx)) or any(not math.isfinite(v) for v in bx):
        raise ValueError('nonfinite or negative quantization scale')
    pf, pi = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)
    lib = ctypes.CDLL(str(Path(host_library).resolve()))
    accum = lib.dg_q4p16_accumulate
    accum.argtypes = [pi, pf, pf, pf, ctypes.c_uint, ctypes.c_int, pf]
    accum.restype = None
    ds = (ctypes.c_float*len(d))(*d)
    xs = (ctypes.c_float*groups)(*sx)
    bs = (ctypes.c_float*groups)(*bx)
    output = (ctypes.c_float*(tiles*ROWS))()
    group_cursor = [0]*tiles
    slots = WORKERS*rounds
    calls = 0
    for first, count, ng, w, x in iter_batches(packed, qx, rows, rounds):
        raw = run(w, x)
        if len(raw) != slots*DOTS or any(type(v) is not int or abs(v) > 64*15*128 for v in raw):
            raise ValueError('invalid device output')
        if any(raw[count*DOTS:]):
            raise ValueError('inactive output rows modified')
        raw_c = (ctypes.c_int32*len(raw))(*raw)
        for s in range(count):
            t = first+s
            g = group_cursor[t]
            if g+ng > groups or any(raw[s*DOTS+ng*ROWS:(s+1)*DOTS]):
                raise ValueError('inactive groups modified or invalid group order')
            accum(ctypes.cast(ctypes.byref(raw_c, s*DOTS*4), pi),
                  ctypes.cast(ctypes.byref(ds, (t*groups+g)*ROWS*4), pf),
                  ctypes.cast(ctypes.byref(xs, g*4), pf), ctypes.cast(ctypes.byref(bs, g*4), pf),
                  ng, int(fused), ctypes.cast(ctypes.byref(output, t*ROWS*4), pf))
            group_cursor[t] += ng
        calls += 1
    if any(g != groups for g in group_cursor) or any(not math.isfinite(v) for v in output):
        raise ValueError('incomplete or nonfinite projection')
    return list(output[:rows]), calls
