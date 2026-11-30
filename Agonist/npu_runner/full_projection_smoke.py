"""Exercise full-geometry callback ABI on synthetic packed projections, CPU only."""
import ctypes as ct
import json
import os
import random
import struct
from pathlib import Path

from q4p16 import ROWS, cpu_runner, dot_chunks
from shadow_bridge import Request, make_callback
from stream_q4p16 import cpu_stream_runner


def main():
    libpath = Path(os.environ['DG_Q4P16_LIB'])
    lib = ct.CDLL(str(libpath.resolve()))
    accumulate = lib.dg_q4p16_accumulate
    pi, pf = ct.POINTER(ct.c_int32), ct.POINTER(ct.c_float)
    accumulate.argtypes = [pi, pf, pf, pf, ct.c_uint, ct.c_int, pf]
    accumulate.restype = None
    tile = cpu_runner(libpath)
    rng = random.Random(606)
    total = 0
    for rows, cols, rounds, op in ((17920, 2048, 280, 1), (2048, 8960, 32, 2)):
        groups = cols//64
        stride = cols*ROWS//2
        ntiles = rows//ROWS
        w = rng.randbytes(ntiles*stride)
        half = struct.pack('<e', 0.03125)
        d = half*(rows*groups)
        qx = [rng.randrange(-127, 128) for _ in range(cols)]
        sx = [rng.randrange(1, 17)/1024 for _ in range(groups)]
        bx = [-8*sx[g]*sum(qx[g*64:(g+1)*64]) for g in range(groups)]
        wb = (ct.c_uint8*len(w)).from_buffer_copy(w)
        db = (ct.c_uint8*len(d)).from_buffer_copy(d)
        qb = (ct.c_int8*cols)(*qx)
        sb = (ct.c_float*groups)(*sx)
        bb = (ct.c_float*groups)(*bx)
        scales = (ct.c_float*(groups*ROWS))(*([0.03125]*(groups*ROWS)))
        run = cpu_stream_runner(libpath, rounds)
        for fused in (0, 1):
            req = Request(1, ct.sizeof(Request), 1, 11, 1, op, 0, rows, cols, cols, rows, fused, 0,
                          *[ct.addressof(a) for a in (wb, db, qb, sb, bb)])
            expected = (ct.c_float*rows)()
            for t in range(ntiles):
                dots = dot_chunks(tile, w[t*stride:(t+1)*stride], qx)
                accumulate((ct.c_int32*len(dots))(*dots), scales, sb, bb, groups, fused,
                           ct.cast(ct.byref(expected, t*ROWS*4), pf))
            receipt = {}
            cb = make_callback(run, libpath, rounds, receipt, full=True)
            actual = (ct.c_float*rows)()
            if cb(ct.byref(req), actual, rows) != 0 or bytes(actual) != bytes(expected):
                raise AssertionError((rows, cols, fused, receipt))
            if receipt['calls'] != (1 if op == 1 else 5):
                raise AssertionError('unexpected submission schedule')
            total += rows
            print(json.dumps({**receipt, 'backend': 'cpu_stream', 'bitwise_matches': rows}))
    assert total == 39936


if __name__ == '__main__':
    main()
