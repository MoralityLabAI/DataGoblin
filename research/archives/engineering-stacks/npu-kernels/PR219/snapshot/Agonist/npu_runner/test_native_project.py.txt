"""Exact packed projection tests against the original per-tile dot/reduction ABI."""
import ctypes as ct
import json
import os
import random
import struct
from pathlib import Path


class Request(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        'abi_version', 'struct_bytes', 'physical', 'visit', 'position', 'op', 'first_row',
        'rows', 'cols', 'k_pad', 'full_rows', 'fused', 'split_active',
    )] + [(name, ct.c_void_p) for name in ('weights', 'scales', 'qx', 'sx', 'bx')]


VP, SZ, I64P = ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int64)
DISPATCH = ct.CFUNCTYPE(ct.c_int, VP, VP, SZ, VP, SZ, VP, SZ, I64P, SZ)


def main():
    native = ct.CDLL(str(Path(os.environ['DG_NATIVE_HOST']).resolve()))
    ref = ct.CDLL(str(Path(os.environ['DG_Q4P16_LIB']).resolve()))
    for fn in (native.dg_project_cpu, native.dg_project_native):
        fn.argtypes = [ct.POINTER(Request), VP, SZ, ct.c_uint, VP, VP, I64P, SZ]
        fn.restype = ct.c_int
    dot = ref.dg_q4p16_dots
    dot.argtypes = [VP, VP, VP]
    dot.restype = None
    accum = ref.dg_q4p16_accumulate
    accum.argtypes = [VP, VP, VP, VP, ct.c_uint, ct.c_int, VP]
    accum.restype = None
    rng = random.Random(81219)
    total = 0
    faults = 0
    for rows, cols, rounds in ((17, 65, 8), (513, 2048, 8), (17920, 2048, 280), (2048, 8960, 32)):
        groups = (cols+63)//64
        kp = groups*64
        tiles = (rows+15)//16
        stride = kp*8
        slots = rounds*4
        calls = ((tiles+slots-1)//slots)*((groups+31)//32)
        weights = rng.randbytes(tiles*stride)
        # Include subnormal, signed zero and normal binary16 scales.
        h = [rng.choice((0, 1, 1023, 0x8000, rng.randrange(0x1800, 0x3000))) for _ in range(tiles*groups*16)]
        packed_scales = struct.pack(f'<{len(h)}H', *h)
        scales = [v[0] for v in struct.iter_unpack('<e', packed_scales)]
        x = [rng.randrange(-127, 128) for _ in range(cols)] + [0]*(kp-cols)
        sx = [rng.randrange(1, 16)/1024 for _ in range(groups)]
        bx = [-8*sx[g]*sum(x[g*64:(g+1)*64]) for g in range(groups)]
        wb = (ct.c_uint8*len(weights)).from_buffer_copy(weights)
        db = (ct.c_uint16*len(h))(*h)
        qb = (ct.c_int8*kp)(*x)
        sb, bb = (ct.c_float*groups)(*sx), (ct.c_float*groups)(*bx)
        for fused in (0, 1):
            expected = (ct.c_float*(tiles*16))()
            for t in range(tiles):
                for g in range(0, groups, 32):
                    ng = min(32, groups-g)
                    pw = weights[t*stride+g*512:t*stride+(g+ng)*512] + bytes([0x88])*((32-ng)*512)
                    px = x[g*64:(g+ng)*64] + [0]*((32-ng)*64)
                    raw = (ct.c_int32*512)()
                    dot((ct.c_uint8*16384).from_buffer_copy(pw), (ct.c_int8*2048)(*px), raw)
                    d = scales[(t*groups+g)*16:(t*groups+g+ng)*16]
                    accum(raw, (ct.c_float*len(d))(*d), ct.byref(sb, g*4), ct.byref(bb, g*4),
                          ng, fused, ct.byref(expected, t*64))
            request = Request(1, ct.sizeof(Request), 1, 11, 1, 1, 0, rows, cols, kp, rows, fused, 0,
                              *[ct.addressof(v) for v in (wb, db, qb, sb, bb)])
            candidate = (ct.c_float*rows)()
            times = (ct.c_int64*(calls*6))()
            assert native.dg_project_cpu(ct.byref(request), candidate, rows, rounds, None, None, times, len(times)) == 0
            assert bytes(candidate) == bytes(expected)[:rows*4], (rows, cols, fused)
            total += rows
            if (rows, cols, fused) == (17, 65, 0):
                original = bytes(candidate)
                for attr, bad in (('abi_version', 0), ('k_pad', 64), ('first_row', 16), ('weights', None)):
                    old = getattr(request, attr)
                    setattr(request, attr, bad)
                    assert native.dg_project_cpu(ct.byref(request), candidate, rows, rounds,
                                                 None, None, times, len(times)) != 0
                    assert bytes(candidate) == original
                    setattr(request, attr, old)
                    faults += 1
                old = db[0]
                db[0] = 0x7c00
                assert native.dg_project_cpu(ct.byref(request), candidate, rows, rounds,
                                             None, None, times, len(times)) != 0
                assert bytes(candidate) == original
                db[0] = old
                faults += 1
            if (rows, cols, fused) == (2048, 8960, 0):
                original = bytes(candidate)
                for failure in (False, True):
                    invoked = [0]

                    @DISPATCH
                    def fail_last(_ctx, _w, _wb, _x, _xb, out, words, timings, nt,
                                  failure=failure, invoked=invoked, calls=calls):
                        invoked[0] += 1
                        if invoked[0] == calls and failure:
                            return -1
                        # Valid zeros for prior packets, an unwritten final group for the final packet.
                        ct.memset(out, 0, words*4)
                        if invoked[0] == calls:
                            (ct.c_int32*words).from_address(out)[words-1] = 122881
                        for i in range(nt):
                            timings[i] = 0
                        return 0

                    rc = native.dg_project_native(ct.byref(request), candidate, rows, rounds,
                                                  VP(1), ct.cast(fail_last, VP), times, len(times))
                    assert rc != 0 and invoked[0] == calls and bytes(candidate) == original
                    faults += 1
        print(json.dumps({'rows': rows, 'cols': cols, 'calls': calls, 'exact_outputs': rows*2}))
    print(json.dumps({'status': 'passed', 'bitwise_matches': total, 'fault_rejections': faults}))
    assert total == 40996 and faults == 7


if __name__ == '__main__':
    main()
