"""Host scale/bias reduction: independently rounded scalar and FMA references."""
import ctypes
import json
import os
import random
import struct
from fractions import Fraction


def f32(x):
    return struct.unpack('<f', struct.pack('<f', float(x)))[0]


def main():
    lib = ctypes.CDLL(os.environ['DG_Q4P16_LIB'])
    fn = lib.dg_q4p16_accumulate
    pf = ctypes.POINTER(ctypes.c_float)
    pi = ctypes.POINTER(ctypes.c_int32)
    fn.argtypes = [pi, pf, pf, pf, ctypes.c_uint, ctypes.c_int, pf]
    fn.restype = None
    rng = random.Random(120162)
    checks = 0
    for groups in (1, 8, 32, 33, 140):
        for fused in (0, 1):
            for _ in range(8):
                dots = [rng.randrange(-120000, 120001) for _ in range(groups * 16)]
                d = [f32(rng.randrange(2049) / 4096) for _ in dots]
                sx = [f32(rng.randrange(1025) / 65536) for _ in range(groups)]
                bx = [f32(rng.randrange(-8192, 8193) / 128) for _ in range(groups)]
                acc = [0.0] * 16
                for g in range(groups):
                    for r in range(16):
                        k = g * 16 + r
                        if fused:
                            t = f32(Fraction(dots[k]) * Fraction(sx[g]) + Fraction(bx[g]))
                            acc[r] = f32(Fraction(d[k]) * Fraction(t) + Fraction(acc[r]))
                        else:
                            t = f32(f32(dots[k] * sx[g]) + bx[g])
                            acc[r] = f32(acc[r] + f32(d[k] * t))
                out = (ctypes.c_float * 16)()
                a = (ctypes.c_int32 * len(dots))(*dots)
                b = (ctypes.c_float * len(d))(*d)
                c = (ctypes.c_float * groups)(*sx)
                e = (ctypes.c_float * groups)(*bx)
                for g in range(0, groups, 32):
                    fn(ctypes.cast(ctypes.byref(a, g*64), pi), ctypes.cast(ctypes.byref(b, g*64), pf),
                       ctypes.cast(ctypes.byref(c, g*4), pf), ctypes.cast(ctypes.byref(e, g*4), pf),
                       min(32, groups-g), fused, out)
                if list(out) != acc:
                    raise AssertionError((groups, fused))
                checks += 16
    print(json.dumps({'backend': 'cpu', 'float_output_checks': checks, 'policies': ['scalar', 'fma']}))


if __name__ == '__main__':
    main()
