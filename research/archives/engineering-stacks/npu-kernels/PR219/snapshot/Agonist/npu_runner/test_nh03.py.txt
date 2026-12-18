"""Unit & offline ABI tests for NH-03 persistent host: SIMD exactness, LRU eviction, invalidation, rejection."""
import ctypes as ct
import os
import random
import struct
import unittest
from pathlib import Path

import nh03_common as nh
from shadow_bridge import Request


def _make_synthetic_case(rng: random.Random, rows: int, cols: int, op: int, fused: int):
    groups = (cols + 63) // 64
    kp = groups * 64
    tiles = (rows + 15) // 16
    stride = kp * 8
    weights = rng.randbytes(tiles * stride)
    h = [rng.choice((0, 1, 1023, 0x8000, rng.randrange(0x1800, 0x3000))) for _ in range(tiles * groups * 16)]
    x = [rng.randrange(-127, 128) for _ in range(cols)] + [0] * (kp - cols)
    sx = [rng.randrange(1, 16) / 1024 for _ in range(groups)]
    bx = [-8 * sx[g] * sum(x[g * 64:(g + 1) * 64]) for g in range(groups)]
    wb = (ct.c_uint8 * len(weights)).from_buffer_copy(weights)
    db = (ct.c_uint16 * len(h))(*h)
    qb = (ct.c_int8 * kp)(*x)
    sb = (ct.c_float * groups)(*sx)
    bb = (ct.c_float * groups)(*bx)
    req = Request(
        1, ct.sizeof(Request), 1, 1, 0, op, 0, rows, cols, kp, rows, fused, 0,
        ct.addressof(wb), ct.addressof(db), ct.addressof(qb), ct.addressof(sb), ct.addressof(bb),
    )
    return req, (wb, db, qb, sb, bb)


class Nh03UnitTests(unittest.TestCase):
    def test_layer_mask_helper(self):
        self.assertEqual(nh.make_layer_mask(0), 0)
        self.assertEqual(nh.make_layer_mask(1), 0b1)
        self.assertEqual(nh.make_layer_mask(2), 0b11)
        self.assertEqual(nh.make_layer_mask(4), 0b1111)
        self.assertEqual(nh.make_layer_mask(8), 0xFF)
        self.assertEqual(nh.make_layer_mask(14), nh.ALL_LAYERS_MASK)

    def test_struct_sizes(self):
        self.assertEqual(ct.sizeof(nh.ResidentConfig), 32)
        self.assertEqual(ct.sizeof(nh.ResidentRustStats), 96)
        self.assertGreater(ct.sizeof(nh.ResidentDetailedStats), 256)
        self.assertGreater(ct.sizeof(nh.ResidentRustExtStats), 128)

    @unittest.skipUnless(os.environ.get('DG_RESIDENT_PKG'), 'optional built resident package dir')
    def test_fast_simd_reduction_bitwise_exact_and_unified_stream32(self):
        pkg = Path(os.environ['DG_RESIDENT_PKG'])
        dll_dir, res_lib, _ = nh.load_nh03_libraries(pkg)
        try:
            ref_lib = ct.CDLL(str((pkg / 'dg-q4-host.dll').resolve()))
            dot = ref_lib.dg_q4p16_dots
            dot.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
            dot.restype = None
            accum = ref_lib.dg_q4p16_accumulate
            accum.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_int, ct.c_void_p]
            accum.restype = None

            cfg_scalar = nh.make_cfg(
                nh.MODE_OFFLINE_CPU | nh.OPT_WEIGHT_CACHE, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 128,
            )
            cfg_fast = nh.make_cfg(
                nh.MODE_OFFLINE_CPU | nh.OPT_WEIGHT_CACHE | nh.OPT_FAST_REDUCE | nh.OPT_UNIFIED_STREAM32,
                nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 128,
            )
            h_scalar = res_lib.dg_resident_open(None, ct.byref(cfg_scalar), None)
            h_fast = res_lib.dg_resident_open(None, ct.byref(cfg_fast), None)
            self.assertIsNotNone(h_scalar)
            self.assertIsNotNone(h_fast)
            try:
                rng = random.Random(30303)
                for rows, cols, op in ((17, 65, 1), (513, 2048, 1), (2048, 2048, 2), (2064, 2048, 1)):
                    for fused in (0, 1):
                        req, bufs = _make_synthetic_case(rng, rows, cols, op, fused)
                        out_s = (ct.c_float * rows)()
                        out_f = (ct.c_float * rows)()
                        self.assertEqual(res_lib.dg_resident_project(h_scalar, ct.byref(req), out_s, rows), 0)
                        self.assertEqual(res_lib.dg_resident_project(h_fast, ct.byref(req), out_f, rows), 0)
                        self.assertEqual(bytes(out_s), bytes(out_f), f'SIMD mismatch for {rows}x{cols} fused={fused}')
                        # Verify against independent dg-q4-host.dll oracle on smaller shapes
                        if rows <= 513:
                            wb, db, qb, sb, bb = bufs
                            groups = (cols + 63) // 64
                            tiles = (rows + 15) // 16
                            stride = groups * 64 * 8
                            w_bytes = bytes(wb)
                            scales = [v[0] for v in struct.iter_unpack('<e', bytes(db))]
                            x_list = list(qb)
                            expected = (ct.c_float * (tiles * 16))()
                            for t in range(tiles):
                                for g in range(0, groups, 32):
                                    ng = min(32, groups - g)
                                    w_slice = w_bytes[t * stride + g * 512:t * stride + (g + ng) * 512]
                                    pw = w_slice + bytes([0x88]) * ((32 - ng) * 512)
                                    px = x_list[g * 64:(g + ng) * 64] + [0] * ((32 - ng) * 64)
                                    raw = (ct.c_int32 * 512)()
                                    dot((ct.c_uint8 * 16384).from_buffer_copy(pw), (ct.c_int8 * 2048)(*px), raw)
                                    d = scales[(t * groups + g) * 16:(t * groups + g + ng) * 16]
                                    accum(raw, (ct.c_float * len(d))(*d), ct.byref(sb, g * 4), ct.byref(bb, g * 4),
                                          ng, fused, ct.byref(expected, t * 64))
                            self.assertEqual(bytes(out_f), bytes(expected)[:rows * 4])
            finally:
                res_lib.dg_resident_close(h_scalar)
                res_lib.dg_resident_close(h_fast)
        finally:
            dll_dir.close()

    @unittest.skipUnless(os.environ.get('DG_RESIDENT_PKG'), 'optional built resident package dir')
    def test_invalidation_stale_weight_and_incompatible_packet_rejection(self):
        pkg = Path(os.environ['DG_RESIDENT_PKG'])
        dll_dir, res_lib, cpu_lib = nh.load_nh03_libraries(pkg)
        try:
            flags = (nh.MODE_OFFLINE_CPU | nh.OPT_WEIGHT_CACHE | nh.OPT_FAST_REDUCE | nh.OPT_CHECK_WEIGHT_DIGEST)
            cfg = nh.make_cfg(flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64)
            h = res_lib.dg_resident_open(None, ct.byref(cfg), None)
            self.assertIsNotNone(h)
            try:
                rng = random.Random(4242)
                req, bufs = _make_synthetic_case(rng, 32, 128, 1, 0)
                wb, db, qb, sb, bb = bufs
                out1 = (ct.c_float * 32)()
                out2 = (ct.c_float * 32)()

                # 1. Cold miss then warm hit
                self.assertEqual(res_lib.dg_resident_project(h, ct.byref(req), out1, 32), 0)
                self.assertEqual(res_lib.dg_resident_project(h, ct.byref(req), out2, 32), 0)
                self.assertEqual(bytes(out1), bytes(out2))
                ds = nh.ResidentDetailedStats()
                self.assertEqual(res_lib.dg_resident_get_detailed_stats(h, ct.byref(ds)), 0)
                self.assertEqual(ds.weight_cache_misses, 1)
                self.assertEqual(ds.weight_cache_hits, 1)

                # 2. Explicit invalidation forces re-prepare
                self.assertEqual(res_lib.dg_resident_invalidate_weights(h, ct.c_void_p(ct.addressof(wb))), 1)
                self.assertEqual(res_lib.dg_resident_project(h, ct.byref(req), out2, 32), 0)
                self.assertEqual(bytes(out1), bytes(out2))
                self.assertEqual(res_lib.dg_resident_get_detailed_stats(h, ct.byref(ds)), 0)
                self.assertEqual(ds.cache_invalidations, 1)
                self.assertEqual(ds.weight_cache_misses, 2)

                # 3. Stale cached weight mutation (middle byte!) detected & rejected with REJECT_STALE_ERROR
                strict_cfg = nh.make_cfg(flags | nh.OPT_REJECT_STALE_ERROR, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64)
                self.assertEqual(res_lib.dg_resident_set_config(h, ct.byref(strict_cfg)), 0)
                mid = len(wb) // 2 + 13
                wb[mid] ^= 0x55
                sentinel = bytes(out2)
                rc = res_lib.dg_resident_project(h, ct.byref(req), out2, 32)
                self.assertEqual(rc, -6)
                self.assertEqual(bytes(out2), sentinel)  # output untouched on rejection
                self.assertEqual(res_lib.dg_resident_get_detailed_stats(h, ct.byref(ds)), 0)
                self.assertEqual(ds.stale_weight_rejections, 1)

                # Now in auto-refresh mode, mutated weight produces fresh exact result different from old out1
                self.assertEqual(res_lib.dg_resident_set_config(h, ct.byref(cfg)), 0)
                out_mut = (ct.c_float * 32)()
                self.assertEqual(res_lib.dg_resident_project(h, ct.byref(req), out_mut, 32), 0)
                self.assertNotEqual(bytes(out_mut), bytes(out1))

                # Mutate scale in-place -> detected as stale!
                db[len(db) // 2] = 0x3c00 if db[len(db) // 2] != 0x3c00 else 0x3800
                out_mut2 = (ct.c_float * 32)()
                self.assertEqual(res_lib.dg_resident_project(h, ct.byref(req), out_mut2, 32), 0)
                self.assertEqual(res_lib.dg_resident_get_detailed_stats(h, ct.byref(ds)), 0)
                self.assertEqual(ds.stale_weight_rejections, 2)

                # 4. Incompatible packet reuse at same weights pointer rejected!
                compat_cfg = nh.make_cfg(
                    flags | nh.OPT_STRICT_PACKET_COMPAT, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64,
                )
                self.assertEqual(res_lib.dg_resident_set_config(h, ct.byref(compat_cfg)), 0)
                bad_req = Request(
                    1, ct.sizeof(Request), 1, 1, 0, 2, 0, 16, 128, 128, 16, 0, 0,
                    ct.addressof(wb), ct.addressof(db), ct.addressof(qb), ct.addressof(sb), ct.addressof(bb),
                )
                out_bad = (ct.c_float * 16)()
                rc = res_lib.dg_resident_project(h, ct.byref(bad_req), out_bad, 16)
                self.assertEqual(rc, -7)
                self.assertEqual(res_lib.dg_resident_get_detailed_stats(h, ct.byref(ds)), 0)
                self.assertEqual(ds.incompatible_packet_rejections, 1)

                # 5. Invalidate all bumps epoch & clears cache
                self.assertGreaterEqual(res_lib.dg_resident_invalidate_all(h), 1)

                # 6. Fault injection returns -3 without corrupting output
                fault_cfg = nh.make_cfg(flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64, inject_fault=1)
                self.assertEqual(res_lib.dg_resident_set_config(h, ct.byref(fault_cfg)), 0)
                snap = bytes(out_mut2)
                self.assertEqual(res_lib.dg_resident_project(h, ct.byref(req), out_mut2, 32), -3)
                self.assertEqual(bytes(out_mut2), snap)

                # 7. Rust arm_ex ABI validation
                self.assertEqual(
                    cpu_lib.dg_npu_resident_arm_ex(None, 0, nh.MASK_MLP, nh.ALL_LAYERS_MASK, 0, None, None), -2,
                )
                self.assertEqual(
                    cpu_lib.dg_npu_resident_arm_ex(ct.c_void_p(1), 4, nh.MASK_MLP, nh.ALL_LAYERS_MASK, 0, None, None),
                    -2,
                )
                self.assertEqual(
                    cpu_lib.dg_npu_resident_arm_ex(
                        ct.c_void_p(1), nh.RUST_MODE_SAMPLED, nh.MASK_MLP, nh.ALL_LAYERS_MASK, 0, ct.c_void_p(1), None,
                    ),
                    -2,
                )
            finally:
                res_lib.dg_resident_close(h)
        finally:
            dll_dir.close()


if __name__ == '__main__':
    unittest.main()
