"""Offline shadow ABI boundary tests; native invocation is separately exercised in CI."""
import ctypes as ct
import unittest
from unittest.mock import patch

from shadow_bridge import Request, decode_request, make_callback


class ShadowBridgeTests(unittest.TestCase):
    def setUp(self):
        self.w = (ct.c_uint8*512)(*([0x88]*512))
        self.d = (ct.c_uint16*16)()
        self.q = (ct.c_int8*64)()
        self.s = (ct.c_float*1)(1.0)
        self.b = (ct.c_float*1)(-0.0)
        self.req = Request(0, ct.sizeof(Request), 0, 2, 1, 1, 0, 16, 63, 64, 16, 0, 0,
                           *[ct.addressof(a) for a in (self.w, self.d, self.q, self.s, self.b)])

    def test_decode(self):
        w, d, q, s, b = decode_request(self.req, 16)
        self.assertEqual(w, bytes([0x88])*512)
        self.assertEqual((len(d), len(q), s, b), (32, 64, [1.0], [-0.0]))

    def test_reject_before_pointer_read(self):
        for key, value in (('abi_version', 1), ('struct_bytes', 0), ('rows', 33), ('k_pad', 63),
                           ('first_row', 1), ('full_rows', 15), ('op', 0), ('fused', 2),
                           ('split_active', 1), ('weights', None), ('cols', 0)):
            old = getattr(self.req, key)
            setattr(self.req, key, value)
            with self.assertRaises(ValueError):
                decode_request(self.req, 16)
            setattr(self.req, key, old)
        with self.assertRaises(ValueError):
            decode_request(self.req, 15)

    def test_full_requires_explicit_abi_and_bounds(self):
        self.req.abi_version = 1
        with self.assertRaises(ValueError):
            decode_request(self.req, 16)
        self.assertEqual(len(decode_request(self.req, 16, full=True)[0]), 512)
        for key, value in (('first_row', 16), ('full_rows', 32)):
            old = getattr(self.req, key)
            setattr(self.req, key, value)
            with self.assertRaises(ValueError):
                decode_request(self.req, 16, full=True)
            setattr(self.req, key, old)
        self.req.rows = self.req.full_rows = 32768
        self.req.cols = self.req.k_pad = 16384
        with self.assertRaisesRegex(ValueError, 'byte cap'):
            decode_request(self.req, 32768, full=True)

    def test_callback_results(self):
        receipt = {}
        cb = make_callback(None, None, 8, receipt)
        out = (ct.c_float*16)()
        with patch('shadow_bridge.project_packed', return_value=([1.0]*16, 1)):
            self.assertEqual(cb(ct.byref(self.req), out, 16), 0)
        self.assertEqual(list(out), [1.0]*16)
        self.assertEqual(receipt['visit'], 2)
        with patch('shadow_bridge.project_packed', side_effect=RuntimeError('dispatch failed')):
            self.assertEqual(cb(ct.byref(self.req), out, 16), -1)
        self.assertEqual(receipt['error'], 'RuntimeError')
        with patch('shadow_bridge.project_packed', return_value=([float('nan')]*16, 1)):
            self.assertEqual(cb(ct.byref(self.req), out, 16), -1)
        with patch('shadow_bridge.project_packed', return_value=([0.0]*15, 1)):
            self.assertEqual(cb(ct.byref(self.req), out, 16), -1)


if __name__ == '__main__':
    unittest.main()
