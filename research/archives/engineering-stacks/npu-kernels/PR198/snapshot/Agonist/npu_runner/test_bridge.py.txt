"""Offline qualification of the loop/packed projection bridge."""
import ctypes
import json
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path

from loop_contract import expected_shapes, fixed_schedule, inspect_checkpoint, plan, visits
from projection_bridge import ARTIFACTS, SOURCES, detect_device, hrx_runner, project_packed, verify_stream_bundle
from q4p16 import HERE, ROWS, cpu_runner, dot_chunks, sha
from stream_q4p16 import cpu_stream_runner


class BridgeTests(unittest.TestCase):
    def test_native_schedules(self):
        cyclic = fixed_schedule(14, 1, 11, 2, 1)
        self.assertEqual(cyclic, (0, *range(1, 11), *range(1, 11), 11, 12, 13))
        self.assertEqual(fixed_schedule(14, 1, 11, 2, 1, True),
                         (0, *(p for p in range(1, 11) for _ in range(2)), 11, 12, 13))
        self.assertEqual(fixed_schedule(3, 0, 3, 8, 0), (0, 1, 2)*8)
        trace = visits(cyclic, 14)
        self.assertEqual(trace[1]['weight_key'], trace[11]['weight_key'])
        self.assertNotEqual(trace[1]['kv_key'], trace[11]['kv_key'])
        shared = visits(cyclic, 14, True)
        self.assertEqual(shared[1]['kv_key'], shared[11]['kv_key'])
        with self.assertRaises(ValueError):
            fixed_schedule(14, 1, 11, 2, 0)

    def test_projection_plan(self):
        ff = [8192, *([8960]*10), *([8192]*3)]
        result = plan(2048, 49152, 16, 4, ff, fixed_schedule(14, 1, 11, 2, 1))
        self.assertEqual(result['kv_cache_count'], 24)
        core = result['physical_blocks'][1]['projections']
        self.assertEqual(core['qkv']['rows'], 3072)
        self.assertEqual(core['qkv']['source_order'], ('q', 'kp', 'v'))
        self.assertEqual(core['gate_up']['rows'], 17920)
        self.assertEqual(core['gate_up']['source_order'], ('gate', 'up'))
        self.assertEqual(core['gate_up']['calls_per_activation'], 1)
        self.assertEqual(core['down']['calls_per_activation'], 5)
        self.assertEqual(core['qkv']['calls_per_activation'], 6)
        self.assertEqual(core['qkv']['fewest_submissions']['calls_per_activation'], 1)
        self.assertEqual(result['projection_calls_per_token_fixed'], 336)

    def test_checkpoint_header(self):
        dims = {'width': 16, 'vocab': 31, 'heads': 4, 'kv': 2, 'ff': [24]*3}
        h, cursor = {}, 0
        for name, shape in expected_shapes(**dims).items():
            count = 4
            for n in shape:
                count *= n
            h[name] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [cursor, cursor+count]}
            cursor += count
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tiny.safetensors'

            def write_header():
                raw = json.dumps(h).encode()
                path.write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(cursor))

            write_header()
            self.assertEqual(inspect_checkpoint(path, **dims)['tensors'], 29)
            h['blocks.0.kp.weight']['shape'] = [16, 16]
            write_header()
            with self.assertRaises(ValueError):
                inspect_checkpoint(path, **dims)
            h['blocks.0.kp.weight']['shape'] = [8, 16]
            h['norm.weight']['data_offsets'] = h['embed.weight']['data_offsets']
            write_header()
            with self.assertRaises(ValueError):
                inspect_checkpoint(path, **dims)

    def test_receipt_and_device_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ARTIFACTS:
                (root / name).write_bytes(name.encode())
            receipt = {'status': 'passed', 'target': 'npu2', 'rounds': 8, 'workers': 4,
                       'ddr_addr_folded': False, 'sources': {n: sha(HERE / n) for n in SOURCES},
                       'artifacts': {n: sha(root / n) for n in ARTIFACTS}}
            (root / 'compile.json').write_text(json.dumps(receipt))
            self.assertEqual(verify_stream_bundle(root, 'npu2', 8), receipt['artifacts'])
            with self.assertRaises(ValueError):
                verify_stream_bundle(root, 'npu2', 32)
            with self.assertRaises(ValueError):
                hrx_runner(root, 'npu2', 8)
            receipt['ddr_addr_folded'] = True
            (root / 'compile.json').write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                verify_stream_bundle(root, 'npu2', 8)
            receipt['ddr_addr_folded'] = False
            (root / 'compile.json').write_text(json.dumps(receipt))
            (root / 'design.xclbin').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                verify_stream_bundle(root, 'npu2', 8)
            dev = root / 'accel0' / 'device'
            dev.mkdir(parents=True)
            (dev / 'driver').symlink_to(root / 'amdxdna')
            (dev / 'vendor').write_text('0x1022')
            (dev / 'device').write_text('0x17f0')
            self.assertEqual(detect_device('npu2', root), dev)
            with self.assertRaises(RuntimeError):
                detect_device('npu1', root)

    def test_stream_projection(self):
        libpath = Path(os.environ['DG_Q4P16_LIB'])
        tile = cpu_runner(libpath)
        lib = ctypes.CDLL(str(libpath.resolve()))
        accum = lib.dg_q4p16_accumulate
        pf, pi = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)
        accum.argtypes = [pi, pf, pf, pf, ctypes.c_uint, ctypes.c_int, pf]
        accum.restype = None
        rng = random.Random(33213)
        count = 0
        for rows, cols in ((17, 63), (513, 2051), (129, 8960)):
            groups, tiles = (cols+63)//64, (rows+15)//16
            kp = groups*64
            weights = rng.randbytes(tiles*kp*8)
            scales = [rng.randrange(16)/64 for _ in range(tiles*groups*ROWS)]
            d = struct.pack(f'<{len(scales)}e', *scales)
            qx = [rng.randrange(-127, 128) for _ in range(cols)] + [0]*(kp-cols)
            sx = [rng.randrange(1, 17)/1024 for _ in range(groups)]
            bx = [-8*sx[g]*sum(qx[g*64:(g+1)*64]) for g in range(groups)]
            run = cpu_stream_runner(libpath, 8)
            for fused in (False, True):
                got, _ = project_packed(run, libpath, weights, d, qx, sx, bx,
                                        rows=rows, cols=cols, rounds=8, fused=fused)
                expected = []
                for t in range(tiles):
                    dots = dot_chunks(tile, weights[t*kp*8:(t+1)*kp*8], qx)
                    acc = (ctypes.c_float*ROWS)()
                    ds = scales[t*groups*ROWS:(t+1)*groups*ROWS]
                    accum((ctypes.c_int32*len(dots))(*dots), (ctypes.c_float*len(ds))(*ds),
                          (ctypes.c_float*groups)(*sx), (ctypes.c_float*groups)(*bx), groups, int(fused), acc)
                    expected.extend(acc)
                self.assertEqual(struct.pack(f'<{rows}f', *got), struct.pack(f'<{rows}f', *expected[:rows]))
                count += rows
            with self.assertRaises(ValueError):
                project_packed(run, libpath, weights, d[:-2], qx, sx, bx,
                               rows=rows, cols=cols, rounds=8, fused=True)
            with self.assertRaises(ValueError):
                project_packed(lambda _w, _x: [], libpath, weights, d, qx, sx, bx,
                               rows=rows, cols=cols, rounds=8, fused=True)
        print(f'{count} bitwise projected output checks')


if __name__ == '__main__':
    unittest.main()
