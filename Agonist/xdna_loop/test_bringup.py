import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bringup


class BringupTests(unittest.TestCase):
    def test_inspection_without_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bringup.devices(Path(tmp)), [])

    def test_fake_sysfs_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / 'accel0' / 'device'
            dev.mkdir(parents=True)
            (dev / 'driver').symlink_to(root / 'amdxdna')
            (dev / 'vendor').write_text('0x1022\n')
            self.assertEqual(bringup.devices(root)[0]['vendor'], '0x1022')
            (dev / 'driver').unlink()
            (dev / 'driver').symlink_to(root / 'other')
            self.assertEqual(bringup.devices(root), [])

    def test_bundle_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in bringup.ARTIFACTS:
                (root / name).write_bytes(name.encode())
            receipt = {'stage': 'compile', 'status': 'passed', 'design': 'tile64', 'target': 'npu2',
                       'toolchain_id': 'test', 'sources': bringup.source_hashes('tile64'),
                       'artifacts': {n: bringup.sha(root / n) for n in bringup.ARTIFACTS}}
            (root / 'compile.json').write_text(json.dumps(receipt))
            self.assertEqual(bringup.verify_bundle(root, 'tile64', 'npu2', 'test'), receipt['artifacts'])
            with self.assertRaises(ValueError):
                bringup.verify_bundle(root, 'tile64', 'npu1', 'test')
            with self.assertRaises(ValueError):
                bringup.verify_bundle(root, 'tile64', 'npu2', 'wrong')
            receipt['sources']['tile64.cc'] = 'stale'
            (root / 'compile.json').write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                bringup.verify_bundle(root, 'tile64', 'npu2', 'test')
            receipt['sources'] = bringup.source_hashes('tile64')
            (root / 'compile.json').write_text(json.dumps(receipt))
            (root / 'design.insts.bin').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                bringup.verify_bundle(root, 'tile64', 'npu2', 'test')

    def test_runtime_patch_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for value in (True, False):
                (root / 'compile.json').write_text(json.dumps({'ddr_addr_folded': value}))
                bringup.verify_runtime_abi(root, value)
                with self.assertRaises(ValueError):
                    bringup.verify_runtime_abi(root, not value)
            for obj in ({}, {'ddr_addr_folded': 0}, {'ddr_addr_folded': 'false'}):
                (root / 'compile.json').write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    bringup.verify_runtime_abi(root, False)

    def test_failed_stage_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'receipt'
            args = ['compile', '--design', 'tile64', '--target', 'npu2', '--toolchain-id', 'test', '--out', str(out)]
            with (patch.object(bringup, 'compile_stage', side_effect=RuntimeError('test failure')),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(bringup.main(args), 1)
            receipt = json.loads((out / 'compile.json').read_text())
            self.assertEqual(receipt['status'], 'failed')
            self.assertIn('test failure', receipt['error'])

    def test_run_requires_opt_in(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bringup.main(['run', '--design', 'tile64', '--target', 'npu2', '--toolchain-id', 'test', '--out', '/tmp'])

    def test_no_device_stops_before_runtime_import(self):
        args = argparse.Namespace(out=Path('/unused'), design='tile64', target='npu2', toolchain_id='test')
        with (patch.object(bringup, 'verify_bundle', return_value={}),
              self.assertRaisesRegex(RuntimeError, 'exactly one')):
            bringup.run_stage(args, {'host': {'xdna_devices': []}})


if __name__ == '__main__':
    unittest.main()
