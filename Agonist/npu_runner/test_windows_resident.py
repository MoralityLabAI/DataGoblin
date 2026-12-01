"""Unit and offline ABI tests for windows_resident.py and win_resident.cc."""
import ctypes as ct
import os
import tempfile
import unittest
from pathlib import Path

import windows_resident as wr


class ResidentUnitTests(unittest.TestCase):
    def test_schedule_depths(self):
        for r in (1, 2, 4, 8, 16):
            s = wr.make_schedule(r)
            self.assertEqual(len(s), 4 + 10 * r)
            self.assertEqual(s[0], 0)
            self.assertEqual(s[-3:], [11, 12, 13])

    def test_config_and_stats_sizes(self):
        self.assertEqual(ct.sizeof(wr.ResidentConfig), 32)
        self.assertEqual(ct.sizeof(wr.ResidentRustStats), 96)

    @unittest.skipUnless(os.environ.get('DG_RESIDENT_PKG'), 'optional built resident package dir')
    def test_offline_abi_and_synthetic_project(self):
        pkg = Path(os.environ['DG_RESIDENT_PKG'])
        res = wr.run_offline_abi_smoke(pkg)
        self.assertEqual(res['status'], 'passed')

    @unittest.skipUnless(
        os.environ.get('DG_RESIDENT_PKG') and os.environ.get('DG_ALEPH_CHECKPOINT'),
        'optional offline full checkpoint ladder',
    )
    def test_offline_checkpoint_smoke(self):
        pkg = Path(os.environ['DG_RESIDENT_PKG'])
        ckpt = Path(os.environ['DG_ALEPH_CHECKPOINT'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'offline_ladder.json'
            res = wr.run_ladder(pkg, ckpt, wr.DEFAULT_SOURCE_SHA256, out, live=False, include_256=False)
            self.assertEqual(res['status'], 'passed')
            self.assertEqual(res['stages']['stage_2_4_joint_qualification']['joint_mlp_scalar']['logit_mismatches'], 0)
            self.assertEqual(
                res['stages']['stage_5_production_and_fault_injection']['fault_inject_scalar']['rust_stats']['fallbacks'],
                1,
            )


if __name__ == '__main__':
    unittest.main()
