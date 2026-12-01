"""Unit tests for the frozen NPU-RESIDENT-01 native-host regression fixture."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

import regression_native_host as rnh


class RegressionFixtureTests(unittest.TestCase):
    def test_expected_geometry_constants(self):
        self.assertEqual(rnh.EXPECTED_GEOMETRY['gate_up']['rows'], 17920)
        self.assertEqual(rnh.EXPECTED_GEOMETRY['gate_up']['cols'], 2048)
        self.assertEqual(rnh.EXPECTED_GEOMETRY['gate_up']['calls'], 1)
        self.assertEqual(rnh.EXPECTED_GEOMETRY['down']['rows'], 2048)
        self.assertEqual(rnh.EXPECTED_GEOMETRY['down']['cols'], 8960)
        self.assertEqual(rnh.EXPECTED_GEOMETRY['down']['calls'], 5)

    def test_assert_full_receipt_accepts_valid_and_rejects_bad_status(self):
        sample = {
            'status': 'passed',
            'child': {
                'status': 'passed',
                'backend': 'hrx_requested',
                'native_host': True,
                'setup_ns': 31109000,
                'verified_session_ns': 1195408200,
                'unchanged_logit_bytes': 589824,
                'unchanged_tokens': 3,
                'dispatches': [{'total_ns': 12294900}],
                'projection': {
                    'status': 'committed_exact',
                    'status_code': 2,
                    'op': 1,
                    'rows': 17920,
                    'cols': 2048,
                    'calls': 1,
                    'callback_wall_ns': 49964600,
                    'native_stages': [{'total_ns': 12294900}],
                },
            },
        }
        parsed = rnh.assert_full_receipt(sample, 'gate_up', live=True)
        self.assertEqual(parsed['status_code'], 2)

        bad = copy.deepcopy(sample)
        bad['child']['projection']['status_code'] = -4
        with self.assertRaises(AssertionError):
            rnh.assert_full_receipt(bad, 'gate_up', live=True)

        bad_logits = copy.deepcopy(sample)
        bad_logits['child']['unchanged_logit_bytes'] = 589820
        with self.assertRaises(AssertionError):
            rnh.assert_full_receipt(bad_logits, 'gate_up', live=True)

    def test_verify_frozen_package_rejects_missing_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                rnh.verify_frozen_package(Path(tmp))

    @unittest.skipUnless(os.environ.get('DG_FROZEN_NATIVE_HOST_PKG'), 'optional live package dir')
    def test_frozen_package_offline_regression(self):
        pkg = Path(os.environ['DG_FROZEN_NATIVE_HOST_PKG'])
        ckpt = Path(os.environ['DG_ALEPH_CHECKPOINT']) if os.environ.get('DG_ALEPH_CHECKPOINT') else None
        with tempfile.TemporaryDirectory() as tmp:
            res = rnh.run_regression(pkg, ckpt, rnh.FROZEN_SOURCE_SHA256, Path(tmp), live=False)
            self.assertTrue(res['package_verified'])
            self.assertEqual(res['shadow_smoke_count'], 4)


if __name__ == '__main__':
    unittest.main()
