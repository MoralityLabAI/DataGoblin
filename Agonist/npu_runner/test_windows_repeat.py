"""Receipt validation tests; no HRX device is used."""
import copy
import unittest

from windows_repeat import IDS, validate


class RepeatReceiptTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{'case': i, 'weight_id': weight_id, 'weight_reload': i in (0, 3, 5),
                      'prepare_ns': 1, 'dispatch_wait_ns': 2, 'readback_ns': 3, 'verify_ns': 4,
                      'total_ns': 10, 'bitwise_mismatches': 0} for i, weight_id in enumerate(IDS)]
        self.rows.append({'status': 'passed', 'backend': 'libhrx_requested', 'cases': 6,
                          'weight_reloads': 3, 'logical_group_dots': 98304, 'setup_ns': 1})

    def test_valid(self):
        self.assertEqual(validate(self.rows, 8, True)['logical_group_dots'], 98304)
        self.assertEqual(validate(self.rows, 8, True)['warm_same_weight_dispatch_median_ns'], 2)

    def test_corrupt(self):
        for i, key, value in ((0, 'case', 1), (0, 'bitwise_mismatches', 1), (3, 'weight_reload', False),
                              (1, 'total_ns', 9), (2, 'dispatch_wait_ns', -1), (6, 'weight_reloads', 2),
                              (6, 'logical_group_dots', 0), (6, 'status', 'failed'), (6, 'setup_ns', -1)):
            rows = copy.deepcopy(self.rows)
            rows[i][key] = value
            with self.assertRaises(ValueError):
                validate(rows, 8, True)
        with self.assertRaises(ValueError):
            validate(self.rows[:-1], 8, True)

    def test_offline(self):
        self.assertEqual(validate([{'status': 'passed', 'backend': 'offline_packet_check', 'cases': 6}],
                                  8, False), {})
        with self.assertRaises(ValueError):
            validate(self.rows, 8, False)


if __name__ == '__main__':
    unittest.main()
