"""Windows device gate tests without a driver or hardware."""
import unittest

from windows_qualify import gate


class WindowsGateTests(unittest.TestCase):
    def test_gate(self):
        good = {'vendor': '1022', 'device': '17F0', 'status': 'OK', 'driver_version': '32.0.203.314'}
        self.assertEqual(gate({'devices': [good]}), good)
        for devices in ([], [good, good], [{**good, 'status': 'Error'}], [{**good, 'device': '1502'}],
                        [{**good, 'driver_version': ''}]):
            with self.assertRaises(RuntimeError):
                gate({'devices': devices})


if __name__ == '__main__':
    unittest.main()
