"""Bounded local capture parser and overlay refusal tests."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import install_capture
from replay_capture import HEADER, MAGIC, read_capture, replay


class CaptureFormatTests(unittest.TestCase):
    def fixture(self):
        # 17 valid rows in two 16-row tiles, one padded K group.
        return (HEADER.pack(MAGIC, 0, 2, 1, 1, 16, 17, 63, 64, 0, 33, 0)
                + bytes([0x88])*1024 + bytes(64) + bytes(64) + bytes(4) + bytes(4) + bytes(68))

    def test_valid_and_replay_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.bin'
            path.write_bytes(self.fixture())
            meta, w, d, q, s, b, expected = read_capture(path)
            self.assertEqual((meta['visit'], meta['rows'], meta['cols']), (2, 17, 63))
            self.assertEqual((len(w), len(d), len(q), len(s), len(b), len(expected)), (1024, 64, 64, 1, 1, 68))
            with patch('replay_capture.project_packed', return_value=([0.0]*17, 1)):
                self.assertEqual(replay(path, None, None, 8)['status'], 'passed')
            with patch('replay_capture.project_packed', return_value=([-0.0]*17, 1)):
                self.assertEqual(replay(path, None, None, 8)['bitwise_mismatches'], 17)

    def test_malformed(self):
        data = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.bin'
            cases = [b'', data[:-1], data+b'x', b'X'+data[1:], b'x'*(1024*1024+1)]
            for field, value in ((3, 9), (4, 17), (5, 33), (7, 63), (8, 2), (10, 1)):
                mutated = bytearray(data)
                struct.pack_into('<I', mutated, 8+field*4, value)
                cases.append(mutated)
            for case in cases:
                path.write_bytes(case)
                with self.assertRaises(ValueError):
                    read_capture(path)

    def test_wrong_source_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            for name in install_capture.PINNED:
                (src / name).write_bytes(b'wrong revision')
            with self.assertRaises(ValueError):
                install_capture.install(root)
            self.assertFalse((src / 'capture_projection.rs').exists())
            self.assertTrue(all((src / n).read_bytes() == b'wrong revision' for n in install_capture.PINNED))


if __name__ == '__main__':
    unittest.main()
