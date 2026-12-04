"""Regression test for inventory scope."""
import unittest
from pathlib import Path

from wave02_scan import load_wave


class Wave02Tests(unittest.TestCase):
    def test_inventory_scope(self):
        directory = Path(__file__).resolve().parent / "wave-02"
        self.assertTrue((directory / "full-document-review.jsonl").is_file())
        rows, binding = load_wave(directory)
        self.assertEqual(len(rows), 86)
        self.assertEqual(len(binding), 64)


if __name__ == "__main__":
    unittest.main()
