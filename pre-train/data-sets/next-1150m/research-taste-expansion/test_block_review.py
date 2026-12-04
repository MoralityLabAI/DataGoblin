"""Finite tests for block-level review labels, not empirical quality scores."""
import json
import tempfile
import unittest
from pathlib import Path

from block_review import analyze_blocks, route, write_shards


class StubTokenizer:
    def encode(self, text, add_special_tokens=False):
        return type("Encoding", (), {"ids": text.split()})()


class BlockReviewTests(unittest.TestCase):
    def test_block_and_numeric_identity(self):
        body = ("A randomized experiment should record the experimental unit, confounding, and provenance "
                "before estimating a treatment effect with independent samples and reporting uncertainty. ")
        rows = analyze_blocks(body + " x+1\n\n" + body + " x-1", StubTokenizer())
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["sha256"], rows[1]["sha256"])
        self.assertIn("experimental_design", rows[0]["facets"])

    def test_shard_conservation(self):
        rows = [{"id": i, "value": str(i)} for i in range(205)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            receipt = write_shards(out, "rows", rows, "id")
            self.assertEqual(receipt["rows"], 205)
            self.assertEqual(receipt["shards"], 3)
            parts = [[json.loads(line) for line in p.read_bytes().splitlines()]
                     for p in sorted(out.glob("rows-*.jsonl"))]
            self.assertEqual([len(p) for p in parts], [100, 100, 5])
            self.assertEqual([r for part in parts for r in part], rows)
            with self.assertRaises(ValueError):
                write_shards(out, "duplicate", [rows[0], rows[0]], "id")

    def test_review_routes(self):
        base = {"facets": ["hypothesis_rivals", "experimental_design", "statistical_validity"],
                "operational_cue": False, "domain_cue": False}
        self.assertEqual(route([base]*3)[0], "general_method_priority")
        self.assertEqual(route([dict(base, operational_cue=True)]*3)[0], "operational_review")
        self.assertEqual(route([dict(base, domain_cue=True)]*3)[0], "domain_transfer_review")
        self.assertEqual(route([])[0], "short_block_review")


if __name__ == "__main__":
    unittest.main()
