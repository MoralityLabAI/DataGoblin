"""Finite tests for block-level review labels, not empirical quality scores."""
import unittest

from block_review import analyze_blocks, route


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

    def test_review_routes(self):
        base = {"facets": ["hypothesis_rivals", "experimental_design", "statistical_validity"],
                "operational_cue": False, "domain_cue": False}
        self.assertEqual(route([base]*3)[0], "general_method_priority")
        self.assertEqual(route([dict(base, operational_cue=True)]*3)[0], "operational_review")
        self.assertEqual(route([dict(base, domain_cue=True)]*3)[0], "domain_transfer_review")
        self.assertEqual(route([])[0], "short_block_review")


if __name__ == "__main__":
    unittest.main()
