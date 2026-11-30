import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from content_authorization import authorize_content


class AuthorizationTests(unittest.TestCase):
    def test_edges_fail_closed(self):
        def entry(h, path):
            return {"source": {"repo": "r/s", "revision": "a"*40, "path": path},
                    "source_sha256": "b"*64, "scrubbed_sha256": "c"*64,
                    "scrub_disposition": "prose_review_required", "root_hints": ["hint"]}
        index = {"x": entry("x", "a.md"), "y": entry("y", "b.md")}
        spec = {"repo": "r/s", "revision": "a"*40, "approved_files": [
            {"blob_sha1": "x", "path": "a.md", "sha256": "b"*64, "scrubbed_sha256": "c"*64,
             "canonical_root": "root"}]}
        dup = {"normalized_exact_groups": [], "review_edges": [{"a": "x", "b": "y"}]}
        review = {"schema": "dg.taste01.semantic-review.v1", "census_summary_sha256": "d"*64,
                  "reviewer": "test", "review_date": "2026-12-01", "edges": []}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"review.json"
            path.write_text(json.dumps(review))
            with self.assertRaises(ValueError):
                authorize_content([(spec, "receipt")], index, dup, path, "d"*64, {"hint": "root"})
            review["edges"] = [{"a": "x", "b": "y", "decision": "duplicate",
                                "keep": "x", "evidence_sha256": "e"*64}]
            path.write_text(json.dumps(review))
            out, _ = authorize_content([(spec, "receipt")], index, dup, path, "d"*64, {"hint": "root"})
            self.assertEqual(len(out), 1)
            review["edges"][0]["keep"] = "y"
            path.write_text(json.dumps(review))
            with self.assertRaises(ValueError):
                authorize_content([(spec, "receipt")], index, dup, path, "d"*64, {"hint": "root"})


if __name__ == "__main__":
    unittest.main()
