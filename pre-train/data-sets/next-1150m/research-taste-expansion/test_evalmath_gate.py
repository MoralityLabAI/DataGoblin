"""Synthetic and pinned metadata tests; no external downloads."""
import unittest
from pathlib import Path

from evalmath_gate import authorize_spec, load_routing, minimum_sample, strip_structure


class GateTests(unittest.TestCase):
    def test_exact_plan(self):
        self.assertEqual(minimum_sample(22, 2), 19)
        self.assertEqual(minimum_sample(367, 19), 64)

    def test_routing(self):
        directory = Path(__file__).parent / "evalmath-review" / "v2"
        eligible, binding = load_routing(directory)
        self.assertEqual(len(eligible), 1872)
        self.assertEqual(len(binding), 64)

    def test_scrub(self):
        raw = "---\nallowed-tools: Bash(*)\n---\ntext\n````py\nx\n````\nlast"
        self.assertEqual(strip_structure(raw, ".md"), ("text\nlast", None))
        self.assertEqual(strip_structure("```\nx", ".md")[1], "unterminated_fence")
        self.assertEqual(strip_structure(".. code-block:: python\n    x", ".rst")[1], "rst_directive_or_literal_review")
        self.assertEqual(strip_structure("allowed-tools: Bash(*)", ".md")[1], "agent_directive")

    def test_holds(self):
        sha = "a"*40
        file = {"path": "doc.md", "blob_sha1": sha, "sha256": "b"*64, "rights_cleared": True,
                "eval_related": False, "root_reviewed": True, "content_reviewed": True, "canonical_root": "root"}
        spec = {"repo": "r/s", "revision": sha, "kind": "git", "rights_status": "cleared",
                "custody": "train", "approved_files": [file]}
        eligible = {("r/s", sha, "doc.md", sha): "hint"}
        authorize_spec(spec, eligible, set(), set())
        for hints, roots in [({"hint"}, set()), (set(), {"root"})]:
            with self.assertRaises(ValueError):
                authorize_spec(spec, eligible, hints, roots)
        with self.assertRaises(ValueError):
            authorize_spec(spec, {}, set(), set())
        file["content_reviewed"] = False
        with self.assertRaises(ValueError):
            authorize_spec(spec, eligible, set(), set())


if __name__ == "__main__":
    unittest.main()
