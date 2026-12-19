"""Offline fixture for candidate collection; run with Python's stdlib unittest."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from collect_sources import approvals, collect


class CollectorTest(unittest.TestCase):
    def test_pinned_tree_review_and_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "example--demo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            data = b"def square(x):\n    return x*x\n"
            (repo / "source.py").write_bytes(data)
            (repo / "tests").mkdir()
            (repo / "tests" / "test_source.py").write_bytes(data)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            tree = subprocess.check_output(["git", "-C", str(repo), "write-tree"]).decode().strip()
            sources = [{"repository": "example/demo", "lane": "mechinterp", "tree_sha": tree}]
            inv = base / "inv"
            inv.mkdir()
            receipt = collect(sources, base, inv, {}, True)
            self.assertEqual(receipt["sources"]["example/demo"]["eligible_metadata_files"], 1)
            row = json.loads((inv / "inventory/example--demo.jsonl").read_text())
            review = base / "review.jsonl"
            row.update(decision="candidate_approved", reviewer="fixture", rights="MIT",
                       holdout_review="passed", license_evidence_sha256="a" * 64,
                       source_sha256=hashlib.sha256(data).hexdigest())
            review.write_text(json.dumps(row) + "\n", encoding="utf-8")
            out = base / "out"
            out.mkdir()
            receipt = collect(sources, base, out, approvals(review))
            self.assertEqual(receipt["admitted_positions"], 0)
            self.assertEqual(receipt["sources"]["example/demo"]["candidate_files"], 1)
            part = out / "candidates/mechinterp/example--demo/part-0000.jsonl"
            record = json.loads(part.read_text())
            self.assertEqual(record["text"], data.decode())
            self.assertEqual(record["custody"], "candidate")
            done = json.loads(part.with_name(part.name + ".done").read_text())
            self.assertEqual(done["sha256"], hashlib.sha256(part.read_bytes()).hexdigest())
            row["source_sha256"] = "b" * 64
            review.write_text(json.dumps(row) + "\n", encoding="utf-8")
            bad = base / "bad"
            bad.mkdir()
            with self.assertRaisesRegex(ValueError, "exact source bytes"):
                collect(sources, base, bad, approvals(review))

    def test_unreviewed_files_are_not_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "example--demo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            (repo / "source.py").write_text("x = 1\n")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            tree = subprocess.check_output(["git", "-C", str(repo), "write-tree"]).decode().strip()
            out = base / "out"
            out.mkdir()
            receipt = collect([{"repository": "example/demo", "lane": "mechinterp", "tree_sha": tree}], base, out, {})
            self.assertEqual(receipt["sources"]["example/demo"]["review_missing"], 1)
            self.assertFalse((out / "candidates").exists())


if __name__ == "__main__":
    unittest.main()
