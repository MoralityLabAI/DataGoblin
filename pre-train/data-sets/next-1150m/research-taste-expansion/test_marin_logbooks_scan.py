"""Offline route, lineage and partition checks for the logbook census."""
import tempfile
import unittest
from pathlib import Path

from marin_logbooks_scan import classify, task_root, write_parts


class LogbookTests(unittest.TestCase):
    def sample(self, **kw):
        row = {"path": "logbooks/20-ema-gram/notebook.md", "bytes": 1000,
               "root_hint": "marin-logbook:issue:20", "git_blob_sha1": "a"*40,
               "rights_evidence": "known_apache_root_file_scope_pending"}
        return dict(row, **kw)

    def test_task_lineage(self):
        self.assertEqual(task_root("logbooks/20-ema-gram/notebook.md"), "marin-logbook:issue:20")
        self.assertEqual(task_root("logbooks/20-other/notes.md"), "marin-logbook:issue:20")

    def test_monotone_holds(self):
        a = self.sample()
        self.assertEqual(classify([a], set()), "notebook_review")
        self.assertEqual(classify([a], {"a"*40}), "prior_blob_hold")
        b = self.sample(rights_evidence="scope_review_required")
        self.assertEqual(classify([a, b], set()), "rights_scope_hold")
        b = self.sample(path="logbooks/20-ema-gram/eval/notes.md")
        self.assertEqual(classify([a, b], set()), "eval_hold")
        b = self.sample(root_hint="marin-logbook:issue:21")
        self.assertEqual(classify([a, b], set()), "cross_task_lineage_hold")

    def test_partition_readback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_parts(root, "sample", [{"id": i} for i in range(201)])
            self.assertEqual([len(p.read_bytes().splitlines()) for p in sorted(root.glob("*.jsonl"))],
                             [100, 100, 1])


if __name__ == "__main__":
    unittest.main()
