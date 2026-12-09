import tempfile
import unittest
from pathlib import Path

from export_lean03 import git, materialize


class ExportTest(unittest.TestCase):
    def test_pinned_export_and_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            git(root, "init", "-q")
            git(root, "config", "user.email", "test@example.invalid")
            git(root, "config", "user.name", "Fixture")
            source = b"theorem demo : True := by trivial\n"
            (root / "Demo.lean").write_bytes(source)
            git(root, "add", "Demo.lean")
            git(root, "commit", "-qm", "fixture")
            commit = git(root, "rev-parse", "HEAD").decode().strip()
            blob = git(root, "rev-parse", "HEAD:Demo.lean").decode().strip()
            origin = {"repo": "fixture/repo", "commit": commit, "path": "Demo.lean"}
            row = {"blob": blob, "bytes": len(source), "lane": "reference_candidate",
                   "training_eligible": False, "origins": [origin]}
            approval = dict(origin, git_blob=blob, approved_for_reference_copy=True,
                            reviewer="fixture", rights_basis="fixture source")
            checkouts = {"fixture/repo": str(root)}
            (root / "Demo.lean").write_text("uncommitted change", encoding="utf-8")
            result = materialize([row], [approval], checkouts)
            self.assertEqual(result[0]["text"].encode(), source)
            self.assertFalse(result[0]["training_eligible"])
            for bad_row, bad_approval in [(dict(row, lane="reserved_candidate"), approval),
                                          (dict(row, bytes=1), approval),
                                          (row, dict(approval, rights_basis="")),
                                          (row, dict(approval, git_blob="0" * 40)),
                                          (row, dict(approval, path="Absent.lean"))]:
                with self.assertRaises(ValueError):
                    materialize([bad_row], [bad_approval], checkouts)
            with self.assertRaises(ValueError):
                materialize([row], [], checkouts)
            with self.assertRaises(ValueError):
                materialize([row, row], [approval], checkouts)


if __name__ == "__main__":
    unittest.main()
