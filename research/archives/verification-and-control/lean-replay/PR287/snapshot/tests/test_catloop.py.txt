"""Independent CATLOOP admission tests with an in-memory verifier double.

Cross-repository integration is exercised by the CATLOOP CI replay command.
"""

import copy
import unittest
from types import SimpleNamespace

from datagoblin.catloop.ingest import digest, replay

PIN = "a" * 64


def record(split="train", root="one", proposed=True, claimed=True):
    task = {"root_id": root, "split": split, "family": "add_zero_right", "task_sha256": "b" * 64}
    value = {"schema": "catloop.trajectory.v1", "root_id": root, "split": split, "family": task["family"],
             "task": task, "proposal": {"correct": proposed}, "verification": {"passed": claimed},
             "origin": "structural_oracle", "verifier_source_sha256": PIN}
    value["record_sha256"] = digest(value)
    return value


class CatloopIntakeTests(unittest.TestCase):
    def setUp(self):
        self.verifier = SimpleNamespace(verify=lambda task, action: {"passed": action["correct"] is True})

    def test_replays_instead_of_trusting_claimed_flag(self):
        result = replay([record(proposed=False, claimed=True), record(root="two", claimed=False)], self.verifier, PIN)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["candidates"][0]["root"], "two")
        self.assertEqual(len(result["failures"]), 1)

    def test_only_train_and_one_presentation_per_root(self):
        rows = [record(), record(), record(split="dev", root="dev"), record(split="test", root="test")]
        result = replay(rows, self.verifier, PIN)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertFalse(result["candidates"][0]["training_ready"])

    def test_colliding_roots_excluded_entirely(self):
        result = replay([record(), record(split="dev")], self.verifier, PIN)
        self.assertEqual(result["candidates"], [])

    def test_hash_pin_and_custody(self):
        changed = record()
        changed["proposal"]["correct"] = False
        pin = record(root="two")
        pin["verifier_source_sha256"] = "x" * 64
        custody = record(root="three")
        custody["task"]["split"] = "test"
        custody["record_sha256"] = digest({k: v for k, v in custody.items() if k != "record_sha256"})
        result = replay([changed, pin, custody], self.verifier, PIN)
        self.assertEqual(result["candidates"], [])

    def test_replay_leaves_records_immutable(self):
        value = record()
        before = copy.deepcopy(value)
        replay([value], self.verifier, PIN)
        self.assertEqual(value, before)


if __name__ == "__main__":
    unittest.main()
