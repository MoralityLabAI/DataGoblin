"""DataGoblin LTS-05 custody and global collection guard tests."""
import json
import tempfile
import unittest
from pathlib import Path

from training.rlt_gym.lts05 import gym


class FixtureClient:
    def __init__(self, base, model, timeout):
        self.model = model
        self.timeout = timeout
        self.returned_model = model
        self.requested = []

    def request(self, path, body=None):
        self.requested.append(path)
        return {"model": self.returned_model}

    def chat(self, messages, cap, seed):
        return self.request("/chat/completions")


class LTS05Tests(unittest.TestCase):
    def test_canonical_git_blob(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.py"
            data = b"print(1)\n"
            path.write_bytes(data.replace(b"\n", b"\r\n"))
            self.assertEqual(gym.pinned_bytes(path, gym.blob(data)), data)
            path.write_bytes(b"print(2)\n")
            with self.assertRaisesRegex(ValueError, "source blob mismatch"):
                gym.pinned_bytes(path, gym.blob(data))

    def test_stage_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "fresh"):
                gym.stage(Path(folder), Path(folder))

    def test_manifest_rehash_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            files = dict(gym.EXPECTED)
            files["train/sft.jsonl"] = gym.sha(b"injected")
            gym.write_json(path / "manifest.json", {
                "schema_version": gym.SCHEMA, "source_commit": gym.SOURCE_COMMIT,
                "source_blobs": gym.BLOBS, "prior_digests": gym.PRIOR, "files": files,
            })
            with self.assertRaisesRegex(ValueError, "manifest"):
                gym.audit(path)

    def test_jsonl_stability(self):
        rows = [{"b": 2, "a": 1}]
        self.assertEqual(gym.jsonl(rows), b'{"a":1,"b":2}\n')
        self.assertEqual(gym.read_rows(gym.jsonl(rows)), rows)

    def test_global_request_cap(self):
        client = gym.guarded_client(FixtureClient, "http://127.0.0.1:8000/v1", "fixture", 1, 2, 10)
        client.request("/models")
        for _ in range(2):
            client.chat([], 10, 0)
        with self.assertRaises(TimeoutError):
            client.chat([], 10, 0)
        self.assertEqual(client.attempts, 2)
        self.assertEqual(client.requested.count("/chat/completions"), 2)

    def test_wall_deadline(self):
        client = gym.guarded_client(FixtureClient, "http://127.0.0.1:8000/v1", "fixture", 1, 2, 10)
        client.deadline = 0
        with self.assertRaises(TimeoutError):
            client.chat([], 10, 0)
        self.assertEqual(client.attempts, 0)
        self.assertEqual(client.requested, [])

    def test_wrong_model_fails_closed(self):
        client = gym.guarded_client(FixtureClient, "http://127.0.0.1:8000/v1", "fixture", 1, 2, 10)
        client.returned_model = "unexpected"
        with self.assertRaisesRegex(ValueError, "model ID mismatch"):
            client.chat([], 10, 0)
        self.assertTrue(client.failed)
        self.assertEqual(client.attempts, 1)

    def test_raw_manifest_has_no_keys(self):
        self.assertNotIn("api_key", json.dumps(gym.PRIOR))
        self.assertEqual(len(gym.BLOBS), 6)


if __name__ == "__main__":
    unittest.main()
