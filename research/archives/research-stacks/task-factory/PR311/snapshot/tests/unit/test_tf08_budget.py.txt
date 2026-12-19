"""TF-08 budget staging controls."""
import json
from collections import Counter

import pytest

from datagoblin.hashing import sha256_file
from datagoblin.training_gym.rlt_gym.tasks import generate_tasks
from datagoblin.training_gym.rlt_gym.tf08_budget import (
    ByteFixture,
    LocalTokenizer,
    key,
    pair,
    read_exclusions,
    render,
    schedule,
    stage,
    structural_signature,
    structure_report,
)


def test_response_mask():
    t = generate_tasks(seed=88, per_family=2, development_only=True)[0]
    r = render(t, ByteFixture())
    assert r["labels"][:r["prompt_tokens"]] == [-100] * r["prompt_tokens"]
    assert r["labels"][r["prompt_tokens"]:] == r["input_ids"][r["prompt_tokens"]:]
    assert r["input_ids"][-1] == 256
    assert sum(x != -100 for x in r["labels"][1:]) == r["response_tokens"]
    assert "candidates" not in r["input"]["task"]
    assert r["training_ready"] is False


def test_pair_and_schedule():
    rows = [
        {"root": str(i), "family": "x", "split": "train", "prompt_tokens": 100,
         "response_tokens": 10, "input": {"word": str(i)}}
        for i in range(12)
    ]
    rows.append({**rows[0], "root": "singleton", "response_tokens": 11})
    a, b, singleton, work = pair(rows)
    assert len(a) == len(b) == 6
    assert [key(r) for r in a] == [key(r) for r in b]
    assert singleton == {"x": 1}
    assert work > 0
    orders = schedule(a, b)
    assert len(orders) == 2
    assert all(sorted(order) == list(range(6)) for order in orders)
    assert max(Counter(r["root"] for r in a+b).values()) * len(orders) <= 4
    with pytest.raises(ValueError):
        pair([*rows, rows[0]])
    with pytest.raises(ValueError):
        pair([{**rows[0], "split": "calibration"}])


def test_exclusions(tmp_path):
    path = tmp_path / "exclude.json"
    path.write_text(json.dumps({"schema": "tf08.exclusions.v1", "problem_digests": ["a"*64]}))
    assert read_exclusions(path, sha256_file(path)) == {"a"*64}
    with pytest.raises(ValueError):
        read_exclusions(path, "b"*64)


def test_stage_replay(tmp_path):
    m = stage(ByteFixture(), tmp_path / "a", 8)
    n = stage(ByteFixture(), tmp_path / "b", 8)
    assert m == n
    assert m["pool_tasks"] == m["reference_checks"] == 112
    assert m["training_ready"] is False
    assert m["model_calls"] == 0
    for name, expected in m["files"].items():
        assert sha256_file(tmp_path / "a" / name) == expected
    for line in (tmp_path / "a" / "calibration.public.jsonl").read_text().splitlines():
        assert set(json.loads(line)) == {"root", "family", "task_digest", "input"}
    with pytest.raises(ValueError):
        stage(ByteFixture(), tmp_path / "a", 8)

def test_structural_alias_overlap():
    rows = generate_tasks(seed=882, per_family=4, development_only=True)
    constraints = [t for t in rows if t["family"] == "constraint_assignment"]
    assert len({t["lineage_id"] for t in constraints}) == 8
    assert len({structural_signature(t) for t in constraints}) == 1
    assert structure_report(rows)["constraint_assignment"]["calibration_rows_overlapping"] == 4

def test_local_tokenizer_contract(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "hello": 1, "[EOS]": 2}, unk_token="[UNK]",
    ))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    backend.save(str(path))
    pinned = sha256_file(path)
    codec = LocalTokenizer(path, pinned, 2)
    assert codec.encode("hello") == [1]
    assert codec.identity["sha256"] == pinned
    with pytest.raises(ValueError):
        LocalTokenizer(path, "f"*64, 2)
    with pytest.raises(ValueError):
        LocalTokenizer(path, pinned, 99)
