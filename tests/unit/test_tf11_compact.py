"""TF-11 compact representation and matched budget controls."""
import json

import pytest

from datagoblin.hashing import sha256_file
from datagoblin.training_gym.rlt_gym.tasks import reference_answer, verify
from datagoblin.training_gym.rlt_gym.tf08_budget import ByteFixture, key
from datagoblin.training_gym.rlt_gym.tf10_routing import generate
from datagoblin.training_gym.rlt_gym.tf11_compact import (
    HEADER,
    audit,
    compact_row,
    decode_answer,
    decode_prompt,
    encode_answer,
    encode_prompt,
    native_world,
    same_world,
    stage,
)


def test_graph_and_answer_roundtrip():
    tasks, _ = generate(4)
    for task in tasks:
        prompt, names = encode_prompt(task)
        indexed, epoch = decode_prompt(prompt)
        assert epoch == task["evidence_epoch"]
        assert same_world(task["input"], native_world(indexed, names))
        assert all(name not in prompt for name in names)
        ref = reference_answer(task)
        assert decode_answer(encode_answer(ref, names), names) == ref
        assert verify(task, ref)["passed"]
        assert audit(task)["path_count"] >= 2
    assert len({len(encode_prompt(t)[0]) for t in tasks}) == 1


def test_strict_decoder():
    task = generate(4)[0][0]
    prompt, names = encode_prompt(task)
    for changed in (
        prompt.replace("EPOCH ", "EPOCH +"),
        prompt + "extra",
        prompt.replace(HEADER, "wrong\n"),
        prompt.replace("\n00 ", "\n01 ", 1),
    ):
        assert changed != prompt
        with pytest.raises(ValueError):
            decode_prompt(changed)
    for text in ("", "0 1 2", "0  1", "0 2 0 1", "0 7 1", "0 1\n", "2 1", "0"):
        with pytest.raises(ValueError):
            decode_answer(text, names)


def test_response_only_mask():
    task = generate(4)[0][0]
    row = compact_row(task, ByteFixture())
    prefix = row["prompt_tokens"]
    assert row["labels"][:prefix] == [-100] * prefix
    assert row["labels"][prefix:] == row["input_ids"][prefix:]
    assert row["input_ids"][-1] == 256
    assert sum(x != -100 for x in row["labels"][1:]) == row["response_tokens"]
    assert set(row["input"]) == {"text"}
    assert not row["training_ready"]


def test_stage_replay(tmp_path):
    a = stage(ByteFixture(), tmp_path / "a", 16)
    b = stage(ByteFixture(), tmp_path / "b", 16)
    assert a == b
    assert a["graph_roundtrips"] == a["distinct_topologies"] == 32
    assert a["simple_path_roundtrips"] >= 64
    assert a["compact"]["distinct_prompt_lengths"] == 1
    assert a["compact"]["all_train_nonpadding"] < a["original"]["all_train_nonpadding"]
    assert not a["checkpoint_training_authorized"]

    def rows(name):
        return [json.loads(s) for s in (tmp_path / "a" / name).read_text().splitlines()]

    u, v = rows("uniform.candidates.jsonl"), rows("novelty.candidates.jsonl")
    assert [key(r) for r in u] == [key(r) for r in v]
    dev = rows("calibration.public.jsonl")
    private = rows("calibration.verifier.jsonl")
    assert len(dev) == len(private) == 16
    for public, secret in zip(dev, private, strict=True):
        assert public["root"] == secret["root"]
        assert set(public["input"]) == {"text"}
        assert "target" not in public and "names" not in public
        assert verify(
            secret["native_task"], decode_answer(secret["compact_target"], secret["names"]),
        )["passed"]
    for name, digest in a["files"].items():
        assert sha256_file(tmp_path / "a" / name) == digest
    with pytest.raises(FileExistsError):
        stage(ByteFixture(), tmp_path / "a", 16)
