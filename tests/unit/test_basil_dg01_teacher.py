"""Provenance, gold isolation and completion boundaries for CPU collection."""

import hashlib
import json
import resource

import pytest

from datagoblin.training_gym.basil_dg01.teacher import (
    completion_metadata,
    enforce_hashes,
    load_public_rows,
    require_external_caps,
    stable_root_seed,
)


def public_row(root="r1", split="train"):
    return {"root_id": root, "split": split, "family": "arithmetic",
            "prompt": "What is 7+9? Return only the integer answer.", "depth": 1}


def write_rows(tmp_path, rows):
    path = tmp_path / "public.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_gold_and_unknown_fields_are_rejected_before_loading(tmp_path):
    for field in ("answer", "expected", "spec", "target"):
        path = write_rows(tmp_path, [{**public_row(), field: 16}])
        with pytest.raises(ValueError, match="exactly"):
            load_public_rows(path, max_rows=1)


def test_confirmation_and_duplicate_roots_cannot_enter_teacher_run(tmp_path):
    path = write_rows(tmp_path, [public_row(split="confirm")])
    with pytest.raises(ValueError, match="train/dev"):
        load_public_rows(path, max_rows=1)
    path = write_rows(tmp_path, [public_row(), public_row()])
    with pytest.raises(ValueError, match="Duplicate"):
        load_public_rows(path, max_rows=1)


def test_filtering_happens_before_limit_and_keeps_whole_roots(tmp_path):
    path = write_rows(tmp_path, [public_row("t1"), public_row("d1", "dev"),
                                 public_row("d2", "dev")])
    assert load_public_rows(path, max_rows=1, split="dev") == [public_row("d1", "dev")]


def test_completion_keeps_full_multitoken_answer_and_raw_tail():
    meta = completion_metadata([9, 8, 7, 2, 99, 1], stop_ids=[2, 3], pad_id=1)
    assert meta["completion_token_ids"] == [9, 8, 7]
    assert meta["token_ids"] == [9, 8, 7, 2, 99, 1]
    assert meta["stop_seen"] and not meta["truncated"]
    assert meta["stop_token_id"] == 2
    assert meta["generated_nonpadding_tokens"] == 3


def test_eos_truncation_empty_completion_and_padding_accounting():
    assert completion_metadata([3, 2, 1], [2, 3], 1)["completion_token_ids"] == []
    meta = completion_metadata([9, 1, 7], [2, 3], 1)
    assert meta["truncated"] and not meta["stop_seen"]
    assert meta["generated_nonpadding_tokens"] == 2
    assert meta["sampled_block_tokens"] == 3


def test_root_rng_is_order_independent_and_depth_agnostic():
    assert stable_root_seed("r1", 42) == stable_root_seed("r1", 42)
    assert stable_root_seed("r1", 42) != stable_root_seed("r2", 42)
    assert stable_root_seed("r1", 42) != stable_root_seed("r1", 43)
    assert 0 <= stable_root_seed("r1", 42) < 2**63 - 1


def test_modified_reference_source_fails_closed(tmp_path):
    path = tmp_path / "reference.py"
    path.write_bytes(b"original\n")
    expected = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    assert enforce_hashes(tmp_path, expected) == expected
    path.write_bytes(b"modified\n")
    with pytest.raises(ValueError, match="Pinned file hash mismatch"):
        enforce_hashes(tmp_path, expected)


def test_cpu_collection_requires_external_finite_hard_caps(monkeypatch):
    monkeypatch.setattr(resource, "getrlimit", lambda _: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    with pytest.raises(RuntimeError, match="external memory and CPU"):
        require_external_caps()
    monkeypatch.setattr(resource, "getrlimit", lambda key: (4096, 8192) if key == resource.RLIMIT_AS else (10, 20))
    assert require_external_caps() == {"address_space_bytes": 8192, "cpu_seconds": 20}
