"""Exercise the scientific admission boundary with explicitly synthetic rows."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from datagoblin.training_gym.basil_dg01 import teacher
from datagoblin.training_gym.basil_dg01.pipeline import (
    _basil_decoder,
    _score_row,
    _validate_manifest,
    _validate_token_receipt,
)
from datagoblin.training_gym.basil_dg01.teacher import (
    ANSWER_PREFIX,
    HF_REPO,
    HF_REVISION,
    completion_metadata,
    stable_root_seed,
)


def _fixture():
    case = {"root_id": "fixture", "family": "modular", "split": "train", "prompt": "3 times 5 mod 7?",
            "depth": 2, "spec": {"a": 3, "b": 5, "modulus": 7}, "answer_text": "1"}
    row = {key: case[key] for key in ("root_id", "family", "split", "prompt", "depth")}
    row.update(model_id=HF_REPO, model_revision=HF_REVISION, loops=4, steps=4,
               seed=stable_root_seed("fixture", 71), stop_seen=True, truncated=False,
               first_answer_token_confidence=0.7, completion_text="1.", elapsed_seconds=0.01)
    return row, case


def test_scalar_admission_and_substring_attack():
    row, case = _fixture()
    assert _score_row(row, case, 71)["accepted"]
    for text in ("11", "1 or 2", "The answer is 1. But 2 also works."):
        row["completion_text"] = text
        assert not _score_row(row, case, 71)["accepted"]


def test_correct_but_truncated_is_rejected():
    row, case = _fixture()
    row.update(stop_seen=False, truncated=True)
    assert _score_row(row, case, 71)["reason"] == "generation_cap"


@pytest.mark.parametrize(("key", "value"), [("model_revision", "latest"), ("split", "dev"),
                                                ("seed", 0), ("loops", 3), ("prompt", "swapped")])
def test_provenance_mutations_fail(key, value):
    row, case = _fixture()
    row[key] = value
    with pytest.raises(ValueError):
        _score_row(row, case, 71)


def _fake_decode(ids):
    """Explicit synthetic decoder; this fixture makes no model-run claim."""
    vocabulary = {0: "<eos>", 1: "<pad>", 3: "<end>"}
    return "".join(vocabulary.get(token, chr(token)) for token in ids)


def _token_fixture():
    row, _ = _fixture()
    final_ids = [ord("1"), ord("."), 3, *([1] * 29)]
    initial = [42] * 32
    row.update(completion_metadata(final_ids, {0, 3}, 1))
    row.update(
        initial_token_ids=initial,
        initial_noise_sha256=hashlib.sha256(json.dumps(initial).encode()).hexdigest(),
        answer_prefix=ANSWER_PREFIX,
        response_text=ANSWER_PREFIX + "1.",
        raw_block_text=_fake_decode(final_ids),
    )
    steps = []
    for index in range(4):
        steps.append({
            "step": index,
            "input_token_ids": initial if index == 0 else final_ids,
            "predicted_x0_token_ids": final_ids,
            "output_token_ids": final_ids,
            "predicted_completion_text": "1.",
            "predicted_stop_seen": True,
            "coda_keep": 7,
            "loophole_source_stage": 7,
            "core_seed": (row["seed"] + 2 + 2 * index) % (2**63 - 1),
            "posterior_seed": None if index == 3 else (row["seed"] + 3 + 2 * index) % (2**63 - 1),
            "draw": "greedy_final" if index == 3 else "official_uniform_posterior",
        })
    row["step_records"] = steps
    return copy.deepcopy(row)


def test_sampled_ids_reconstruct_all_full_answer_metadata():
    _validate_token_receipt(_token_fixture(), _fake_decode)


@pytest.mark.parametrize(("key", "value"), [
    ("completion_text", "9"),
    ("raw_block_text", "1."),
    ("stop_seen", False),
    ("stop_index", 0),
    ("completion_token_ids", [ord("9")]),
    ("initial_noise_sha256", "forged"),
    ("response_text", "The answer is 9"),
])
def test_token_receipt_rejects_forged_decoded_text_or_stop_metadata(key, value):
    row = _token_fixture()
    row[key] = value
    with pytest.raises(ValueError):
        _validate_token_receipt(row, _fake_decode)


@pytest.mark.parametrize(("key", "value"), [
    ("predicted_completion_text", "9"),
    ("predicted_stop_seen", False),
    ("input_token_ids", [81] * 32),
    ("coda_keep", 6),
    ("core_seed", 0),
    ("draw", "greedy_final"),
])
def test_token_receipt_rejects_mutated_denoising_step(key, value):
    row = _token_fixture()
    row["step_records"][1][key] = value
    with pytest.raises(ValueError):
        _validate_token_receipt(row, _fake_decode)


def test_token_receipt_requires_all_steps_and_valid_integer_ids():
    row = _token_fixture()
    row["step_records"].pop()
    with pytest.raises(ValueError, match="four denoising"):
        _validate_token_receipt(row, _fake_decode)
    for token in (-1, 65536, True, 4.0):
        row = _token_fixture()
        row["token_ids"][0] = token
        with pytest.raises(ValueError, match="invalid 32-token"):
            _validate_token_receipt(row, _fake_decode)


def test_initial_noise_content_is_bound_to_its_hash():
    row = _token_fixture()
    row["initial_token_ids"][0] += 1
    with pytest.raises(ValueError, match="noise hash"):
        _validate_token_receipt(row, _fake_decode)


def test_basil_decoder_refuses_an_unpinned_file(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="tokenizer SHA"):
        _basil_decoder(path)


def _manifest_fixture():
    return {
        "experiment_id": "BASIL-DG-01-CPU-TEACHER",
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "checkpoint_sha256": {
            "model.safetensors": teacher.WEIGHTS_SHA256,
            "config.json": teacher.CONFIG_SHA256,
            "tokenizer/tokenizer.json": teacher.TOKENIZER_SHA256,
        },
        "upstream_revision": teacher.UPSTREAM_REVISION,
        "native_source_sha256": dict(teacher.UPSTREAM_HASHES),
        "bc01_revision": teacher.BC01_REVISION,
        "bc01_source_sha256": dict(teacher.BC01_HASHES),
        "collector_sha256": hashlib.sha256(Path(teacher.__file__).read_bytes()).hexdigest(),
        "loops": [1, 4],
        "native_loop_count": 4,
        "steps_per_block": 4,
        "block_size": 32,
        "generation_blocks": 1,
        "fixed_answer_prefix": ANSWER_PREFIX,
        "think": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "greedy_final": True,
        "gold_tokens_supplied": 0,
        "device": "cpu",
        "dtype": "bfloat16",
    }


def test_manifest_requires_pinned_checkpoint_and_implementation():
    manifest = _manifest_fixture()
    _validate_manifest(manifest)
    for field in ("checkpoint_sha256", "native_source_sha256", "bc01_source_sha256"):
        changed = copy.deepcopy(manifest)
        first_key = next(iter(changed[field]))
        changed[field][first_key] = "forged"
        with pytest.raises(ValueError, match=field):
            _validate_manifest(changed)
