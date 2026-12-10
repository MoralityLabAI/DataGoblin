"""Mutation checks on explicitly synthetic calibration receipts."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from datagoblin.training_gym.basil_dg01.calibration import (
    _aggregate,
    _alpha,
    _answer_score,
    _validate_calibration_manifest,
    _validate_calibration_tokens,
    _validate_same_root,
)
from datagoblin.training_gym.basil_dg01.teacher import (
    ANSWER_PREFIX,
    HF_REPO,
    HF_REVISION,
    completion_metadata,
    stable_root_seed,
)


def fake_decode(ids):
    vocabulary = {0: "<eos>", 1: "<pad>", 3: "<end>"}
    return "".join(vocabulary.get(token, chr(token)) for token in ids)


def fixture(steps=32):
    case = {"root_id": "synthetic_dev", "family": "modular", "split": "dev",
            "prompt": "3 times 5 mod 7?", "depth": 2,
            "spec": {"a": 3, "b": 5, "modulus": 7}, "answer_text": "1"}
    row = {key: case[key] for key in ("root_id", "family", "split", "prompt", "depth")}
    final_ids = [ord("1"), ord("."), 3, *([1] * 29)]
    initial = [42] * 32
    row.update(completion_metadata(final_ids, {0, 3}, 1))
    row.update(
        model_id=HF_REPO, model_revision=HF_REVISION, loops=4, steps=steps,
        native_loop_count=4, reduced_depth_intervention=False,
        seed=stable_root_seed(case["root_id"], 71),
        initial_token_ids=initial, initial_noise_sha256=hashlib.sha256(json.dumps(initial).encode()).hexdigest(),
        answer_prefix=ANSWER_PREFIX, response_text=ANSWER_PREFIX + "1.", completion_text="1.",
        raw_block_text=fake_decode(final_ids), first_answer_token_confidence=0.7,
        prompt_tokens=64, prompt_padding_tokens=3, prompt_nonpadding_tokens=61,
        model_forward_calls=steps + 1, executed_layer_token_positions=(64 + steps * 32) * 29,
        elapsed_seconds=0.1,
        sampler_provenance={"fixture": "synthetic_not_model_evidence", "steps": steps},
    )
    records = []
    for index in range(steps):
        final = index == steps - 1
        t = 1 - index / steps
        records.append({
            "step": index, "t": t, "alpha_t": _alpha(t), "alpha_s": _alpha(1 - (index + 1) / steps),
            "input_token_ids": initial if index == 0 else final_ids,
            "predicted_x0_token_ids": final_ids, "output_token_ids": final_ids,
            "predicted_completion_text": "1.", "predicted_stop_seen": True,
            "coda_keep": 7, "loophole_source_stage": 7,
            "core_seed": (row["seed"] + 2 + 2 * index) % (2**63 - 1),
            "posterior_seed": None if final else (row["seed"] + 3 + 2 * index) % (2**63 - 1),
            "draw": "greedy_final" if final else "official_uniform_posterior",
        })
    row["step_records"] = records
    return copy.deepcopy(row), case


def test_reconstructs_all_32_steps_and_whole_answer():
    row, case = fixture()
    _validate_calibration_tokens(row, fake_decode)
    baseline, _ = fixture(4)
    _validate_same_root(row, baseline, case, 71)
    assert _answer_score(row, case)["accepted"]
    assert _alpha(0.25) == pytest.approx(0.75025, abs=1e-7)
    assert _alpha(1 / 32) == pytest.approx(0.96878125, abs=1e-7)


@pytest.mark.parametrize(("key", "value"), [
    ("completion_text", "2"), ("response_text", "The answer is 2"),
    ("raw_block_text", "1."), ("stop_seen", False), ("initial_noise_sha256", "fake"),
])
def test_rejects_forged_completion_or_stop_fields(key, value):
    row, _ = fixture()
    row[key] = value
    with pytest.raises(ValueError):
        _validate_calibration_tokens(row, fake_decode)


@pytest.mark.parametrize(("key", "value"), [
    ("input_token_ids", [81] * 32), ("predicted_completion_text", "9"),
    ("coda_keep", 6), ("core_seed", 0), ("posterior_seed", 0),
    ("draw", "greedy_final"), ("alpha_t", 0.5), ("t", 0.99),
])
def test_rejects_mutations_late_in_32_step_trajectory(key, value):
    row, _ = fixture()
    row["step_records"][23][key] = value
    with pytest.raises(ValueError):
        _validate_calibration_tokens(row, fake_decode)


def test_requires_full_trajectory_and_matching_final_greedy_draw():
    row, _ = fixture()
    row["step_records"].pop()
    with pytest.raises(ValueError, match="32 denoising"):
        _validate_calibration_tokens(row, fake_decode)
    row, _ = fixture()
    row["step_records"][-1]["output_token_ids"][0] = ord("9")
    with pytest.raises(ValueError):
        _validate_calibration_tokens(row, fake_decode)


@pytest.mark.parametrize(("key", "value"), [
    ("seed", 0), ("initial_noise_sha256", "other"), ("prompt_tokens", 96),
    ("split", "train"), ("loops", 1), ("steps", 16), ("model_revision", "latest"),
    ("model_forward_calls", 32), ("executed_layer_token_positions", 0),
    ("first_answer_token_confidence", float("nan")),
])
def test_root_pairing_and_compute_accounting_fail_closed(key, value):
    row, case = fixture()
    baseline, _ = fixture(4)
    row[key] = value
    with pytest.raises(ValueError):
        _validate_same_root(row, baseline, case, 71)


def test_calibration_manifest_changes_only_registered_settings():
    baseline = {"hf_revision": HF_REVISION, "base_seed": 71, "think": False,
                "selected_root_ids": ["train", "dev"], "loops": [1, 4],
                "reduced_depth_intervention": [1], "steps_per_block": 4}
    calibration = {**baseline, "selected_root_ids": ["dev"], "loops": [4],
                   "reduced_depth_intervention": [], "steps_per_block": 32}
    _validate_calibration_manifest(baseline, calibration, ["dev"])
    for key, value in (("base_seed", 72), ("think", True), ("selected_root_ids", ["newdev"]),
                       ("loops", [1, 4]), ("steps_per_block", 16)):
        with pytest.raises(ValueError, match="manifest setting"):
            _validate_calibration_manifest(baseline, {**calibration, key: value}, ["dev"])


def test_paired_summary_keeps_both_repairs_and_regressions():
    good, case = fixture()
    bad = {**good, "completion_text": "2."}
    stopped = {**good, "stop_seen": False, "truncated": True}
    pairs = []
    for before, after in ((bad, good), (good, bad), (good, good), (stopped, stopped)):
        b, a = _answer_score(before, case), _answer_score(after, case)
        pairs.append({"baseline_4_steps": b, "calibration_32_steps": a,
                      "acceptance_delta": int(a["accepted"]) - int(b["accepted"])})
    totals = _aggregate(pairs)
    assert totals["paired_outcomes"] == {"improved": 1, "degraded": 1, "both_accepted": 1, "both_rejected": 1}
    assert totals["accuracy_delta"] == 0
    assert totals["calibration_32_steps"]["reasons"]["generation_cap"] == 1
