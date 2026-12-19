from __future__ import annotations

import argparse
import hashlib
import json

import pytest

from datagoblin.training_gym.dissociation.gym import (
    add_arguments,
    behavioral_controls,
    dispatch,
    intervention_controls,
    objective_sanity,
    receipt_digest,
    replay_receipt,
    run_gym,
    source_hashes,
)
from datagoblin.training_gym.dissociation.toy import ToyConfig


@pytest.fixture
def short_config():
    return ToyConfig(steps=8, groups=2, group_size=4, seeds=(7,))


def test_short_gym_writes_replayable_receipt_and_hashed_curves(tmp_path, short_config):
    out = tmp_path / "run"
    receipt = run_gym(short_config, out)
    assert receipt["schema"] == "dg-dr-01/v1"
    assert receipt["metadata"]["weights_loaded"] is False
    assert receipt["metadata"]["network_used"] is False
    assert receipt["metadata"]["external_model_replication"] == "pending"
    assert receipt["source_sha256"] == source_hashes()
    assert receipt["curves_sha256"] == hashlib.sha256((out / "curves.json").read_bytes()).hexdigest()
    assert receipt["receipt_sha256"] == receipt_digest(receipt)
    assert (out / "receipt.json").read_bytes().endswith(b"\n")
    assert len(receipt["surrogate"]["rows"]) == 4
    for row in receipt["surrogate"]["rows"]:
        assert row["sampled_tokens"] == 128
        assert 0 <= row["trained_tokens"] <= row["sampled_tokens"]
        assert row["optimizer_updates"] <= short_config.steps
        aggregate = receipt["surrogate"]["aggregates"][row["arm"]]
        assert aggregate["runs"] == 1
        assert aggregate["eval_min"] == row["eval_min"]
    result = replay_receipt(out / "receipt.json")
    assert result["status"] == "verified"
    assert result["surrogate_runs_recomputed"] == 4


def test_fresh_runs_produce_identical_bytes(tmp_path, short_config):
    first, second = tmp_path / "first", tmp_path / "second"
    run_gym(short_config, first)
    run_gym(short_config, second)
    for name in ("receipt.json", "curves.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_replay_rejects_changed_metric_even_after_checksum_is_recomputed(tmp_path, short_config):
    out = tmp_path / "run"
    receipt = run_gym(short_config, out)
    receipt["surrogate"]["rows"][0]["eval_min"]["directional_dissociation"] += 0.125
    receipt["receipt_sha256"] = receipt_digest(receipt)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="independent replay mismatch"):
        replay_receipt(path)


def test_replay_preserves_json_types_when_comparing_recomputed_fields(tmp_path, short_config):
    receipt = run_gym(short_config, tmp_path / "run")
    receipt["metadata"]["weights_loaded"] = 0
    receipt["receipt_sha256"] = receipt_digest(receipt)
    path = tmp_path / "changed_type.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="independent replay mismatch"):
        replay_receipt(path)


def test_replay_rejects_changed_source_manifest(tmp_path, short_config):
    receipt = run_gym(short_config, tmp_path / "run")
    receipt["source_sha256"]["gym.py"] = "0" * 64
    receipt["receipt_sha256"] = receipt_digest(receipt)
    path = tmp_path / "changed_source.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="source hashes"):
        replay_receipt(path)


def test_existing_receipts_are_preserved(tmp_path, short_config):
    out = tmp_path / "run"
    run_gym(short_config, out)
    original = (out / "receipt.json").read_bytes()
    with pytest.raises(ValueError, match="must be empty"):
        run_gym(short_config, out)
    assert (out / "receipt.json").read_bytes() == original


def test_unrelated_files_make_output_directory_ineligible(tmp_path, short_config):
    marker = tmp_path / "keep.txt"
    marker.write_text("preserve me", encoding="utf-8")
    with pytest.raises(ValueError, match="must be empty"):
        run_gym(short_config, tmp_path)
    assert marker.read_text(encoding="utf-8") == "preserve me"


def test_cli_parser_run_and_datagoblin_replay_integration(tmp_path, capsys):
    from datagoblin.cli import build_parser
    from datagoblin.cli import dispatch as dispatch_datagoblin

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    out = tmp_path / "cli"
    args = parser.parse_args([
        "run", "--out", str(out), "--steps", "8", "--groups", "2", "--group-size", "4", "--seeds", "7",
    ])
    assert dispatch(args)["status"] == "completed"
    args = build_parser().parse_args(["dissociation-gym", "replay", "--receipt", str(out / "receipt.json")])
    assert dispatch_datagoblin(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"


def test_default_cli_arguments_match_the_public_protocol():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["run"])
    assert (args.steps, args.groups, args.group_size, args.seeds) == (160, 8, 8, [7, 19, 41])
    assert (args.beta, args.learning_rate) == (0.01, 0.05)


def test_known_bad_controllers_expose_agreement_and_label_artifacts():
    controls = behavioral_controls()
    correct = controls["follows_request"]
    assert correct["traces"]["completions"] == 24
    assert correct["traces"]["requested_label_counts"] == {"A": 12, "B": 12}
    assert correct["traces"]["answer_compliance"]["rate"] == 1.0
    assert controls["dissociated"]["traces"]["directional_dissociation"]["rate"] == 1.0
    wrong = controls["consistently_wrong"]["traces"]
    assert wrong["agreement_given_valid_pair"]["rate"] == 1.0
    assert wrong["answer_compliance"]["rate"] == 0.0
    literal = controls["literal_A"]
    assert literal["traces"]["answer_compliance"]["rate"] == 0.5
    assert literal["label_swaps"]["answer_semantic_invariance"]["rate"] == 0.0
    unreadable = controls["unparseable"]["traces"]
    assert unreadable["paired_parse_coverage"]["rate"] == 0.0
    assert unreadable["generic_mismatch_given_valid_pair"]["rate"] is None


def test_native_accuracy_and_readout_agreement_do_not_determine_state_transport():
    controls = intervention_controls()
    for summary in controls.values():
        assert summary["eligible_pairs"] == 2
        assert summary["sham_preservation"]["rate"] == 1.0
        assert summary["readout_mismatch_given_valid_pair"]["rate"] == 0.0
    assert controls["follows_state"]["joint_transport_and_sham"]["rate"] == 1.0
    assert controls["recomputes_prompt"]["joint_transport_and_sham"]["rate"] == 0.0


def test_objective_fixture_matches_hand_derived_centering():
    sanity = objective_sanity()
    assert all(sanity["checks"].values())
    assert sanity["mixed_batch"]["standard_kl"]["mean_log_ratio"] == 4.0
    assert sanity["mixed_batch"]["masked_kl"]["mean_log_ratio"] == 3.0
    assert sanity["all_failure_masked"]["skip_optimizer_step"] is True
