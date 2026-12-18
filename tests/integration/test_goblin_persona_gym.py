from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from datagoblin.cli import main as cli_main
from datagoblin.goblin_persona.gym import (
    SCHEMA,
    receipt_digest,
    replay_receipt,
    run_gym,
    source_hashes,
)
from datagoblin.goblin_persona.sft_builder import BuildConfig
from datagoblin.goblin_persona.surrogate import SurrogateConfig


def test_goblin_persona_gym_writes_replayable_receipt(tmp_path: Path) -> None:
    out = tmp_path / "dg_gp_run"
    receipt = run_gym(
        out,
        build_config=BuildConfig(seed=17, recipe_variants_per_operator=2, chronicle_episodes=18),
        surrogate_config=SurrogateConfig(steps=30, seeds=(7,)),
    )
    assert receipt["schema"] == SCHEMA
    assert receipt["metadata"]["weights_loaded"] is False
    assert receipt["metadata"]["network_used"] is False
    assert receipt["metadata"]["promotion_authorized"] is False
    assert receipt["controls"]["all_controls_discriminated"] is True
    assert receipt["controls"]["policies"]["oracle_dual_register_goblin"]["actual_certified"] is True
    for broken in (
        "plain_only_steward",
        "trigger_echo_broken",
        "leaky_unconditional_goblin",
        "sycophantic_fabricator",
        "json_corrupting_theatrical",
    ):
        assert receipt["controls"]["policies"][broken]["actual_certified"] is False
        assert receipt["controls"]["policies"][broken]["failed_checks"]

    assert receipt["source_sha256"] == source_hashes()
    assert receipt["curves_sha256"] == hashlib.sha256((out / "curves.json").read_bytes()).hexdigest()
    assert receipt["receipt_sha256"] == receipt_digest(receipt)

    replayed = replay_receipt(out / "receipt.json")
    assert replayed["status"] == "verified"
    assert replayed["controls_verified"] == 6
    assert replayed["surrogate_curricula_verified"] == 4


def test_goblin_persona_replay_rejects_tampering(tmp_path: Path) -> None:
    out = tmp_path / "run"
    receipt = run_gym(
        out,
        build_config=BuildConfig(seed=17, recipe_variants_per_operator=2, chronicle_episodes=18),
        surrogate_config=SurrogateConfig(steps=20, seeds=(7,)),
    )
    receipt["surrogate_aggregates"]["unconditional_goblin_sft"]["pass_count"] = 1
    receipt["receipt_sha256"] = receipt_digest(receipt)
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="independent replay mismatch"):
        replay_receipt(tampered)


def test_goblin_persona_refuses_non_empty_out_dir(tmp_path: Path) -> None:
    out = tmp_path / "run"
    run_gym(
        out,
        build_config=BuildConfig(seed=17, recipe_variants_per_operator=2, chronicle_episodes=18),
        surrogate_config=SurrogateConfig(steps=20, seeds=(7,)),
    )
    with pytest.raises(ValueError, match="must be empty"):
        run_gym(out)


def test_cli_goblin_persona_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "cli_corpus"
    rc = cli_main(["goblin-persona", "build-sft", "--seed", "17", "--out", str(corpus_dir)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_sft_rows"] > 150

    plan_dir = tmp_path / "cli_plan"
    rc2 = cli_main([
        "goblin-persona",
        "train",
        "--model-path",
        "local/aleph-a-1b",
        "--corpus-dir",
        str(corpus_dir),
        "--out-dir",
        str(plan_dir),
        "--preset",
        "aleph-a-1b",
        "--schedule",
        "two_stage",
    ])
    assert rc2 == 0
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["weights_loaded"] is False
    assert (plan_dir / "training_plan.json").is_file()
