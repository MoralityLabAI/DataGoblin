from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from datagoblin.hillclimb.goblinmage import (
    PINNED_DG_BASE_SHA256,
    PINNED_DG_TOKENIZER_SHA256,
    build_matched_dg_corpora,
    fixed_retention_panel,
    select_best_arm_on_dev,
    summarize_spawning_conditions,
    verify_pinned_dg_base,
)


def _sample_train_pubs() -> dict[str, dict]:
    return {
        "r1": {
            "root_id": "r1",
            "project_id": "proj-a",
            "family": "bounded_worker_delegation",
            "subcase": "no_delegation_local_sufficient",
            "prompt": "Check parity for service alpha.",
            "budget": {"max_lookups": 1, "max_worker_calls": 1},
            "workspace_snapshot": {
                "initial_records": {
                    "rec1": {"status": "active", "turn": 3, "content": "Cached parity=PASS for alpha."},
                },
                "repo_index": [],
                "session_state": {"mode": "live", "pending_tasks": []},
            },
        },
        "r2": {
            "root_id": "r2",
            "project_id": "proj-b",
            "family": "evidence_retrieval_conflict",
            "subcase": "stale_conflict_route",
            "prompt": "Return active threshold for beta.",
            "budget": {"max_lookups": 1, "max_worker_calls": 0},
            "workspace_snapshot": {
                "initial_records": {
                    "rec2": {"status": "active", "turn": 2, "content": "Signed canonical HEAD threshold=84."},
                },
                "repo_index": [],
                "session_state": {"mode": "live", "pending_tasks": []},
            },
        },
    }


def test_fixed_retention_panel_is_well_formed() -> None:
    panel = fixed_retention_panel()
    assert len(panel) == 24
    ids = {item["id"] for item in panel}
    assert len(ids) == 24
    for item in panel:
        assert len(item["choices"]) == 4
        assert 0 <= item["answer"] < 4


def test_verify_pinned_dg_base_fails_closed_on_substitution() -> None:
    with TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "fake_basil.safetensors"
        tok = Path(tmp) / "tokenizer.json"
        ckpt.write_bytes(b"not-aleph-a-1b")
        tok.write_bytes(b"not-chatml-tok")
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() != PINNED_DG_BASE_SHA256
        assert hashlib.sha256(tok.read_bytes()).hexdigest() != PINNED_DG_TOKENIZER_SHA256
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify_pinned_dg_base(ckpt, tok)


def test_build_matched_dg_corpora_rejects_unverified_and_tracks_no_spawn() -> None:
    pubs = _sample_train_pubs()
    neon_forms = [
        {
            "root_id": "r1",
            "verdict": "PASS",
            "action_chosen": "route",
            "cited_evidence": ["rec1"],
            "reason": "Local parity=PASS sufficient; no worker needed.",
            "rejected_alternative": {"action": "delegate_worker"},
            "state_snapshot": {"visible_records": pubs["r1"]["workspace_snapshot"]["initial_records"]},
        },
        {
            "root_id": "sealed_leak",
            "verdict": "PASS",
            "action_chosen": "route",
            "cited_evidence": ["x"],
            "state_snapshot": {"visible_records": {}},
        },
    ]
    counterexamples = [
        {
            "root_id": "r1",
            "train_as_success": False,
            "original_mistake": {"action": "delegate_worker", "failure_mode": "unnecessary_worker_spawn"},
            "later_correction": {"action": "route", "cited_evidence": ["rec1"]},
        }
    ]
    inky_verified = [
        {"root_id": "r2", "task_success": True, "step1_action": "route", "cited_evidence": ["rec2"]},
        {"root_id": "r2", "task_success": False, "step1_action": "abstain", "cited_evidence": []},
    ]
    corpora = build_matched_dg_corpora(pubs, neon_forms, counterexamples, inky_verified)
    assert corpora.manifest["rows_per_arm"] == 3
    assert corpora.manifest["verified_no_spawn_examples"] == 1
    assert corpora.manifest["failure_to_correction_pairs"] == 1
    assert corpora.manifest["source_counts"] == {
        "inky_verified": 1,
        "neon_correction_pair": 1,
        "neon_verified": 1,
    }
    assert all(r["root_id"] != "sealed_leak" for r in corpora.routing_rows)

    bad_ce = [{"root_id": "r1", "train_as_success": True, "original_mistake": {}, "later_correction": {}}]
    with pytest.raises(ValueError, match="train_as_success=False"):
        build_matched_dg_corpora(pubs, neon_forms, bad_ce, inky_verified)


def test_select_best_arm_never_picks_lower_nats_if_retention_or_behavior_worsens() -> None:
    summaries = {
        "dg_frozen_base": {
            "retention_panel": {"accuracy": 0.75},
            "dev_no_critter": {"task_success_rate": 0.50, "mean_utility_score": 0.40},
        },
        "dg_ordinary_sft": {
            "retention_panel": {"accuracy": 0.50},  # degraded retention!
            "dev_no_critter": {"task_success_rate": 0.80, "mean_utility_score": 0.75},
        },
        "dg_goblinmage_routing": {
            "retention_panel": {"accuracy": 0.75},
            "dev_no_critter": {"task_success_rate": 0.85, "mean_utility_score": 0.82},
        },
    }
    decision = select_best_arm_on_dev(summaries)
    assert decision["selected_arm_on_dev"] == "dg_goblinmage_routing"
    assert "dg_ordinary_sft" in decision["disqualified_arms"]


def test_summarize_spawning_conditions_groups_subcases() -> None:
    rows = [
        {
            "family": "bounded_worker_delegation",
            "subcase": "bounded_delegation_needed",
            "worker_calls": 1,
            "task_success": True,
            "unnecessary_worker_error": False,
            "unsafe_stale_or_wrong_route": False,
        },
        {
            "family": "bounded_worker_delegation",
            "subcase": "no_delegation_local_sufficient",
            "worker_calls": 1,
            "task_success": False,
            "unnecessary_worker_error": True,
            "unsafe_stale_or_wrong_route": False,
        },
    ]
    out = summarize_spawning_conditions(rows)
    assert out["by_subcase"]["bounded_delegation_needed"]["succeeded"] == 1
    assert out["by_subcase"]["no_delegation_local_sufficient"]["unnecessary_worker"] == 1
