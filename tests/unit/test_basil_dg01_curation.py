"""Custody, verifier and budget-boundary tests for BASIL-DG-01 curation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from datagoblin.training_gym.basil_dg01.curation import (
    DG_TOKENIZER_SHA256,
    POLICIES,
    PROMPT_SUFFIX,
    TokenAccountant,
    curate_candidates,
)


def candidate(root: str, *, prompt: str | None = None, answer: str = "1", **overrides):
    result = {
        "root_id": root,
        "split": "train",
        "family": "arithmetic",
        "depth": 1,
        "prompt": prompt if prompt is not None else f"Task {root}",
        "answer_text": answer,
        "teacher": {"model": "test-fixture", "revision": "fixture-v1", "loops": 4},
        "verified": True,
        "verification_scope": "final_answer_only",
        "features": {"confidence": 0.5, "loop_gain": 0.0, "revision_gain": None, "geometry_novelty": None},
        "source_rights_review_required": True,
    }
    result.update(overrides)
    return result


def curate(rows, *, policy="random", budget=1000, verifier=None, **kwargs):
    return curate_candidates(
        rows,
        policy=policy,
        budget_tokens=budget,
        accountant=TokenAccountant.byte_proxy(),
        verifier=verifier if verifier is not None else lambda row: row["answer_text"] == "1",
        **kwargs,
    )


def test_explicit_proxy_counts_utf8_and_full_target():
    row = candidate("x", prompt="計算", answer="1")
    result = curate([row])
    encoded = result.selected_rows[0]
    prompt_bytes = list((row["prompt"] + PROMPT_SUFFIX).encode())
    assert encoded["token_ids"] == [*prompt_bytes, ord("1")]
    assert encoded["target_start"] == len(prompt_bytes)
    assert result.receipt["selected_nonpadding_tokens"] == len(prompt_bytes) + 1
    assert result.receipt["supervised_target_tokens"] == 1
    assert result.token_manifest["tokenizer"]["mode"] == "BYTE_PROXY"
    assert result.token_manifest["tokenizer"]["dg_token_counts"] is False
    assert result.token_manifest["serialization"]["truncated_tokens"] == 0
    assert encoded["training_ready"] is False


def test_pinned_tokenizer_requires_exact_file_hash(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text('{"untrusted": true}')
    with pytest.raises(ValueError, match="SHA mismatch"):
        TokenAccountant.from_tokenizer_file(path)


def test_tokenizer_lock_matches_repository_curriculum():
    project = Path(__file__).resolve().parents[2]
    curriculum = json.loads((project / "training/data/aleph_10b_mix.json").read_text())
    assert curriculum["tokenizer"]["sha256"] == DG_TOKENIZER_SHA256


def test_non_train_rows_never_reach_verifier_or_selected_data():
    calls = []

    def check(row):
        calls.append(row["root_id"])
        return True

    rows = [candidate("t"), candidate("d", split="dev"), candidate("e", split="test")]
    result = curate(rows, verifier=check)
    assert calls == ["t"]
    assert result.receipt["selected_root_ids"] == ["t"]
    assert len(result.audit_rows) == 3
    assert result.receipt["rejection_reasons"] == {"non_train_split": 2}


@pytest.mark.parametrize("collision", ["root", "normalized_prompt"])
def test_cross_split_collision_fails_before_verification(collision):
    rows = [candidate("a", prompt="calculate  1"), candidate("b", prompt="other", split="dev")]
    if collision == "root":
        rows[1]["root_id"] = "a"
    else:
        rows[1]["prompt"] = "calculate\n1"
    with pytest.raises(ValueError, match="Split collision"):
        curate(rows, verifier=lambda row: pytest.fail("split custody must run first"))


def test_forged_verified_flag_is_rechecked_and_failure_preserved():
    wrong = candidate("wrong", answer="2")
    right = candidate("right")
    result = curate([wrong, right])
    assert result.receipt["selected_root_ids"] == ["right"]
    assert result.audit_rows[0]["candidate"] == wrong
    assert result.audit_rows[0]["reason"] == "independent_verification_failed"
    assert result.receipt["by_family"]["arithmetic"]["input_rows"] == 2


def test_truthy_non_boolean_verifier_fails_closed():
    result = curate([candidate("a")], verifier=lambda row: {"accepted": False})
    assert result.selected_rows == []
    assert result.audit_rows[0]["reason"] == "verification_error"
    assert result.audit_rows[0]["verifier_error_type"] == "TypeError"


def test_unclaimed_correct_answer_does_not_silently_change_the_claim():
    result = curate([candidate("a", verified=False)])
    assert result.selected_rows == []
    assert result.audit_rows[0]["reason"] == "candidate_not_claimed_verified"


def test_semantic_duplicate_and_root_reuse_cannot_increase_budget():
    rows = [
        candidate("one", prompt="Task   A"),
        candidate("two", prompt="Task A"),
        candidate("one", prompt="Task B"),
    ]
    result = curate(rows)
    assert result.receipt["selected_roots"] == 1
    assert result.receipt["rejection_reasons"] == {"duplicate_root": 1, "duplicate_semantic_record": 1}
    assert len(result.audit_rows) == len(rows)


@pytest.mark.parametrize("policy", ["confidence", "loop_gain"])
def test_missing_rank_feature_keeps_common_quota_and_records_deficit(policy):
    rows = [candidate("a"), candidate("b")]
    rows[0]["features"][policy] = None
    baseline = curate(rows, policy="random", budget=30)
    ranked = curate(rows, policy=policy, budget=30)
    assert ranked.receipt["common_pool_sha256"] == baseline.receipt["common_pool_sha256"]
    assert ranked.receipt["family_quota_tokens"] == baseline.receipt["family_quota_tokens"]
    assert ranked.audit_rows[0]["reason"] == f"missing_or_invalid_{policy}"
    assert ranked.receipt["underfill_tokens"] > 0


def test_invalid_probability_is_excluded():
    row = candidate("a")
    row["features"]["confidence"] = 7.0
    result = curate([row], policy="confidence")
    assert result.audit_rows[0]["reason"] == "confidence_out_of_range"
    assert result.selected_rows == []


def test_complete_subset_reaches_budget_that_greedy_ranking_misses():
    # Byte costs are prompt length + 9 delimiter bytes + one answer byte.
    rows = [candidate("a", prompt="a" * 10), candidate("b", prompt="b" * 6), candidate("c", prompt="c" * 4)]
    for row, confidence in zip(rows, (0.99, 0.5, 0.4), strict=True):
        row["features"]["confidence"] = confidence
    result = curate(rows, policy="confidence", budget=30)
    assert set(result.receipt["selected_root_ids"]) == {"b", "c"}
    assert result.receipt["selected_nonpadding_tokens"] == 30
    assert result.receipt["exact_budget_filled"] is True
    assert result.receipt["strata"][0]["solver"] == "exact_subset_sum"


def test_remainder_is_disclosed_without_truncation_or_replay():
    result = curate([candidate("a", prompt="a" * 10)], budget=19)
    assert result.selected_rows == []
    assert result.receipt["underfill_tokens"] == 19
    assert result.receipt["exact_budget_filled"] is False
    assert result.token_manifest["serialization"]["truncated_tokens"] == 0


def test_family_and_length_quotas_are_stable_across_policies():
    rows = [
        candidate("a", prompt="a" * 10, family="arithmetic"),
        candidate("b", prompt="b" * 80, family="arithmetic"),
        candidate("c", prompt="c" * 10, family="pointer"),
        candidate("d", prompt="d" * 80, family="pointer"),
    ]
    receipts = [curate(rows, policy=policy, budget=400).receipt for policy in POLICIES]
    expected = [("arithmetic", "1-64", 100), ("arithmetic", "65-128", 100),
                ("pointer", "1-64", 100), ("pointer", "65-128", 100)]
    for receipt in receipts:
        actual = [(entry["family"], entry["length_bin"], entry["quota_tokens"]) for entry in receipt["strata"]]
        assert actual == expected
    assert len({receipt["common_pool_sha256"] for receipt in receipts}) == 1


def test_quota_deficits_cannot_be_hidden_by_other_families():
    rows = [candidate("a", family="available")]
    result = curate(rows, budget=100, family_weights={"available": 1, "missing": 1})
    absent = next(entry for entry in result.receipt["strata"] if entry["family"] == "missing")
    assert absent["quota_tokens"] == 50
    assert absent["underfill_tokens"] == 50
    assert result.receipt["quota_redistribution"] is False


def test_diversity_prefers_rare_depth_at_same_length():
    rows = [candidate("a", depth=1), candidate("b", depth=1), candidate("c", depth=9)]
    cost = TokenAccountant.byte_proxy().measure(rows[0]).nonpadding_tokens
    result = curate(rows, policy="diversity", budget=cost)
    assert result.receipt["selected_root_ids"] == ["c"]
    assert "no BPD claim" in result.receipt["diversity_interpretation"]


def test_diversity_needs_explicit_depth():
    row = candidate("a")
    del row["depth"]
    result = curate([row], policy="diversity")
    assert result.selected_rows == []
    assert result.audit_rows[0]["reason"] == "missing_or_invalid_depth"


def test_zero_budget_and_empty_pool_are_valid_accounting_results():
    result = curate([], budget=0)
    assert result.receipt["selected_nonpadding_tokens"] == 0
    assert result.receipt["exact_budget_filled"] is True
    assert result.receipt["promotion_authorized"] is False


def test_seeded_selection_is_reproducible_and_input_is_immutable():
    rows = [candidate(str(index)) for index in range(12)]
    before = json.dumps(rows, sort_keys=True)
    first = curate(rows, budget=100, seed=812)
    second = curate(rows, budget=100, seed=812)
    assert first.receipt == second.receipt
    assert first.selected_rows == second.selected_rows
    assert json.dumps(rows, sort_keys=True) == before


def test_write_keeps_failures_and_hashes_exact_outputs(tmp_path):
    result = curate([candidate("a"), candidate("b", answer="wrong")])
    hashes = result.write(tmp_path)
    for filename, expected in hashes.items():
        assert hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest() == expected
    audit = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert len(audit) == 2
    assert audit[1]["candidate"]["answer_text"] == "wrong"
    saved_receipt = json.loads((tmp_path / "selection_receipt.json").read_text())
    assert saved_receipt["training_ready"] is False
    assert saved_receipt["source_rights_review_required"] is True


def test_write_refuses_nonempty_output_and_preserves_receipt_hashes(tmp_path):
    result = curate([candidate("a")])
    hashes = result.write(tmp_path)
    with pytest.raises(ValueError, match="immutable receipt"):
        result.write(tmp_path)
    for filename, expected in hashes.items():
        assert hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("field,value", [("source_rights_review_required", False), ("verified", 1)])
def test_malformed_admission_claims_fail_closed(field, value):
    row = candidate("a")
    row[field] = value
    with pytest.raises(ValueError):
        curate([row])
