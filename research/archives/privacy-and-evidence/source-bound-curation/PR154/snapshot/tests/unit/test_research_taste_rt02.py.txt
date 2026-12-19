"""RT-02 regression fixtures. Synthetic data only; no source payload or paid calls."""
import json

import pytest

from datagoblin.research_taste.rt02 import (
    admission_error, bound_receipt, canonical, checked_proposal, decision_error,
    decision_windows, incremental_roots, passage_keys, proposal_judgment,
    raw_windows, review_revision, sha256,
)


def row(family="expert_idea_judgment", root="air:idea:1"):
    return {
        "episode_id": "fixture", "canonical_root": root, "component_id": "component",
        "assigned_split": "train", "family": family, "parent_lane": "scientific_papers",
        "source_name": "fixture", "source_uri": "https://example.org/source",
        "source_revision": "revision", "content_sha256": "1"*64,
        "identity_json": json.dumps({"original_ids": ["1"]}),
        "authority_json": "{}", "action_json": "{}", "context_json": "{}",
        "objectives_json": "{}", "labels_json": json.dumps({
            "novelty": {"available": True, "value": 7},
            "feasibility": {"available": True, "value": 5},
            "outcome": {"available": True, "value": 9},
        }), "text": "Original fixture text.",
    }


def approved(r):
    return {
        "episode_binding": bound_receipt(r), "approved": True, "steward": "fixture",
        "review_date": "2026-11-29", "rights": True, "attribution": True, "privacy": True,
        "benchmark_custody": True, "reference_coverage": True,
        "component_receipts": [{
            "component_id": "proposal-1", "source_uri": "https://example.org/source",
            "revision_or_timestamp": "rev", "license_or_permission": "fixture",
            "attribution": "fixture", "permitted_for_intended_use": True,
        }],
    }


def proposal(r):
    text = "We will test whether an ablation distinguishes two hypotheses."
    return {
        "canonical_root": r["canonical_root"], "original_id": "1",
        "version": "original_ideation", "text": text, "sha256": sha256(text),
        "source_uri": "https://example.org/proposal", "rights_receipt_id": "proposal-1",
    }


def test_admission_requires_exact_bound_external_receipt():
    r = row()
    a = approved(r)
    assert admission_error(r, None) == "missing_independent_approval"
    assert admission_error(r, a) is None
    assert admission_error(dict(r, text="mutated"), a) == "approval_binding_mismatch"
    assert admission_error(dict(r, labels_json="{}"), a) == "approval_binding_mismatch"
    assert admission_error(dict(r, assigned_split="dev"), a) == "non_train"
    assert admission_error(r, dict(a, rights=False)) == "unresolved_rights"


def test_proposal_join_and_outcome_absence():
    r = row()
    p = proposal(r)
    d = proposal_judgment(r, p)
    assert d["context"] == p["text"]
    assert json.loads(d["target"]) == {"feasibility": 5, "novelty": 7}
    with pytest.raises(ValueError):
        checked_proposal(r, dict(p, version="edited_execution"))
    with pytest.raises(ValueError):
        checked_proposal(r, dict(p, original_id="wrong"))
    with pytest.raises(ValueError):
        checked_proposal(r, dict(p, text="mutated"))
    a = approved(r)
    a["decision_binding"] = sha256(canonical(d))
    assert decision_error(r, d, a) == "unverified_decision_chronology"
    a["decision_chronology"] = True
    assert decision_error(r, d, a) is None
    assert decision_error(r, dict(d, target="future"), a) == "decision_binding_mismatch"
    d2 = dict(d, proposal_receipt_id="unlicensed")
    a["decision_binding"] = sha256(canonical(d2))
    assert decision_error(r, d2, a) == "proposal_rights_not_covered"


def test_review_score_update_excludes_followup_and_final_score():
    r = row("peer_review_revision", "rr:paper:1")
    raw = {"paper_id": "1", "reviewer_id": "R", "initial_score_unified": 3,
           "final_score_unified": 7}
    thread = {"paper_id": "1", "reviewer_id": "R", "messages": [
        {"role": "system", "content": "wrapper"},
        {"role": "user", "content": "wrapper"},
        {"role": "assistant", "content": "Original critique"},
        {"role": "user", "content": "Ablation results"},
        {"role": "assistant", "content": "New score 7"},
        {"role": "user", "content": "Thanks for the 7"},
    ]}
    d = review_revision(r, raw, thread, "Original critique")
    assert "Original critique" in d["context"]
    assert "Ablation results" in d["context"]
    assert "New score" not in d["context"] and "Thanks" not in d["context"]
    assert "7" not in d["context"]
    assert d["target"] == "7"
    with pytest.raises(ValueError):
        review_revision(r, raw, thread, "Later edited critique")
    with pytest.raises(ValueError):
        review_revision(r, dict(raw, reviewer_id="X"), thread, "Original critique")


def test_decision_views_same_target_and_boundaries():
    target = [51, 52, 53]
    views = decision_windows(list(range(4000)), target, [900])
    for cap, (ids, first) in views.items():
        assert len(ids) == cap
        assert ids[first:] == target
        assert ids[first-1] == 900
        assert first == cap-len(target)
    with pytest.raises(ValueError):
        decision_windows([1], list(range(257)), [3])
    with pytest.raises(ValueError):
        decision_windows([], [1], [2])


def test_raw_window_no_repeat_and_shift_accounting():
    data = list(range(4097))
    windows = list(raw_windows(data))
    assert [len(ids) for ids, _ in windows] == [2048, 2048]
    assert sum(len(ids)-first for ids, first in windows) == 4094
    assert windows[0][0] + windows[1][0] == data[:-1]


def test_passage_hash_survives_embedding_in_other_text():
    shared = " ".join("term" + str(i) for i in range(96))
    left = "unrelated introduction\n\n" + shared
    right = "different prefix words " + shared + " ending"
    assert passage_keys(left) & passage_keys(right)
    assert not passage_keys("short paragraph")


def test_incremental_exclusion_by_root_even_if_content_changed():
    a, b = {"canonical_root": "A", "hash": "new"}, {"canonical_root": "B"}
    assert incremental_roots([a, b], {"A": "old"}) == [b]
    with pytest.raises(ValueError):
        incremental_roots([a, a], {})
