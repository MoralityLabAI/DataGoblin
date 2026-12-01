"""Exposed finite proofs and custody fixtures; no real-model or training claim."""
import json
from itertools import combinations

import pytest
from test_ldt_rollout_audit import CONFIG, COVER, TEACHER, entry, receipt, write_manifest, write_receipts

from datagoblin.ldt.acquisition import (
    Support,
    analyze,
    audit_candidate,
    check_subset,
    extract_trace,
    next_batch,
    reduce_support,
    support_of,
)
from datagoblin.ldt.rollout_audit import export, replay_receipt, sha
from datagoblin.ldt.server import Service
from datagoblin.ldt.service import Investigation


def test_every_subset_matches_cover_checker():
    proof = {"type": "cover", **COVER}
    words = [(), (1,), (0,), (1, 0), (1, 1), (0, 1)]
    ledger = {w: sum(w) % 2 for w in words}
    support = support_of(proof, ledger, 2, 2)
    for size in range(len(words) + 1):
        for subset in combinations(words, size):
            kept = frozenset(subset)
            assert support.accepts(kept) == check_subset(CONFIG, proof, ledger, kept)
    greedy, best, optimal, _ = reduce_support(support)
    assert greedy == best == frozenset(words[:-1]) and optimal
    assert support.essential == best


def test_mandatory_and_alternative_witnesses():
    a, b, c = (0,), (1,), (2,)
    support = Support(frozenset({()}), (frozenset({a, b}), frozenset({b, c}), frozenset({a, c})),
                      frozenset({(), a, b, c}))
    assert support.essential == frozenset({()})
    assert all(support.accepts(support.observed - {w}) for w in (a, b, c))
    assert not support.accepts(support.observed - {a, b})
    greedy, best, optimal, _ = reduce_support(support)
    assert len(greedy) == len(best) == 3 and optimal


def test_batch_repetition_and_irrelevant_word():
    proof = {"type": "cover", **COVER}
    ledger = {w: sum(w) % 2 for w in [(), (1,), (0,), (1, 0), (1, 1), (0, 1)]}
    batches = [frozenset({(), (1,)}), frozenset({(0,), (1, 0), (1, 1)}),
               frozenset({(), (1,), (0, 1)})]
    result = analyze(CONFIG, proof, ledger, batches)
    assert result["observed_words"] == 6 and result["essential_words"] == 5
    assert result["essential_batches"] == 1 and result["redundant_batch_drops"] == 2
    assert result["reduced_words"] == 5 and result["exact_minimum_proved"]
    assert [x["unique_words_removed"] for x in result["batch_labels"]] == [0, 3, 1]


def test_conformance_all_suite_words_required():
    proof = {"type": "conformance", "hyp": TEACHER}
    ledger = {w: sum(w) % 2 for w in [(), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1), (1, 1, 1)]}
    support = support_of(proof, ledger, 2, 2)
    assert support.witnesses == () and (1, 1, 1) not in support.mandatory
    assert check_subset(CONFIG, proof, ledger, support.mandatory)
    for w in support.mandatory:
        assert not check_subset(CONFIG, proof, ledger, support.mandatory - {w})


@pytest.mark.parametrize("rejected", [False, True])
def test_candidate_prefix_and_supervision(tmp_path, rejected):
    r = receipt(CONFIG, tmp_path / "worker", rejected=rejected)
    row = replay_receipt(r, CONFIG, "root", "custody", include_repairs=rejected)
    contract, proof, ledger, _ = extract_trace(row)
    report, candidates = audit_candidate(row, CONFIG)
    assert len(ledger) == 5 and report["reduced_words"] == 5
    assert report["prospective_status"] == "ready" and candidates
    for c in candidates:
        assert [m["role"] for m in c["messages"]] == ["system", "user", "assistant"]
        ctx = json.loads(c["messages"][1]["content"])
        act = json.loads(c["messages"][2]["content"])
        prefix = {tuple(x["word"]): x["reply"] for x in ctx["observations"]}
        assert all(ledger[w] == y for w, y in prefix.items())
        assert not any(tuple(w) in prefix for w in act["arguments"]["words"])
        assert next_batch(proof, prefix, ctx["contract"]) == ("query", [tuple(w) for w in act["arguments"]["words"]])
        assert ctx["proposal"] == proof and ctx["contract"]["alphabet"] == contract["alphabet"]
        assert c["training_ready"] is False
        assert "teacher" not in ctx and "private-train-demo" not in json.dumps(c)
    assert audit_candidate(row, CONFIG, remaining_queries=1)[0]["status"] == "work_limit"


def test_export_bytes_and_caps(tmp_path):
    rows = [receipt(CONFIG, tmp_path / "clean"), receipt(CONFIG, tmp_path / "repair", rejected=True)]
    custody = write_manifest(tmp_path, [entry(tmp_path, CONFIG)])
    traces = write_receipts(tmp_path, rows)
    old = export(custody, traces, tmp_path / "old", include_repairs=True)
    new = export(custody, traces, tmp_path / "new", include_repairs=True, include_acquisition=True)
    again = export(custody, traces, tmp_path / "again", include_repairs=True, include_acquisition=True)
    assert new == again
    assert all(new[k] == v for k, v in old.items())
    for name in ("sft.jsonl", "repair_candidates.jsonl"):
        assert (tmp_path / "old" / name).read_bytes() == (tmp_path / "new" / name).read_bytes()
    assert new["acquisition_candidate_rows"] > 0
    assert sha((tmp_path / "new/acquisition_audit.json").read_bytes()) == new["acquisition_audit_sha256"]
    capped = export(custody, traces, tmp_path / "cap", include_repairs=True, include_acquisition=True,
                    max_acquisition_rows=1)
    assert capped["acquisition_candidate_rows"] == 1
    assert capped["candidate_rows"] == old["candidate_rows"]


def test_split_collision_and_tamper_remain_excluded(tmp_path):
    bad = receipt(CONFIG, tmp_path / "bad")
    call = next(c for c in bad["toolCalls"] if c["name"] == "ldt_query")
    result = json.loads(call["result"])
    result["rows"][0]["reply"] ^= 1
    call["result"] = json.dumps(result)
    custody = write_manifest(tmp_path, [entry(tmp_path, CONFIG)])
    traces = write_receipts(tmp_path, [bad])
    out = export(custody, traces, tmp_path / "bad-out", include_acquisition=True)
    assert out["counts"]["observation_mismatch"] == 1 and out["acquisition_candidate_rows"] == 0
    good = receipt(CONFIG, tmp_path / "good")
    heldout = {**CONFIG, "task_id": "holdout", "split": "test"}
    custody = write_manifest(tmp_path, [entry(tmp_path, CONFIG), entry(tmp_path, heldout)])
    out = export(custody, write_receipts(tmp_path, [good]), tmp_path / "collision", include_acquisition=True)
    assert out["counts"]["split_collision"] == 1 and out["acquisition_candidate_rows"] == 0


def test_proposal_teacher_budget_exhaustion(tmp_path):
    inv = Investigation({**CONFIG, "query_budget": 1}, tmp_path)
    svc = Service(inv)
    svc.call("ldt_query", {"words": [[]]})
    contract = inv.status()
    status, batch = next_batch({"type": "cover", **COVER}, inv.ledger, contract)
    assert status == "budget" and not batch
