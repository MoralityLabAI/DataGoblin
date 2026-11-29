"""Master runner qualification without live provider access or private inputs."""
from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest

from datagoblin.fable_master import packets as p
from datagoblin.fable_master import transport as t
from datagoblin.fable_master.__main__ import parser, run
from datagoblin.fable_master.bridge import grant_check, job_from_body


def rates():
    return {"model": p.MODEL, "api_version": "fixture", "rate_evidence": "test-only fixture",
            "standard": {"input": 5, "output": 25, "cache_creation": 6.25, "cache_read": 0.5},
            "batch": {"input": 2.5, "output": 12.5, "cache_creation": 3.125, "cache_read": 0.25}}


def ledger_at(tmp_path, cap=1_000_000):
    evidence = tmp_path / "reconciled.json"
    p.write(evidence, {"all_prior_usage_reconciled": True, "legacy_runners_stopped": True,
                       "historical_committed_micro_usd": 100_000, "provider_limit_confirmed": True})
    return t.Ledger.create(tmp_path / "ledger.sqlite", cap=cap, reserve=100_000,
                           historical=100_000, evidence=evidence, rates=rates())


def plan_for(*campaigns):
    bundles = []
    for i, cid in enumerate(campaigns):
        bundles.append(p.make_bundle(cid, [{"custom_id": f"native-{i}", "root_id": f"root-{i}",
                                             "system": "public fixture", "user": f"toy problem {cid}"}],
                                     max_tokens=128))
    return p.make_plan(bundles)


def review(plan):
    return {"plan_sha256": plan["plan_sha256"], "public_inputs_reviewed": True,
            "no_gold_or_sealed": True, "provider_use_authorized": True, "reviewer": "fixture"}


class FakeProvider:
    def __init__(self, *, ambiguous=False, wrong_ids=False, failure=False):
        self.calls = []
        self.jobs = None
        self.ambiguous = ambiguous
        self.wrong_ids = wrong_ids
        self.failure = failure

    def call(self, method, path, body=None):
        self.calls.append((method, path))
        if path.endswith("count_tokens"):
            return 200, b'{"input_tokens":20}'
        if path == "/v1/messages/batches":
            self.jobs = body["requests"]
            if self.ambiguous:
                raise TimeoutError("fixture lost response")
            return 200, b'{"id":"msgbatch_fixture"}'
        if path == "/v1/messages":
            return 200, p.canonical(self.message(0)).encode()
        if path.endswith("/results"):
            rows = []
            for i, job in enumerate(self.jobs):
                cid = "foreign-id" if self.wrong_ids and i == 0 else job["custom_id"]
                result = {"type": "errored", "error": {"type": "fixture"}} if self.failure and i == 0 else {
                    "type": "succeeded", "message": self.message(i)}
                rows.append({"custom_id": cid, "result": result})
            return 200, ("\n".join(p.canonical(r) for r in rows) + "\n").encode()
        return 200, b'{"processing_status":"ended"}'

    @staticmethod
    def message(i):
        return {"id": f"msg_fixture_{i}", "model": p.MODEL, "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 10, "output_tokens_details": {"thinking_tokens": 7}},
                "content": [{"type": "thinking", "thinking": "", "signature": "fixture"},
                            {"type": "text", "text": "public final answer"}]}


def submit(ledger, plan, tmp_path, provider, **kwargs):
    opts = {"archive": tmp_path / "archive", "approved": plan["plan_sha256"], "public_review": review(plan),
            "execute": True, "local_cap": 100_000, "provider": provider}
    opts.update(kwargs)
    return t.submit(ledger, plan, **opts)


def test_catalog_and_plan():
    catalog = p.catalog()
    assert len(catalog["distill_gyms"]) == 25
    assert len(catalog["campaigns"]) >= 19
    assert catalog["unresolved"] == []
    plan = plan_for("DISTILL-EXAMS", "DG-COTP-02", "LSA-WR-01", "PROOF-COMPACT-BENCH")
    assert len(p.verify_plan(plan)["jobs"]) == 4
    plan["jobs"][0]["user"] = "tampered"
    with pytest.raises(ValueError, match="plan hash"):
        p.verify_plan(plan)
    with pytest.raises(ValueError, match="archive/offline"):
        p.make_bundle("GB-BF-02", [{"custom_id": "x", "system": "", "user": "no"}])


def test_native_import_and_cli_plan(tmp_path):
    native = tmp_path / "native.json"
    p.write(native, {"requests": [{"custom_id": "original-id", "root_id": "root-1",
                                   "system": "scientist", "user": "public prompt"}],
                     "custody": "research_only", "training_eligible": False})
    bundle = tmp_path / "bundle.json"
    run(parser().parse_args(["import", "--campaign", "DG-RPG-01", "--input", str(native),
                             "--out", str(bundle)]))
    plan = tmp_path / "plan.json"
    result = run(parser().parse_args(["plan", "--bundles", str(bundle), "--out", str(plan)]))
    assert result["paid_calls"] == 0 and result["requests"] == 1
    assert p.read(plan)["jobs"][0]["native_id"] == "original-id"


def test_batch_and_native_export(tmp_path):
    ledger = ledger_at(tmp_path)
    plan = plan_for("DISTILL-EXAMS", "DG-COTP-02")
    provider = FakeProvider()
    try:
        sent = submit(ledger, plan, tmp_path, provider)
        assert sent["batch_id"] == "msgbatch_fixture"
        assert ledger.status()["held_micro_usd"] > 0
        result = t.collect(ledger, sent["submission"], provider)
        assert result["status"] == "collected" and result["records"] == 2
        assert ledger.status()["reconciled_new_micro_usd"] == 350
        assert ledger.status()["held_micro_usd"] == 0
        assert t.collect(ledger, sent["submission"], provider) == result
        out = tmp_path / "native"
        t.export_native(ledger, sent["submission"], out)
        data = p.read(out / "DISTILL-EXAMS" / "native_results.json")
        assert data["native-0"]["visible_text"] == "public final answer"
        assert data["native-0"]["billed_thinking_tokens"] == 7
        assert data["native-0"]["returned_thinking_chars"] == 0
        assert data["native-0"]["training_eligible"] is False
        raw = gzip.decompress((out / "DISTILL-EXAMS" / "raw_msgbatch_fixture.jsonl.gz").read_bytes())
        assert b'"signature":"fixture"' in raw
    finally:
        ledger.close()


def test_review_and_budget_fail_closed(tmp_path):
    ledger = ledger_at(tmp_path)
    plan = plan_for("DISTILL-EXAMS")
    provider = FakeProvider()
    try:
        with pytest.raises(ValueError, match="approval"):
            submit(ledger, plan, tmp_path, provider, execute=False)
        assert provider.calls == []
        with pytest.raises(ValueError, match="authorization exceeded"):
            submit(ledger, plan, tmp_path, provider, local_cap=1)
        assert provider.calls == [("POST", "/v1/messages/count_tokens")]
        assert ledger.status()["held_micro_usd"] == 0
    finally:
        ledger.close()


def test_ambiguous_reservation_and_duplicate(tmp_path):
    ledger = ledger_at(tmp_path)
    plan = plan_for("DISTILL-EXAMS")
    provider = FakeProvider(ambiguous=True)
    try:
        with pytest.raises(TimeoutError):
            submit(ledger, plan, tmp_path, provider)
        held = ledger.status()["held_micro_usd"]
        assert held > 0
        duplicate = FakeProvider()
        with pytest.raises(sqlite3.IntegrityError):
            submit(ledger, plan, tmp_path, duplicate, archive=tmp_path / "other-archive")
        assert duplicate.calls == [("POST", "/v1/messages/count_tokens")]
        assert ledger.status()["held_micro_usd"] == held
        assert ledger.submission(plan["plan_sha256"])["status"] == "reserved_uncertain"
    finally:
        ledger.close()


def test_missing_results_and_failure_cost(tmp_path):
    ledger = ledger_at(tmp_path)
    plan = plan_for("DG-SRS-01", "DG-LEAN-01")
    provider = FakeProvider(wrong_ids=True)
    try:
        sent = submit(ledger, plan, tmp_path, provider)
        held = ledger.status()["held_micro_usd"]
        with pytest.raises(ValueError, match="result ID mismatch"):
            t.collect(ledger, sent["submission"], provider)
        assert ledger.status()["held_micro_usd"] == held
        raw_path = Path(ledger.submission(sent["submission"])["archive_dir"]) / "provider_results.jsonl.gz"
        assert raw_path.exists()
        # The raw bytes are retained even when the provider identity contract fails.
        assert b"foreign-id" in gzip.decompress(raw_path.read_bytes())
    finally:
        ledger.close()


def test_standard_and_unpriced_batch_failure(tmp_path):
    ledger = ledger_at(tmp_path)
    try:
        plan = plan_for("DISTILL-PROGRAMS")
        out = submit(ledger, plan, tmp_path, FakeProvider(), mode="standard")
        assert out["status"] == "collected"
        assert ledger.status()["reconciled_new_micro_usd"] == 350
        plan2 = plan_for("DG-SRS-01", "DG-LEAN-01")
        provider = FakeProvider(failure=True)
        sent = submit(ledger, plan2, tmp_path, provider)
        # Unique provider message identities across submissions are mandatory.
        result = t.collect(ledger, sent["submission"], provider)
        assert result["status"] == "collected_held"
        assert ledger.status()["held_micro_usd"] > 0
    finally:
        ledger.close()


def test_bridge_grant_and_limits():
    grant = {"campaign": "GOBLINBENCH-RV21", "native_commit": p.campaign("GOBLINBENCH-RV21")["commit"],
             "public_inputs_reviewed": True, "no_gold_or_sealed": True, "provider_use_authorized": True,
             "reviewer": "fixture", "max_calls": 2, "max_new_micro_usd": 20000, "max_output_tokens": 512,
             "max_input_tokens": 2048, "effort": "low"}
    assert grant_check(grant, p.digest(grant), True)["id"] == grant["campaign"]
    b = job_from_body({"messages": [{"role": "user", "content": "public observation"}],
                       "max_tokens": 256}, grant, 0)
    assert b["jobs"][0]["max_tokens"] == 256
    with pytest.raises(ValueError, match="turn output cap"):
        job_from_body({"prompt": "test", "max_tokens": 513}, grant, 0)
