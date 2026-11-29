"""Hosted offline regression: protected budget and actual finite mathematics."""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction

import pytest

from datagoblin.fable_master import allocation as a
from datagoblin.fable_master import packets as mp
from datagoblin.fable_master.transport import Ledger
from datagoblin.lab_syn import work
from datagoblin.lab_syn.__main__ import (
    check_packet,
    freeze,
    mock_decision,
    observe,
    prepare,
    qualify,
    revise,
)


def ledger_at(tmp_path):
    evidence=tmp_path/"history.json"
    mp.write(evidence,{"all_prior_usage_reconciled":True,"legacy_runners_stopped":True,
        "historical_committed_micro_usd":100000,"provider_limit_confirmed":True})
    rates={"model":mp.MODEL,"api_version":"offline_fixture","rate_evidence":"fixture only",
        "standard":{"input":5,"output":25,"cache_creation":10,"cache_read":1},
        "batch":{"input":3,"output":12,"cache_creation":6,"cache_read":1}}
    return Ledger.create(tmp_path/"ledger.sqlite",cap=3000000,reserve=100000,
                         historical=100000,evidence=evidence,rates=rates)


def activate(ledger,tmp_path,remaining=2000000):
    evidence=tmp_path/"balance.json"
    mp.write(evidence,{"remaining_promo_micro_usd":remaining,"billing_usage_reconciled":True,
        "provider_limit_confirmed":True,"legacy_runners_stopped":True,"reviewer":"test",
        "verified_at":"fixture"})
    return a.activation(ledger,remaining,evidence,True)


def job(name,campaign,round_index=1):
    prefix="labsyn" if campaign==a.LAB else "fm03"
    native=prefix+f"-r{round_index}-"+mp.digest(name)[:48] if campaign in (a.LAB,a.FRONTIER) else name
    return {"id":name,"campaign":campaign,"native_id":native,"system":"fixture","user":name}


def reserve(ledger,job,cost):
    ledger.reserve(job["id"],"batch",[job],[cost],"/fixture",3000000)


def test_partition_and_no_borrow(tmp_path):
    ledger=ledger_at(tmp_path)
    try:
        with pytest.raises(ValueError,match="activate LAB-SYN"):
            reserve(ledger,job("unprotected",a.FRONTIER),1)
        p=activate(ledger,tmp_path)
        assert p["caps_micro_usd"]=={"mathematics":1000000,"frontier":500000,"dependent":400000}
        assert p["billing_reserve_micro_usd"]==100000
        assert ledger.status()["historical_micro_usd"]==100000
        reserve(ledger,job("frontier",a.FRONTIER),500000)
        with pytest.raises(ValueError,match="protected frontier"):
            reserve(ledger,job("frontier2",a.FRONTIER),1)
        reserve(ledger,job("revision",a.FRONTIER,2),100000)
        reserve(ledger,job("other","DISTILL-EXAMS"),300000)
        with pytest.raises(ValueError,match="protected dependent"):
            reserve(ledger,job("other2","DG-SRS-01"),1)
        protected=ledger.status()["protected_allocation"]
        assert protected["remaining_micro_usd"]["mathematics"]==1000000
        # A second process opening the same ledger sees the same reserve.
        second=Ledger(ledger.path)
        try:
            with pytest.raises(ValueError,match="allocation already frozen"):
                a.activation(second,2000000,tmp_path/"balance.json",True)
            reserve(second,job("math",a.LAB),1000000)
        finally:
            second.close()
        assert ledger.status()["protected_allocation"]["remaining_micro_usd"]=={
            "mathematics":0,"frontier":0,"dependent":0}
        assert ledger.status()["committed_micro_usd"]==2000000
        # Actual metering is authoritative. An overrun triggers a fail-closed policy.
        ledger.settle("frontier",[{"id":"frontier","status":"succeeded","cost_micro_usd":500001,
                                   "message_id":"fixture-msg"}])
        assert ledger.status()["protected_allocation"]["over_allocation"]
        with pytest.raises(ValueError):
            reserve(ledger,job("math2",a.LAB),1)
    finally:
        ledger.close()


def test_supersede_unused_allocation_updates_shared_cap_and_archives_policy(tmp_path):
    ledger = ledger_at(tmp_path)
    observer = Ledger(ledger.path)
    try:
        old = activate(ledger, tmp_path)
        old_sha = old["policy_sha256"]
        evidence = tmp_path / "replacement.json"
        mp.write(evidence, {
            **mp.read(tmp_path / "balance.json"),
            "remaining_promo_micro_usd": 4_000_000,
            "supersedes_policy_sha256": old_sha,
        })
        with pytest.raises(ValueError, match="does not match"):
            a.activation(ledger, 4_000_000, evidence, True, supersede_unused="0" * 64)
        assert observer.status()["cap_micro_usd"] == 3_000_000
        replacement = a.activation(ledger, 4_000_000, evidence, True, supersede_unused=old_sha)
        assert replacement["caps_micro_usd"] == {"mathematics": 2_000_000, "frontier": 1_000_000, "dependent": 800_000}
        assert replacement["supersedes_policy_sha256"] == old_sha
        assert observer.status()["cap_micro_usd"] == 4_100_000
        assert observer.status()["committed_micro_usd"] == 100_000
        archived = observer.db.execute("SELECT value FROM metadata WHERE key=?",
                                       (f"{a.KEY}:superseded:{old_sha}",)).fetchone()[0]
        assert json.loads(archived)["allocation"]["policy_sha256"] == old_sha
        assert json.loads(archived)["config"]["cap"] == 3_000_000
    finally:
        observer.close()
        ledger.close()


def test_supersede_rejects_a_previously_used_bucket_even_when_its_charge_is_zero(tmp_path):
    ledger = ledger_at(tmp_path)
    try:
        old = activate(ledger, tmp_path)
        old_sha = old["policy_sha256"]
        reserve(ledger, job("used", a.LAB), 5)
        ledger.settle("used", [{"id": "used", "status": "succeeded", "cost_micro_usd": 0,
                                "message_id": "fixture-zero"}])
        evidence = tmp_path / "replacement.json"
        mp.write(evidence, {**mp.read(tmp_path / "balance.json"), "supersedes_policy_sha256": old_sha})
        with pytest.raises(ValueError, match="only an unused allocation"):
            a.activation(ledger, 2_000_000, evidence, True, supersede_unused=old_sha)
        assert ledger.status()["protected_allocation"]["policy_sha256"] == old_sha
        assert ledger.status()["cap_micro_usd"] == 3_000_000
    finally:
        ledger.close()


def test_keep_larger_existing_reserve_and_attestation(tmp_path):
    ledger=ledger_at(tmp_path)
    try:
        evidence=tmp_path/"bad.json"
        mp.write(evidence,{"remaining_promo_micro_usd":1000000})
        with pytest.raises(ValueError,match="attestation"):
            a.activation(ledger,1000000,evidence,True)
        p=activate(ledger,tmp_path,1000000)
        assert p["billing_reserve_micro_usd"]==100000
        assert p["caps_micro_usd"]["mathematics"]==500000
        assert sum(p["caps_micro_usd"].values())+p["billing_reserve_micro_usd"]==1000000
    finally:
        ledger.close()


def test_pending_hold_blocks_activation(tmp_path):
    ledger=ledger_at(tmp_path)
    try:
        reserve(ledger,job("pending","DISTILL-EXAMS"),10)
        with pytest.raises(ValueError,match="settle all"):
            activate(ledger,tmp_path)
    finally:
        ledger.close()


@pytest.mark.parametrize("track",work.TRACKS)
def test_exact_bridges(track):
    for i in range(4):
        p=work.build(track,137+i)
        result=work.solve(track,p)
        assert result
        assert all(isinstance(Fraction(v),Fraction) for v in result.values())


def test_complementary_monitors_and_gate():
    p={"weights":[1,1,1,1],"rewards":[[4,0],[4,8],[4,8],[4,0]],"depth_price":0,
       "probes":[[0,0,4,4],[0,4,0,4],[2,2,2,2]],"prices":["1/4","1/4","1"]}
    result=work.monitor(p,True)
    assert result["blind_utility"]==result["greedy_net"]==4
    assert result["optimal_net"]==Fraction(11,2)
    assert result["oracle_utility"]==6
    g=work.gated({"U":["1/2","1/4"],"gates":[["0","1/2"],["1","0"],["-1","1"]],
                  "epsilon":"1/100","k":4,"margin":"1/10"},True)
    assert g["L_0"]==Fraction(3,4) and g["L_1"]==g["L_2"]==Fraction(5,4)


def test_prepare_and_dependent_revision(tmp_path):
    result=prepare(tmp_path/"wave",20261129,work.TRACKS,"medium",24576)
    assert result["requests"]==6 and result["paid_calls"]==0
    plan=mp.verify_plan(mp.read(tmp_path/"wave"/"plan.json"))
    assert all(j["campaign"]==a.LAB for j in plan["jobs"])
    packet=mp.read(tmp_path/"wave"/"public"/"decision_monitor.json")
    check_packet(packet)
    assert "exact_answers" not in packet and "gold" not in packet["work_problem"]
    d=mock_decision(packet)
    f=freeze(tmp_path/"frozen",packet,d,"mock",{"kind":"offline_mock","training_eligible":False})
    assert f["training_eligible"] is False
    obs=observe(tmp_path/"frozen"/"frozen.json",tmp_path/"obs.json")
    assert obs["correct"]==obs["total"]
    assert obs["theorem_status"]=="independent_proof_review_pending"
    result=revise(tmp_path/"frozen"/"frozen.json",tmp_path/"obs.json",tmp_path/"r2","medium",24576)
    assert result["requests"]==1
    p2=mp.read(tmp_path/"r2"/"public"/"decision_monitor.json")
    assert p2["round"]==2 and p2["seed"]!=packet["seed"]
    check_packet(p2)


def test_fm03_initial_wave_balanced():
    from datagoblin.fable_frontier.design import rank_candidates, roster
    chosen=rank_candidates(roster()[0])[:12]
    assert set(Counter(r["family"] for r in chosen).values())=={2}
    assert all(r["split"]=="discovery" for r in chosen)


def test_full_qualification(tmp_path):
    result=qualify(tmp_path/"qualification.json",count=2)
    assert result["cases"]==12 and result["independent_checks_passed"]
