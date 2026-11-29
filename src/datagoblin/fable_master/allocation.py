"""Immutable portfolio allocation, enforced inside the existing SQLite reservation.

The operator supplies a verified remaining promotional balance and billing
attestation. No balance estimate, ledger reset, or provider call is made.
All amounts are integer micro-USD. Existing ledger safety reserve is retained.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .packets import canonical, digest, require

KEY = "lab_syn_01_allocation"
BUCKETS = ("mathematics", "frontier", "dependent")
FRONTIER = "FABLE-MASTER-03"
LAB = "LAB-SYN-01"


def bucket(campaign, native_id):
    if campaign == LAB:
        require(re.fullmatch(r"labsyn-r[12]-[0-9a-f]{48}", native_id) is not None, "invalid LAB-SYN request ID")
        return "mathematics"
    if campaign == FRONTIER:
        require(re.fullmatch(r"fm03-r[12]-[0-9a-f]{48}", native_id) is not None, "invalid FM03 request ID")
        return "frontier" if native_id.startswith("fm03-r1-") else "dependent"
    # Other explicitly reviewed master plans may use only the smaller
    # dependent/other-research allocation. They never draw from mathematics.
    return "dependent"


def policy(ledger):
    row = ledger.db.execute("SELECT value FROM metadata WHERE key=?", (KEY,)).fetchone()
    if row is None:
        return None
    result = json.loads(row[0])
    require(result["policy_sha256"] == digest({k:v for k,v in result.items() if k!="policy_sha256"}),
            "allocation digest mismatch")
    return result


def activation(ledger, remaining, evidence, confirmed):
    require(confirmed, "explicit --confirm-allocation required")
    require(type(remaining) is int and remaining > 0, "positive verified remaining promotional balance")
    raw = Path(evidence).read_bytes()
    doc = json.loads(raw)
    require(doc.get("remaining_promo_micro_usd") == remaining
            and doc.get("billing_usage_reconciled") is True
            and doc.get("provider_limit_confirmed") is True
            and doc.get("legacy_runners_stopped") is True
            and isinstance(doc.get("reviewer"), str) and bool(doc["reviewer"].strip())
            and isinstance(doc.get("verified_at"), str) and bool(doc["verified_at"].strip()),
            "operator-reviewed reconciliation and balance attestation required")
    import hashlib

    with ledger.transaction():
        require(policy(ledger) is None, "allocation already frozen")
        status = ledger.status()
        require(not status["over_cap"] and status["held_micro_usd"] == 0,
                "settle all outstanding master reservations before allocation")
        committed = status["committed_micro_usd"]
        gross = min(remaining, ledger.meta["cap"] - committed)
        billing = max(ledger.meta["reserve"], (gross + 19)//20)
        math = (gross + 1)//2
        require(gross >= billing + math, "remaining balance cannot protect half plus existing reserve")
        other = gross - billing - math
        frontier = min(gross//4, other*5//9)
        dependent = other-frontier
        cutoff = ledger.db.execute("SELECT COALESCE(MAX(rowid),0) FROM requests").fetchone()[0]
        result = {"schema":"dg.fable_master01.lab_syn_allocation.v1",
                  "verified_remaining_micro_usd":remaining,
                  "allocated_base_micro_usd":gross,
                  "committed_at_activation_micro_usd":committed,
                  "ledger_cutoff_rowid":cutoff,
                  "billing_reserve_micro_usd":billing,
                  "caps_micro_usd":{"mathematics":math,"frontier":frontier,"dependent":dependent},
                  "new_global_limit_micro_usd":committed+gross-billing,
                  "evidence_sha256":hashlib.sha256(raw).hexdigest(),
                  "training_eligible":False}
        result["policy_sha256"]=digest(result)
        ledger.db.execute("INSERT INTO metadata VALUES(?,?)",(KEY,canonical(result)))
    return report(ledger)


def report(ledger):
    p=policy(ledger)
    if p is None:
        return None
    used=Counter({b:0 for b in BUCKETS})
    for campaign,native_id,cost in ledger.db.execute(
            "SELECT campaign,native_id,COALESCE(actual,reserved) FROM requests WHERE rowid>?",
            (p["ledger_cutoff_rowid"],)):
        used[bucket(campaign,native_id)] += int(cost)
    caps=p["caps_micro_usd"]
    return {**p,"used_micro_usd":dict(used),
            "remaining_micro_usd":{k:max(0,caps[k]-used[k]) for k in BUCKETS},
            "over_allocation":any(used[k]>caps[k] for k in BUCKETS)}


def enforce(ledger,jobs,costs,current_committed):
    """Called only while the master holds BEGIN IMMEDIATE."""
    p=report(ledger)
    if p is None:
        require(not any(j["campaign"] in (LAB,FRONTIER) for j in jobs),
                "activate LAB-SYN math reserve before FM03 or LAB-SYN paid generation")
        return
    require(not p["over_allocation"],"an allocation exceeded its cap; reconcile before any new generation")
    require(current_committed+sum(costs)<=p["new_global_limit_micro_usd"],
            "protected portfolio global cap")
    requested=Counter()
    for j,c in zip(jobs,costs,strict=True):
        requested[bucket(j["campaign"],j["native_id"])]+=c
    for lane,amount in requested.items():
        require(amount<=p["remaining_micro_usd"][lane],f"protected {lane} allocation exhausted")
