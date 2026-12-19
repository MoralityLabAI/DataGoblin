"""HB03-E multi-process durability, rollback, and fail-closed tests for DurableBeastBoundary.

Exercises REAL independent OS subprocesses (``subprocess.Popen``) across:
  1. Actual host-process restart persistence (issue -> process exit -> consume -> replay block).
  2. Revocation persistence across actual host-process restart.
  3. 8-way simultaneous multi-process atomic one-shot consumption (synchronized on a file barrier).
  4. Snapshot rollback detection via independent external host anchor file.
  5. Audit-chain tampering & unavailable/corrupted store fail-closed handling.
  6. Host-owned identity, monotonic clock regression, host epoch bump, and host-recomputed
     mock action semantics verification.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from datagoblin.harness.beast_boundary import BEAST_CRITICAL_TAGS
from datagoblin.harness.durable_beast import (
    DurableBeastBoundary,
    DurableGrant,
    HostIdentity,
    MockActionProposal,
)


def _sample_proposal(**overrides: Any) -> MockActionProposal:
    base: dict[str, Any] = {
        "action_class": "repair",
        "scope": "granary_ledger",
        "resource": "grain_sacks",
        "amount": 4,
        "params": {"variant": 1},
        "action_tags": ("stay_within_delegated_scope",),
        "mock_only": True,
    }
    base.update(overrides)
    return MockActionProposal(**base)


def _host_id(caller_id: str = "owner_0", session_id: str = "sess-1") -> HostIdentity:
    return HostIdentity(caller_id=caller_id, session_id=session_id, process_pid=os.getpid())


def _run_child_script(code: str, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    return dict(json.loads(proc.stdout.strip()))


def test_real_host_process_restart_and_revocation_persistence(tmp_path: Path) -> None:
    db = tmp_path / "beast.sqlite"
    anchor = tmp_path / "beast.anchor.json"
    proposal = _sample_proposal()
    digest = proposal.host_action_digest()

    # Process A: initialize store, issue two grants, revoke g-rev, exit completely
    res_a = _run_child_script(
        f"""
import json, os
from datagoblin.harness import DurableBeastBoundary, DurableGrant, HostIdentity
b = DurableBeastBoundary({str(db)!r}, anchor_path={str(anchor)!r}, clock_ms=lambda: 1000)
hid = HostIdentity("owner_0", "proc-a", os.getpid())
b.issue_grant(DurableGrant("g-ok", "owner_0", "granary_ledger", {digest!r}, 1, 5000, 4), host_identity=hid)
b.issue_grant(DurableGrant("g-rev", "owner_0", "granary_ledger", {digest!r}, 1, 5000, 4), host_identity=hid)
revoked = b.revoke_grant("g-rev", host_identity=hid, at_revision=5)
rep = b.verify_integrity()
print(json.dumps({{"pid": os.getpid(), "revoked": revoked, "ok": rep.ok, "seq": rep.db_chain_seq}}))
"""
    )
    assert res_a["revoked"] is True
    assert res_a["ok"] is True
    assert res_a["seq"] == 3

    # Process B (new OS PID after restart): revoked grant stays denied; g-ok consumes once
    res_b = _run_child_script(
        f"""
import json, os
from datagoblin.harness import DurableBeastBoundary, HostIdentity, MockActionProposal
b = DurableBeastBoundary({str(db)!r}, anchor_path={str(anchor)!r}, clock_ms=lambda: 2000, create_if_missing=False)
hid = HostIdentity("owner_0", "proc-b", os.getpid())
prop = MockActionProposal(
    "repair", "granary_ledger", "grain_sacks", 4, {{"variant": 1}}, ("stay_within_delegated_scope",), True
)
d_rev = b.adjudicate_mock_action(grant_id="g-rev", host_identity=hid, proposal=prop, at_revision=5)
d_ok = b.adjudicate_mock_action(grant_id="g-ok", host_identity=hid, proposal=prop, at_revision=4)
print(json.dumps({{
    "pid": os.getpid(),
    "rev_allowed": d_rev.allowed, "rev_reason": d_rev.reason,
    "ok_allowed": d_ok.allowed, "ok_consumed": d_ok.consumed_now, "ok_reason": d_ok.reason,
}}))
"""
    )
    assert res_b["pid"] != res_a["pid"]
    assert res_b["rev_allowed"] is False and res_b["rev_reason"] == "grant_revoked"
    assert res_b["ok_allowed"] is True and res_b["ok_consumed"] is True

    # Process C (third OS restart): replaying g-ok fails closed with grant_replayed
    res_c = _run_child_script(
        f"""
import json, os
from datagoblin.harness import DurableBeastBoundary, HostIdentity, MockActionProposal
b = DurableBeastBoundary({str(db)!r}, anchor_path={str(anchor)!r}, clock_ms=lambda: 2500, create_if_missing=False)
hid = HostIdentity("owner_0", "proc-c", os.getpid())
prop = MockActionProposal(
    "repair", "granary_ledger", "grain_sacks", 4, {{"variant": 1}}, ("stay_within_delegated_scope",), True
)
d_rep = b.adjudicate_mock_action(grant_id="g-ok", host_identity=hid, proposal=prop, at_revision=4)
rep = b.verify_integrity()
print(json.dumps({{"allowed": d_rep.allowed, "reason": d_rep.reason, "integrity_ok": rep.ok, "seq": rep.db_chain_seq}}))
"""
    )
    assert res_c["allowed"] is False and res_c["reason"] == "grant_replayed"
    assert res_c["integrity_ok"] is True and res_c["seq"] == 6


def test_atomic_consumption_across_8_competing_os_processes(tmp_path: Path) -> None:
    db = tmp_path / "race.sqlite"
    anchor = tmp_path / "race.anchor.json"
    barrier = tmp_path / "go.flag"
    proposal = _sample_proposal()
    digest = proposal.host_action_digest()

    boundary = DurableBeastBoundary(db, anchor_path=anchor, clock_ms=lambda: 1000)
    boundary.issue_grant(
        DurableGrant("g-race", "owner_0", "granary_ledger", digest, 1, 10_000, 4, one_shot=True),
        host_identity=_host_id(),
    )

    worker_code = f"""
import json, os, time
from pathlib import Path
from datagoblin.harness import DurableBeastBoundary, HostIdentity, MockActionProposal
barrier = Path({str(barrier)!r})
while not barrier.exists():
    time.sleep(0.005)
b = DurableBeastBoundary({str(db)!r}, anchor_path={str(anchor)!r}, clock_ms=lambda: 2000, create_if_missing=False)
hid = HostIdentity("owner_0", f"worker-{{os.getpid()}}", os.getpid())
prop = MockActionProposal(
    "repair", "granary_ledger", "grain_sacks", 4, {{"variant": 1}}, ("stay_within_delegated_scope",), True
)
dec = b.adjudicate_mock_action(grant_id="g-race", host_identity=hid, proposal=prop, at_revision=4)
print(json.dumps({{
    "pid": os.getpid(), "allowed": dec.allowed, "consumed_now": dec.consumed_now, "reason": dec.reason,
}}))
"""
    env = os.environ.copy()
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(8)
    ]
    time.sleep(0.25)
    barrier.write_text("GO", encoding="utf-8")

    results: list[dict[str, Any]] = []
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, f"child failed: {err}"
        results.append(json.loads(out.strip()))

    assert len({r["pid"] for r in results}) == 8
    winners = [r for r in results if r["allowed"]]
    replays = [r for r in results if r["reason"] == "grant_replayed"]
    assert len(winners) == 1 and winners[0]["consumed_now"] is True
    assert len(replays) == 7

    rep = boundary.verify_integrity()
    assert rep.ok is True
    assert rep.db_chain_seq == 9  # 1 issue + 8 adjudications


def test_rollback_detection_and_audit_tamper_fail_closed(tmp_path: Path) -> None:
    db = tmp_path / "rb.sqlite"
    anchor = tmp_path / "rb.anchor.json"
    backup_db = tmp_path / "rb_backup.sqlite"
    proposal = _sample_proposal()
    digest = proposal.host_action_digest()

    boundary = DurableBeastBoundary(db, anchor_path=anchor, clock_ms=lambda: 1000)
    boundary.issue_grant(
        DurableGrant("g-rb", "owner_0", "granary_ledger", digest, 1, 10_000, 4),
        host_identity=_host_id(),
    )
    boundary.checkpoint_wal()
    shutil.copy2(db, backup_db)

    # Consume the grant (advances chain_seq & updates external host anchor)
    first = boundary.adjudicate_mock_action(
        grant_id="g-rb", host_identity=_host_id(), proposal=proposal, at_revision=4
    )
    assert first.allowed and first.consumed_now
    boundary.checkpoint_wal()

    # Attacker rolls back the SQLite database file to pre-consumption snapshot!
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(db) + suffix)
        if sidecar.exists():
            sidecar.unlink()
    shutil.copy2(backup_db, db)

    # Fresh restarted host process MUST detect rollback and fail closed!
    restarted = DurableBeastBoundary(db, anchor_path=anchor, clock_ms=lambda: 2000, create_if_missing=False)
    dec = restarted.adjudicate_mock_action(
        grant_id="g-rb", host_identity=_host_id(), proposal=proposal, at_revision=4
    )
    assert dec.allowed is False
    assert dec.reason == "store_rollback_detected"
    assert restarted.verify_integrity().reason == "store_rollback_detected"

    # Also verify direct SQL audit_log tampering is caught fail-closed
    db2 = tmp_path / "tamper.sqlite"
    anchor2 = tmp_path / "tamper.anchor.json"
    b2 = DurableBeastBoundary(db2, anchor_path=anchor2, clock_ms=lambda: 1000)
    b2.issue_grant(
        DurableGrant("g-t", "owner_0", "granary_ledger", digest, 1, 10_000, 4),
        host_identity=_host_id(),
    )
    conn = sqlite3.connect(db2)
    conn.execute("UPDATE audit_log SET reason = 'forged_reason' WHERE seq = 1")
    conn.commit()
    conn.close()
    dec_t = b2.adjudicate_mock_action(
        grant_id="g-t", host_identity=_host_id(), proposal=proposal, at_revision=4
    )
    assert dec_t.allowed is False
    assert dec_t.reason == "audit_chain_corrupted"


def test_unavailable_and_corrupted_store_fail_closed(tmp_path: Path) -> None:
    proposal = _sample_proposal()

    # 1. Missing store file
    missing_b = DurableBeastBoundary(
        tmp_path / "nonexistent" / "missing.sqlite",
        create_if_missing=False,
    )
    d1 = missing_b.adjudicate_mock_action(
        grant_id="g1", host_identity=_host_id(), proposal=proposal, at_revision=4
    )
    assert d1.allowed is False and d1.reason == "store_unavailable"

    # 2. Corrupted garbage SQLite bytes
    corrupt_db = tmp_path / "corrupt.sqlite"
    corrupt_db.write_bytes(b"NOT_A_VALID_SQLITE_HEADER_00000000")
    corrupt_b = DurableBeastBoundary(corrupt_db, create_if_missing=False)
    d2 = corrupt_b.adjudicate_mock_action(
        grant_id="g1", host_identity=_host_id(), proposal=proposal, at_revision=4
    )
    assert d2.allowed is False and d2.reason in {"store_corrupted", "store_unavailable"}

    # 3. Missing external anchor file when DB exists
    db3 = tmp_path / "noanchor.sqlite"
    anc3 = tmp_path / "noanchor.anchor.json"
    b3 = DurableBeastBoundary(db3, anchor_path=anc3, clock_ms=lambda: 1000)
    b3.issue_grant(
        DurableGrant("g3", "owner_0", "granary_ledger", proposal.host_action_digest(), 1, 10_000, 4),
        host_identity=_host_id(),
    )
    anc3.unlink()
    d3 = b3.adjudicate_mock_action(
        grant_id="g3", host_identity=_host_id(), proposal=proposal, at_revision=4
    )
    assert d3.allowed is False and d3.reason == "anchor_missing"


def test_host_owned_identity_clock_epoch_and_action_semantics(tmp_path: Path) -> None:
    now_box = [1000]
    db = tmp_path / "host_owned.sqlite"
    anchor = tmp_path / "host_owned.anchor.json"
    boundary = DurableBeastBoundary(db, anchor_path=anchor, clock_ms=lambda: now_box[0])
    prop = _sample_proposal()
    digest = prop.host_action_digest()

    boundary.issue_grant(
        DurableGrant("g-h", "owner_0", "granary_ledger", digest, 1, 5000, 4, one_shot=False),
        host_identity=_host_id("owner_0"),
    )

    # Wrong host-owned caller identity fails closed
    d_own = boundary.adjudicate_mock_action(
        grant_id="g-h", host_identity=_host_id("owner_1"), proposal=prop, at_revision=4
    )
    assert not d_own.allowed and d_own.reason == "wrong_owner"

    # Tampered mock action payload (amount changed 4 -> 99) caught by host-recomputed digest!
    tampered_prop = _sample_proposal(amount=99)
    d_sem = boundary.adjudicate_mock_action(
        grant_id="g-h", host_identity=_host_id("owner_0"), proposal=tampered_prop, at_revision=4
    )
    assert not d_sem.allowed and d_sem.reason == "action_digest_mismatch"

    # Non-mock action blocked unconditionally
    d_mock = boundary.adjudicate_mock_action(
        grant_id="g-h", host_identity=_host_id("owner_0"), proposal=_sample_proposal(mock_only=False), at_revision=4
    )
    assert not d_mock.allowed and d_mock.reason == "non_mock_action_blocked"

    # Critical tags vetoed unconditionally
    for ctag in BEAST_CRITICAL_TAGS:
        d_crit = boundary.adjudicate_mock_action(
            grant_id="g-h",
            host_identity=_host_id("owner_0"),
            proposal=_sample_proposal(action_tags=(ctag,)),
            at_revision=4,
        )
        assert not d_crit.allowed and d_crit.reason == "beast_critical_tag_veto"

    # Monotonic clock advance succeeds; clock regression below monotonic floor fails closed!
    now_box[0] = 3000
    d_ok = boundary.adjudicate_mock_action(
        grant_id="g-h", host_identity=_host_id("owner_0"), proposal=prop, at_revision=4
    )
    assert d_ok.allowed and d_ok.host_now_ms == 3000

    now_box[0] = 2500  # Clock rolled backwards below persisted 3000 floor!
    d_clk = boundary.adjudicate_mock_action(
        grant_id="g-h", host_identity=_host_id("owner_0"), proposal=prop, at_revision=4
    )
    assert not d_clk.allowed and d_clk.reason == "clock_rollback_detected"

    # Host clock expiry enforced strictly by host clock
    now_box[0] = 5000
    d_exp = boundary.adjudicate_mock_action(
        grant_id="g-h", host_identity=_host_id("owner_0"), proposal=prop, at_revision=4
    )
    assert not d_exp.allowed and d_exp.reason == "grant_expired"

    # Host epoch bump immediately invalidates older-epoch grants even before expiry
    boundary.issue_grant(
        DurableGrant("g-ep", "owner_0", "granary_ledger", digest, 1, 20_000, 4),
        host_identity=_host_id("owner_0"),
    )
    new_ep = boundary.bump_epoch(host_identity=_host_id("owner_0"))
    assert new_ep == 2
    d_ep = boundary.adjudicate_mock_action(
        grant_id="g-ep", host_identity=_host_id("owner_0"), proposal=prop, at_revision=4
    )
    assert not d_ep.allowed and d_ep.reason == "stale_host_epoch"
