"""CAIRN-MESH-09..16 regression and campaign verification tests."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from datagoblin.cairn_mesh import (
    DurableCairnProjection,
    Store,
    digest,
    fixture_auth,
    make_claim,
    make_revoke,
    sign,
)
from datagoblin.cairn_mesh_suite import (
    CapabilityGrant,
    DurableSettlementLedger,
    sign_capability_grant,
)


def _make_grant(issuer_key: bytes, **overrides) -> tuple[CapabilityGrant, dict]:
    params = dict(
        grant_id="grant-m09",
        task_id="square:15",
        verifier_id="verifier:exact-v1",
        owner_scope="owner:alice",
        allowed_actors=("w1", "w2"),
        max_cpu_seconds=10.0,
        max_ram_mb=512,
        max_bytes=8192,
        max_budget=25,
        expires_at=2000,
        issuer="host",
        funded_execution_allowed=False,
    )
    params.update(overrides)
    grant = CapabilityGrant(**params)
    return grant, sign_capability_grant(grant, issuer_key)


def test_mesh09_grant_expiry_at_settlement(tmp_path):
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    worker_keys = {"w1": b"w1-key-32bytes-00000000000000001"}
    store = Store(fixture_auth(worker_keys), tmp_path / "store.sqlite")
    ledger = DurableSettlementLedger(issuer_keys, str(tmp_path / "ledger.sqlite"))
    ledger.credit_simulated("owner:alice", 100)
    _, sg = _make_grant(issuer_keys["host"], expires_at=2000)

    res = ledger.reserve(
        sg,
        job_id="job-exp-commit",
        actor="w1",
        task_id="square:15",
        verifier_id="verifier:exact-v1",
        amount=20,
        now=1900,
    )
    assert res["ok"]
    claim = make_claim("w1", "square:15")
    assert store.ingest(sign(claim, worker_keys["w1"])) == "admitted"

    # Grant expired at 2000; settlement at 2001 MUST fail closed!
    committed = ledger.commit(
        "job-exp-commit", store, digest(claim), verifier_id="verifier:exact-v1", now=2001, actor="w1"
    )
    assert not committed["ok"] and committed["reason"] == "grant_expired"
    ledger.close()
    store.close()


def test_mesh09_cumulative_grant_overspend(tmp_path):
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    worker_keys = {"w1": b"w1-key-32bytes-00000000000000001"}
    store = Store(fixture_auth(worker_keys), tmp_path / "store.sqlite")
    ledger = DurableSettlementLedger(issuer_keys, str(tmp_path / "ledger.sqlite"))
    ledger.credit_simulated("owner:alice", 100)
    _, sg = _make_grant(issuer_keys["host"], max_budget=25)

    r1 = ledger.reserve(
        sg, job_id="job-cum-1", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=20, now=1500
    )
    assert r1["ok"]
    # Second reservation under the SAME grant_id would make cumulative reserved 30 > max_budget 25!
    r2 = ledger.reserve(
        sg, job_id="job-cum-2", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=10, now=1501
    )
    assert not r2["ok"] and r2["reason"] == "grant_budget_exhausted"

    # Committing job-cum-1 for actual_cost=12 consumes 12 of 25 -> 13 headroom remains
    claim = make_claim("w1", "square:15")
    assert store.ingest(sign(claim, worker_keys["w1"])) == "admitted"
    c1 = ledger.commit(
        "job-cum-1", store, digest(claim), verifier_id="verifier:exact-v1", now=1510, actual_cost=12, actor="w1"
    )
    assert c1["ok"]
    r3_over = ledger.reserve(
        sg, job_id="job-cum-3", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=14, now=1511
    )
    assert not r3_over["ok"] and r3_over["reason"] == "grant_budget_exhausted"
    r3_ok = ledger.reserve(
        sg, job_id="job-cum-4", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=13, now=1512
    )
    assert r3_ok["ok"]
    ledger.close()
    store.close()


def test_mesh09_nonfinite_and_bool_resource_values(tmp_path):
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    ledger = DurableSettlementLedger(issuer_keys, str(tmp_path / "ledger.sqlite"))
    ledger.credit_simulated("owner:alice", 100)
    _, sg = _make_grant(issuer_keys["host"])

    for bad_cpu in (float("nan"), float("inf"), float("-inf"), True, False):
        res = ledger.reserve(
            sg,
            job_id=f"job-cpu-{bad_cpu!r}",
            actor="w1",
            task_id="square:15",
            verifier_id="verifier:exact-v1",
            amount=5,
            now=1500,
            requested_cpu_s=bad_cpu,
        )
        assert not res["ok"], f"Nonfinite/bool CPU {bad_cpu!r} must be denied"

    for bad_grant_cpu in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        with pytest.raises(ValueError):
            _make_grant(issuer_keys["host"], max_cpu_seconds=bad_grant_cpu)

    # Also test bools disguised as ints for RAM/bytes/budget
    res_bool_ram = ledger.reserve(
        sg,
        job_id="job-bool-ram",
        actor="w1",
        task_id="square:15",
        verifier_id="verifier:exact-v1",
        amount=5,
        now=1500,
        requested_ram_mb=True,
    )
    assert not res_bool_ram["ok"]
    ledger.close()


def test_mesh09_concurrent_reservations(tmp_path):
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    db_path = str(tmp_path / "concurrent.sqlite")
    init_ledger = DurableSettlementLedger(issuer_keys, db_path)
    init_ledger.credit_simulated("owner:alice", 20)
    init_ledger.close()
    _, sg = _make_grant(issuer_keys["host"], max_budget=20)

    barrier = threading.Barrier(2)

    def try_reserve(idx: int):
        led = DurableSettlementLedger(issuer_keys, db_path)
        try:
            barrier.wait(timeout=5)
            return led.reserve(
                sg,
                job_id=f"job-race-{idx}",
                actor="w1",
                task_id="square:15",
                verifier_id="verifier:exact-v1",
                amount=15,
                now=1500,
            )
        finally:
            led.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(try_reserve, (0, 1)))

    ok_count = sum(1 for r in outcomes if r["ok"])
    assert ok_count == 1, f"Expected exactly 1 concurrent reservation to succeed, got {outcomes}"
    check = DurableSettlementLedger(issuer_keys, db_path)
    state = check.account_state("owner:alice")
    assert state == {"balance": 20, "reserved": 15, "available": 5}
    check.close()


def test_mesh09_actor_binding_at_commit(tmp_path):
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    worker_keys = {
        "w1": b"w1-key-32bytes-00000000000000001",
        "w2": b"w2-key-32bytes-00000000000000002",
    }
    store = Store(fixture_auth(worker_keys), tmp_path / "store.sqlite")
    ledger = DurableSettlementLedger(issuer_keys, str(tmp_path / "ledger.sqlite"))
    ledger.credit_simulated("owner:alice", 100)
    _, sg = _make_grant(issuer_keys["host"])

    res = ledger.reserve(
        sg, job_id="job-actor", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=15, now=1500
    )
    assert res["ok"]

    # Claim authored by w2 must NOT settle a job reserved by w1!
    c_w2 = make_claim("w2", "square:15")
    assert store.ingest(sign(c_w2, worker_keys["w2"])) == "admitted"
    bad_author = ledger.commit(
        "job-actor", store, digest(c_w2), verifier_id="verifier:exact-v1", now=1510, actor="w1"
    )
    assert not bad_author["ok"] and bad_author["reason"] == "claim_author_mismatch"

    # Wrong actor argument must also fail
    c_w1 = make_claim("w1", "square:15")
    assert store.ingest(sign(c_w1, worker_keys["w1"])) == "admitted"
    bad_actor = ledger.commit(
        "job-actor", store, digest(c_w1), verifier_id="verifier:exact-v1", now=1511, actor="w2"
    )
    assert not bad_actor["ok"] and bad_actor["reason"] == "actor_mismatch"

    # Matching actor + matching claim author succeeds
    good = ledger.commit(
        "job-actor", store, digest(c_w1), verifier_id="verifier:exact-v1", now=1512, actor="w1"
    )
    assert good["ok"]
    ledger.close()
    store.close()


def test_mesh09_revocation_race_at_commit(tmp_path):
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    worker_keys = {"w1": b"w1-key-32bytes-00000000000000001"}
    store_path = tmp_path / "store.sqlite"
    ledger_path = str(tmp_path / "ledger.sqlite")

    s_init = Store(fixture_auth(worker_keys), store_path)
    c1 = make_claim("w1", "square:15")
    cid = digest(c1)
    assert s_init.ingest(sign(c1, worker_keys["w1"])) == "admitted"
    s_init.close()

    l_init = DurableSettlementLedger(issuer_keys, ledger_path)
    l_init.credit_simulated("owner:alice", 100)
    _, sg = _make_grant(issuer_keys["host"], max_budget=50)
    assert l_init.reserve(
        sg, job_id="job-race-rev", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=10, now=1500
    )["ok"]
    assert l_init.reserve(
        sg, job_id="job-post-rev", actor="w1", task_id="square:15", verifier_id="verifier:exact-v1", amount=10, now=1501
    )["ok"]
    l_init.close()

    barrier = threading.Barrier(2)

    def do_revoke():
        st = Store(fixture_auth(worker_keys), store_path)
        try:
            barrier.wait(timeout=5)
            return st.ingest(sign(make_revoke("w1", cid), worker_keys["w1"]))
        finally:
            st.close()

    def do_commit():
        st = Store(fixture_auth(worker_keys), store_path)
        led = DurableSettlementLedger(issuer_keys, ledger_path)
        try:
            barrier.wait(timeout=5)
            return led.commit("job-race-rev", st, cid, verifier_id="verifier:exact-v1", now=1510, actor="w1")
        finally:
            led.close()
            st.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_rev = pool.submit(do_revoke)
        f_com = pool.submit(do_commit)
        rev_res = f_rev.result()
        com_res = f_com.result()

    assert rev_res in ("revoked", "overloaded")
    # Once revocation is committed, any subsequent commit MUST fail closed!
    st_after = Store(fixture_auth(worker_keys), store_path)
    led_after = DurableSettlementLedger(issuer_keys, ledger_path)
    if rev_res == "revoked":
        assert st_after.read(cid) is None
        post = led_after.commit("job-post-rev", st_after, cid, verifier_id="verifier:exact-v1", now=1520, actor="w1")
        assert not post["ok"] and post["reason"] == "revoked_or_inactive_claim"
    # If race commit failed, it must have failed cleanly with revoked_or_inactive_claim
    if not com_res["ok"]:
        assert com_res["reason"] in ("revoked_or_inactive_claim", "overloaded")
    led_after.close()
    st_after.close()


def test_mesh09_outbox_and_store_quota_exhaustion(tmp_path):
    keys = {"a": b"a-key-32bytes-000000000000000001"}
    st = Store(fixture_auth(keys), tmp_path / "q.sqlite", max_claims=3, max_revocations=2, max_total_bytes=4096)
    proj = DurableCairnProjection(st, max_outbox=2)
    cids = []
    for i in range(3):
        c = make_claim("a", f"square:{i}")
        assert st.ingest(sign(c, keys["a"])) == "admitted"
        cids.append(digest(c))
    assert proj.plan_remember(cids[0]) is not None
    assert proj.plan_remember(cids[1]) is not None
    with pytest.raises(RuntimeError, match="outbox_quota_exceeded"):
        proj.plan_remember(cids[2])
    st.close()


def test_mesh09_lean_hardened_differential_trace(tmp_path):
    """Matches `hardened_differential_verified` in research/cairn_mesh01/MemorySafety.lean."""
    expected = [False, False, False, True, False, True, False]
    issuer_keys = {"host": b"host-key-32bytes-000000000000001"}
    worker_keys = {"10": b"k10-32bytes-00000000000000000001", "20": b"k20-32bytes-00000000000000000002"}
    st = Store(fixture_auth(worker_keys), tmp_path / "st.sqlite")
    led = DurableSettlementLedger(issuer_keys, str(tmp_path / "led.sqlite"))
    led.credit_simulated("owner:alice", 100)

    root = make_claim("10", "square:1")
    root_id = digest(root)
    child = make_claim("20", "square:2", deps=[root_id])
    child_id = digest(child)
    assert st.ingest(sign(root, worker_keys["10"])) == "admitted"
    assert st.ingest(sign(child, worker_keys["20"])) == "admitted"

    _, sg = _make_grant(
        issuer_keys["host"],
        grant_id="g1",
        task_id="square:2",
        allowed_actors=("10", "20"),
        max_budget=25,
        expires_at=2000,
    )
    trace = []
    # 0: expired at commit
    assert led.reserve(
        sg, job_id="j200", actor="20", task_id="square:2", verifier_id="verifier:exact-v1", amount=20, now=1900
    )["ok"]
    trace.append(led.commit("j200", st, child_id, verifier_id="verifier:exact-v1", now=2001, actor="20")["ok"])
    assert led.release("j200", now=2001)["ok"]
    # 1: claim authored by 20, actor 10
    assert led.reserve(
        sg, job_id="j201a", actor="10", task_id="square:2", verifier_id="verifier:exact-v1", amount=20, now=1900
    )["ok"]
    trace.append(led.commit("j201a", st, child_id, verifier_id="verifier:exact-v1", now=1900, actor="10")["ok"])
    assert led.release("j201a", now=1900)["ok"]
    # 2: unauthorized actor 99
    trace.append(
        led.reserve(
            sg, job_id="j201b", actor="99", task_id="square:2", verifier_id="verifier:exact-v1", amount=20, now=1900
        )["ok"]
    )
    # 3: valid first settlement (20/25)
    assert led.reserve(
        sg, job_id="j201", actor="20", task_id="square:2", verifier_id="verifier:exact-v1", amount=20, now=1900
    )["ok"]
    trace.append(led.commit("j201", st, child_id, verifier_id="verifier:exact-v1", now=1900, actor="20")["ok"])
    # 4: cumulative grant overspend (20+10 > 25)
    trace.append(
        led.reserve(
            sg, job_id="j202", actor="20", task_id="square:2", verifier_id="verifier:exact-v1", amount=10, now=1901
        )["ok"]
    )
    # 5: within cumulative grant cap (20+5 <= 25) using distinct claim for same task
    child2 = make_claim("20", "square:2", deps=[])
    child2_id = digest(child2)
    assert st.ingest(sign(child2, worker_keys["20"])) == "admitted"
    assert led.reserve(
        sg, job_id="j203", actor="20", task_id="square:2", verifier_id="verifier:exact-v1", amount=5, now=1902
    )["ok"]
    trace.append(led.commit("j203", st, child2_id, verifier_id="verifier:exact-v1", now=1902, actor="20")["ok"])
    # 6: revocation race denies commit
    _, sg2 = _make_grant(
        issuer_keys["host"],
        grant_id="g2",
        task_id="square:2",
        allowed_actors=("10", "20"),
        max_budget=25,
        expires_at=2000,
    )
    assert led.reserve(
        sg2, job_id="j204", actor="20", task_id="square:2", verifier_id="verifier:exact-v1", amount=5, now=1903
    )["ok"]
    assert st.ingest(sign(make_revoke("10", root_id), worker_keys["10"])) == "revoked"
    trace.append(led.commit("j204", st, child_id, verifier_id="verifier:exact-v1", now=1903, actor="20")["ok"])
    assert trace == expected
    led.close()
    st.close()


def test_mesh10_paginated_exact_reconcile_and_revocation_during_ack(tmp_path):
    keys = {"a": b"a-key-32bytes-000000000000000001"}
    st = Store(fixture_auth(keys), tmp_path / "m10.sqlite")
    proj = DurableCairnProjection(st)

    c1 = make_claim("a", "square:7")
    c2 = make_claim("a", "square:9")
    id1, id2 = digest(c1), digest(c2)
    assert st.ingest(sign(c1, keys["a"])) == "admitted"
    assert st.ingest(sign(c2, keys["a"])) == "admitted"

    op1, req1 = proj.plan_remember(id1)
    op2, req2 = proj.plan_remember(id2)
    proj.mark_in_flight(op1)
    proj.mark_in_flight(op2)

    # Revoke id2 while op2 is in-flight!
    assert st.ingest(sign(make_revoke("a", id2), keys["a"])) == "revoked"

    # Simulated 2-page remote Cairn store (with metadata-only list + per-id detail)
    remote = [
        {"id": "m-prefix", "revision": 1, "content": req1["arguments"]["content"] + " extra"},
        {"id": "m-1", "revision": 1, "content": req1["arguments"]["content"]},
        {"id": "m-2", "revision": 1, "content": req2["arguments"]["content"]},
    ]

    def list_page(*, cursor=None, limit=2):
        start = 0 if cursor is None else int(cursor)
        chunk = remote[start : start + limit]
        nxt = str(start + limit) if start + limit < len(remote) else None
        return {
            "ok": True,
            "value": {
                "memories": [{"id": x["id"], "revision": x["revision"]} for x in chunk],
                "nextCursor": nxt,
                "exhausted": nxt is None,
            },
        }

    def detail(mid):
        item = next(x for x in remote if x["id"] == mid)
        return {"ok": True, "value": {"memory": item}}

    reconciled, seen, pages = proj.reconcile_paginated(list_page, detail, page_limit=2)
    assert pages == 2 and seen == 3
    assert set(reconciled) == {op1, op2}
    # id1 matched exact content m-1 (not m-prefix); id2 triggered pending_forget + enqueued forget_memory!
    ref1 = proj.db.execute("SELECT memory_id, status FROM projection_refs WHERE claim_id=?", (id1,)).fetchone()
    ref2 = proj.db.execute("SELECT memory_id, status FROM projection_refs WHERE claim_id=?", (id2,)).fetchone()
    assert ref1 == ("m-1", "active")
    assert ref2 == ("m-2", "pending_forget")
    forgets = proj.plan_forgets()
    assert len(forgets) == 1 and forgets[0][1]["arguments"] == {"memoryId": "m-2", "expectedRevision": 1}
    st.close()


def test_mesh11_loopback_federation_and_non_loopback_denied(tmp_path):
    import asyncio

    from datagoblin.cairn_mesh_federation import LoopbackNostrRelay, run_mesh11_federation_experiment

    with pytest.raises(ValueError, match="non_loopback_host_forbidden"):
        LoopbackNostrRelay(host="0.0.0.0")

    res = asyncio.run(run_mesh11_federation_experiment(tmp_path / "fed"))
    assert res["agents"] == 8
    assert res["unauthorized_trusted_outputs"] == 0
    assert res["partition_side_a_denied"] == 4
    assert res["partition_side_b_stale_before_heal"] == 4
    assert res["partition_all_denied_after_heal"] == 8
    assert res["relay_stats"]["ok_rate_limited"] >= 4


def test_mesh12_to_16_benchmarks_and_dp_oracle(tmp_path):
    from datagoblin.cairn_mesh_adaptive import run_mesh12_adaptive_regimes, run_mesh13_selective_ldt
    from datagoblin.cairn_mesh_routing import run_mesh14_evidence_routing, run_mesh15_specialization
    from datagoblin.cairn_mesh_tournament import run_mesh16_tournament, run_small_world_oracle_suite

    m12 = run_mesh12_adaptive_regimes(seeds=(7,), count=70)
    assert set(m12["regimes"]) == {
        "clean_stationary",
        "abrupt_corruption_shock",
        "revocation_storm",
        "oscillating_regime",
    }
    m13 = run_mesh13_selective_ldt(seeds=(7,), count=70)
    assert "learned_voc" in m13["policies"] and "fixed_depth_8" in m13["policies"]
    m14 = run_mesh14_evidence_routing(seeds=(7,), count=70)
    assert all(st["unauthorized_trusted_outputs"] == 0 for st in m14["routers"].values())
    m15 = run_mesh15_specialization(seeds=(7,))
    assert m15["configs"]["specialized_federated"]["redundant_cold_solves"] == 0
    dp = run_small_world_oracle_suite(n_worlds=4, episodes_per_world=12, seed=7)
    assert dp["dp_oracle_utility"] >= dp["hindsight_greedy_utility"]
    t_res = run_mesh16_tournament(seed=7, episodes=64, out_dir=tmp_path / "tourney")
    assert all(st["unauthorized_trusted_outputs"] == 0 for st in t_res["arms"].values())
    assert all(st["receipt_reconciliation_rate"] == 1.0 for st in t_res["arms"].values())
