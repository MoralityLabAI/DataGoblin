import json

import pytest

from datagoblin.cairn_mesh import (
    BudgetLedger,
    CairnProjection,
    DurableCairnProjection,
    Store,
    canonical,
    digest,
    fit,
    fixture_auth,
    make_claim,
    make_revoke,
    nip01_serialize,
    nostr_auth,
    parse_cairn_envelope,
    run,
    schedule,
    sign,
    solve,
    verify,
)
from datagoblin.cairn_mesh_bench import (
    EXTENDED_FAMILIES,
    export_train_only_sft_jsonl,
    extended_schedule,
    fit_ldt_controller,
    fit_linear_controller,
    fit_tabular_controller,
    paired_bootstrap_by_root,
    run_extended_arm,
    solve_extended,
    verify_extended_task,
)
from datagoblin.cairn_mesh_suite import (
    CapabilityGrant,
    DistributedBountyMarket,
    DurableSettlementLedger,
    sign_capability_grant,
)
from datagoblin.hillclimb.curate import curate


def test_authority_reorder_revocation(tmp_path):
    keys = {"a": b"a", "b": b"b"}
    path = tmp_path / "memory.sqlite"
    node = Store(fixture_auth(keys), path)
    root = make_claim("a", "square:3")
    item = digest(root)
    child = make_claim("b", "gcd:6", deps=[item])
    assert node.ingest(sign(child, keys["b"])) == "inactive"
    assert node.ingest(sign(root, keys["b"])) == "denied"
    assert node.ingest(sign(root, keys["a"])) == "admitted"
    assert node.ingest(sign(root, keys["a"])) == "admitted"
    assert node.read(digest(child)) == child
    assert node.ingest(sign(make_claim("a", "square:4", answer=99), keys["a"])) == "invalid_evidence"
    assert node.ingest(sign(make_claim("a", "square:5", visibility="private"), keys["a"])) == "denied"
    node.ingest(sign(make_revoke("b", item), keys["b"]))
    assert node.active(digest(child))
    projection = CairnProjection(node)
    assert projection.remember(digest(child))["name"] == "remember_memory"
    projection.acknowledge(digest(child), "fixture-ref", 1)
    ledger = BudgetLedger(5)
    assert ledger.settle("job1", "gcd:6", node, digest(child), 3)
    assert not ledger.settle("job1", "gcd:6", node, digest(child), 1)
    assert not ledger.settle("job2", "gcd:6", node, digest(child), 3)
    node.ingest(sign(make_revoke("a", item), keys["a"]))
    assert projection.read(digest(child)) is None
    assert projection.forget_requests()[0]["arguments"]["expectedRevision"] == 1
    assert not ledger.settle("job3", "gcd:6", node, digest(child), 1)
    node.close()
    node = Store(fixture_auth(keys), path)
    assert node.ingest(sign(root, keys["a"])) == "inactive"
    assert node.lookup("gcd:6") is None
    node.close()


def test_malformed_and_early_revocation():
    keys = {"a": b"a"}
    node = Store(fixture_auth(keys))
    root = make_claim("a", "mod:19")
    item = digest(root)
    for bad in (None, [], {}, {"body": []}, {"body": {"author": []}}, {"x": "a" * 5000}):
        assert node.ingest(bad) == "denied"
    node.ingest(sign(make_revoke("a", item), keys["a"]))
    assert node.ingest(sign(root, keys["a"])) == "inactive"
    assert node.ingest(sign(make_claim("a", "square:1", deps=["0" * 64] * 9), keys["a"])) == "denied"
    node.close()


def test_nostr_real_signature():
    lib = pytest.importorskip("coincurve")
    import hashlib

    key = lib.PrivateKey.from_int(7)
    pub = key.public_key_xonly.format().hex()
    body = make_claim(pub, "square:9")
    event = {"pubkey": pub, "created_at": 1, "kind": 7777, "tags": [], "content": canonical(body).decode()}
    wire = [0, pub, 1, 7777, [], event["content"]]
    item = hashlib.sha256(json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    event.update(id=item, sig=key.sign_schnorr(bytes.fromhex(item)).hex())
    assert nostr_auth(event) == body
    node = Store(nostr_auth)
    assert node.ingest(event) == "admitted"
    assert node.ingest(dict(event, sig="0" * 128)) == "denied"
    assert node.ingest(dict(event, content="tampered")) == "denied"
    node.close()


def test_campaign_and_custody():
    summary, train = run(7, 256)
    assert summary == run(7, 256)[0]
    assert len(train) == 512 and all(row["split"] == "train" for row in train)
    roots = [{x[1] for x in schedule(7, split, 256)} for split in ("train", "dev", "test")]
    assert not roots[0] & roots[1] and not roots[0] & roots[2] and not roots[1] & roots[2]
    with pytest.raises(ValueError, match="custody"):
        fit([dict(train[0], split="test")])
    for arms in summary["results"].values():
        for row in arms.values():
            assert row["correct"] + row["abstained"] == 256
            assert row["utility"] == 20 * row["correct"] - row["spend"]


def test_extended_oracles_and_bounded_ancestry():
    for family in ("boolean_repair", "shortest_path"):
        for root in range(128):
            task = f"{family}:{root}"
            answer = solve(task)
            assert verify(task, answer)
            assert not verify(task, answer + 1)
    keys = {"a": b"a"}
    node = Store(fixture_auth(keys))
    deps = []
    for x in range(33):
        body = make_claim("a", f"square:{x}", deps=deps)
        result = node.ingest(sign(body, keys["a"]))
        assert result == ("admitted" if x < 32 else "inactive")
        deps = [digest(body)]
    assert node.read(deps[0]) is None
    node.close()


def test_paired_audit():
    rows = []
    run(7, 64, audit=rows)
    assert len(rows) == 640
    for split in ("dev", "test"):
        for index in range(64):
            group = [r for r in rows if r["split"] == split and r["episode"] == index]
            assert len(group) == 5
            assert len({(r["root"], r["node"], r["cap"]) for r in group}) == 1
            assert all(r["spend"] <= r["cap"] for r in group)


def test_nip01_escaping_quotas_and_overload(tmp_path):
    pub = "a" * 64
    wire = nip01_serialize(pub, 1, 7777, [["e", "0" * 64]], "a\bb\fc\n\u4e2d").decode("utf-8")
    assert r"\b" in wire and r"\f" in wire and "\u4e2d" in wire
    with pytest.raises(ValueError, match="surrogate"):
        nip01_serialize(pub, 1, 7777, [], "\ud800")

    keys = {"a": b"a"}
    st = Store(fixture_auth(keys), tmp_path / "quota.sqlite", max_claims=2, max_revocations=1, max_total_bytes=2000)
    c0 = make_claim("a", "square:1")
    c1 = make_claim("a", "square:2")
    c2 = make_claim("a", "square:3")
    assert st.ingest(sign(c0, keys["a"])) == "admitted"
    assert st.ingest(sign(c1, keys["a"])) == "admitted"
    assert st.ingest(sign(c2, keys["a"])) == "overloaded"
    assert st.ingest(sign(c0, keys["a"])) == "admitted"
    # Claim quota saturation does not block author revocation quota
    assert st.ingest(sign(make_revoke("a", digest(c0)), keys["a"])) == "revoked"
    assert st.ingest(sign(make_revoke("a", digest(c1)), keys["a"])) == "overloaded"
    assert st.denial_counts["quota_claims"] == 1
    assert st.denial_counts["quota_revocations"] == 1
    st.close()


def test_durable_cairn_projection_crash_ack_and_authority_gate(tmp_path):
    keys = {"a": b"a"}
    db_path = tmp_path / "durable.sqlite"
    store = Store(fixture_auth(keys), db_path)
    proj = DurableCairnProjection(store)
    root = make_claim("a", "square:8")
    root_id = digest(root)
    assert store.ingest(sign(root, keys["a"])) == "admitted"

    # Parse real Cairn 0.3.11 response envelope
    mid, rev = parse_cairn_envelope(
        {"ok": True, "value": {"memory": {"id": "mem-1", "revision": 1}, "deduplicated": False}}
    )
    assert (mid, rev) == ("mem-1", 1)

    op_id, req = proj.plan_remember(root_id)
    assert req["name"] == "remember_memory"
    proj.mark_in_flight(op_id)
    # Simulate crash after remote commit before local ack -> reconcile idempotently
    reconciled = proj.reconcile_in_flight([{"id": "mem-1", "revision": 1, "content": req["arguments"]["content"]}])
    assert reconciled == [op_id]

    corr_op, corr_req = proj.plan_correct(root_id, f"Verified {root_id}: updated")
    assert corr_req["arguments"]["expectedRevision"] == 1
    proj.acknowledge(corr_op, "mem-1", 2)

    # Revoke in Store -> authority gate refuses immediately, even before Cairn forget executes
    assert store.ingest(sign(make_revoke("a", root_id), keys["a"])) == "revoked"
    assert proj.read(root_id) is None
    forgets = proj.plan_forgets()
    assert len(forgets) == 1 and forgets[0][1]["arguments"] == {"memoryId": "mem-1", "expectedRevision": 2}
    store.close()


def test_bitagent_capability_durable_settlement_and_bounties(tmp_path):
    issuer_keys = {"host": b"host-key"}
    worker_keys = {"w1": b"w1-key", "w2": b"w2-key"}
    store = Store(fixture_auth(worker_keys))
    ledger = DurableSettlementLedger(issuer_keys, str(tmp_path / "ledger.sqlite"))
    ledger.credit_simulated("owner:lab", 100)

    with pytest.raises(PermissionError, match="production_payment_gate_closed"):
        ledger.execute_production_payment("bc1qtest", 10)

    grant = CapabilityGrant(
        grant_id="g1",
        task_id="square:6",
        verifier_id="v1",
        owner_scope="owner:lab",
        allowed_actors=("w1",),
        max_cpu_seconds=5.0,
        max_ram_mb=256,
        max_bytes=4096,
        max_budget=20,
        expires_at=500,
        issuer="host",
    )
    sg = sign_capability_grant(grant, issuer_keys["host"])
    assert not ledger.reserve(sg, job_id="j0", actor="w2", task_id="square:6", verifier_id="v1", amount=10, now=100)[
        "ok"
    ]
    assert ledger.reserve(sg, job_id="j1", actor="w1", task_id="square:6", verifier_id="v1", amount=20, now=100)["ok"]
    c = make_claim("w1", "square:6")
    assert store.ingest(sign(c, worker_keys["w1"])) == "admitted"
    committed = ledger.commit("j1", store, digest(c), verifier_id="v1", now=110, actual_cost=12)
    assert committed["ok"]
    assert not ledger.commit("j1", store, digest(c), verifier_id="v1", now=111)["ok"]
    assert ledger.account_state("owner:lab") == {"balance": 88, "reserved": 0, "available": 88}

    # Stage 08 bounty simulation with fraud & duplicate prevention
    market = DistributedBountyMarket(ledger, "host", issuer_keys["host"])
    assert market.post_bounty(
        bounty_id="b1",
        sponsor_scope="owner:lab",
        task_id="gcd:10",
        verifier_id="v1",
        reward=30,
        allowed_workers=("w1", "w2"),
        expires_at=500,
        now=120,
    )["ok"]
    bad = sign(make_claim("w1", "gcd:10", answer=999), worker_keys["w1"])
    assert not market.submit_and_verify(
        bounty_id="b1", worker="w1", claim_event=bad, store=store, verifier_id="v1", now=121
    )["ok"]
    good = sign(make_claim("w1", "gcd:10"), worker_keys["w1"])
    assert market.submit_and_verify(
        bounty_id="b1", worker="w1", claim_event=good, store=store, verifier_id="v1", now=122
    )["ok"]
    dup = sign(make_claim("w2", "gcd:10"), worker_keys["w2"])
    assert not market.submit_and_verify(
        bounty_id="b1", worker="w2", claim_event=dup, store=store, verifier_id="v1", now=123
    )["ok"]
    assert ledger.account_state("owner:lab")["balance"] == 58
    ledger.close()
    store.close()


def test_extended_research_bench_controllers_and_curation(tmp_path):
    for fam in EXTENDED_FAMILIES:
        for root in range(10):
            task = f"{fam}:{root}"
            ans, _ = solve_extended(task, epoch=3)
            assert verify_extended_task(task, ans, epoch=3)
            assert not verify_extended_task(task, ans + 99999, epoch=3)

    tr_sched = extended_schedule(7, "train", 140)
    dv_sched = extended_schedule(8, "dev", 70)
    _, tr_rows, _ = run_extended_arm(tr_sched, "uncertainty_heuristic", collect_train=True)
    tab = fit_tabular_controller(tr_rows)
    lin = fit_linear_controller(tr_rows)
    ldt = fit_ldt_controller(tr_rows, max_loops=3)

    st_h, _, eps_h = run_extended_arm(dv_sched, "uncertainty_heuristic")
    st_t, _, eps_t = run_extended_arm(dv_sched, "fitted_tabular", tabular=tab)
    st_l, _, eps_l = run_extended_arm(dv_sched, "fitted_linear", linear=lin)
    st_d, _, _ = run_extended_arm(dv_sched, "ldt", ldt=ldt, ldt_max_loops=3)
    for st in (st_h, st_t, st_l, st_d):
        assert st["stale_or_unauthorized_answers"] == 0
    boot = paired_bootstrap_by_root(eps_l, eps_h, n_boot=100)
    assert set(boot) == set(EXTENDED_FAMILIES)
    assert len(eps_t) == 70

    sft_path = tmp_path / "train_sft.jsonl"
    assert export_train_only_sft_jsonl(tr_rows, sft_path) == len(tr_rows)
    manifest = curate([sft_path], tmp_path / "curated", max_per_root=4)
    assert manifest["leakage_roots"] == 0 and manifest["training_ready"] is False


def test_lean_differential_finite_trace():
    """Matches `differential_fixture_verified` in research/cairn_mesh01/MemorySafety.lean."""
    expected = [False, True, True, False, True, True, False, False, True, False, False, False]
    keys = {"10": b"k10", "20": b"k20"}
    st = Store(fixture_auth(keys))
    root = make_claim("10", "square:1")
    root_id = digest(root)
    child = make_claim("20", "square:2", deps=[root_id])
    child_id = digest(child)
    deep = make_claim("20", "square:3", deps=[child_id])
    deep_id = digest(deep)

    def py_active_fuel(fuel, cid):
        if fuel == 0:
            return False
        body = st._body(cid)
        if body is None:
            return False
        if st.db.execute("SELECT 1 FROM revocations WHERE target=? AND author=?", (cid, body["author"])).fetchone():
            return False
        return all(py_active_fuel(fuel - 1, d) for d in body["deps"])

    trace = []
    st.ingest(sign(child, keys["20"]))
    trace.append(st.active(child_id))
    st.ingest(sign(root, keys["10"]))
    trace.append(st.active(child_id))
    st.ingest(sign(make_revoke("20", root_id), keys["20"]))
    trace.append(st.active(child_id))
    st.ingest(sign(deep, keys["20"]))
    trace.append(py_active_fuel(2, deep_id))
    trace.append(py_active_fuel(3, deep_id))
    l0 = BudgetLedger(10)
    trace.append(l0.settle("101", "square:2", st, child_id, 6))
    trace.append(l0.settle("101", "square:2", st, child_id, 1))
    trace.append(l0.settle("102", "square:2", st, child_id, 5))
    trace.append(l0.settle("103", "square:2", st, child_id, 4))
    st.ingest(sign(make_revoke("10", root_id), keys["10"]))
    trace.append(st.active(child_id))
    trace.append(st.active(deep_id))
    trace.append(BudgetLedger(10).settle("104", "square:2", st, child_id, 1))
    assert trace == expected
    st.close()
