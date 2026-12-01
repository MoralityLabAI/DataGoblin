import json

import pytest

from datagoblin.cairn_mesh import (
    BudgetLedger,
    CairnProjection,
    Store,
    canonical,
    digest,
    fit,
    fixture_auth,
    make_claim,
    make_revoke,
    nostr_auth,
    run,
    schedule,
    sign,
    solve,
    verify,
)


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
