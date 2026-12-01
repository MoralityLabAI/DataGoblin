from datagoblin.cairn_mesh import Node, claim, run, sign


def test_authority_and_evidence():
    keys = {"a": b"a", "b": b"b"}
    n = Node(keys)
    root = claim("a", 3, keys["a"])
    assert n.ingest(root) == "admitted"
    assert n.ingest(root) == "admitted"
    assert n.ingest(claim("a", 3, keys["b"])) == "denied"
    assert n.ingest(claim("a", 4, keys["a"], answer=99)) == "invalid_evidence"
    assert n.ingest(claim("a", 5, keys["a"], visibility="private")) == "denied"
    child = claim("b", 6, keys["b"], deps=[root["id"]])
    assert n.ingest(child) == "admitted"
    revoke = lambda a: sign({"kind":"revoke", "author":a, "target":root["id"], "visibility":"public"}, keys[a])
    n.ingest(revoke("b"))
    assert n.active(child["id"])
    n.ingest(revoke("a"))
    assert not n.active(child["id"])
    assert n.lookup(6) is None
    assert n.ingest(root) == "inactive"
    fresh = Node(keys)
    fresh.ingest(revoke("a"))
    assert fresh.ingest(root) == "inactive"
    assert fresh.ingest(child) == "missing_dependency"


def test_paired_schedule():
    results = run()
    assert all(a["correct"] == 256 for a in results.values())
    assert results["mesh"]["oracle_calls"] < results["local"]["oracle_calls"] < results["cold"]["oracle_calls"]
    assert results == run()
