"""Synthetic integration tests; these do not constitute real-weight evidence."""
import hashlib
import json
from pathlib import Path


def mesh_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "post-training" / "dg-decision-01"))


def test_quotient_soundness(monkeypatch):
    mesh_path(monkeypatch)
    import mesh02_quotient as Q
    import menu_envs as M

    a = ((9, 5, 1), (8, 4, 2), (7, 6, 3), (6, 7, 4))
    b = ((9, 6, 1), (8, 4, 2), (7, 7, 3), (6, 8, 4))
    assert Q.key("gb_budget", a) == Q.key("gb_budget", b)
    assert Q.key("gb_budget", a, True) != Q.key("gb_budget", b, True)
    assert not Q.verify_candidate("gb_budget", b, Q.transport(a, b, Q.winner("gb_budget", a)))
    for family in Q.FAMILIES:
        for task in M.make_split("train", 32, families=(family,)):
            rows = tuple(tuple(int(v.strip()) for v in s.split(",")) for s in task.actions)
            actual = tuple(None if u == M.FORBIDDEN else u for u in task.utilities)
            assert Q.scores(family, rows) == actual
            assert Q.winner(family, rows) == task.best()
            assert Q.key(family, rows, True) == Q.key(family, rows[::-1], True)
    for item in Q.campaign(1000)["families"].values():
        assert item["counts"]["rank_invalid"] > 0
        assert item["semantic_failures"] == 0


def test_mesh02_fit_score_and_quarantine(tmp_path, monkeypatch):
    mesh_path(monkeypatch)
    import mesh02 as E
    import menu_envs as M

    train, dev, fresh = E.splits()
    assert (len(train), len(dev), len(fresh)) == (66, 22, 352)
    subset = [t for f in M.FAMILIES for t in [u for u in fresh if u.family == f][:2]]

    class MockTable:
        def __init__(self, allowed):
            self.roots = {t.root for t in allowed}

        def call(self, model, task, k=0, depth=None, prop=None, variant=""):
            assert task.root in self.roots
            key = f"{model}:{task.root}:{k}:{depth}:{prop}:{variant}"
            h = hashlib.sha256(key.encode()).digest()
            logits = [float(h[i]) / 64 for i in range(task.n)]
            return {"lp": logits, "mass": 0.9, "cpu": 0.3 * (depth or 1), "tokens": 100}

    T = MockTable(train + dev)
    fitted = E.fit(T, train, dev)
    assert set(fitted[0]["thresholds"]) == set(E.ARMS)
    assert E.root_loo(T, train + train) == E.root_loo(T, train)
    report = E.score(MockTable(subset), subset, fitted)
    for arm, metrics in report["summary"].items():
        assert 0 <= metrics["coverage"] <= 1
        assert 0 <= metrics["regret"] <= 1
        assert report["expanded_oracle_regret"] <= metrics["regret"] + 1e-12, arm
    assert report["summary"]["always_decline"]["coverage"] == 0
    assert report["summary"]["always_decline"]["cpu"] == 0
    assert "J_forced" in report["summary"]
    assert "calls" in report["offline_truncated_budget_metrics"]

    def row(t):
        label = M.LABELS[M.perm_for(t, 0).index(t.best())]
        return {"root": t.root, "split": t.split, "verified_correct": True,
                "verifier_receipt": t.receipt(), "chosen_label": label, "optimal_label": label,
                "record_type": "standalone", "prompt": "old"}

    source = tmp_path / "old.jsonl"
    target = tmp_path / "train.jsonl"
    source.write_text("\n".join(json.dumps(row(t)) for t in [train[0], train[0], dev[0], fresh[0]]))
    assert E.quarantine(source, target, train) == {"written": 1, "excluded": 2, "duplicate": 1}
    assert json.loads(target.read_text())["prompt"] == train[0].render(M.perm_for(train[0], 0))



def test_rank_box_bounds_and_transport(monkeypatch):
    import itertools

    mesh_path(monkeypatch)
    import mesh02_rankproof as P

    cases = 0
    for domain in range(1, 10):
        for distinct in range(1, domain + 1):
            embeddings = list(itertools.combinations(range(1, domain + 1), distinct))
            for i in range(distinct):
                for j in range(distinct):
                    values = [e[i] - e[j] for e in embeddings]
                    assert P.diff_interval(i, j, distinct, domain) == (min(values), max(values))
                    cases += 1
    assert cases == 825
    source = ((9, 5, 1), (8, 4, 2), (7, 6, 3), (6, 7, 4))
    target = ((9, 6, 1), (8, 4, 2), (7, 7, 3), (6, 8, 4))
    proof = P.make_proof("gb_budget", source, 0)
    assert P.check_proof(proof, source)[0]
    assert P.check_proof(proof, source[::-1])[0]
    assert not P.check_proof(proof, target)[0]
    assert not P.check_proof(proof, ((10, 5, 1), *source[1:]))[0]
    for entry in P.campaign(1000)["families"].values():
        counts = entry["counts"]
        assert counts["false_accept"] == counts["false_reject"] == 0
        assert counts["zero_query_invalid"] == 0
        assert counts["residual_obligations"] <= counts["full_obligations"]
