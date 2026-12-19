"""Pure bridge checks. The native workflows provide separate real-kernel receipts."""
import itertools
from pathlib import Path


def mesh_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "post-training" / "dg-decision-01"))


def test_lean_menu_provenance(monkeypatch):
    mesh_path(monkeypatch)
    import mesh04_lean as L

    assert set(L.MENUS) == set(L.SPLITS)
    assert len(L.MENUS) == 7
    assert set(L.SPLITS.values()) == {"train", "dev", "confirm"}
    for ctx, goal, options in L.MENUS.values():
        assert len(options) == len(set(options)) == 4
        for term in options:
            source = L.proof_source(ctx, goal, term)
            assert source.startswith("import MathCan.RankBoxCertificate\n")
            assert f"exact ({term})" in source
            assert "sorry" not in source and "#print axioms mesh04_candidate" in source


def test_partial_certificate_all_box_corners(monkeypatch):
    mesh_path(monkeypatch)
    import mesh04_storyworld as S

    vectors = [(4, 1, 3), (2, 2, 0), (1, 4, 3), (3, 2, 2)]
    lo, hi = [1, 1, 1], [3, 4, 3]
    source, _ = S.solve(vectors, [2, 2, 2])
    residual, work = S.compile_certificate(vectors, source, lo, hi)
    assert work == 3 * (len(vectors) - 1) * len(lo)
    for weights in itertools.product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
        _, truth = S.solve(vectors, weights)
        d, value, calls, _ = S.guarded_solve(vectors, weights, source, residual)
        assert value == truth == S.score(vectors[d], weights)
        assert 1 <= calls <= len(vectors)


def test_action_menu_never_self_targets(monkeypatch):
    mesh_path(monkeypatch)
    import mesh04_storyworld as S

    options = S.action_menu("A", ["A", "B", "C"])
    assert len(options) == 7
    assert options[0] == {"type": "wait"}
    assert all(a.get("target") != "A" for a in options)
