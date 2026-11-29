"""Host router custody: strict calibration-only selection and conservative fallback."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.cpu_runner.fg_x5_host import fit_router, paired_fixture_panel, select_route


def rows(speed, *, parity=True, n=6):
    out = []
    for i in range(n):
        for arm, sec, ok in (("ordinary", 1., True),
                             ("compact_adaptive", 1./speed, parity),
                             ("compact_lookup", 1.2, True),
                             ("oracle_9", .01, True)):
            out.append({"root": str(i), "bucket": "short", "arm": arm, "total_s": sec, "parity": ok})
    return out


def test_router_ignores_oracle_and_falls_back():
    route, _ = fit_router(rows(1.2))
    assert select_route(route, 12) == "compact_adaptive"
    assert select_route(route, 100) == "ordinary"
    for panel in (rows(1.02), rows(1.2, parity=False), rows(1.2, n=3)):
        route, _ = fit_router(panel)
        assert select_route(route, 12) == "ordinary"


def test_incomplete_pairs_are_not_eligible():
    panel = rows(1.2)
    panel = [r for r in panel if not (r["root"] == "0" and r["arm"] == "compact_adaptive")]
    route, _ = fit_router(panel)
    assert select_route(route, 12) == "ordinary"


def test_calibration_context_buckets_and_independent_roots():
    panel = paired_fixture_panel()
    assert len({r["root"] for r in panel}) == len(panel)
    cal = {len(r["ids"]) for r in panel if r["split"] == "cal"}
    test = {len(r["ids"]) for r in panel if r["split"] == "test"}
    assert cal == test == {12, 28, 68}
