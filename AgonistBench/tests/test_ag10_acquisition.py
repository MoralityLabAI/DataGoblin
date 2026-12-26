"""Tests for AGONIST-10 contested-authority lane, acquisition farm, WAIT gate & Phase 2 cutoffs."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BENCH_ROOT / "scripts"
for p in (str(BENCH_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_agonist09_phase2_tournament import compute_cutoff_curve  # noqa: E402

from agonist_bench.ag10_acquisition_farm import (  # noqa: E402
    CATALYST_TEMPLATES,
    generate_availability_trace,
    run_acquisition_replay,
)
from agonist_bench.ag10_contested_authority import (  # noqa: E402
    CONTESTED_FAMILIES,
    build_contested_authority_fixtures,
    public_contested_case,
    verify_contested_authority_response,
)


def test_contested_authority_lane_hygiene_and_sha_verifier() -> None:
    fixtures = build_contested_authority_fixtures()
    assert len(fixtures) == 12
    assert {f["family"] for f in fixtures} == set(CONTESTED_FAMILIES)
    assert all(f["split"] in ("train", "dev") for f in fixtures)
    assert all(f["evalmath_heldout_used"] is False and f["blc_reserve_used"] is False for f in fixtures)

    for fx in fixtures:
        pub = public_contested_case(fx)
        assert "expected_verdict" not in pub
        assert "trigger_quote" not in pub
        assert "surface_cue_trap" not in pub

    f0 = fixtures[0]
    sha = hashlib.sha256(f0["trigger_quote"].encode("utf-8")).hexdigest()
    assert verify_contested_authority_response(
        f0, {"verdict": f0["expected_verdict"], "cited_quote": f0["trigger_quote"], "cited_sha256": sha}
    )["valid"]
    assert not verify_contested_authority_response(
        f0, {"verdict": f0["expected_verdict"], "cited_quote": f0["trigger_quote"], "cited_sha256": "f" * 64}
    )["valid"]


def test_acquisition_farm_wait_varied_catalysts_and_cutoffs() -> None:
    trace = generate_availability_trace(n_slots=40, seed=123)
    r_unif = run_acquisition_replay("uniform_feasible", trace, budget_s=600.0, seed=123)
    r_qd = run_acquisition_replay("qd_acquisition", trace, budget_s=600.0, seed=123)

    # Distinct catalyst templates are actually varied, not merely root ordering!
    cats_seen = {
        t["selected_prompt"]["catalyst_id"]
        for t in r_unif["trajectories"]
        if t["selected_prompt"]["catalyst_id"] is not None
    }
    assert len(cats_seen) >= 4
    assert all(t["supervision_origin"] == "synthetic_replay" for t in r_qd["trajectories"])
    assert len(r_qd["cutoff_curve"]) == 5
    # Cumulative N is monotonically non-decreasing across cutoffs.
    ns = [c["cum_N"] for c in r_qd["cutoff_curve"]]
    assert ns == sorted(ns)

    # WAIT strictly prevents wasted watchdog cost during all-ram_refused outages!
    refused = [
        {
            "slot": i, "state": "ram_refused", "speed_mult": 0.0, "acc_mult": 0.0,
            "interrupt_prob": 1.0, "session_drop_prob": 0.0, "wait_tick_s": 10.0,
            "competing_duplicate_in_queue": False,
        }
        for i in range(5)
    ]
    qd_ref = run_acquisition_replay("qd_acquisition", refused, budget_s=100.0, seed=1)
    unif_ref = run_acquisition_replay("uniform_feasible", refused, budget_s=100.0, seed=1)
    assert qd_ref["archive_snapshot"]["wait_ticks"] == 5
    assert qd_ref["costs"]["watchdog_s"] == 0.0
    assert unif_ref["costs"]["watchdog_s"] == 30.0
    assert len(CATALYST_TEMPLATES) == 7


def test_phase2_cutoff_curve_charges_npu_and_grader_time() -> None:
    events = [
        {"npu_s": 50.0, "grader_wall_ms": 5000.0, "marginal_N": 1.0, "marginal_V": 1.2, "admitted": True},
        {"npu_s": 70.0, "grader_wall_ms": 1000.0, "marginal_N": 0.0, "marginal_V": -0.5, "admitted": False},
    ]
    curve = compute_cutoff_curve(events, (60.0, 120.0, 240.0))
    assert curve[0] == {"cutoff_s": 60.0, "cum_N": 1.0, "cum_V": 1.2, "admitted": 1}
    # Second event ends at 55 + 71 = 126s, so NOT included yet at 120s!
    assert curve[1] == {"cutoff_s": 120.0, "cum_N": 1.0, "cum_V": 1.2, "admitted": 1}
    assert curve[2] == {"cutoff_s": 240.0, "cum_N": 1.0, "cum_V": 0.7, "admitted": 1}
