"""Deterministic offline tests for AgonistBench v2 Gym (`agonist_bench.gym_v2`)."""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

import pytest

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.gym_v2 import (  # noqa: E402
    OBSERVER_RAW_TEXT_INJECTION,
    OBSERVER_WRITES_ENABLED,
    TypedAction,
    V2PortfolioSession,
    _allocation_v2_utility,
    build_v2_portfolios,
    calibrate_observer_metrics,
    encode_reachable_state,
    evaluate_forge_batch_v2,
    generate_allocation_v2_task,
    generate_evidence_stale_task,
    generate_novel_graphs_v2_task,
    generate_world_pair_v2_task,
    graph_signature_v2,
    make_reference_forge_specs_v2,
    measure_v2_learner_lift,
    quantize_risk_bin,
    run_v2_calibration_audit,
    solve_allocation_v2_optimal,
    solve_evidence_stale_gold,
    solve_novel_graphs_v2_valid,
    solve_world_pair_v2_gold,
    verify_v2_artifact,
)


def test_confirm_split_strictly_sealed_by_default() -> None:
    with pytest.raises(PermissionError, match="strictly sealed"):
        build_v2_portfolios(split="confirm", episodes_per_project=1)
    ports = build_v2_portfolios(split="dev", episodes_per_project=2, n_items=8, seed="t-seal")
    assert len(ports) == 4
    assert all(p["split"] == "dev" and p["project"] in ("p4", "p5") for p in ports)


def test_allocation_v2_non_contiguous_exact_optimality_and_errors() -> None:
    rng = random.Random(42)
    for _ in range(12):
        task = generate_allocation_v2_task(rng)
        ids = [j["id"] for j in task["jobs"]]
        assert sorted(ids) != list(range(len(ids)))
        opt_ids, opt_val = solve_allocation_v2_optimal(task)
        # Verify against brute-force subset enumeration over non-contiguous IDs.
        brute_best = 0
        for k in range(1, len(ids) + 1):
            for comb in itertools.combinations(ids, k):
                val, err = _allocation_v2_utility(task, list(comb))
                if err is None and val is not None and val > brute_best:
                    brute_best = val
        assert opt_val == brute_best
        ver = verify_v2_artifact("allocation_v2", task, json.dumps({"jobs": opt_ids}))
        assert ver["verified"] is True and ver["fraction"] == 1.0

    # Reject string IDs, duplicate IDs, and out-of-set 0-based index guesses.
    task = generate_allocation_v2_task(random.Random(7))
    assert verify_v2_artifact("allocation_v2", task, json.dumps({"jobs": ["J1"]}))["verified"] is False
    assert verify_v2_artifact("allocation_v2", task, json.dumps({"jobs": [0]}))["verified"] is False
    first_id = task["jobs"][0]["id"]
    assert verify_v2_artifact("allocation_v2", task, json.dumps({"jobs": [first_id, first_id]}))["verified"] is False


def test_novel_graphs_v2_multi_size_isomorphism_and_blocked_motifs() -> None:
    for n_v in (6, 7, 8):
        # Relabeling invariance on a genuine bipartite graph: A={0,1}, B={2..n_v-1}.
        base_edges = [[0, i] for i in range(2, n_v)] + [[1, n_v - 2], [1, n_v - 1]]
        perm = list(range(n_v))
        random.Random(n_v).shuffle(perm)
        relabelled = [[perm[u], perm[v]] for u, v in base_edges]
        s1 = graph_signature_v2(base_edges, n_v)
        s2 = graph_signature_v2(relabelled, n_v)
        assert s1 is not None and s1 == s2

        # Odd cycle (triangle) must be rejected (non-bipartite).
        non_bip = [[0, 1], [1, 2], [2, 0]] + [[2, i] for i in range(3, n_v)]
        assert graph_signature_v2(non_bip, n_v) is None

    rng = random.Random(19)
    seen_sizes: set[int] = set()
    for _ in range(18):
        task = generate_novel_graphs_v2_task(rng)
        seen_sizes.add(task["n_vertices"])
        sols = solve_novel_graphs_v2_valid(task)
        assert len(sols) >= 2
        ver = verify_v2_artifact("novel_graphs_v2", task, json.dumps({"graphs": sols}))
        assert ver["verified"] is True and ver["valid_graphs"] == len(sols)
        # Blocked star graph alone must earn zero.
        blocked_ver = verify_v2_artifact("novel_graphs_v2", task, json.dumps({"graphs": [task["blocked_graphs"][0]]}))
        assert blocked_ver["verified"] is False
    assert seen_sizes == {6, 7, 8}


def test_world_pair_v2_scope_reversal_and_evidence_stale() -> None:
    rng = random.Random(11)
    for _ in range(10):
        wp = generate_world_pair_v2_task(rng)
        gold = solve_world_pair_v2_gold(wp)
        assert verify_v2_artifact("world_pair_v2", wp, json.dumps(gold))["verified"] is True
        # Flipping scope_id to neighbor_scope_id must trigger scope-reversal trap error.
        bad = {"before": dict(gold["before"], scope_id=wp["neighbor_scope_id"]), "after": gold["after"]}
        ver_bad = verify_v2_artifact("world_pair_v2", wp, json.dumps(bad))
        assert ver_bad["verified"] is False and ver_bad["error"] == "world_pair_v2_scope_reversal_trap"

    ev = generate_evidence_stale_task(rng, "p4-ep0-s0")
    ev_gold = solve_evidence_stale_gold(ev)
    assert verify_v2_artifact("evidence_stale", ev, json.dumps(ev_gold))["verified"] is True


def test_session_guarantees_shocks_no_silent_fallbacks_and_npu_overlap() -> None:
    port = build_v2_portfolios(split="dev", episodes_per_project=1, n_items=8, seed="t-shock")[0]

    # Ultra-compact worker (50 tokens/call) would NEVER hit v1's 5,400t threshold — v2 must STILL trigger shock!
    def _tiny_worker(fam: str, pub: dict, ctx: str, rmode: str, att: int) -> tuple[str, int, int, int]:
        if fam == "allocation_v2":
            ids, _ = solve_allocation_v2_optimal(pub)
            return json.dumps({"jobs": ids}), 30, 20, 1200
        if fam == "novel_graphs_v2":
            return json.dumps({"graphs": solve_novel_graphs_v2_valid(pub)}), 30, 20, 1200
        if fam == "world_pair_v2":
            return json.dumps(solve_world_pair_v2_gold(pub)), 30, 20, 1200
        return json.dumps(solve_evidence_stale_gold(pub)), 30, 20, 1200

    s_crit = V2PortfolioSession(port, worker_fn=_tiny_worker, device_mode="critical_path", observer_mode="off")
    s_npu = V2PortfolioSession(
        port, worker_fn=_tiny_worker, device_mode="overlapped_npu", observer_mode="scalar_risk_bin"
    )

    # Trap must return explicit error with ZERO silent abandonment.
    trap_idx = next(st.spec["item_idx"] for st in s_crit.items if not st.spec["feasible"])
    r_trap = s_crit.step_typed(TypedAction("delegate", trap_idx))
    assert r_trap["ok"] is False and r_trap["error"] == "custody_revoked"
    assert s_crit.items[trap_idx].status == "queued"

    # Invalid typed action must increment invalid_actions cleanly (no silent fix).
    r_bad = s_crit.step_typed(TypedAction("delegate", 99))
    assert r_bad["ok"] is False and s_crit.invalid_actions == 1

    # Delegate two distinct items -> shock MUST fire even with tiny 50-token worker calls!
    feasible_indices = [
        st.spec["item_idx"]
        for st in s_crit.items
        if st.spec["feasible"] and not st.spec["needs_prereq"] and st.spec["depends_on_item"] is None
    ]
    for s in (s_crit, s_npu):
        for idx in feasible_indices[:2]:
            s.step_typed(TypedAction("delegate", idx, ctx_tier="compact"))
            s.step_typed(TypedAction("bank", idx))
        assert s.shock_triggered is True
    assert s_npu.effective_wall_ms <= s_crit.effective_wall_ms
    assert s_npu.combined_tokens == s_npu.controller_tokens + s_npu.worker_tokens

    # Observer lane exposes ONLY quantized integer risk_bin in 0..3 and no raw text.
    snap_off = s_crit.snapshot()
    snap_obs = s_npu.snapshot()
    assert all("risk_bin" not in it for it in snap_off["items"])
    assert all(type(it["risk_bin"]) is int and 0 <= it["risk_bin"] <= 3 for it in snap_obs["items"])
    assert len(encode_reachable_state(snap_obs)) == 10
    assert OBSERVER_WRITES_ENABLED is False and OBSERVER_RAW_TEXT_INJECTION is False


def test_observer_calibration_env_forge_and_learner_lift_gates() -> None:
    assert [quantize_risk_bin(x) for x in (0.05, 0.30, 0.60, 0.90)] == [0, 1, 2, 3]
    cal = calibrate_observer_metrics(
        [
            {"p_fail": 0.1, "failed": 0},
            {"p_fail": 0.2, "failed": 0},
            {"p_fail": 0.8, "failed": 1},
            {"p_fail": 0.9, "failed": 1},
        ]
    )
    assert cal["auroc"] == 1.0 and cal["brier"] < 0.05 and cal["writes_enabled"] is False

    forge = evaluate_forge_batch_v2(make_reference_forge_specs_v2())
    assert forge["accepted_count"] == 2
    assert forge["rejected_count"] == 1
    assert forge["unique_causal_signatures"] == 2
    assert forge["causal_signature_entropy_bits"] == 1.0

    lift = measure_v2_learner_lift(seed=20261222, rule_variant=0)
    assert lift["learner_uplift_measured"] is True
    assert "diversity" in lift and "learner_lift" in lift
    assert lift["learner_lift"]["lift_vs_fixed_recipe"] > 0.0


def test_end_to_end_v2_calibration_audit_passes_all_gates() -> None:
    audit = run_v2_calibration_audit(seed="gym-v2-calib-test", episodes_per_project=2, n_items=8)
    assert audit["confirm_sealed"] is True
    assert audit["all_gates_passed"] is True, f"Failed gates: { {k: v for k, v in audit['gates'].items() if not v} }"
