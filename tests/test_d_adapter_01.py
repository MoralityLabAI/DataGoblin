"""Unit & Dry-Run Tests for D-ADAPTER-01 (Hosted-CI Safe: Pure NumPy tests always run; Torch tests guarded)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from research.d_adapter_01 import FROZEN_ARENA_ADAPTERS, HELDOUT_FAMILIES, build_combination_roster
from research.d_adapter_01.arena_registry import DAdapterRegistry, verify_d_adapter_item
from research.d_adapter_01.intertwiner import (
    compute_ordinary_adapter_similarity,
    evaluate_intertwiner_heldout_jvp,
    fit_equal_rank_cca,
    fit_equal_rank_pca,
    fit_intertwiner_d,
    fit_shuffled_intertwiner_controls,
    intertwiner_objective_and_grad,
)
from research.d_adapter_01.scoring_and_gate import (
    kendall_tau_b,
    paired_bootstrap_spearman_contrast,
    score_predictions_against_arena,
    spearman_rho,
    topk_combination_regret,
    verify_pre_arena_commitment,
)


def test_registry_custody_disjoint_and_verifiers() -> None:
    reg = DAdapterRegistry.build(
        calib_traces_per_role=2,
        calib_eval_per_role=2,
        heldout_per_family=4,
        check_nancloud02_disjoint=True,
    )
    assert reg.custody_audit["cross_split_root_overlaps"] == 0
    assert reg.custody_audit["cross_split_fingerprint_overlaps"] == 0
    assert reg.custody_audit["nancloud02_root_overlaps"] == 0
    assert reg.custody_audit["nancloud02_fingerprint_overlaps"] == 0
    assert reg.custody_audit["sealed_reads"] == 0
    assert set(reg.custody_audit["heldout_by_family"]) == set(HELDOUT_FAMILIES)

    # Every gold response passes its exact native verifier and corrupt JSON fails
    for it in reg.heldout_arena:
        ok = verify_d_adapter_item(it, it.gold_response)
        assert ok.passed and ok.parse_ok
        bad = verify_d_adapter_item(it, "not json")
        assert not bad.passed and not bad.parse_ok

    roster = build_combination_roster()
    assert len(roster["calib_pairs"]) == 12
    assert len(roster["fresh_combinations"]) == 45
    assert len(roster["all_arena_combinations"]) == 51
    calib_ids = {c["combo_id"] for c in roster["calib_pairs"]}
    fresh_ids = {c["combo_id"] for c in roster["fresh_combinations"]}
    assert calib_ids.isdisjoint(fresh_ids)


def test_intertwiner_gradient_conjugation_recovery_and_noncollapse() -> None:
    rng = np.random.default_rng(7)
    k = 6
    n_traces = 10
    # Known well-conditioned ground-truth intertwiner D_* in [0.6, 1.6]
    u, _, vt = np.linalg.svd(rng.standard_normal((k, k)))
    s_true = np.linspace(1.4, 0.7, k)
    s_true = s_true / np.sqrt(np.mean(s_true**2))
    D_true = (u * s_true[None, :]) @ vt
    if np.trace(D_true) < 0:
        D_true = -D_true
    D_inv = np.linalg.inv(D_true)

    J1 = rng.standard_normal((n_traces, k, k))
    J2 = np.einsum("ij,njl,lk->nik", D_true, J1, D_inv)

    # 1. Analytical gradient vs finite difference check (< 1e-5)
    D_probe = np.eye(k) + 0.15 * rng.standard_normal((k, k))
    loss0, grad_an = intertwiner_objective_and_grad(D_probe, J1, J2, lambda_nc=0.05, lambda_cond=0.25)
    assert np.isfinite(loss0)
    eps = 1e-6
    grad_fd = np.zeros_like(D_probe)
    for i in range(k):
        for j in range(k):
            Dp, Dm = D_probe.copy(), D_probe.copy()
            Dp[i, j] += eps
            Dm[i, j] -= eps
            lp, _ = intertwiner_objective_and_grad(Dp, J1, J2, lambda_nc=0.05, lambda_cond=0.25)
            lm, _ = intertwiner_objective_and_grad(Dm, J1, J2, lambda_nc=0.05, lambda_cond=0.25)
            grad_fd[i, j] = (lp - lm) / (2.0 * eps)
    rel_g_err = np.linalg.norm(grad_an - grad_fd) / (np.linalg.norm(grad_fd) + 1e-12)
    assert rel_g_err < 1e-5

    # 2. Intertwiner recovery on exact conjugate traces (lambda_nc small -> near-exact recovery)
    fit = fit_intertwiner_d(J1, J2, lambda_nc=0.005, steps=220, lr=0.08)
    assert fit["noncollapse_certified"] and fit["conditioning_certified"]
    assert fit["sigma_min"] >= 0.5 - 1e-5
    assert fit["cond_number"] <= 4.0 + 1e-4
    assert fit["rel_commutativity_err"] < 0.05

    # Held-out fresh trace conjugation fidelity must beat shuffled controls
    J1_ho = rng.standard_normal((5, k, k))
    J2_ho = np.einsum("ij,njl,lk->nik", D_true, J1_ho, D_inv)
    ev_d = evaluate_intertwiner_heldout_jvp(fit["D"], J1_ho, J2_ho)
    shuf = fit_shuffled_intertwiner_controls(J1, J2, seed=42)
    ev_sh = evaluate_intertwiner_heldout_jvp(shuf["shuffled_trace_d"]["D"], J1_ho, J2_ho)
    assert ev_d["heldout_tangent_cosine"] > 0.98
    assert ev_d["heldout_rel_comm_err"] < ev_sh["heldout_rel_comm_err"]

    # 3. Hard noncollapse on degenerate zero / rank-1 Jacobians
    J_zero = np.zeros((4, k, k))
    fit_z = fit_intertwiner_d(J_zero, J_zero, steps=30)
    assert fit_z["noncollapse_certified"] and fit_z["conditioning_certified"]
    assert fit_z["sigma_min"] >= 0.5 - 1e-5


def test_baselines_scoring_regret_and_fail_closed_gate() -> None:
    rng = np.random.default_rng(11)
    n, d, k = 16, 24, 6
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    H0 = rng.standard_normal((n, d))
    H1 = H0 + 0.3 * rng.standard_normal((n, d))
    H2 = H1 + 0.05 * rng.standard_normal((n, d))
    cca = fit_equal_rank_cca(H1, H2, Q)
    pca = fit_equal_rank_pca(H1, H2, H0, Q)
    assert 0.8 <= cca["mean_cca_corr"] <= 1.0
    assert 0.5 <= pca["grassmann_cos"] <= 1.0

    # Ordinary factored LoRA similarity exactness vs explicit matrix expansion
    st_a = {
        "L0.q_proj.p0.A": rng.standard_normal((4, 16)),
        "L0.q_proj.p0.B": rng.standard_normal((16, 4)),
        "L0.q_proj.p1.A": rng.standard_normal((4, 16)),
        "L0.q_proj.p1.B": rng.standard_normal((16, 4)),
    }
    st_b = {kk: vv + 0.2 * rng.standard_normal(vv.shape) for kk, vv in st_a.items()}
    sim = compute_ordinary_adapter_similarity(st_a, st_b, scaling=2.0)
    dw_a0 = 2.0 * (st_a["L0.q_proj.p0.B"] @ st_a["L0.q_proj.p0.A"])
    dw_b0 = 2.0 * (st_b["L0.q_proj.p0.B"] @ st_b["L0.q_proj.p0.A"])
    exact_cos0 = float(np.sum(dw_a0 * dw_b0) / (np.linalg.norm(dw_a0) * np.linalg.norm(dw_b0)))
    assert abs(sim["dw_cos_p0"] - exact_cos0) < 1e-5

    # Spearman / Kendall / Top-k regret sanity
    truth = np.array([0.1, 0.2, 0.4, 0.7, 0.9, 1.0])
    perfect = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    reversed_p = perfect[::-1]
    assert abs(spearman_rho(perfect, truth) - 1.0) < 1e-6
    assert abs(kendall_tau_b(perfect, truth) - 1.0) < 1e-6
    reg_ok = topk_combination_regret(perfect, truth)
    reg_bad = topk_combination_regret(reversed_p, truth)
    assert reg_ok["top1"]["best_in_topk_regret"] == 0.0
    assert reg_bad["top3"]["mean_topk_regret"] > 0.3
    ct = paired_bootstrap_spearman_contrast(perfect, reversed_p, truth, n_boot=200)
    assert ct["diff_a_minus_b"] > 1.5

    # Fail-closed promotion gate test: if CCA beats D on fresh combos, gate MUST DENY promotion!
    all_fresh = build_combination_roster()["fresh_combinations"]
    roster = (
        [c for c in all_fresh if c["mode"] == "blend"][:4]
        + [c for c in all_fresh if c["mode"] == "cross_pass"][:4]
    )
    dummy_pre = {
        "schema": "d_adapter01.pre_arena_predictions.v1",
        "frozen_utc": "2027-01-01T00:00:00+00:00",
        "single_predictions": {},
        "combination_predictions": {},
    }
    from research.d_adapter_01 import METHODS_ALL

    for m in METHODS_ALL:
        dummy_pre["single_predictions"][m] = {
            "global": {
                a: {
                    "zeroshot_structural_score": 0.1,
                    "prior_plus_structural_pass": 0.1,
                    "prior_plus_structural_nll": 0.1,
                }
                for a in FROZEN_ARENA_ADAPTERS
            },
            "by_family": {
                f: {
                    a: {
                        "zeroshot_structural_score": 0.1,
                        "prior_plus_structural_pass": 0.1,
                        "prior_plus_structural_nll": 0.1,
                    }
                    for a in FROZEN_ARENA_ADAPTERS
                }
                for f in HELDOUT_FAMILIES
            },
        }
        # Give equal_rank_cca perfect ranking and intertwiner_d anti-correlated ranking
        dummy_pre["combination_predictions"][m] = {}
        for i, c in enumerate(roster):
            val = float(i) if m == "equal_rank_cca" else float(-i)
            dummy_pre["combination_predictions"][m][c["combo_id"]] = {
                "zeroshot_compat_score": val,
                "zeroshot_pred_pass": val,
                "zeroshot_pred_nll": val,
                "calibrated_pred_synergy_pass": val,
                "calibrated_pred_synergy_nll": val,
                "calibrated_pred_pass": val,
                "calibrated_pred_nll": val,
            }
    import hashlib
    import json

    dummy_pre["commitment_sha256"] = hashlib.sha256(
        json.dumps(dummy_pre, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert verify_pre_arena_commitment(dummy_pre)

    dummy_arena = {
        "arena_started_utc": "2027-01-01T01:00:00+00:00",
        "base": {"verified_pass_rate": 0.2, "per_family_pass_rate": {f: 0.2 for f in HELDOUT_FAMILIES}},
        "singles": {
            a: {
                "verified_pass_rate": 0.3,
                "gold_nll_gain": 0.1,
                "per_family_pass_rate": {f: 0.3 for f in HELDOUT_FAMILIES},
                "per_family_nll_gain": {f: 0.1 for f in HELDOUT_FAMILIES},
            }
            for a in FROZEN_ARENA_ADAPTERS
        },
        "combinations": {
            c["combo_id"]: {"verified_pass_rate": 0.1 + 0.1 * i, "gold_nll_gain": 0.05 * i}
            for i, c in enumerate(roster)
        },
    }
    res = score_predictions_against_arena(
        pre_arena_predictions=dummy_pre,
        arena_results=dummy_arena,
        arena_combinations=roster,
        adapter_names=list(FROZEN_ARENA_ADAPTERS),
        intervention_fidelity={
            "per_operator": {
                "intertwiner_d": {"mean_state_transport_cos": 0.5},
                "equal_rank_cca": {"mean_state_transport_cos": 0.9},
            }
        },
        custody_audit={"cross_split_root_overlaps": 0, "nancloud02_root_overlaps": 0, "sealed_reads": 0},
        noncollapse_audit={"all_certified": True},
    )
    assert res["promotion_gate"]["lifecycle_state"] == "PROMOTION_DENIED_BELOW_BASELINE"
    assert not res["promotion_gate"]["all_technical_gates_passed"]
    assert not res["promotion_gate"]["hard_checks"]["beats_all_baselines_fresh_combos_pass"]


def test_forward_ad_jvp_matches_finite_difference_on_mock_nb43() -> None:
    torch = pytest.importorskip("torch")
    from research.d_adapter_01.jvp_extractor import (
        audit_jvp_vs_finite_difference,
        capture_base_trace_cache,
        fit_frozen_base_probe_bases,
    )
    from research.nancloud_01.nanbeige43_rei_engine import MockNanbeige43
    from research.nancloud_02.pass_conditioned_engine import PassConditionedAdapterBank

    torch.manual_seed(0)
    model = MockNanbeige43(vocab_size=64, d=32, n_layers=6)
    bank = PassConditionedAdapterBank(model, rank_per_pass=4, alpha_per_pass=8.0)
    bank.add_adapter("mock_a", seed=17)
    with torch.no_grad():
        for w in bank.wrappers.values():
            w.lora_B_p0["mock_a"].normal_(0.0, 0.1)
            w.lora_B_p1["mock_a"].normal_(0.0, 0.1)

    pids = [torch.randint(4, 60, (1, 12)) for _ in range(4)]
    caches = capture_base_trace_cache(model, bank, pids)
    bases = fit_frozen_base_probe_bases(caches, rank=6)
    audit = audit_jvp_vs_finite_difference(model, bank, caches[0], bases["Q_p0"], adapter_name="mock_a")
    assert audit["jvp_backend"] == "forward_ad_exact"
    assert audit["ad_vs_fd_cosine"] > 0.999
    assert audit["ad_vs_fd_rel_err"] < 0.01
    assert audit["passed"]


def test_d_adapter_01_cpu_dry_run_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from research.d_adapter_01.run_d_adapter_01 import run_d_adapter_01

    r_dir = tmp_path / "receipts"
    w_dir = tmp_path / "work"
    out = run_d_adapter_01(mode="dry_run", receipts_dir=r_dir, work_dir=w_dir)
    assert out["gate"]["hard_checks"]["pre_arena_commitment_sha_valid"]
    assert out["gate"]["hard_checks"]["pre_arena_timestamp_precedes_arena"]
    assert out["gate"]["hard_checks"]["all_intertwiners_noncollapse_and_conditioned"]
    assert (tmp_path / "VERDICT.md").is_file()
    assert (tmp_path / "HANDOFF.md").is_file()
    assert (tmp_path / "SHA256SUMS.txt").is_file()
