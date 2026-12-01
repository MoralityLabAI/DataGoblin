"""Unit tests for SE16-NATIVE residual-retention memory, theorem bounds, and receipt auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datagoblin.research.se16_residual_retention import (
    analytical_retention_jacobian,
    clipped_retention_step_np,
    exact_overwrite_step_np,
    run_h65536_se16_erase_stress,
    smooth_retention_step_np,
    validate_retention_theorem,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SE16_EXP_DIR = REPO_ROOT / "experiments" / "se16_native"
if str(SE16_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(SE16_EXP_DIR))

import audit_se16_receipts  # noqa: E402


def test_residual_retention_bounds_pure_numpy() -> None:
    """Pure-NumPy check (CI-safe without torch): ||r_post|| <= gamma*tau, ||J_key|| <= alpha*gamma, ||J|| <= alpha."""
    rng = np.random.default_rng(1602)
    for d in (1, 6):
        k = rng.normal(size=d)
        k /= np.linalg.norm(k)
        s = rng.normal(size=(d, 4))
        for var in ("smooth", "clipped"):
            for alpha, gamma, tau, v_scale in (
                (0.95, 0.6, 0.5, 1.0),
                (1.0, 0.7, 0.5, 0.0),
                (1.0, 0.8, 0.25, 1e5),
            ):
                v = alpha * (k @ s) if v_scale == 0.0 else v_scale * rng.normal(size=4)
                step_fn = smooth_retention_step_np if var == "smooth" else clipped_retention_step_np
                _, _, r_post = step_fn(s, k, v, alpha=alpha, gamma=gamma, tau=tau)
                assert float(np.linalg.norm(r_post)) <= gamma * tau + 1e-9

                j_ana, diag = analytical_retention_jacobian(
                    s, k, v, alpha=alpha, gamma=gamma, tau=tau, variant=var
                )
                assert diag["key_aligned_spectral_norm"] <= alpha * gamma + 1e-12
                assert diag["full_spectral_norm"] <= alpha + 1e-12
                if d == 1:
                    assert diag["full_spectral_norm"] <= alpha * gamma + 1e-12

                # Central FD check (scale h when ||v||=1e5 to prevent float64 cancellation)
                h = 1e-8 if v_scale == 0.0 else (1e-4 if v_scale >= 1e4 else 1e-7)
                j_fd = np.zeros_like(j_ana)
                for col in range(s.size):
                    e = np.zeros_like(s)
                    e.ravel()[col] = h
                    sp, _, _ = step_fn(s + e, k, v, alpha=alpha, gamma=gamma, tau=tau)
                    sm, _, _ = step_fn(s - e, k, v, alpha=alpha, gamma=gamma, tau=tau)
                    j_fd[:, col] = ((sp - sm) / (2.0 * h)).ravel()
                assert float(np.max(np.abs(j_ana - j_fd))) < 1e-5


def test_exact_overwrite_zero_residual() -> None:
    rng = np.random.default_rng(1603)
    k = rng.normal(size=8)
    k /= np.linalg.norm(k)
    s = rng.normal(size=(8, 4))
    v = rng.normal(size=4) * 100.0
    _, _, r_post = exact_overwrite_step_np(s, k, v, alpha=0.98)
    assert float(np.linalg.norm(r_post)) < 1e-12


def test_retention_theorem_validation_vs_jacrev_and_quantization() -> None:
    pytest.importorskip("torch")
    res = validate_retention_theorem()
    assert res["all_exact_cases_passed"] is True
    assert max(r["max_abs_diff_vs_jacrev"] for r in res["real_arithmetic_exact_validation"]) < 1e-10
    assert max(r["max_abs_diff_vs_fd"] for r in res["real_arithmetic_exact_validation"]) < 1e-5
    # Verify normalized-key tolerance flags positive ||k|| > 1 drift cleanly
    tol_pos = next(r for r in res["normalized_key_tolerance_sweep"] if r["delta_k"] == 0.05)
    assert tol_pos["excess_over_gamma_tau"] > 0.0


def test_se16_erase_stress_all_five_gates_finite() -> None:
    res = run_h65536_se16_erase_stress(horizon=2048, seed=1604)
    for gate in (
        "se15_radial_damping",
        "constant_arm_f",
        "smooth_residual_retention",
        "clipped_residual_retention",
        "exact_key_overwrite",
    ):
        assert res[gate]["fp32_all_finite"] is True
        assert res[gate]["fp32_final_norm"] <= res[gate]["warm_norm"] + 1e-5
    assert res["asym_erase_reference"]["fp32_all_finite"] is False


def test_se16_auditor_catches_leaks_and_ignores_decimals(tmp_path: Path) -> None:
    seeds_path = tmp_path / "confirm_seeds.json"
    seeds_path.write_text(json.dumps({"seeds": [8411]}), encoding="utf-8")

    gates = (
        "se15_radial_damping",
        "constant_arm_f",
        "smooth_residual_retention",
        "clipped_residual_retention",
        "exact_key_overwrite",
    )
    (tmp_path / "SE16_STAGE_A_OVERWRITE_GYM.json").write_text(
        json.dumps(
            {
                "confirmation_learned_200step": {"summary_by_gate": {g: {} for g in gates}},
                "confirmation_matched_strength": {"summary_by_gate": {g: {} for g in gates}},
                "h65536_erase_stress": {
                    "smooth_residual_retention": {"fp32_all_finite": True},
                    "clipped_residual_retention": {"fp32_all_finite": True},
                    "asym_erase_reference": {"fp32_all_finite": False},
                },
                "benign_decimal": 0.8411,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE16_STAGE_B_THEOREM_VALIDATION.json").write_text(
        json.dumps(
            {
                "all_exact_cases_passed": True,
                "normalized_key_tolerance_sweep": [{} for _ in range(6)],
                "floating_point_and_quantized_measurements": [{} for _ in range(4)],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE16_STAGE_C_ALLOCATION_GYM.json").write_text(
        json.dumps(
            {
                "verified_content_binding_audit": {"tampered_rejections_100pct": True},
                "allocation_wire_vs_heap": [{"total_wire_bytes_charged": 8184}],
                "confirmation_frontier_by_policy": {"workload_adaptive": {}},
            }
        ),
        encoding="utf-8",
    )
    transforms = (
        "raw_cosine",
        "train_mean_centering",
        "pca_remove_dominant",
        "shrinkage_whitening",
        "supervised_contrastive_projection",
    )
    (tmp_path / "SE16_STAGE_D_SEMANTIC_GEOMETRY.json").write_text(
        json.dumps(
            {
                "aleph_1b_100m": {"by_transform": {t: {} for t in transforms}},
                "aleph_1b_10m_v2": {"by_transform": {t: {} for t in transforms}},
                "controls": {"train_only_synthetic_carrier": {}, "random_orthogonal_carrier": {}},
                "checkpoint_inventory": {"post_100m_local_checkpoint_present": False},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE16_STAGE_E_TRUTH_ADAPTIVE_DEPTH.json").write_text(
        json.dumps(
            {
                "stopping_supervision_target": "independent_exact_arithmetic_truth_only",
                "aleph_1b_100m_live_confirmation_32": {
                    "direct_symbolic_solver": {},
                    "distilled_stability_aware": {"execution_mode": "live_dynamic_batch_eviction"},
                },
                "kc_gym_216_heldout": {
                    "direct_symbolic_solver": {"exact_accuracy": 1.0},
                    "exact_verifier_gated": {"errors_given_certified_exit": 0},
                },
                "native_runtime_promotion_gate": {"durable_memory_subsystem_decoupled": True},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE16_RESOURCE_RECEIPTS.json").write_text(
        json.dumps(
            {
                "compute_policy": {
                    "device": "cpu_only",
                    "threads_configured": 2,
                    "paid_inference_calls": 0,
                    "remote_downloads": 0,
                    "backbone_weights_frozen": True,
                    "native_kv_runtime_frozen": True,
                },
                "peak_rss_mib_by_process": {"extract_10m": 650.0, "live_adaptive": 880.0, "campaign": 320.0},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE16_RESULTS.md").write_text("# Clean SE16 Report\nDecimal 0.8411 ok.\n", encoding="utf-8")

    ok = audit_se16_receipts.audit_se16_directory(tmp_path, confirm_seeds_file=seeds_path)
    assert ok["status"] == "PASS"

    (tmp_path / "SE16_RESULTS.md").write_text(r"Bad C:\Users\bob\x and seed 8411", encoding="utf-8")
    bad = audit_se16_receipts.audit_se16_directory(tmp_path, confirm_seeds_file=seeds_path)
    assert bad["status"] == "FAIL"
    leak_chk = next(c for c in bad["checks"] if c["check"] == "scrubbed_no_private_paths_or_seeds")
    assert len(leak_chk["leaks"]) == 2
