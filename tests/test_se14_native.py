"""Unit tests for SE14-NATIVE KC-GYM-01 halting, budgeted INT8 ResearchMembrane cache,
state-dependent Jacobian validation, and independent receipt auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datagoblin.research.se14_kc_gym import (
    run_kc25_verified_vs_empirical_halting,
    run_kc_gym_smoke_parity,
)
from datagoblin.research.se14_memory import (
    SE14_MEMORY_ARMS,
    AlephMemoryAdapter,
    BudgetedINT8DurableCache,
    evaluate_adaptive_halting_controllers,
    measure_complete_recurrent_stability,
)


def test_kc_gym_01_halt_invariant_entry_parity():
    res = run_kc_gym_smoke_parity()
    assert res["passed"] is True
    assert res["total_tasks"] == 648
    assert res["reference_passed"] == 648
    assert res["corruptions_rejected"] == 648
    assert res["null_rejected"] == 648


def test_kc25_verified_zero_errors_vs_empirical_extrapolation_failure():
    rows = run_kc25_verified_vs_empirical_halting()
    assert all(r["verified_wrong_future"] == 0 for r in rows)
    extrap = next(r for r in rows if r["family"] == "extrapolation_shift")
    assert extrap["verified_certified_halts"] == 0
    assert extrap["empirical_bound_wrong_future"] > 0


def test_budgeted_int8_cache_accounting_and_research_membrane():
    cache = BudgetedINT8DurableCache(byte_budget=4096, key_dim=64, val_dim=16)
    bd = cache.byte_breakdown()
    assert bd["persistent_bytes_allocated"] <= 4096
    assert bd["bytes_per_slot_total"] == 64 + 16 + 8 + 4 + 12

    rng = np.random.default_rng(14)
    k = rng.normal(size=64)
    k /= np.linalg.norm(k)
    v = rng.normal(size=16)
    assert cache.promote(
        1, k, v, proposer_id="adapter", verifier_id="se14_independent_verifier", valid_proof=True
    )
    # Self-verified, untrusted verifier, tampered binding, proof-less MUST all be rejected
    assert not cache.promote(
        2, k, -v, proposer_id="se14_independent_verifier", verifier_id="se14_independent_verifier", valid_proof=True
    )
    assert not cache.promote(
        2, k, -v, proposer_id="adapter", verifier_id="untrusted_prover", valid_proof=True
    )
    assert not cache.promote(
        2, k, -v, proposer_id="adapter", verifier_id="se14_independent_verifier", valid_proof=True, tamper_binding=True
    )
    assert not cache.promote(
        2, k, -v, proposer_id="adapter", verifier_id=None, valid_proof=False
    )
    assert cache.rejected_unauthorized == 4
    val_out, cos_hit = cache.read_nearest(k)
    assert val_out is not None and cos_hit > 0.99


def test_se14_memory_adapters_exact_8192_budget():
    pytest.importorskip("torch")
    for arm in SE14_MEMORY_ARMS:
        model = AlephMemoryAdapter(arm, in_width=2048, bottleneck=64, val_dim=16)
        acct = model.memory_accounting()
        assert acct["total_persistent_state_bytes"] <= 8192
        assert acct["adamw_optimizer_state_bytes_fp32"] == 2 * acct["trainable_param_bytes_fp32"]
        if arm == "arm_f_hybrid_int8":
            assert acct["plastic_state_bytes"] == 4096
            assert acct["durable_cache_bytes"] <= 4096


def test_complete_state_dependent_jacobian_exceeds_frozen_erase():
    pytest.importorskip("torch")
    res = measure_complete_recurrent_stability([201], rank=6, val_dim=4, feat_dim=6, steps=6)
    assert res["jvp_vjp_validation_all_passed"] is True
    sharp = res["regimes"]["sharp_state_sensitive_gate"]
    assert sharp["frozen_erase_gain_max"] == pytest.approx(1.0, abs=1e-5)
    assert sharp["full_state_dep_jacobian_max_exact"] > 1.0


def test_empirical_halt_controller_labels_and_fallback():
    rng = np.random.default_rng(7)
    n_p, max_p, width = 8, 4, 32
    panel = {
        "hidden_by_pass": rng.normal(size=(n_p, max_p + 1, width)).astype(np.float32),
        "pass_top1": np.tile(np.array([10, 10, 10, 10], dtype=np.int64), (n_p, 1)),
        "pass_margins": np.full((n_p, max_p), 2.5, dtype=np.float32),
        "pass_top1_probs": np.full((n_p, max_p), 0.9, dtype=np.float32),
        "pass_jvp_mean": np.full((n_p, max_p), 3.0, dtype=np.float32),
        "pass_jvp_max": np.full((n_p, max_p), 4.0, dtype=np.float32),
        "pass_forward_s": np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (n_p, 1)),
        "jvp_overhead_s": np.full(n_p, 0.5),
    }
    res = evaluate_adaptive_halting_controllers(panel, [0, 1, 2, 3], [4, 5, 6, 7])
    vg = res["operating_point_0_85"]["verifier_gated"]
    assert vg["certification_tier"] == "empirical_with_full_depth_fallback"
    assert vg["verified_accuracy"] == 1.0


def test_se14_auditor_catches_leaks(tmp_path: Path):
    exp_dir = Path(__file__).resolve().parents[1] / "experiments" / "se14_native"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    import audit_se14_receipts as auditor

    (tmp_path / "SE14_RESULTS.md").write_text("C:\\Users\\alice\\private\n", encoding="utf-8")
    (tmp_path / "SE14_QUALIFICATION.json").write_text(
        json.dumps(
            {
                "se13_repro": {"audit_status": "PASS", "fixture_65536_passed": True},
                "aleph_extraction": {"native_r2_parity_passed": True, "all_hidden_finite": True},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE14_MEMORY_TRAINING.json").write_text(
        json.dumps(
            {
                "memory_accounting_by_arm": {
                    "existing_scalar_aligned": {
                        "total_persistent_state_bytes": 8192,
                        "trainable_param_bytes_fp32": 100,
                        "adamw_optimizer_state_bytes_fp32": 200,
                    },
                    "arm_f_plastic_only": {
                        "total_persistent_state_bytes": 8192,
                        "trainable_param_bytes_fp32": 100,
                        "adamw_optimizer_state_bytes_fp32": 200,
                    },
                    "arm_f_hybrid_int8": {
                        "plastic_state_bytes": 4096,
                        "durable_cache_bytes": 4088,
                        "total_persistent_state_bytes": 8184,
                        "trainable_param_bytes_fp32": 100,
                        "adamw_optimizer_state_bytes_fp32": 200,
                        "durable_cache_breakdown": {},
                    },
                },
                "confirmation_horizon_eval": {
                    "existing_scalar_aligned": {"nonfinite_roots_any_horizon": 0},
                    "arm_f_plastic_only": {"nonfinite_roots_any_horizon": 0},
                    "arm_f_hybrid_int8": {"nonfinite_roots_any_horizon": 0},
                },
                "confirmation_membrane_audit": {
                    "total_false_admissions": 0,
                    "total_true_admissions": 12,
                    "total_true_attempts": 12,
                    "total_attack_attempts": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE14_STABILITY_JACOBIAN.json").write_text(
        json.dumps({"complete_recurrent_stability": {"jvp_vjp_validation_all_passed": True}}),
        encoding="utf-8",
    )
    (tmp_path / "SE14_HALTING_KC_GYM.json").write_text(
        json.dumps(
            {
                "kc_gym_parity": {"passed": True, "total_tasks": 648},
                "kc25_verified_vs_empirical": [{"verified_wrong_future": 0}],
                "aleph_halting_controllers": {
                    "baselines": {"fixed_depth_r4": {"verified_accuracy": 1.0}},
                    "operating_point_0_85": {
                        "verifier_gated": {
                            "verified_accuracy": 1.0,
                            "certification_tier": "empirical_with_full_depth_fallback",
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE14_RESOURCE_RECEIPTS.json").write_text(
        json.dumps(
            {
                "compute_policy": {
                    "device": "cpu_only",
                    "threads_configured": 2,
                    "paid_inference_calls": 0,
                    "remote_downloads": 0,
                    "backbone_weights_frozen": True,
                    "variable_depth_kv_modified": False,
                    "runtime_promoted": False,
                },
                "extraction_peak_rss_mib": 900.0,
                "campaign_peak_rss_mib": 500.0,
            }
        ),
        encoding="utf-8",
    )
    res = auditor.audit_se14_directory(tmp_path)
    assert res["status"] == "FAIL"
    leak_chk = next(c for c in res["checks"] if c["check"] == "scrubbed_no_private_paths_or_seeds")
    assert not leak_chk["passed"]
