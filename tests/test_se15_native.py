"""Unit tests for SE15-NATIVE semantic memory qualification & radial residual gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datagoblin.research.se15_packed_memory import (
    PackedINT8DurableCache,
    canonical_record_digest,
    measure_packed_vs_process_memory,
)
from datagoblin.research.se15_radial_gate import (
    analytical_radial_jacobian_matrix,
    radial_residual_step_np,
    run_h65536_radial_erase_stress,
    validate_radial_gate_derivatives,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SE15_EXP_DIR = REPO_ROOT / "experiments" / "se15_native"
if str(SE15_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(SE15_EXP_DIR))

import audit_se15_receipts  # noqa: E402


def test_radial_gate_analytical_jacobian_bounds_numpy() -> None:
    """Pure-NumPy check (runs even without torch in CI): ||J||_2 <= alpha across r=0, huge r, alpha=1."""
    rng = np.random.default_rng(1501)
    k = rng.normal(size=8)
    k /= np.linalg.norm(k)
    s = rng.normal(size=(8, 4))

    for alpha, eta, lam, mode in (
        (1.0, 0.85, 1.5, "zero_r"),
        (0.95, 0.9, 2.0, "normal"),
        (1.0, 1.0, 1.0, "extreme_r"),
        (0.7, 0.5, 0.0, "normal"),
    ):
        if mode == "zero_r":
            v = alpha * (k @ s)
        elif mode == "extreme_r":
            v = alpha * (k @ s) + 1e6 * np.array([1.0, 0.0, 0.0, 0.0])
        else:
            v = rng.normal(size=4)
        j_ana, diag = analytical_radial_jacobian_matrix(s, k, v, alpha=alpha, eta=eta, lam=lam)
        sv = float(np.linalg.norm(j_ana, 2))
        assert sv <= alpha + 1e-12
        assert 0.0 <= diag["mu_rad"] <= diag["mu_tan"] <= eta + 1e-12
        # Also verify central FD matches analytical Jacobian
        h = 1e-8 if mode == "zero_r" else 1e-7
        j_fd = np.zeros_like(j_ana)
        for col in range(s.size):
            e = np.zeros_like(s)
            e.ravel()[col] = h
            sp, _, _ = radial_residual_step_np(s + e, k, v, alpha=alpha, eta=eta, lam=lam)
            sm, _, _ = radial_residual_step_np(s - e, k, v, alpha=alpha, eta=eta, lam=lam)
            j_fd[:, col] = ((sp - sm) / (2.0 * h)).ravel()
        assert float(np.max(np.abs(j_ana - j_fd))) < 1e-5


def test_radial_gate_derivative_validation_vs_jacrev() -> None:
    """Validate analytical radial Jacobian against torch.func.jacrev and central FD."""
    pytest.importorskip("torch")
    res = validate_radial_gate_derivatives()
    assert res["all_passed"] is True
    assert res["all_satisfy_le_alpha"] is True
    assert max(r["max_abs_diff_vs_jacrev"] for r in res["cases"]) < 1e-10
    assert max(r["max_abs_diff_vs_fd"] for r in res["cases"]) < 1e-5


def test_radial_gate_erase_stress_stays_bounded() -> None:
    """Erase-only stress test: radial gate stays finite with Jacobian <= 1.0 while asymmetric reference grows."""
    res = run_h65536_radial_erase_stress(horizon=2048, dim=8, seed=1509)
    rg = res["radial_residual_gate"]
    assert rg["fp32_all_finite"] is True
    assert rg["max_local_jacobian_gain"] <= 1.0 + 1e-9
    assert rg["fp32_final_norm"] <= rg["warm_norm"] + 1e-5
    asym = res["asym_erase_reference"]
    assert (not asym["fp32_all_finite"]) or asym["fp32_max_sampled_norm"] > 10.0 * rg["warm_norm"]


def test_packed_int8_cache_serialization_and_membrane_binding() -> None:
    """Packed binary serialization obeys byte cap, catches bit-flips, and enforces membrane digest binding."""
    rng = np.random.default_rng(1502)
    cache = PackedINT8DurableCache(byte_budget=4096, key_dim=64, val_dim=16)
    assert cache.capacity == (4096 - 32) // (24 + 64 + 16)

    k0 = rng.normal(size=64)
    k0 /= np.linalg.norm(k0)
    v0 = rng.normal(size=16)

    # Unauthorized / tampered promotions MUST be rejected
    assert not cache.promote(0, k0, v0, proposer_id="m", verifier_id=None, valid_proof=False)
    assert not cache.promote(0, k0, v0, proposer_id="m", verifier_id="untrusted", valid_proof=True)
    assert not cache.promote(
        0,
        k0,
        v0,
        proposer_id="m",
        verifier_id="se15_independent_verifier",
        valid_proof=True,
        tamper_content_digest=True,
    )
    assert not cache.promote(
        0, k0, v0, proposer_id="m", verifier_id="se15_independent_verifier", valid_proof=True, tamper_state_binding=True
    )
    assert len(cache.records) == 0

    # Valid independently verified promotion succeeds and binds canonical digest
    assert cache.promote(0, k0, v0, proposer_id="m", verifier_id="se15_independent_verifier", valid_proof=True)
    rec = cache.records[0]
    assert rec.content_digest_hex == canonical_record_digest(0, rec.key_q, rec.key_scale, rec.val_q, rec.val_scale)
    assert len(rec.receipt_hash) == 64

    # Fill past capacity to test eviction and strict binary size cap
    for i in range(1, cache.capacity + 5):
        ki = rng.normal(size=64)
        ki /= np.linalg.norm(ki)
        vi = rng.normal(size=16)
        assert cache.promote(i, ki, vi, proposer_id="m", verifier_id="se15_independent_verifier", valid_proof=True)
    assert cache.evictions == 5
    blob = cache.to_packed_bytes()
    assert len(blob) <= 4096

    # Round-trip deserialization succeeds
    restored = PackedINT8DurableCache.from_packed_bytes(blob, byte_budget=4096)
    assert len(restored.records) == cache.capacity

    # Bit-flip inside payload MUST trigger digest mismatch
    corrupted = bytearray(blob)
    corrupted[-1] ^= 0x01
    with pytest.raises(ValueError, match="canonical record digest mismatch"):
        PackedINT8DurableCache.from_packed_bytes(bytes(corrupted), byte_budget=4096)


def test_measure_packed_vs_process_memory() -> None:
    m4 = measure_packed_vs_process_memory(4096, 64, 16)
    m8 = measure_packed_vs_process_memory(8192, 64, 16)
    assert m4["roundtrip_verified"] is True and m4["packed_serialized_bytes_full"] <= 4096
    assert m8["roundtrip_verified"] is True and m8["packed_serialized_bytes_full"] <= 8192
    assert m8["capacity_slots"] > m4["capacity_slots"]
    assert m4["python_retained_heap_bytes"] > 0


def test_se15_auditor_catches_leaks_and_ignores_decimals(tmp_path: Path) -> None:
    """Auditor catches leaked Windows path & integer confirmation seed, while ignoring decimal fractions."""
    seeds_path = tmp_path / "confirm_seeds.json"
    seeds_path.write_text(json.dumps({"seeds": [9157]}), encoding="utf-8")

    # Minimal valid-schema payloads
    (tmp_path / "SE15_STAGE_A_BOUNDARIES.json").write_text(
        json.dumps(
            {
                "se14_repro_audit_status": "PASS",
                "unseen_causal_switches_development": {"unseen_eval_answers_inserted_into_memory": False},
                "unseen_causal_switches_confirmation": {"unseen_eval_answers_inserted_into_memory": False},
                "benign_metric": 4.9157,  # MUST NOT false-positive as seed 9157
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE15_STAGE_B_FACTORIAL.json").write_text(
        json.dumps(
            {
                "packed_serialization_measurements": {
                    "budget_4096": {"roundtrip_verified": True, "packed_serialized_bytes_full": 4000},
                    "budget_8192": {"roundtrip_verified": True, "packed_serialized_bytes_full": 8000},
                },
                "confirmation": {"by_record_count": {"12": {}, "39": {}, "78": {}, "156": {}}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE15_STAGE_C_RADIAL_GATE.json").write_text(
        json.dumps(
            {
                "derivative_validation": {"all_passed": True, "all_satisfy_le_alpha": True},
                "h65536_erase_only_stress": {
                    "radial_residual_gate": {"fp32_all_finite": True, "max_local_jacobian_gain": 1.0}
                },
                "confirmation_200step": {
                    "summary_by_gate": {
                        "radial_residual_gate": {"all_finite_all_horizons": True, "max_full_jacobian_gain_max": 0.99}
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE15_STAGE_D_SEMANTIC.json").write_text(
        json.dumps(
            {
                "kc_gym_exact_checker_audit": {
                    "smoke_passed": True,
                    "admitted_verified_answers": 10,
                    "total_tasks": 10,
                },
                "representations": {
                    "real_frozen_aleph_100m": {},
                    "train_only_synthetic_carrier": {},
                    "random_orthogonal_carrier": {},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE15_STAGE_E_ADAPTIVE_DEPTH.json").write_text(
        json.dumps(
            {
                "confirmation_aleph_math_32": {
                    "fixed_r4": {
                        "extra_backbone_passes_at_inference": 0,
                        "task_exact_correctness": 0.5,
                        "agreement_with_r4": 1.0,
                    }
                },
                "kc_gym_exact_verifier_heldout_72": {"errors_given_certified_exit": 0},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE15_RESOURCE_RECEIPTS.json").write_text(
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
                "extraction_peak_rss_mib": 700.0,
                "campaign_peak_rss_mib": 400.0,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE15_RESULTS.md").write_text("# Clean Report\nMetric: 4.9157\n", encoding="utf-8")

    ok = audit_se15_receipts.audit_se15_directory(tmp_path, confirm_seeds_file=seeds_path)
    assert ok["status"] == "PASS"

    # Now inject a leaked path and integer confirmation seed
    (tmp_path / "SE15_RESULTS.md").write_text(r"Leaked C:\Users\alice\file and seed 9157", encoding="utf-8")
    bad = audit_se15_receipts.audit_se15_directory(tmp_path, confirm_seeds_file=seeds_path)
    assert bad["status"] == "FAIL"
    leak_chk = next(c for c in bad["checks"] if c["check"] == "scrubbed_no_private_paths_or_seeds")
    assert not leak_chk["passed"]
    assert len(leak_chk["leaks"]) == 2
