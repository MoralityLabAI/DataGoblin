"""Unit tests for SE17-NATIVE norm-corrected retention, exact dyadic postconditions,
evidence-conditioned bounded writes, and receipt auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datagoblin.research.se17_precision_memory import (
    DegenerateKeyError,
    EvidenceBoundWriteGate,
    analytical_norm_corrected_jacobian,
    bounded_write_retention_np,
    certified_escalating_write,
    decode_state_storage,
    encode_state_storage,
    norm_corrected_retention_np,
    validate_stage_a_norm_corrected,
    verify_exact_dyadic_residual_cap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SE17_EXP_DIR = REPO_ROOT / "experiments" / "se17_native"
if str(SE17_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(SE17_EXP_DIR))

import audit_se17_receipts  # noqa: E402


def test_norm_corrected_nonunit_keys_and_degenerate_rejection_numpy() -> None:
    """CI-safe NumPy check: norm-corrected bounds hold for arbitrary nonzero ||k|| != 1."""
    rng = np.random.default_rng(1710)
    with pytest.raises(DegenerateKeyError):
        norm_corrected_retention_np(np.zeros((6, 4)), np.zeros(6), np.ones(4))
    with pytest.raises(DegenerateKeyError):
        norm_corrected_retention_np(np.zeros((6, 4)), np.full(6, 1e-12), np.ones(4))

    for d, k_scale in ((1, 3.5), (6, 0.25), (6, 7.0)):
        s = rng.normal(size=(d, 4))
        k = rng.normal(size=d)
        k = (k / np.linalg.norm(k)) * k_scale
        v = rng.normal(size=4) * 30.0
        _, _, r_post = norm_corrected_retention_np(s, k, v, alpha=0.95, gamma=0.6, tau=0.5)
        assert float(np.linalg.norm(r_post)) <= 0.30 + 1e-10
        _, diag = analytical_norm_corrected_jacobian(s, k, v, alpha=0.95, gamma=0.6, tau=0.5)
        assert diag["key_aligned_gain"] <= 0.95 * 0.6 + 1e-12
        assert diag["full_jacobian_gain"] <= 0.95 + 1e-12
        if d == 1:
            assert diag["full_jacobian_gain"] <= 0.95 * 0.6 + 1e-12


def test_stage_a_validation_vs_jacrev() -> None:
    pytest.importorskip("torch")
    res = validate_stage_a_norm_corrected()
    assert res["degenerate_keys_rejected"] is True
    assert res["all_exact_cases_passed"] is True
    assert max(r["max_abs_diff_vs_jacrev"] for r in res["exact_cases"]) < 1e-10
    assert all(r["se17_excess"] == 0.0 for r in res["se16_vs_se17_key_drift_comparison"])


def test_packed_storage_roundtrip_and_exact_dyadic_verification() -> None:
    rng = np.random.default_rng(1711)
    s = rng.normal(size=(8, 4))
    k = rng.normal(size=8) * 1.4
    v = rng.normal(size=4) * 20.0
    s_next, _, _ = norm_corrected_retention_np(s, k, v, alpha=1.0, gamma=0.5, tau=0.5)

    for fmt in ("fp64", "fp32", "fp16", "int8_tensor", "int8_row", "int4_row"):
        blob = encode_state_storage(s_next, fmt)
        dec = decode_state_storage(blob)
        assert dec.shape == s_next.shape
        chk = verify_exact_dyadic_residual_cap(dec, k, v, gamma=0.5, tau=0.5)
        assert isinstance(chk["exact_dyadic_passed"], bool)
    # FP64 decoded state must satisfy exact dyadic cap
    fp64_chk = verify_exact_dyadic_residual_cap(
        decode_state_storage(encode_state_storage(s_next, "fp64")), k, v, gamma=0.5, tau=0.5
    )
    assert fp64_chk["exact_dyadic_passed"] is True

    # Escalation with pure-NumPy ladder (no torch required) certifies and abstains under tight byte cap
    esc_ok = certified_escalating_write(
        s,
        k,
        v,
        alpha=1.0,
        gamma=0.5,
        tau=0.5,
        storage_ladder=("int4_row", "int8_row", "fp16", "fp64"),
        compute_prec="fp64",
    )
    assert esc_ok["accepted"] is True
    esc_tight = certified_escalating_write(
        s,
        k,
        v,
        alpha=1.0,
        gamma=0.5,
        tau=0.5,
        storage_ladder=("int4_row", "int8_row", "fp64"),
        compute_prec="fp64",
        max_bytes=40,
    )
    assert esc_tight["accepted"] is False
    assert esc_tight["status"] == "ABSTAIN_BUDGET_EXCEEDED_ON_ESCALATION"


def test_bounded_writes_displacement_feasibility_and_membrane_gate() -> None:
    rng = np.random.default_rng(1712)
    s = np.zeros((8, 4))
    k = rng.normal(size=8) * 1.5
    # Infeasible huge outlier spike for low-trust B = 0.5 -> bounded displacement & abstention from cap
    v_spike = rng.normal(size=4) * 100.0
    out_low = bounded_write_retention_np(s, k, v_spike, alpha=1.0, gamma=0.5, tau=0.5, bound_b=0.5)
    assert out_low["displacement_fro"] <= 0.5 + 1e-10
    assert out_low["feasible_for_gamma_tau_cap"] is False
    assert out_low["abstained_from_cap_certificate"] is True
    _, diag_cap = analytical_norm_corrected_jacobian(s, k, v_spike, alpha=0.95, gamma=0.5, tau=0.5, bound_b=0.5)
    assert diag_cap["full_jacobian_gain"] <= 0.95 + 1e-12

    # Feasible high-trust write -> cap certified
    out_hi = bounded_write_retention_np(s, k, v_spike, alpha=1.0, gamma=0.5, tau=0.5, bound_b=500.0)
    assert out_hi["feasible_for_gamma_tau_cap"] is True
    assert out_hi["cap_certified"] is True
    assert out_hi["r_post_norm"] <= 0.25 + 1e-9

    # Membrane binding: unverified / untrusted / tampered writes strictly downgraded to B_low
    gate = EvidenceBoundWriteGate(b_low=0.5, b_high=25.0)
    b1, ok1 = gate.resolve_write_budget(0, k, v_spike, proposer_id="m", verifier_id=None, valid_proof=False)
    b2, ok2 = gate.resolve_write_budget(0, k, v_spike, proposer_id="m", verifier_id="bad_v", valid_proof=True)
    b3, ok3 = gate.resolve_write_budget(
        0, k, v_spike, proposer_id="m", verifier_id="se17_independent_verifier", valid_proof=True, tamper_content=True
    )
    b4, ok4 = gate.resolve_write_budget(
        0, k, v_spike, proposer_id="m", verifier_id="se17_independent_verifier", valid_proof=True
    )
    assert (b1, ok1) == (0.5, False)
    assert (b2, ok2) == (0.5, False)
    assert (b3, ok3) == (0.5, False)
    assert (b4, ok4) == (25.0, True)


def test_se17_auditor_catches_leaks_and_ignores_decimals(tmp_path: Path) -> None:
    seeds_path = tmp_path / "confirm_seeds.json"
    seeds_path.write_text(json.dumps({"seeds": [9511]}), encoding="utf-8")

    (tmp_path / "SE17_STAGE_A_NORM_CORRECTED.json").write_text(
        json.dumps(
            {
                "degenerate_keys_rejected": True,
                "all_exact_cases_passed": True,
                "se16_vs_se17_key_drift_comparison": [{"se17_excess": 0.0}],
                "benign_decimal": 0.9511,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE17_PRECISION_PROBE_RECEIPT.json").write_text(
        json.dumps(
            {
                "arithmetic_vs_storage_matrix": [{} for _ in range(8)],
                "escalation_and_abstention_64writes": {"certified_accepted": 64},
                "horizon_error_propagation": {
                    "1024": {"all_finite": True},
                    "8192": {"all_finite": True},
                    "65536": {"all_finite": True},
                },
            }
        ),
        encoding="utf-8",
    )
    gates = (
        "se15_radial_damping",
        "se16_smooth_retention",
        "se16_clipped_retention",
        "constant_arm_f",
        "se17_bounded_write_retention",
        "exact_key_overwrite",
    )
    (tmp_path / "SE17_STAGE_C_BOUNDED_WRITES.json").write_text(
        json.dumps(
            {
                "confirmation_200step": {"summary_by_gate": {g: {} for g in gates}},
                "membrane_trust_binding_audit": {"all_unauthorized_downgraded": True},
                "feasibility_and_displacement_audit": {"all_displacement_bounds_respected": True},
            }
        ),
        encoding="utf-8",
    )
    pols = (
        "plastic_only_8192",
        "cache_only_8192",
        "fixed_hybrid_4096_4096",
        "offline_oracle_upper_bound",
        "causal_online_allocator",
    )
    (tmp_path / "SE17_STAGE_D_FIXED_BYTE_MEMORY.json").write_text(
        json.dumps(
            {
                "all_transitions_within_8192_bytes": True,
                "causal_online_uses_past_events_only": True,
                "pareto_frontier_policies": ["causal_online_allocator"],
                "confirmation_by_policy": {p: {} for p in pols},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE17_STAGE_E_WHITENED_RETRIEVAL.json").write_text(
        json.dumps(
            {
                "dimension_compression_sweep": {"16": {}, "32": {}, "64": {}, "128": {}},
                "lexical_surface_baseline": {},
                "full_2048d_whitened": {},
                "native_adaptive_depth_status": "HELD_NOT_RERUN_ON_UNCHANGED_100M_CHECKPOINT",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE17_RESOURCE_RECEIPTS.json").write_text(
        json.dumps(
            {
                "compute_policy": {
                    "device": "cpu_only",
                    "threads_configured": 2,
                    "paid_inference_calls": 0,
                    "remote_downloads": 0,
                    "backbone_weights_frozen": True,
                    "native_kv_runtime_frozen": True,
                    "native_adaptive_depth_promoted": False,
                },
                "peak_rss_mib_by_process": {"extract": 660.0, "probe": 310.0, "campaign": 320.0},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE17_RESULTS.md").write_text("# Clean SE17 Report\nDecimal 0.9511 ok.\n", encoding="utf-8")

    assert audit_se17_receipts.audit_se17_directory(tmp_path, confirm_seeds_file=seeds_path)["status"] == "PASS"

    (tmp_path / "SE17_RESULTS.md").write_text(r"Bad C:\Users\alice\x and seed 9511", encoding="utf-8")
    bad = audit_se17_receipts.audit_se17_directory(tmp_path, confirm_seeds_file=seeds_path)
    assert bad["status"] == "FAIL"
    leak_chk = next(c for c in bad["checks"] if c["check"] == "scrubbed_no_private_paths_or_seeds")
    assert len(leak_chk["leaks"]) == 2
