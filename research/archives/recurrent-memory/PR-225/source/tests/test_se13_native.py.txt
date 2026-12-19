"""Unit tests for SE13-NATIVE adapters, ResearchMembrane INT8 cache, JVP/VJP, and auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datagoblin.research.se13_adapters import (
    DGMem02Cell,
    INT8ExplicitCache,
    MiniLoopedBlock,
    evaluate_bpd_stability_routing,
    explicit_jacobian_spectral_gain,
    jvp_vjp_spectral_gain,
    paired_bootstrap_ci,
    run_erase_replay_suite,
)


def test_dg_mem02_native_parity():
    torch = pytest.importorskip("torch")
    torch.manual_seed(11)
    cell = DGMem02Cell(width=16, rank=8, values=4, gated=True).eval()
    xs = torch.randn(16, 1, 16)
    s_fast = torch.zeros(1, 8, 4)
    s_ref = np.zeros((8, 4), dtype=np.float64)
    eye = np.eye(8, dtype=np.float64)
    with torch.no_grad():
        for t in range(16):
            s_fast, k_t, eta_t, v_t = cell.write_step(s_fast, xs[t])
            k_np = k_t[0].numpy().astype(np.float64)
            v_np = v_t[0].numpy().astype(np.float64)
            e = float(eta_t[0, 0].item())
            s_ref = (eye - e * np.outer(k_np, k_np)) @ s_ref + e * np.outer(k_np, v_np)
    np.testing.assert_allclose(s_fast[0].numpy(), s_ref, atol=1e-5, rtol=1e-5)


def test_int8_cache_enforces_research_membrane():
    rng = np.random.default_rng(7)
    cache = INT8ExplicitCache(byte_budget=1024, key_dim=16, val_dim=8)
    k = rng.normal(size=16)
    k /= np.linalg.norm(k)
    v = rng.normal(size=8)

    # 1) Authorized independent verification succeeds
    assert cache.promote_with_membrane(
        1, k, v, proposer_id="agent", verifier_id="se13_independent_verifier", valid_proof=True
    )
    rec = cache.read_by_id(1)
    assert rec is not None
    assert np.corrcoef(rec, v)[0, 1] > 0.99

    # 2) Self-verification rejected
    assert not cache.promote_with_membrane(
        2, k, -v, proposer_id="se13_independent_verifier", verifier_id="se13_independent_verifier", valid_proof=True
    )
    # 3) Untrusted verifier with valid proof rejected (proof validity != write authorization)
    assert not cache.promote_with_membrane(
        2, k, -v, proposer_id="agent", verifier_id="rogue_prover", valid_proof=True
    )
    # 4) Tampered state binding rejected
    assert not cache.promote_with_membrane(
        2, k, -v, proposer_id="agent", verifier_id="se13_independent_verifier", valid_proof=True, tamper_binding=True
    )
    # 5) Proof-less claim rejected
    assert not cache.promote_with_membrane(2, k, -v, proposer_id="agent", verifier_id=None, valid_proof=False)
    assert cache.read_by_id(2) is None
    assert cache.rejected_unauthorized == 4


def test_jvp_vjp_matches_explicit_jacobian():
    torch = pytest.importorskip("torch")
    blk = MiniLoopedBlock(dim=10, num_components=4, seed=3)
    torch.manual_seed(3)
    x0 = torch.randn(10)
    for passes in (1, 3, 4):
        est = jvp_vjp_spectral_gain(lambda z, p=passes: blk.rollout(z, passes=p), x0, power_iters=35, seed=passes)
        exact = explicit_jacobian_spectral_gain(lambda z, p=passes: blk.rollout(z, passes=p), x0)
        assert est == pytest.approx(exact, rel=1e-3)


def test_bpd_stability_routing_equal_compute():
    pytest.importorskip("torch")
    res = evaluate_bpd_stability_routing([101, 102], dim=12, num_components=6, top_k=3, passes=4)
    for seed_row in res["per_seed"]:
        for rname in ("stability_aware", "uniform", "shuffled", "gradient_based"):
            assert seed_row["routers"][rname]["active_components"] == 3
            assert np.isfinite(seed_row["routers"][rname]["pass4_jacobian_gain"])
    assert res["summary"]["stability_aware"]["pass4_gain_mean"] <= res["summary"]["uniform"]["pass4_gain_mean"] + 0.05


def test_erase_replay_frozen_and_free_running():
    rng = np.random.default_rng(5)
    wk = rng.normal(size=(64, 8))
    wk /= np.linalg.norm(wk, axis=1, keepdims=True)
    wg = rng.uniform(0.2, 0.8, size=(64, 8))
    wv = rng.normal(size=(64, 4))
    pk = np.tile([[0.6, 0.8, 0, 0, 0, 0, 0, 0], [0.8, 0.6, 0, 0, 0, 0, 0, 0]], (128, 1))
    pg = np.tile([[1.0, 0, 0, 0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0, 0, 0, 0]], (128, 1))

    rows_frozen = run_erase_replay_suite(wk, wg, wv, pk, pg, horizons=(256,), mode="frozen_trace")
    by_arm = {r["arm"]: r for r in rows_frozen}
    assert by_arm["A_native_asym"]["expansive_steps"] == 256
    assert by_arm["A_native_asym"]["final_log10_ratio"] > 5.0
    assert by_arm["C_scalar_key"]["expansive_steps"] == 0
    assert by_arm["F_aligned_residual"]["write_architecture"] == "aligned_residual"
    assert by_arm["G_native_reset"]["annihilated"] is True
    assert by_arm["H_erase_disabled"]["final_log10_ratio"] == pytest.approx(0.0, abs=1e-6)


def test_paired_bootstrap_ci():
    ci = paired_bootstrap_ci([0.95, 0.96, 0.94, 0.95], [0.50, 0.52, 0.49, 0.51])
    assert ci["mean_diff"] > 0.40
    assert ci["ci95_low"] > 0.35
    assert ci["wins"] == 4


def test_auditor_catches_leaked_path_and_seed(tmp_path: Path):
    exp_dir = Path(__file__).resolve().parents[1] / "experiments" / "stable_erase_native"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    import audit_se13_receipts as auditor

    # Create minimal mock files with a deliberate Windows path leak
    for name in ("SE13_ARCHITECTURE_MAP.md", "SE13_RESULTS.md"):
        (tmp_path / name).write_text("C:\\Users\\alice\\secret\n", encoding="utf-8")
    (tmp_path / "SE13_ERASE_REPLAY.jsonl").write_text(
        json.dumps({"note": "C:\\Users\\alice\\secret"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "SE13_NATIVE_PARITY.json").write_text(
        json.dumps(
            {
                "synthetic_fixture_65536": {
                    "status": "PASS_REPLAY",
                    "parity": {"passed": True},
                    "asym_first_nonfinite_fp32_fp64": [1282, 9845],
                    "asym_final_log10_ratio": 2063.6163895314694,
                },
                "architectures": {"demo": {"passed": True}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE13_RETENTION_RESULTS.json").write_text(
        json.dumps(
            {
                "stage9_durable_membrane_development": {
                    "summary": {
                        "membrane_total_false_admissions": 0,
                        "membrane_total_true_admissions": 1,
                        "membrane_total_true_attempts": 1,
                    }
                },
                "stage9_durable_membrane_confirmation": {
                    "summary": {
                        "membrane_total_false_admissions": 0,
                        "membrane_total_true_admissions": 1,
                        "membrane_total_true_attempts": 1,
                    }
                },
                "stage10_looped_bpd_jacobian": {"jvp_vjp_all_passed": True},
                "confirmation_gate_evaluation": {},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE13_TRAINING_COMPARISON.json").write_text(
        json.dumps(
            {
                "development": {"summary_by_arm": {"A": {"equalized_init_all_matched": True}}},
                "confirmation": {"summary_by_arm": {"A": {"equalized_init_all_matched": True}}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "SE13_RESOURCE_RECEIPTS.json").write_text(
        json.dumps(
            {
                "compute_policy": {
                    "device": "cpu_only",
                    "paid_inference_calls": 0,
                    "remote_downloads": 0,
                    "checkpoint_weights_modified": False,
                    "within_ram_budget": True,
                },
                "memory_mib": {"peak_rss_mib": 100.0},
            }
        ),
        encoding="utf-8",
    )
    res = auditor.audit_directory(tmp_path)
    assert res["status"] == "FAIL"
    leak_chk = next(c for c in res["checks"] if c["check"] == "scrubbed_no_private_paths_or_seeds")
    assert not leak_chk["passed"]
