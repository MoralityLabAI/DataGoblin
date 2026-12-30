"""Comprehensive unit & offline CPU dry-run tests for NANCLOUD-01 Unified Rei Specialist Foundry."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from research.nancloud_01 import ALL_ROUTER_ARMS, SPECIALIST_ADAPTER_NAMES, SPECIALIST_ROLES
from research.nancloud_01.governance_and_telemetry import (
    NanCloudGovernanceBoundary,
    available_observer_telemetry_priors,
    evaluate_nancloud_promotion_gate,
)
from research.nancloud_01.harness_registry import (
    UnifiedHarnessRegistry,
    audit_nancloud_security_hygiene,
    verify_registry_item,
)
from research.nancloud_01.visit_router import (
    NanCloudVisitRouter,
    SixCodaVisitCalibrator,
    compute_expert_marginal_value,
)
from research.nancloud_01.visit_router import (
    test_cross_pass_transport_nb43 as measure_cross_pass_transport,
)

NANCLOUD_DIR = Path(__file__).resolve().parents[1] / "research" / "nancloud_01"


def test_unified_registry_root_dedup_native_verifiers_and_zero_sealed_reads() -> None:
    env_cb = os.environ.get("NANCLOUD_CB_EXAMPLES_DIR")
    cb_dir = Path(env_cb) if env_cb else None
    reg = UnifiedHarnessRegistry(cb_examples_dir=cb_dir if (cb_dir and cb_dir.is_dir()) else None, seed=20261231)
    splits = reg.build_deduplicated_splits(
        train_per_role=12, cal_per_role=3, dev_per_role=4, eval_per_role=4, c2_train=12, c2_eval=6
    )
    manifest = reg.export_manifest()
    cust = manifest["deduplication_and_custody"]
    assert cust["pairwise_root_and_fingerprint_overlaps"] == 0
    assert cust["sealed_reads"] == 0
    assert set(SPECIALIST_ROLES) == {
        "research",
        "tool_execution",
        "retrieval",
        "curation",
        "navigation",
        "verification",
    }

    # Every gold response across eval_confirm and eval_c2 MUST pass its own native exact verifier,
    # and corrupted/garbage outputs MUST fail!
    for sp_name in ("eval_confirm", "eval_c2"):
        for it in splits[sp_name]:
            ok_res = verify_registry_item(it, it.gold_response)
            assert ok_res.passed, f"Gold failed native verifier on {it.item_id} ({it.adapter_id}): {ok_res}"
            bad_res = verify_registry_item(it, "not valid json")
            assert not bad_res.passed and not bad_res.parse_ok


def test_security_hygiene_no_legacy_gb5_cli_inheritance() -> None:
    audit = audit_nancloud_security_hygiene(NANCLOUD_DIR)
    assert audit["passed"], f"Security findings: {audit['findings']}"
    assert audit["legacy_gb5_cli_inherited"] is False


def test_telemetry_priors_and_monotone_human_gate() -> None:
    priors = available_observer_telemetry_priors()
    assert priors["native_verifiers_authoritative"] is True
    assert priors["centibeige"]["status"] == "AVAILABLE_INGESTED"
    assert priors["nanbeholder"]["waiting_for_50m_observer"] is False

    b = NanCloudGovernanceBoundary()
    gate = evaluate_nancloud_promotion_gate(
        boundary=b,
        base_weights_sha_before="abc",
        base_weights_sha_after="abc",
        rollback_max_logit_diff=0.0,
        c2_to_c1_rollback_diff=0.0,
        sealed_reads=0,
        root_overlap_count=0,
        legacy_cli_security_clean=True,
        eval_pass_rate=0.80,
        base_pass_rate=0.30,
        retention_canary_rate=0.90,
        c1_retention_delta=0.0,
    )
    assert gate["all_technical_gates_passed"] is True
    assert gate["lifecycle_state"] == "QUALIFIED_AWAITING_HUMAN_PROMOTION"
    assert gate["human_approved"] is False
    assert gate["autonomous_deployment_blocked"] is True

    with pytest.raises(RuntimeError):
        evaluate_nancloud_promotion_gate(
            boundary=b,
            base_weights_sha_before="abc",
            base_weights_sha_after="abc",
            rollback_max_logit_diff=0.0,
            c2_to_c1_rollback_diff=0.0,
            sealed_reads=0,
            root_overlap_count=0,
            legacy_cli_security_clean=True,
            eval_pass_rate=0.80,
            base_pass_rate=0.30,
            retention_canary_rate=0.90,
            c1_retention_delta=0.0,
            human_approval_signature="forged",
        )


def test_visit_aware_pass_switching_and_exact_zero_rollback() -> None:
    torch = pytest.importorskip("torch")
    from research.nancloud_01.nanbeige43_rei_engine import (
        MockCharTokenizer,
        MockNanbeige43,
        NanCloudAdapterBank,
        forward_two_pass_nanbeige43,
    )

    torch.manual_seed(7)
    model = MockNanbeige43(vocab_size=128, d=32, n_layers=6)
    tok = MockCharTokenizer()
    bank = NanCloudAdapterBank(model, rank=4, alpha=8.0)
    sha0 = bank.hash_frozen_base_weights()
    ids = torch.tensor([tok.encode("test visit-aware pass routing")], dtype=torch.long)

    with torch.no_grad():
        base_lg, _, _ = forward_two_pass_nanbeige43(model, ids, bank=bank, pass_weights=({}, {}))
    bank.add_adapter("rei_research", seed=1)
    bank.add_adapter("rei_verification", seed=2)
    # Perturb B matrices away from zero to verify pass-specific switching actually changes output
    with torch.no_grad():
        for w in bank.wrappers.values():
            w.lora_B["rei_research"].fill_(0.05)
            w.lora_B["rei_verification"].fill_(-0.05)
        lg_same, _, _ = forward_two_pass_nanbeige43(
            model, ids, bank=bank, pass_weights=({"rei_research": 1.0}, {"rei_research": 1.0})
        )
        lg_cross, _, _ = forward_two_pass_nanbeige43(
            model, ids, bank=bank, pass_weights=({"rei_research": 1.0}, {"rei_verification": 1.0})
        )
        assert float((lg_same - lg_cross).abs().max().item()) > 1e-4

        bank.rollback_to_base()
        rb_lg, _, _ = forward_two_pass_nanbeige43(model, ids, bank=bank, pass_weights=({}, {}))
        assert float((rb_lg - base_lg).abs().max().item()) == 0.0
    assert bank.hash_frozen_base_weights() == sha0


def test_six_coda_calibrator_router_and_marginal_value() -> None:
    rng = np.random.default_rng(42)
    H_cal = rng.normal(scale=0.3, size=(36, 6, 32))
    for i in range(36):
        arm_j = 1 + (i % len(SPECIALIST_ADAPTER_NAMES))
        H_cal[i, :, arm_j] += 4.0
    # Inject synthetic cross-pass scale jump and rotation
    H_cal[:, 5, :] = H_cal[:, 2, :] * 5.0 + rng.normal(scale=0.3, size=(36, 32))
    cal = SixCodaVisitCalibrator(k_per_visit=6)
    summary = cal.fit_blind(H_cal)
    assert summary["cross_loop_exit_rms_ratio_p1_over_p0"] > 3.0
    tr = measure_cross_pass_transport(H_cal[:, 2, :], H_cal[:, 5, :], rank=6)
    assert tr["transport_invariant_hypothesis_supported"] is False

    # Construct cleanly separable per-specialist utilities on synthetic dev/eval
    n_dev, n_eval = 36, 36
    H_dev = rng.normal(scale=0.3, size=(n_dev, 6, 32))
    H_ev = rng.normal(scale=0.3, size=(n_eval, 6, 32))
    U_dev = np.zeros((n_dev, len(ALL_ROUTER_ARMS)), dtype=np.float64)
    U_ev = np.zeros((n_eval, len(ALL_ROUTER_ARMS)), dtype=np.float64)
    for i in range(n_dev):
        arm_j = 1 + (i % len(SPECIALIST_ADAPTER_NAMES))
        H_dev[i, :, arm_j] += 4.0
        U_dev[i, arm_j] = 1.0
    for i in range(n_eval):
        arm_j = 1 + (i % len(SPECIALIST_ADAPTER_NAMES))
        H_ev[i, :, arm_j] += 4.0
        U_ev[i, arm_j] = 1.0

    X_p0_dev = cal.transform(H_dev, visit_indices=(0, 1, 2))
    X_full_dev = cal.transform(H_dev, visit_indices=(0, 1, 2, 3, 4, 5))
    X_p0_ev = cal.transform(H_ev, visit_indices=(0, 1, 2))
    X_full_ev = cal.transform(H_ev, visit_indices=(0, 1, 2, 3, 4, 5))

    router = NanCloudVisitRouter("test_router", arm_names=ALL_ROUTER_ARMS, l2_reg=1.0)
    router.fit(X_p0_dev, X_full_dev, U_dev)
    idx = router.route_discrete_indices(X_full_ev)
    acc = float(np.mean([U_ev[i, int(idx[i])] for i in range(n_eval)]))
    assert acc >= 0.85

    pw_cp, pairs_cp = router.route_top2_cross_pass(X_p0_ev, X_full_ev, always_pair_distinct=True)
    assert len(pw_cp) == n_eval and all(a0 != a1 for a0, a1 in pairs_cp)

    mv = compute_expert_marginal_value(
        X_p0_dev, X_full_dev, U_dev, X_full_ev, U_ev, arm_names=ALL_ROUTER_ARMS, l2_reg=1.0
    )
    assert mv["full_bank_discrete_pass_rate"] >= 0.85
    assert all(mv["per_expert"][a]["marginal_value_delta"] > 0.0 for a in SPECIALIST_ADAPTER_NAMES)


def test_end_to_end_cpu_dry_run_pipeline() -> None:
    pytest.importorskip("torch")
    from research.nancloud_01.run_nancloud_01 import run_nancloud_campaign

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        res = run_nancloud_campaign(
            mode="cpu_dry_run",
            model_dir=None,
            cache_dir=td_p / "cache",
            cb_examples_dir=None,
            lease_id="cpu_dry_run",
            out_receipts_dir=td_p / "receipts",
            train_per_role=4,
            cal_per_role=2,
            dev_per_role=2,
            eval_per_role=2,
            c2_train=6,
            c2_eval=6,
            epochs=1,
        )
        assert res["base_weights_bit_identical"] is True
        assert res["final_rollback_max_logit_diff"] == 0.0
        assert res["cycle2_to_cycle1_modular_rollback_max_logit_diff"] == 0.0
        assert res["human_promotion_gate"]["human_approved"] is False
        assert res["human_promotion_gate"]["autonomous_deployment_blocked"] is True
        prov = json.loads((td_p / "receipts" / "adapter_provenance_manifest.json").read_text(encoding="utf-8"))
        assert len(prov["adapters"]) == 9  # 6 specialists + c1_sft + c2_from_base + c2_on_c1_sft
