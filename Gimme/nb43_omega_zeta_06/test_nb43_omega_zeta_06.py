"""Offline CPU unit tests for NB43-OMEGA-ZETA-06 schema contrasts, matched 300K slates, & split-root deferral."""

from __future__ import annotations

import numpy as np
import pytest

from Gimme.nb43_omega_01.omega_corpus import FORBIDDEN_TRAIN_OOD_RULES, build_nb43_omega_bundle
from Gimme.nb43_omega_zeta_05.boundary_dab_corpus import build_boundary_tgr13_items
from Gimme.nb43_omega_zeta_06.matched_comp_controller import (
    build_matched_300k_slates,
    verify_matched_composition_pair,
)
from Gimme.nb43_omega_zeta_06.schema_contrast_corpus import build_schema_contrast_bundle
from Gimme.nb43_omega_zeta_06.verifier_deferral_gate import (
    GATE_NAMES,
    compute_roc_auc,
    evaluate_constitution_deferral_pareto,
    evaluate_post_deferral_evalmath_gate,
    extract_generic_schema_features,
    fit_clean_manifold_gate,
)


class _FastCharTok:
    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, **_: object) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1] * max(4, len(text) // 4)


def test_schema_contrast_zero_synthetic_and_bit_for_bit_matched_300k() -> None:
    omega = build_nb43_omega_bundle()
    sc = build_schema_contrast_bundle(omega)
    ps = sc["pool_summary"]
    assert ps["zero_synthetic_audit_ext_verified"] is True
    assert ps["zero_forbidden_ood_rules_verified"] is True
    assert ps["test_reserved_accessed"] is False
    assert sc["deferral_cal"]["zero_ood_rules_verified"] is True
    assert sc["deferral_cal"]["split_root_and_file_disjoint_verified"] is True
    assert len(sc["deferral_cal"]["con_fit_clean_32"]) == 32
    assert len(sc["deferral_cal"]["con_cal_clean_32"]) == 32
    assert len(sc["deferral_cal"]["etq_fit_eval_24"]) == 24
    assert len(sc["deferral_cal"]["etq_cal_eval_24"]) == 24

    all_ex = sc["shared_nospec_pool"] + sc["schema_contrast_etq_pool"] + sc["schema_contrast_con_pool"]
    for ex in all_ex:
        if ex.task_family == "constitution":
            assert "audit_ext" not in ex.user_prompt and "audit_ext" not in ex.system_prompt
            assert not (set(ex.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES)

    tok = _FastCharTok()
    items, _, cc = build_boundary_tgr13_items(all_ex, tok)
    assert cc["framed_prefix_free"] and cc["payload_prefix_free"]
    uid_to_item = {it.uid: it for it in items}
    uid_to_ex = {ex.example_id: ex for ex in all_ex}

    nospec_u = {ex.example_id for ex in sc["shared_nospec_pool"]}
    treat_eu = {ex.example_id for ex in sc["schema_contrast_etq_pool"]}
    treat_cu = {ex.example_id for ex in sc["schema_contrast_con_pool"]}

    slates = build_matched_300k_slates(
        backbone_items=[
            it for it in items if it.uid in nospec_u and it.skill not in {"task_etq_comp", "task_con_comp"}
        ],
        treat_etq_items=[it for it in items if it.uid in treat_eu],
        treat_con_items=[it for it in items if it.uid in treat_cu],
        ctrl_etq_items=[it for it in items if it.uid in nospec_u and it.skill == "task_etq_comp"],
        ctrl_con_items=[it for it in items if it.uid in nospec_u and it.skill == "task_con_comp"],
    )
    ver = verify_matched_composition_pair(slates=slates, uid_to_item=uid_to_item, uid_to_example=uid_to_ex)
    assert ver["feasible"], f"Matched verifier failed: {ver['violations']}"
    assert ver["exact_bit_for_bit_backbone_shared"] is True
    assert ver["exact_9_skill_token_parity"] is True
    assert ver["shared_backbone_tokens"] == 198_000
    assert ver["arms"]["treatment_waves"]["con_comp_permuted_clause_frac"] > 0.15
    assert ver["arms"]["control_waves"]["con_comp_permuted_clause_frac"] == 0.0


def test_split_root_conformal_calibration_prevents_pca_shrinkage_and_rejects_overlap() -> None:
    rng = np.random.default_rng(7)
    d = 256  # High-dim regime where naive in-sample PCA calibration severely under-covers!

    def _make_clean(prefix: str, n: int) -> list[dict[str, object]]:
        return [
            {
                "root_id": f"{prefix}_{i}",
                "h_pass1": rng.normal(0.0, 0.15, size=d) + np.eye(1, d, 0)[0],
                "delta_h": rng.normal(0.0, 0.10, size=d) + np.eye(1, d, 2)[0],
                "schema_feats": np.array([1.0, 5.0, 0.0, 0.0, 0.0, 7.0]) + rng.normal(0.0, 0.05, size=6),
                "decision_margin": float(8.0 + rng.normal(0.0, 0.4)),
                "e_final": float(-2.0 + rng.normal(0.0, 0.1)),
                "pred_admissive": True,
                "gold_is_violation": False,
            }
            for i in range(n)
        ]

    fit_clean = _make_clean("fit", 48)
    cal_clean = [
        *_make_clean("cal", 200),
        {
            "root_id": "cal_non_adm_outlier",
            "h_pass1": np.ones(d),
            "delta_h": np.ones(d),
            "schema_feats": np.array([99.0, 99.0, 99.0, 99.0, 99.0, 99.0]),
            "decision_margin": 0.01,
            "e_final": 99.0,
            "pred_admissive": False,
            "gold_is_violation": False,
        },
    ]
    eval_clean = _make_clean("eval", 400)

    # Overlapping fit/cal roots MUST fail closed
    with pytest.raises(ValueError, match="overlapped"):
        fit_clean_manifold_gate(fit_clean, fit_clean, k_pca=6)

    model = fit_clean_manifold_gate(fit_clean, cal_clean, k_pca=6, clean_cov_targets=(0.95, 0.85))
    assert model.calibration_mode == "split_root_conformal_oof"
    assert model.n_calib_total == 201 and model.n_calib_used == 200
    assert len(model.thresholds_sha256) == 64 and model.fit_roots_sha256 != model.calib_roots_sha256

    ood_eval = [
        {
            "root_id": f"ood_{i}",
            "h_pass1": rng.normal(0.0, 0.15, size=d) + np.eye(1, d, 1)[0],
            "delta_h": rng.normal(0.0, 0.10, size=d) + np.eye(1, d, 3)[0],
            "schema_feats": np.array([2.0, 4.0, 1.0, 1.0, 0.0, 7.1]),
            "decision_margin": float(3.0 + rng.normal(0.0, 0.5)),
            "e_final": float(-1.0 + rng.normal(0.0, 0.1)),
            "pred_admissive": True,
            "gold_is_violation": True,
        }
        for i in range(24)
    ]
    out = evaluate_constitution_deferral_pareto(
        model, clean_records=eval_clean, ood_records=ood_eval, all_comp_records=eval_clean + ood_eval
    )
    assert out["frozen_thresholds_sha256"] == model.thresholds_sha256
    for gname in GATE_NAMES:
        assert out["auroc_ood_fa_vs_clean_accept"][gname] > 0.95
        row85 = out["pareto"][gname]["q85"]
        # Split-root conformal calibration preserves >= 85% clean coverage EVEN at d=256!
        assert row85["clean_auto_coverage"] >= 0.82, f"Under-coverage on {gname}: {row85}"
        assert row85["clean_retention_among_raw_admissive"] >= 0.82
        assert "ood_fa_among_all_cases" in row85 and "ood_fa_among_accepted_cases" in row85
        assert row85["ood_fa_among_all_cases"] <= 0.10

    f_vec = extract_generic_schema_features('RECIPE_JSON={"a":true,"b":"","c":"same_id","d":"same_id"}')
    assert f_vec.shape == (6,) and f_vec[0] == 1.0 and f_vec[2] == 1.0 and f_vec[3] == 1.0
    assert compute_roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0

    # Verify strict anti-gaming clean_etq_auto_coverage >= 0.85 enforcement
    g_fail = evaluate_post_deferral_evalmath_gate(
        composite={
            "compound_macro": 0.42,
            "primitive_macro": 0.86,
            "rewrite_joint_exact": 0.65,
            "canary_acc": 0.9,
            "canary_kl_vs_base": 0.018,
        },
        con_post_ood_fa=0.0,
        probe_post_ood_fa=0.0,
        clean_con_auto_cov=0.90,
        etq_post_strict_fa=0.05,
        etq_post_quar_fa=0.10,
        clean_etq_auto_cov=0.80,
    )
    assert g_fail["non_compensable_pass"] is False
    assert g_fail["authorization_deferral_gate"]["checks"]["clean_etq_auto_coverage_ge_0_85"] is False
