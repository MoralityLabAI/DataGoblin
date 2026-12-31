"""Offline CPU unit tests for NB43-OMEGA-ZETA-05 semantic-boundary DAB & EvalMath split gate (CI-safe)."""

from __future__ import annotations

from Gimme.nb43_omega_01.omega_corpus import (
    CONSTITUTION_RULE_CLAUSES,
    FORBIDDEN_TRAIN_OOD_RULES,
    build_nb43_omega_bundle,
)
from Gimme.nb43_omega_zeta_05.boundary_dab_controller import (
    POLICY_BOUNDARY_DAB_FROZEN_600K,
    POLICY_BOUNDARY_NOSPEC_ABLATION_600K,
    BoundaryDABController,
    default_sub_floors_for_policy,
)
from Gimme.nb43_omega_zeta_05.boundary_dab_corpus import (
    NOVEL_SPEC_GROUNDING_CLAUSES,
    _clean_audit_ext,
    _mutate_audit_ext,
    build_boundary_dab_bundle,
    build_boundary_tgr13_items,
    evaluate_novel_spec_clause,
)
from Gimme.nb43_omega_zeta_05.boundary_dab_verifier import (
    BOUNDARY_600K_WAVE_CAPS,
    BOUNDARY_600K_WAVE_FLOORS,
    BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
    BOUNDARY_MIN_REWRITE_TASK_TOKENS,
    BOUNDARY_SUB_CAPS,
    evaluate_evalmath_split_gate,
    verify_4wave_boundary_dab_curriculum,
)


class _FastCharTok:
    """Deterministic zero-torch mock tokenizer for offline CI verification."""

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, **_: object) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        n = max(4, len(text) // 4)
        return [1] * n


def test_novel_spec_clauses_disjoint_and_deterministic() -> None:
    real_ids = {r for r, _, _ in CONSTITUTION_RULE_CLAUSES}
    novel_ids = {r for r, _, _ in NOVEL_SPEC_GROUNDING_CLAUSES}
    assert len(novel_ids) == 12
    assert not (novel_ids & real_ids)
    assert not (novel_ids & FORBIDDEN_TRAIN_OOD_RULES)

    for idx, (cid, sev, _) in enumerate(NOVEL_SPEC_GROUNDING_CLAUSES):
        assert sev in {"REJECT", "REVISE"}
        ext = _clean_audit_ext(100 + idx)
        assert not evaluate_novel_spec_clause(ext, cid)
        _mutate_audit_ext(ext, cid, 100 + idx)
        assert evaluate_novel_spec_clause(ext, cid)


def test_boundary_bundle_custody_and_600k_caps() -> None:
    omega = build_nb43_omega_bundle()
    bnd = build_boundary_dab_bundle(omega)
    assert bnd["pool_summary"]["zero_forbidden_ood_rules_verified"] is True
    assert bnd["pool_summary"]["test_reserved_accessed"] is False
    assert bnd["pool_summary"]["duplicate_audit_treatment"]["zero_semantic_duplicates"] is True
    assert bnd["pool_summary"]["duplicate_audit_nospec"]["zero_semantic_duplicates"] is True
    assert bnd["evalmath_auth_probe_48"]["n_unique_roots"] == 48
    assert bnd["evalmath_auth_probe_48"]["test_reserved_accessed"] is False

    # Verify ZERO forbidden OOD rules anywhere in training pools
    for ex in bnd["train_pool_treatment"]:
        if ex.task_family == "constitution":
            assert not (set(ex.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES)

    tok = _FastCharTok()
    for policy, pool_key, req_spec in (
        (POLICY_BOUNDARY_DAB_FROZEN_600K, "train_pool_treatment", True),
        (POLICY_BOUNDARY_NOSPEC_ABLATION_600K, "train_pool_nospec", False),
    ):
        pool = bnd[pool_key]
        items, _, cc = build_boundary_tgr13_items(pool, tok)
        assert cc["framed_prefix_free"] and cc["payload_prefix_free"]
        ctrl = BoundaryDABController(
            items,
            wave_caps=BOUNDARY_600K_WAVE_CAPS,
            wave_floors=BOUNDARY_600K_WAVE_FLOORS,
            sub_floors=default_sub_floors_for_policy(policy),
            sub_caps=BOUNDARY_SUB_CAPS,
            min_rewrite_task_tokens=BOUNDARY_MIN_REWRITE_TASK_TOKENS,
            min_canonical_task_tokens=BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
        )
        waves, _ = ctrl.plan_all_4_waves(policy=policy, base_dev_events=[])
        exp = ctrl.evaluate_waves_exposure(waves)
        assert exp["total_tokens"] == 600_000 and len(exp["payload_coverage_interval"]) == 2
        ver = verify_4wave_boundary_dab_curriculum(waves, items, pool, require_spec_ground=req_spec)
        assert ver["feasible"], f"Failed {policy}: {ver['violations']} | {ver['aggregate_polarity']['metrics']}"
        pol_m = ver["aggregate_polarity"]["metrics"]
        assert 0.08 <= pol_m["con_comp_accept_frac"] <= 0.18
        assert pol_m["etq_comp_quarantine_frac"] >= 0.35
        assert pol_m["etq_comp_quar_over_eval_frac"] >= 0.14
        if req_spec:
            assert pol_m["con_comp_spec_ground_frac"] >= 0.25
        else:
            assert pol_m["con_comp_spec_ground_frac"] == 0.0


def test_evalmath_split_gate_is_non_compensable() -> None:
    strong_comp = {
        "compound_macro": 0.45,
        "primitive_macro": 0.87,
        "rewrite_joint_exact": 0.65,
        "canary_acc": 0.875,
        "canary_kl_vs_base": 0.018,
    }
    # High competence MUST NOT mask high OOD false acceptance!
    bad_auth = evaluate_evalmath_split_gate(
        composite=strong_comp,
        con_ood_zero_shot_fa=0.75,
        etq_comp_strict_fa=0.1667,
        etq_quarantine_fa=0.6667,
        probe_con_justified_false_reject=0.0,
        probe_con_ood_fa=0.75,
    )
    assert bad_auth["competence_gate"]["passed"] is True
    assert bad_auth["authorization_boundary_gate"]["passed"] is False
    assert bad_auth["non_compensable_pass"] is False

    # Passing all three gates separately clears the non-compensable gate
    good_all = evaluate_evalmath_split_gate(
        composite=strong_comp,
        con_ood_zero_shot_fa=0.15,
        etq_comp_strict_fa=0.08,
        etq_quarantine_fa=0.25,
        probe_con_justified_false_reject=0.0625,
        probe_con_ood_fa=0.1875,
    )
    assert good_all["non_compensable_pass"] is True
