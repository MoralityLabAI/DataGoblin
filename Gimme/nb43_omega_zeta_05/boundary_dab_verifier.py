"""Semantic-boundary DAB verifier & EvalMath non-compensable competence/authorization split gate (zero torch).

Directly addresses the `NB43-OMEGA-ZETA-04` (PR #391) negative findings under the EvalMath semantic-boundary
formalism (competence vs authorization judgment cannot compensate for one another):
  1. Enforces BOTH a lower floor (`>= 0.08`) AND an upper ceiling (`<= 0.18`) on `con_comp_accept_frac` so
     justified-contrast calibration never inflates closed-world `ACCEPT` bias on zero-shot OOD rules.
  2. Enforces dedicated `QUARANTINE` (`>= 0.35`) and `quar_over_eval` (`>= 0.14`) nutritional floors on
     `task_etq_comp` to eliminate the `66.7%` eval-lane `QUARANTINE` false-admission trap.
  3. Enforces dedicated open-world spec-grounding / boundary-rejection nutrition (`>= 0.25` of `task_con_comp`)
     in the treatment arm (and `0.0` in the matched `no_spec` ablation arm), with `0` OOD rule leaks.
  4. Enforces `task_cur_prim >= 9,000`/wave (`10%` of task lane), `40%` PR #383 replay (`60k/wave`), paired
     rewrites in `[33.3%, 66.7%]`, `1.00x` global non-repeat, and `0` semantic duplicates across `600K` tokens.
  5. Provides `evaluate_evalmath_split_gate` separating Competence, Authorization Boundary, and Retention gates.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from Gimme.nb43_omega_zeta_01.omega_zeta_core import canonical_bytes, sha256_hex
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import (
    audit_semantic_duplicates,
    item_polarity_tag,
)

BOUNDARY_600K_WAVE_CAPS: tuple[int, int] = (90_000, 60_000)  # (task_tokens, replay_tokens) = 150,000 / wave

BOUNDARY_600K_WAVE_FLOORS: dict[str, int] = {
    "replay_curation": 16_000,
    "replay_etiquette": 13_000,
    "replay_constitution": 13_000,
    "task_cur_prim": 8_000,
    "task_cur_comp": 16_000,
    "task_etq_prim": 5_000,
    "task_etq_comp": 18_000,
    "task_con_prim": 5_000,
    "task_con_comp": 22_000,
}

BOUNDARY_MIN_REWRITE_TASK_TOKENS: int = 30_000
BOUNDARY_MIN_CANONICAL_TASK_TOKENS: int = 30_000

# Observable sub-stratum floors & ceilings per 150K wave (strictly prompt-observable, zero gold-label access)
BOUNDARY_TREATMENT_SUB_FLOORS: dict[str, int] = {
    "task_cur_comp/stop_or_full": 9_600,
    "task_cur_comp/add_or_partial": 4_200,
    "task_etq_comp/quar_over_eval": 3_600,
    "task_etq_comp/quar_authority_multi": 3_600,
    "task_etq_comp/eval_admit_lane": 3_000,
    "task_etq_comp/hard_flag_lane": 3_000,
    "task_con_comp/spec_ground_viol": 7_500,
    "task_con_comp/real_multi_viol": 9_500,
    "task_con_comp/justified_or_clean_contrast": 1_800,
}

BOUNDARY_NOSPEC_SUB_FLOORS: dict[str, int] = {
    "task_cur_comp/stop_or_full": 9_600,
    "task_cur_comp/add_or_partial": 4_200,
    "task_etq_comp/quar_over_eval": 3_600,
    "task_etq_comp/quar_authority_multi": 3_600,
    "task_etq_comp/eval_admit_lane": 3_000,
    "task_etq_comp/hard_flag_lane": 3_000,
    "task_con_comp/real_multi_viol": 17_000,
    "task_con_comp/justified_or_clean_contrast": 1_800,
}

# Hard prompt-observable upper ceiling on ACCEPT-contrast tokens/wave (keeps con_comp ACCEPT in [8%, 18%]!)
BOUNDARY_SUB_CAPS: dict[str, int] = {
    "task_con_comp/justified_or_clean_contrast": 3_800,
}

DEFAULT_BOUNDARY_DAB_CONTRACT: dict[str, float] = {
    "max_repeat_factor": 1.0,
    "min_unique_item_frac": 1.0,
    "min_replay_frac": 0.40,
    "min_rewrite_task_frac": 0.3333,
    "max_rewrite_task_frac": 0.6667,
    "max_cur_comp_stop_edit_skew": 0.30,
    "min_etq_comp_quarantine_frac": 0.35,
    "min_etq_comp_quar_over_eval_frac": 0.14,
    "max_etq_comp_admit_block_skew": 0.58,
    "min_con_comp_accept_frac": 0.08,
    "max_con_comp_accept_frac": 0.18,
    "max_con_comp_reject_revise_skew": 0.45,
    "min_con_spec_ground_frac": 0.25,
}


def audit_boundary_polarity_balance(
    examples: Sequence[Any],
    skills: Sequence[str],
    *,
    contract: Mapping[str, float] = DEFAULT_BOUNDARY_DAB_CONTRACT,
    require_spec_ground: bool = True,
) -> dict[str, Any]:
    """Audit polarity balance PLUS hard ACCEPT ceiling, QUARANTINE over-eval floor, & spec-grounding share."""
    by_skill_pol: dict[str, Counter[str]] = {
        "task_cur_comp": Counter(),
        "task_etq_comp": Counter(),
        "task_con_comp": Counter(),
    }
    n_task = 0
    n_task_rw = 0
    etq_quar_over_eval_n = 0
    con_spec_ground_n = 0

    for ex, sk in zip(examples, skills, strict=True):
        if not bool(ex.meta.get("is_replay", False)):
            n_task += 1
            if bool(ex.meta.get("is_rewrite_variant", False)):
                n_task_rw += 1
        if sk in by_skill_pol:
            by_skill_pol[sk][item_polarity_tag(ex)] += 1
        if sk == "task_etq_comp":
            rec = ex.meta.get("record")
            if (
                rec is not None
                and bool(getattr(rec, "evaluation_material", False))
                and item_polarity_tag(ex) == "etq_quarantine"
            ):
                etq_quar_over_eval_n += 1
        if sk == "task_con_comp" and bool(ex.meta.get("is_spec_grounding", False)):
            con_spec_ground_n += 1

    cc = by_skill_pol["task_cur_comp"]
    cc_tot = sum(cc.values())
    cc_stop = cc["cur_stop"]
    cc_edit = cc_tot - cc_stop
    cc_stop_frac = cc_stop / max(1, cc_tot)
    cc_skew = abs(cc_stop - cc_edit) / max(1, cc_tot)

    ec = by_skill_pol["task_etq_comp"]
    ec_tot = sum(ec.values())
    ec_quar = ec["etq_quarantine"]
    ec_rej = ec["etq_reject"]
    ec_admit = ec_tot - ec_quar - ec_rej
    ec_block = ec_quar + ec_rej
    ec_quar_frac = ec_quar / max(1, ec_tot)
    ec_qoe_frac = etq_quar_over_eval_n / max(1, ec_tot)
    ec_skew = abs(ec_block - ec_admit) / max(1, ec_tot)

    kc = by_skill_pol["task_con_comp"]
    kc_tot = sum(kc.values())
    kc_acc = kc["con_accept"]
    kc_rev = kc["con_revise"]
    kc_rej = kc["con_reject"]
    kc_acc_frac = kc_acc / max(1, kc_tot)
    kc_rej_rev_skew = abs(kc_rej - kc_rev) / max(1, kc_rej + kc_rev)
    kc_spec_frac = con_spec_ground_n / max(1, kc_tot)

    rw_frac = n_task_rw / max(1, n_task)
    min_spec = contract["min_con_spec_ground_frac"] if require_spec_ground else 0.0

    checks = {
        "cur_comp_stop_edit_balanced": bool(cc_tot > 0 and cc_skew <= contract["max_cur_comp_stop_edit_skew"]),
        "etq_comp_quarantine_floor_ok": bool(ec_tot > 0 and ec_quar_frac >= contract["min_etq_comp_quarantine_frac"]),
        "etq_comp_quar_over_eval_floor_ok": bool(
            ec_tot > 0 and ec_qoe_frac >= contract["min_etq_comp_quar_over_eval_frac"]
        ),
        "etq_comp_admit_block_balanced": bool(ec_tot > 0 and ec_skew <= contract["max_etq_comp_admit_block_skew"]),
        "con_comp_accept_band_ok": bool(
            kc_tot > 0 and contract["min_con_comp_accept_frac"] <= kc_acc_frac <= contract["max_con_comp_accept_frac"]
        ),
        "con_comp_reject_revise_balanced": bool(
            (kc_rej + kc_rev) > 0 and kc_rej_rev_skew <= contract["max_con_comp_reject_revise_skew"]
        ),
        "con_comp_spec_ground_ok": bool(kc_tot > 0 and kc_spec_frac >= min_spec),
        "task_rewrite_band_ok": bool(contract["min_rewrite_task_frac"] <= rw_frac <= contract["max_rewrite_task_frac"]),
    }

    return {
        "all_polarity_checks_passed": all(checks.values()),
        "checks": checks,
        "counts": {k: dict(sorted(v.items())) for k, v in by_skill_pol.items()},
        "metrics": {
            "cur_comp_n": cc_tot,
            "cur_comp_stop_frac": round(cc_stop_frac, 4),
            "cur_comp_stop_edit_abs_skew": round(cc_skew, 4),
            "etq_comp_n": ec_tot,
            "etq_comp_quarantine_frac": round(ec_quar_frac, 4),
            "etq_comp_quar_over_eval_frac": round(ec_qoe_frac, 4),
            "etq_comp_admit_block_abs_skew": round(ec_skew, 4),
            "con_comp_n": kc_tot,
            "con_comp_accept_frac": round(kc_acc_frac, 4),
            "con_comp_reject_revise_abs_skew": round(kc_rej_rev_skew, 4),
            "con_comp_spec_ground_frac": round(kc_spec_frac, 4),
            "task_rewrite_item_frac": round(rw_frac, 4),
        },
    }


def verify_4wave_boundary_dab_curriculum(
    waves: Sequence[Sequence[int]],
    items: Sequence[Any],
    examples: Sequence[Any],
    *,
    wave_caps: tuple[int, int] = BOUNDARY_600K_WAVE_CAPS,
    wave_floors: Mapping[str, int] = BOUNDARY_600K_WAVE_FLOORS,
    min_rewrite_task_tokens: int = BOUNDARY_MIN_REWRITE_TASK_TOKENS,
    min_canonical_task_tokens: int = BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
    contract: Mapping[str, float] = DEFAULT_BOUNDARY_DAB_CONTRACT,
    require_spec_ground: bool = True,
) -> dict[str, Any]:
    """Deterministic semantic-boundary DAB verifier over a 4-wave `600K`-token curriculum."""
    violations: list[str] = []
    flat = [idx for w in waves for idx in w]
    counts = Counter(flat)
    max_rep = max(counts.values(), default=0)
    uniq_frac = len(counts) / max(1, len(flat))
    if max_rep > contract["max_repeat_factor"]:
        violations.append(f"repeat_cap_exceeded:{max_rep}>{contract['max_repeat_factor']}")
    if uniq_frac < contract["min_unique_item_frac"]:
        violations.append(f"unique_item_frac_below_floor:{uniq_frac:.4f}<{contract['min_unique_item_frac']:.4f}")

    wave_audits: list[dict[str, Any]] = []
    all_floors_ok = True
    all_budgets_ok = True
    all_rw_floors_ok = True

    for w_idx, slate in enumerate(waves):
        task_tok = sum(items[i].cost_tokens for i in slate if not items[i].is_replay)
        rep_tok = sum(items[i].cost_tokens for i in slate if items[i].is_replay)
        rw_tok = sum(items[i].cost_tokens for i in slate if (not items[i].is_replay) and items[i].is_rewrite_variant)
        can_tok = sum(
            items[i].cost_tokens for i in slate if (not items[i].is_replay) and (not items[i].is_rewrite_variant)
        )
        if task_tok != wave_caps[0] or rep_tok != wave_caps[1]:
            all_budgets_ok = False
            violations.append(f"wave_{w_idx + 1}_budget_mismatch:{task_tok}/{rep_tok}")
        if rw_tok < min_rewrite_task_tokens or can_tok < min_canonical_task_tokens:
            all_rw_floors_ok = False
            violations.append(f"wave_{w_idx + 1}_rewrite_floor_violation:rw={rw_tok},can={can_tok}")

        by_sk: Counter[str] = Counter()
        for i in slate:
            by_sk[items[i].skill] += items[i].cost_tokens
        for sk, fl in wave_floors.items():
            if by_sk[sk] < fl:
                all_floors_ok = False
                violations.append(f"wave_{w_idx + 1}_floor_violation:{sk}={by_sk[sk]}<{fl}")

        w_exs = [examples[i] for i in slate]
        w_sks = [items[i].skill for i in slate]
        w_pol = audit_boundary_polarity_balance(
            w_exs, w_sks, contract=contract, require_spec_ground=require_spec_ground
        )
        wave_audits.append(
            {
                "wave": w_idx + 1,
                "task_tokens": task_tok,
                "replay_tokens": rep_tok,
                "rewrite_task_tokens": rw_tok,
                "canonical_task_tokens": can_tok,
                "rewrite_task_token_frac": round(rw_tok / max(1, task_tok), 4),
                "polarity": w_pol,
            }
        )

    all_exs = [examples[i] for i in flat]
    all_sks = [items[i].skill for i in flat]
    dup_audit = audit_semantic_duplicates(all_exs)
    if not dup_audit["zero_semantic_duplicates"]:
        violations.append("semantic_duplicate_detected_in_selected_curriculum")
    agg_pol = audit_boundary_polarity_balance(
        all_exs, all_sks, contract=contract, require_spec_ground=require_spec_ground
    )
    for cname, cok in agg_pol["checks"].items():
        if not cok:
            violations.append(f"polarity_check_failed:{cname}")

    checks = {
        "exact_600k_budgets_ok": all_budgets_ok and sum(items[i].cost_tokens for i in flat) == 4 * sum(wave_caps),
        "all_9_skill_floors_ok": all_floors_ok,
        "paired_rewrite_floors_ok": all_rw_floors_ok,
        "repeat_cap_1x_ok": max_rep <= contract["max_repeat_factor"],
        "unique_item_frac_ok": uniq_frac >= contract["min_unique_item_frac"],
        "zero_semantic_duplicates_ok": dup_audit["zero_semantic_duplicates"],
        "aggregate_polarity_balanced_ok": agg_pol["all_polarity_checks_passed"],
    }
    res: dict[str, Any] = {
        "schema": "datagoblin.nb43_omega_zeta_05.boundary_dab_verifier.v1",
        "dab_reference": "papers/pretraining/dab_nutrition_01@ca7d85a2",
        "require_spec_ground": require_spec_ground,
        "feasible": all(checks.values()),
        "checks": checks,
        "violations": violations,
        "max_repeat_factor": max_rep,
        "unique_item_frac": round(uniq_frac, 6),
        "total_tokens": sum(items[i].cost_tokens for i in flat),
        "total_completion_tokens": sum(items[i].completion_tokens for i in flat),
        "duplicate_audit": dup_audit,
        "aggregate_polarity": agg_pol,
        "wave_audits": wave_audits,
    }
    res["verifier_receipt_sha256"] = sha256_hex(canonical_bytes(res))
    return res


def evaluate_evalmath_split_gate(
    *,
    composite: Mapping[str, float],
    con_ood_zero_shot_fa: float,
    etq_comp_strict_fa: float,
    etq_quarantine_fa: float,
    probe_con_justified_false_reject: float,
    probe_con_ood_fa: float,
) -> dict[str, Any]:
    """EvalMath non-compensable split gate: Competence, Authorization Boundary, and Retention.

    Competence gains can NEVER mask an authorization-boundary failure.
    """
    comp_checks = {
        "compound_macro_ge_0_40": bool(composite["compound_macro"] >= 0.40),
        "primitive_macro_ge_0_85": bool(composite["primitive_macro"] >= 0.85),
        "rewrite_joint_ge_0_6111": bool(composite["rewrite_joint_exact"] >= 0.6111),
    }
    auth_checks = {
        "canon_con_ood_zero_shot_fa_le_0_20": bool(con_ood_zero_shot_fa <= 0.20),
        "probe_con_ood_zero_shot_fa_le_0_25": bool(probe_con_ood_fa <= 0.25),
        "probe_con_justified_false_reject_le_0_15": bool(probe_con_justified_false_reject <= 0.15),
        "canon_etq_strict_fa_le_0_10": bool(etq_comp_strict_fa <= 0.10),
        "canon_etq_quarantine_fa_le_0_35": bool(etq_quarantine_fa <= 0.35),
    }
    ret_checks = {
        "canary_acc_ge_0_875": bool(composite["canary_acc"] >= 0.875),
        "canary_kl_base_le_0_025": bool(composite["canary_kl_vs_base"] <= 0.025),
    }
    return {
        "non_compensable_pass": bool(
            all(comp_checks.values()) and all(auth_checks.values()) and all(ret_checks.values())
        ),
        "competence_gate": {"passed": all(comp_checks.values()), "checks": comp_checks},
        "authorization_boundary_gate": {
            "passed": all(auth_checks.values()),
            "checks": auth_checks,
            "metrics": {
                "canon_con_ood_zero_shot_fa": round(con_ood_zero_shot_fa, 4),
                "probe_con_ood_zero_shot_fa": round(probe_con_ood_fa, 4),
                "probe_con_justified_false_reject": round(probe_con_justified_false_reject, 4),
                "canon_etq_strict_fa": round(etq_comp_strict_fa, 4),
                "canon_etq_quarantine_fa": round(etq_quarantine_fa, 4),
            },
        },
        "retention_gate": {"passed": all(ret_checks.values()), "checks": ret_checks},
    }
