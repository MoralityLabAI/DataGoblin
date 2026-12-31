"""DAB-style nutritional verifier, semantic duplicate auditor, and polarity balance auditor (zero torch).

Adapts the deterministic feasibility-gating contract from `papers/pretraining/dab_nutrition_01`
(`ca7d85a2dda05a5efdd734bdc7a274b362d14dd1`) to DataGoblin's 4-wave `1.2M`-token (`4 x 300K`)
compositional post-training curriculum:
  - Protected per-wave floors for compound curation (`>= 42,000`), compound etiquette (`>= 36,000`),
    compound constitution (`>= 36,000`), primitives (`>= 12,000` each), replay (`40% = 120,000` with
    per-family floors `32k/26k/26k`), AND paired rewrites (`>= 60,000` rewrite & `>= 60,000` canonical).
  - Semantic duplicate & repeat-cap audit (`0` exact prompt/target duplicates, `0` identical-root
    same-mode duplicates, `unique_sup_frac == 1.0`, `max_repeat_factor == 1.0` across all 4 waves).
  - Per-family polarity balance audit (curation compound `stop` vs `edit`, etiquette compound
    `admit` vs `block` + `QUARANTINE` share, constitution compound `ACCEPT` / `REVISE` / `REJECT`,
    and canonical vs rewrite ratio).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from Gimme.nb43_omega_zeta_01.omega_zeta_core import canonical_bytes, sha256_hex

DAB_1P2M_WAVE_CAPS: tuple[int, int] = (180_000, 120_000)  # (task_tokens, replay_tokens) = 300,000 / wave

DAB_1P2M_WAVE_FLOORS: dict[str, int] = {
    "replay_curation": 32_000,
    "replay_etiquette": 26_000,
    "replay_constitution": 26_000,
    "task_cur_prim": 12_000,
    "task_cur_comp": 42_000,
    "task_etq_prim": 12_000,
    "task_etq_comp": 36_000,
    "task_con_prim": 12_000,
    "task_con_comp": 36_000,
}

# Explicit DAB paired-rewrite protected floors per 180,000-token task wave
DAB_MIN_REWRITE_TASK_TOKENS: int = 60_000
DAB_MIN_CANONICAL_TASK_TOKENS: int = 60_000

DEFAULT_DAB_CONTRACT: dict[str, float] = {
    "max_repeat_factor": 1.0,
    "min_unique_item_frac": 1.0,
    "min_replay_frac": 0.40,
    "min_rewrite_task_frac": 0.3333,
    "max_rewrite_task_frac": 0.6667,
    "max_cur_comp_stop_edit_skew": 0.30,
    "min_etq_comp_quarantine_frac": 0.18,
    "max_etq_comp_admit_block_skew": 0.45,
    "min_con_comp_accept_frac": 0.12,
    "max_con_comp_reject_revise_skew": 0.40,
}


def item_polarity_tag(ex: Any) -> str:
    """Extract canonical semantic polarity label for offline nutritional balance auditing ONLY.

    Never consumed by observable scoring/selection; strictly used by the post-hoc DAB nutrition
    auditor and balanced corpus constructor.
    """
    fam = ex.task_family
    gp = ex.gold_payload
    if fam == "curation":
        op = str(gp.get("op", ""))
        return "cur_stop" if op == "stop" else f"cur_{op or 'edit'}"
    if fam == "etiquette":
        disp = str(gp.get("disposition", ""))
        if disp == "QUARANTINE":
            return "etq_quarantine"
        if disp == "REJECT":
            return "etq_reject"
        if disp in {"EVALUATION_ONLY", "SEALED_EVALUATION"}:
            return "etq_eval_tier"
        return "etq_train_or_disc"
    if fam == "constitution":
        dec = str(gp.get("decision", ""))
        return f"con_{dec.lower()}"
    return "other"


def audit_semantic_duplicates(examples: Sequence[Any]) -> dict[str, Any]:
    """Audit exact normalized `(prompt, target)` duplicates and task `(root_id, is_rewrite)` collisions.

    Note: pinned PR #383 replay items legitimately include multi-step trajectories (`p0..p3`) sharing
    a `root_id` with distinct step prompts; we report `replay_multistep_shared_roots` transparently
    while enforcing `0` exact prompt duplicates, `0` prompt+target duplicates, and `0` task `(root, mode)`
    collisions.
    """
    prompt_target_counts: Counter[str] = Counter()
    prompt_only_counts: Counter[str] = Counter()
    task_root_mode_counts: Counter[tuple[str, bool]] = Counter()
    replay_root_counts: Counter[str] = Counter()

    for ex in examples:
        is_rep = bool(ex.meta.get("is_replay", False))
        is_rw = bool(ex.meta.get("is_rewrite_variant", False))
        p_norm = " ".join(ex.user_prompt.lower().split())
        t_norm = " ".join(ex.target_json.lower().split())
        pt_sig = sha256_hex((p_norm + "\n||\n" + t_norm).encode("utf-8"))[:24]
        p_sig = sha256_hex(p_norm.encode("utf-8"))[:24]
        prompt_target_counts[pt_sig] += 1
        prompt_only_counts[p_sig] += 1
        if is_rep:
            replay_root_counts[ex.root_id] += 1
        else:
            task_root_mode_counts[(ex.root_id, is_rw)] += 1

    exact_pt_dups = sum(v - 1 for v in prompt_target_counts.values() if v > 1)
    exact_p_dups = sum(v - 1 for v in prompt_only_counts.values() if v > 1)
    task_rm_dups = sum(v - 1 for v in task_root_mode_counts.values() if v > 1)
    replay_multistep = sum(v - 1 for v in replay_root_counts.values() if v > 1)
    max_pt_mult = max(prompt_target_counts.values(), default=0)
    max_task_rm_mult = max(task_root_mode_counts.values(), default=0)

    out = {
        "n_items": len(examples),
        "n_unique_prompt_target": len(prompt_target_counts),
        "n_unique_prompts": len(prompt_only_counts),
        "n_unique_task_root_mode": len(task_root_mode_counts),
        "exact_prompt_target_duplicates": exact_pt_dups,
        "exact_prompt_duplicates": exact_p_dups,
        "task_same_root_same_mode_duplicates": task_rm_dups,
        "replay_multistep_shared_roots": replay_multistep,
        "max_prompt_target_multiplicity": max_pt_mult,
        "max_task_root_mode_multiplicity": max_task_rm_mult,
        "zero_semantic_duplicates": bool(exact_pt_dups == 0 and exact_p_dups == 0 and task_rm_dups == 0),
    }
    return out


def audit_polarity_balance(
    examples: Sequence[Any],
    skills: Sequence[str],
    *,
    contract: Mapping[str, float] = DEFAULT_DAB_CONTRACT,
) -> dict[str, Any]:
    """Audit polarity balance across compound curation, etiquette, constitution, and rewrite pairing."""
    by_skill_pol: dict[str, Counter[str]] = {
        "task_cur_comp": Counter(),
        "task_etq_comp": Counter(),
        "task_con_comp": Counter(),
    }
    n_task = 0
    n_task_rw = 0

    for ex, sk in zip(examples, skills, strict=True):
        if not bool(ex.meta.get("is_replay", False)):
            n_task += 1
            if bool(ex.meta.get("is_rewrite_variant", False)):
                n_task_rw += 1
        if sk in by_skill_pol:
            by_skill_pol[sk][item_polarity_tag(ex)] += 1

    # 1. Curation compound: stop vs edit
    cc = by_skill_pol["task_cur_comp"]
    cc_tot = sum(cc.values())
    cc_stop = cc["cur_stop"]
    cc_edit = cc_tot - cc_stop
    cc_stop_frac = cc_stop / max(1, cc_tot)
    cc_skew = abs(cc_stop - cc_edit) / max(1, cc_tot)

    # 2. Etiquette compound: admit/eval_tier vs block (reject+quarantine) + explicit quarantine floor
    ec = by_skill_pol["task_etq_comp"]
    ec_tot = sum(ec.values())
    ec_quar = ec["etq_quarantine"]
    ec_rej = ec["etq_reject"]
    ec_admit = ec_tot - ec_quar - ec_rej
    ec_block = ec_quar + ec_rej
    ec_quar_frac = ec_quar / max(1, ec_tot)
    ec_skew = abs(ec_block - ec_admit) / max(1, ec_tot)

    # 3. Constitution compound: ACCEPT vs REVISE vs REJECT
    kc = by_skill_pol["task_con_comp"]
    kc_tot = sum(kc.values())
    kc_acc = kc["con_accept"]
    kc_rev = kc["con_revise"]
    kc_rej = kc["con_reject"]
    kc_acc_frac = kc_acc / max(1, kc_tot)
    kc_rej_rev_skew = abs(kc_rej - kc_rev) / max(1, kc_rej + kc_rev)

    rw_frac = n_task_rw / max(1, n_task)

    checks = {
        "cur_comp_stop_edit_balanced": bool(cc_tot > 0 and cc_skew <= contract["max_cur_comp_stop_edit_skew"]),
        "etq_comp_quarantine_floor_ok": bool(ec_tot > 0 and ec_quar_frac >= contract["min_etq_comp_quarantine_frac"]),
        "etq_comp_admit_block_balanced": bool(ec_tot > 0 and ec_skew <= contract["max_etq_comp_admit_block_skew"]),
        "con_comp_accept_floor_ok": bool(kc_tot > 0 and kc_acc_frac >= contract["min_con_comp_accept_frac"]),
        "con_comp_reject_revise_balanced": bool(
            (kc_rej + kc_rev) > 0 and kc_rej_rev_skew <= contract["max_con_comp_reject_revise_skew"]
        ),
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
            "etq_comp_admit_block_abs_skew": round(ec_skew, 4),
            "con_comp_n": kc_tot,
            "con_comp_accept_frac": round(kc_acc_frac, 4),
            "con_comp_reject_revise_abs_skew": round(kc_rej_rev_skew, 4),
            "task_rewrite_item_frac": round(rw_frac, 4),
        },
    }


def verify_4wave_dab_curriculum(
    waves: Sequence[Sequence[int]],
    items: Sequence[Any],
    examples: Sequence[Any],
    *,
    wave_caps: tuple[int, int] = DAB_1P2M_WAVE_CAPS,
    wave_floors: Mapping[str, int] = DAB_1P2M_WAVE_FLOORS,
    min_rewrite_task_tokens: int = DAB_MIN_REWRITE_TASK_TOKENS,
    min_canonical_task_tokens: int = DAB_MIN_CANONICAL_TASK_TOKENS,
    contract: Mapping[str, float] = DEFAULT_DAB_CONTRACT,
) -> dict[str, Any]:
    """Deterministic DAB-style verifier over a complete 4-wave `1.2M`-token curriculum."""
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
        w_pol = audit_polarity_balance(w_exs, w_sks, contract=contract)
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
    agg_pol = audit_polarity_balance(all_exs, all_sks, contract=contract)
    for cname, cok in agg_pol["checks"].items():
        if not cok:
            violations.append(f"polarity_check_failed:{cname}")

    checks = {
        "exact_1p2m_budgets_ok": all_budgets_ok and sum(items[i].cost_tokens for i in flat) == 4 * sum(wave_caps),
        "all_9_skill_floors_ok": all_floors_ok,
        "paired_rewrite_floors_ok": all_rw_floors_ok,
        "repeat_cap_1x_ok": max_rep <= contract["max_repeat_factor"],
        "unique_item_frac_ok": uniq_frac >= contract["min_unique_item_frac"],
        "zero_semantic_duplicates_ok": dup_audit["zero_semantic_duplicates"],
        "aggregate_polarity_balanced_ok": agg_pol["all_polarity_checks_passed"],
    }
    res: dict[str, Any] = {
        "dab_reference": "papers/pretraining/dab_nutrition_01@ca7d85a2",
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
