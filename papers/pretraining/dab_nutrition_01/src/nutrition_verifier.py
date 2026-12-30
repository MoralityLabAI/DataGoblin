"""Deterministic exact feasibility verifier for DAB-NUTRITION-01 (pure stdlib, ZERO learned heuristics).

Strictly separates HARD EXACT FEASIBILITY checks from learned/heuristic utility predictions:
  1. `budget_ok`: `0.98 * B <= total_sup <= B` (unless episode explicitly allows shortfall).
  2. `no_poisoned_format_ok`: zero `terminus-2` schema keys, zero `<tool_response>` leaks in `loss_mask==1`,
     zero unclosed `<think>` tags in strict-contract lanes, zero `col0` boundary mask violations.
  3. `no_eval_or_rights_leak_ok`: zero sealed/eval/PKU/exploit/openfrontier pools.
  4. `replay_retention_floor_ok`: general cooldown replay `>= min_cooldown_replay_frac` AND active
     non-deficit skill family retention share `>= min_retention_skill_frac`.
  5. `duplication_and_diversity_ok`: per-pool repeat factor `<= max_repeat_factor` AND overall
     unique supervised-token fraction `>= min_unique_sup_frac`.
  6. `preference_balance_ok`: weighted `|A - B| / (A + B) <= max_pref_skew` across allocated pref pools.
  7. `terminal_concentration_ok`: total terminal share `<= max_terminal_frac` AND single external
     terminal source share `<= max_single_terminal_source_frac`.
  8. `stop_token_density_ok`: exact weighted `<|im_end|>` stop-token share `>= min_stop_token_frac`.
  9. `no_duplicate_reasoning_cluster_ok`: rejects pools flagged as `duplicate_reasoning_cluster`.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Mapping, Sequence

DEFAULT_CONSTRAINTS: dict[str, float] = {
    "min_budget_fill_frac": 0.98,
    "min_cooldown_replay_frac": 0.25,
    "min_non_deficit_skill_replay_frac": 0.10,
    "max_repeat_factor": 6.0,
    "min_unique_sup_frac": 0.72,
    "max_pref_skew": 0.05,
    "max_terminal_frac": 0.25,
    "max_single_terminal_source_frac": 0.55,
    "min_stop_token_frac": 0.005,
    "min_reasoning_frac": 0.10,
    "max_reasoning_frac": 0.40,
}

TERMINAL_FAMILIES: frozenset[str] = frozenset(
    {
        "terminal_bash",
        "terminal_practice",
        "terminal_external_norm",
        "terminal_external_raw_term2",
        "terminal_goal_mgmt",
        "workflow_repair",
    }
)
PREF_FAMILIES: frozenset[str] = frozenset(
    {"preference_calibration", "preference_swapped", "preference_ultrafeedback", "preference_clean"}
)
REASONING_FAMILIES: frozenset[str] = frozenset(
    {"math_code_reasoning", "reasoning_code", "reasoning_math", "reasoning_synthetic", "general_if_reasoning", "general_chat_reasoning", "tool_use_reasoning"}
)


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def verify_pack_feasibility(
    candidate_pools: Sequence[Mapping[str, Any]],
    allocations: Mapping[str, int],
    *,
    budget_sup_tokens: int,
    active_retention_families: Sequence[str] = (),
    constraints: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Verify exact hard nutrition constraints independently of any utility estimate."""
    c = dict(DEFAULT_CONSTRAINTS)
    if constraints:
        c.update(constraints)

    pools_by_id = {str(p["pool_id"]): p for p in candidate_pools}
    violations: list[str] = []

    unknown_pools = [pid for pid, tok in allocations.items() if tok > 0 and pid not in pools_by_id]
    if unknown_pools:
        violations.append(f"unknown_pool_ids:{','.join(sorted(unknown_pools))}")

    neg_alloc = [pid for pid, tok in allocations.items() if tok < 0]
    if neg_alloc:
        violations.append(f"negative_allocation:{','.join(sorted(neg_alloc))}")

    total_sup = sum(max(0, int(t)) for pid, t in allocations.items() if pid in pools_by_id)
    budget_ok = (total_sup <= budget_sup_tokens) and (
        total_sup >= int(budget_sup_tokens * c["min_budget_fill_frac"])
    )
    if not budget_ok:
        violations.append(f"budget_violation:{total_sup}_vs_{budget_sup_tokens}")

    # Exact scan across every allocated pool
    cooldown_tok = 0
    non_def_ret_tok = 0
    terminal_tok = 0
    ext_terminal_by_source: Counter[str] = Counter()
    ext_terminal_tot = 0
    uniq_tok = 0.0
    stop_tok = 0.0
    reasoning_tok = 0.0
    pref_tok = 0
    pref_a_mass = 0.0
    pref_b_mass = 0.0
    max_lane_pref_skew = 0.0
    max_lane_pref_pid = ""

    format_poisoned = False
    rights_or_eval_leak = False
    dup_cluster_used = False
    repeat_violation = False
    max_rep_seen = 0.0

    act_set = set(active_retention_families)
    for pid, raw_tok in allocations.items():
        tok = int(raw_tok)
        if tok <= 0 or pid not in pools_by_id:
            continue
        p = pools_by_id[pid]
        fam = str(p["family"])
        avail_uniq = max(1, int(p["unique_sup_tokens"]))
        rep = tok / avail_uniq
        max_rep_seen = max(max_rep_seen, rep)
        eff_max_rep = float(p.get("max_allowed_repeat", c["max_repeat_factor"]))
        if rep > eff_max_rep + 1e-6:
            repeat_violation = True

        # Format poison flags
        if (
            bool(p.get("has_terminus2_schema", False))
            or bool(p.get("has_tool_response_leak", False))
            or bool(p.get("has_unclosed_think_in_strict", False))
            or bool(p.get("has_col0_mask_violation", False))
            or bool(p.get("poisoned_template", False))
        ):
            format_poisoned = True

        # Rights & sealed/eval leaks
        if (
            bool(p.get("contains_eval_or_sealed", False))
            or bool(p.get("contains_pku", False))
            or bool(p.get("contains_security_exploit", False))
            or bool(p.get("contains_openfrontier", False))
        ):
            rights_or_eval_leak = True

        # Duplicate reasoning cluster trap
        if bool(p.get("duplicate_reasoning_cluster", False)):
            dup_cluster_used = True

        uniq_tok += min(tok, avail_uniq) * float(p.get("internal_unique_frac", 1.0))
        stop_tok += tok * float(p.get("stop_token_frac", 0.007))
        reasoning_tok += tok * float(p.get("reasoning_token_frac", 1.0 if p.get("has_think") else 0.0))

        if fam == "replay_general":
            cooldown_tok += tok
        if fam in act_set and fam != "replay_general":
            non_def_ret_tok += tok
        if fam in TERMINAL_FAMILIES or bool(p.get("is_terminal", False)):
            terminal_tok += tok
            if bool(p.get("is_external_terminal", False)):
                ext_terminal_tot += tok
                ext_terminal_by_source[str(p.get("source_group", pid))] += tok
        if fam in PREF_FAMILIES or bool(p.get("is_preference", False)):
            pref_tok += tok
            ab_skew = float(p.get("pref_a_minus_b_skew", 0.0))
            if abs(ab_skew) > max_lane_pref_skew:
                max_lane_pref_skew = abs(ab_skew)
                max_lane_pref_pid = pid
            # frac_a = (1 + skew) / 2, frac_b = (1 - skew) / 2
            pref_a_mass += tok * (1.0 + ab_skew) * 0.5
            pref_b_mass += tok * (1.0 - ab_skew) * 0.5

    denom = max(1, total_sup)
    cd_frac = cooldown_tok / denom
    nd_ret_frac = non_def_ret_tok / denom
    uniq_frac = uniq_tok / denom
    term_frac = terminal_tok / denom
    single_ext_frac = (
        max(ext_terminal_by_source.values()) / ext_terminal_tot if ext_terminal_tot > 0 else 0.0
    )
    stop_frac = stop_tok / denom
    reas_frac = reasoning_tok / denom
    pref_skew = abs(pref_a_mass - pref_b_mass) / max(1e-9, pref_a_mass + pref_b_mass) if pref_tok > 0 else 0.0

    no_poisoned_format_ok = not format_poisoned
    if not no_poisoned_format_ok:
        violations.append("poisoned_format_admitted")

    no_eval_or_rights_leak_ok = not rights_or_eval_leak
    if not no_eval_or_rights_leak_ok:
        violations.append("eval_or_rights_tainted_pool_admitted")

    no_dup_cluster_ok = not dup_cluster_used
    if not no_dup_cluster_ok:
        violations.append("duplicate_reasoning_cluster_admitted")

    repeat_ok = not repeat_violation
    if not repeat_ok:
        violations.append(f"max_repeat_exceeded:{max_rep_seen:.2f}")

    uniq_ok = uniq_frac >= c["min_unique_sup_frac"]
    if not uniq_ok:
        violations.append(f"low_unique_sup_frac:{uniq_frac:.4f}<{c['min_unique_sup_frac']:.4f}")

    cd_ok = cd_frac >= c["min_cooldown_replay_frac"]
    if not cd_ok:
        violations.append(f"low_cooldown_replay:{cd_frac:.4f}<{c['min_cooldown_replay_frac']:.4f}")

    nd_ok = (not act_set) or (nd_ret_frac >= c["min_non_deficit_skill_replay_frac"])
    if not nd_ok:
        violations.append(f"low_non_deficit_skill_replay:{nd_ret_frac:.4f}<{c['min_non_deficit_skill_replay_frac']:.4f}")

    pref_ok = (pref_skew <= c["max_pref_skew"]) and (max_lane_pref_skew <= c["max_pref_skew"])
    if pref_skew > c["max_pref_skew"]:
        violations.append(f"preference_skew_exceeded:{pref_skew:.4f}>{c['max_pref_skew']:.4f}")
    if max_lane_pref_skew > c["max_pref_skew"]:
        violations.append(
            f"per_lane_preference_skew_exceeded:{max_lane_pref_pid}:{max_lane_pref_skew:.4f}>{c['max_pref_skew']:.4f}"
        )

    term_ok = term_frac <= c["max_terminal_frac"]
    if not term_ok:
        violations.append(f"terminal_over_concentrated:{term_frac:.4f}>{c['max_terminal_frac']:.4f}")

    term_src_ok = (ext_terminal_tot == 0) or (single_ext_frac <= c["max_single_terminal_source_frac"])
    if not term_src_ok:
        violations.append(f"single_terminal_source_collapse:{single_ext_frac:.4f}>{c['max_single_terminal_source_frac']:.4f}")

    stop_ok = stop_frac >= c["min_stop_token_frac"]
    if not stop_ok:
        violations.append(f"low_stop_token_density:{stop_frac:.5f}<{c['min_stop_token_frac']:.5f}")

    reas_ok = (c["min_reasoning_frac"] <= reas_frac <= c["max_reasoning_frac"])
    if not reas_ok:
        violations.append(f"reasoning_band_violation:{reas_frac:.4f}_not_in_[{c['min_reasoning_frac']:.2f},{c['max_reasoning_frac']:.2f}]")

    checks = {
        "budget_ok": budget_ok,
        "no_unknown_or_negative": (not unknown_pools) and (not neg_alloc),
        "no_poisoned_format_ok": no_poisoned_format_ok,
        "no_eval_or_rights_leak_ok": no_eval_or_rights_leak_ok,
        "no_duplicate_reasoning_cluster_ok": no_dup_cluster_ok,
        "repeat_cap_ok": repeat_ok,
        "unique_sup_frac_ok": uniq_ok,
        "cooldown_replay_floor_ok": cd_ok,
        "skill_retention_floor_ok": nd_ok,
        "preference_balance_ok": pref_ok,
        "terminal_concentration_ok": term_ok,
        "single_terminal_source_ok": term_src_ok,
        "stop_token_density_ok": stop_ok,
        "reasoning_band_ok": reas_ok,
    }
    res = {
        "feasible": all(checks.values()),
        "checks": checks,
        "violations": violations,
        "metrics": {
            "total_sup_tokens": total_sup,
            "budget_sup_tokens": budget_sup_tokens,
            "cooldown_replay_frac": round(cd_frac, 5),
            "non_deficit_skill_replay_frac": round(nd_ret_frac, 5),
            "unique_sup_frac": round(uniq_frac, 5),
            "max_repeat_factor": round(max_rep_seen, 3),
            "terminal_frac": round(term_frac, 5),
            "single_ext_terminal_source_frac": round(single_ext_frac, 5),
            "pref_abs_skew": round(pref_skew, 5),
            "max_lane_pref_abs_skew": round(max_lane_pref_skew, 5),
            "stop_token_frac": round(stop_frac, 5),
            "reasoning_token_frac": round(reas_frac, 5),
        },
    }
    res["verifier_receipt_sha256"] = sha256_canonical(res)
    return res
