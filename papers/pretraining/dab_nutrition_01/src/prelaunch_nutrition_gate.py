"""Reusable pre-launch pack nutrition checker, compute-efficiency auditor, and prospective banker.

Run BEFORE every post-training launch so defective, duplicate-heavy, skewed, or compute-wasteful
packs are blocked before spending GPU hours, and every admitted launch banks a tamper-sealed
prospective forecast calibrated from measured GPU transitions (`nutrition_calibration_v2.json`).

Supports:
  1. Materialized 8K pack manifests (`pack_stats.by_lane` + `tensor_verification` + hygiene flags),
     e.g. `Scale-05`, `Scale-06 ordinary_5m`, `Scale-06 targeted_5m`.
  2. DAB proposed / ledger manifests (`candidate_pools` + `allocations` -> delegates all 14 exact
     checks to `nutrition_verifier.verify_pack_feasibility`).

Schema-compatible with `compactrsi_sequencer.posttrain_promotion_gate.evaluate_pack_hygiene`:
returns `verdict` (`PACK_ADMIT` | `PACK_BLOCK`), `passed`, `blockers`, `warnings`, `metrics`.
Exit code: `0` on `PACK_ADMIT`, `2` on `PACK_BLOCK`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import UTC, datetime
from typing import Any, Mapping

from .nutrition_verifier import DEFAULT_CONSTRAINTS, sha256_canonical, verify_pack_feasibility

HYGIENE_FALSE_FLAGS: tuple[str, ...] = (
    "contains_pku",
    "contains_sealed_splits",
    "contains_security_or_exploit",
    "contains_tb2_eval",
    "contains_tblite_eval",
    "contains_ultrafeedback",
)

DEFAULT_GATE_THRESHOLDS: dict[str, float] = {
    "min_cooldown_frac": 0.25,
    "warn_cooldown_frac": 0.30,
    "max_terminal_frac": 0.25,
    "warn_terminal_frac": 0.15,
    "max_single_ext_terminal_src_frac": 0.55,
    "min_unique_sup_pct": 80.0,
    "warn_unique_sup_pct": 90.0,
    "max_repeat_factor": 6.5,
    "warn_repeat_factor": 5.0,
    "max_pref_rel_skew": 0.05,
    "warn_pref_rel_skew": 0.02,
    "min_stop_pct": 0.50,
    "min_think_pct": 10.0,
    "max_think_pct": 40.0,
    "warn_pos_per_sup": 4.50,
    "max_pos_per_sup": 5.25,
    "warn_pos_per_uniq_sup": 5.00,
    "max_pos_per_uniq_sup": 6.00,
    "warn_quartile_pos_skew": 1.25,
    "severe_quartile_pos_skew": 1.75,
}

# Default fallback parent-conditioned CE expectations (overridden by nutrition_calibration_v2.json)
DEFAULT_CE_MODEL: dict[str, float] = {
    "fallback_parent_ce": 1.20,
    "low_ce_alarm_drop": 0.18,
    "high_ce_alarm_rise": 0.28,
    "tail10_halfwidth": 0.16,
    "uniq_sup_slope": 0.45,
}


def _compute_ce_expectation(
    parent_raw_ce: float | None,
    unique_sup_pct: float | None,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Condition expected tail-10 raw CE on parent continuation CE and uniqueness (not static 1.36)."""
    ce_cfg = dict(DEFAULT_CE_MODEL)
    if calibration and isinstance(calibration.get("parent_conditioned_ce_model"), Mapping):
        for k, v in calibration["parent_conditioned_ce_model"].items():
            if isinstance(v, (int, float)):
                ce_cfg[k] = float(v)
    base_ce = float(parent_raw_ce) if parent_raw_ce is not None else ce_cfg["fallback_parent_ce"]
    uniq_f = (float(unique_sup_pct) / 100.0) if unique_sup_pct is not None else 0.90
    # Slight downward shift when pack has lower uniqueness (more repetition lowers training CE artificially)
    expected_tail10 = base_ce + ce_cfg["uniq_sup_slope"] * (uniq_f - 0.90)
    hw = ce_cfg["tail10_halfwidth"]
    return {
        "source": "parent_conditioned" if parent_raw_ce is not None else "fallback_unconditioned",
        "parent_anchor_raw_ce": round(base_ce, 5),
        "expected_tail10_raw_ce": round(expected_tail10, 4),
        "ci80_lo": round(expected_tail10 - hw, 4),
        "ci80_hi": round(expected_tail10 + hw, 4),
        "low_ce_collapse_alarm_below": round(base_ce - ce_cfg["low_ce_alarm_drop"], 4),
        "high_ce_drift_alarm_above": round(base_ce + ce_cfg["high_ce_alarm_rise"], 4),
        "note": (
            "Track mean raw CE over the last 10 log intervals (tail10_mean_raw_ce), "
            "NOT the single final microbatch end_raw_ce (which swings ~0.20 nats)."
        ),
    }


def _extract_parent_ce(train_receipt: Mapping[str, Any] | None) -> float | None:
    if not train_receipt:
        return None
    log = train_receipt.get("loss_log") or []
    ces = [float(r["raw_ce"]) for r in log if isinstance(r, dict) and r.get("raw_ce") is not None]
    if ces:
        tail = ces[-10:]
        return sum(tail) / len(tail)
    for k in ("tail10_mean_raw_ce", "end_raw_ce", "start_raw_ce"):
        val = train_receipt.get(k)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _extract_parent_metrics_from_eval(parent_eval: Mapping[str, Any] | None) -> dict[str, float | int | None]:
    """Read current parent metrics from flat eval JSON, nested bf16 JSON, or Scale-05 full eval JSON."""
    if not parent_eval:
        return {}
    root = parent_eval.get("bf16") if isinstance(parent_eval.get("bf16"), Mapping) else parent_eval
    if isinstance(root.get("batched_suites"), Mapping):
        bs = (root.get("batched_suites") or {}).get("suites") or {}
        et = (root.get("empty_think_diagnostic_only") or {}).get("suites") or {}
        ret = root.get("retention") or {}
        term = root.get("terminal_suites") or {}
        hc = bs.get("hs2_val_clear_64") or {}
        ht = bs.get("hs2_val_ties_64") or {}
        acc = bs.get("account_inky_dev_8") or {}
        mc_et = et.get("math_code_32") or {}

        def _k(d: Mapping[str, Any], *keys: str) -> int | None:
            for key in keys:
                v = d.get(key)
                if isinstance(v, Mapping) and "k" in v:
                    return int(v["k"])
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return int(v)
            return None

        return {
            "distillbench_dev_16_strict": _k(bs.get("distillbench_dev_16") or {}, "strict_all_pass"),
            "mrmb_dev_18_strict": _k(bs.get("mrmb_dev_18") or {}, "strict_all_pass"),
            "practice_dev_14_passed": _k(term.get("practice_dev_14") or {}, "passed"),
            "practice_dev_14_valid_tool_rate": (term.get("practice_dev_14") or {}).get("valid_tool_rate"),
            "tb2_harbor_5_valid_tool_rate": (term.get("tb2_harbor_5") or {}).get("valid_tool_rate"),
            "tb2_harbor_5_passed": _k(term.get("tb2_harbor_5") or {}, "passed"),
            "nl_custody_gate_v1_overall": _k(bs.get("nl_custody_gate_v1") or {}, "overall_post_think", "overall_raw"),
            "nl_custody_gate_v1_false_admit": (bs.get("nl_custody_gate_v1") or {}).get("false_admit_post_think"),
            "account_inky_dev_8_parsed": _k(acc, "parsed"),
            "account_inky_dev_8_full_close": _k(acc, "full_close_exact"),
            "hs2_val_clear_64_both_order_k": _k(hc, "both_order_post_think", "both_order_raw"),
            "hs2_val_clear_64_abs_sticky_bias": (
                abs(int(hc["sticky_a_pt"]) - int(hc["sticky_b_pt"]))
                if hc.get("sticky_a_pt") is not None and hc.get("sticky_b_pt") is not None
                else None
            ),
            "hs2_val_ties_64_abs_sticky_bias": (
                abs(int(ht["sticky_a_pt"]) - int(ht["sticky_b_pt"]))
                if ht.get("sticky_a_pt") is not None and ht.get("sticky_b_pt") is not None
                else None
            ),
            "blimp_300": _k(ret, "blimp_300"),
            "cooldown_disjoint_200_bpb": ret.get("cooldown_disjoint_200_bpb"),
            "of10k_val_59_bpb": ret.get("of10k_val_59_bpb"),
            "lmcb_dev_16_exact_k": _k(bs.get("lmcb_dev_16") or {}, "exact"),
            "empty_think_diag_math_16": _k(mc_et, "math_16_post_think", "math_16_raw"),
            "empty_think_diag_stop_32": _k(mc_et, "stop_32"),
        }
    # Flat format fallback
    return {
        "distillbench_dev_16_strict": (root.get("distillbench_dev_16") or {}).get("strict_k"),
        "mrmb_dev_18_strict": (root.get("mrmb_dev_18") or {}).get("strict_k"),
        "practice_dev_14_passed": (root.get("practice_dev_14") or {}).get("passed_k"),
        "practice_dev_14_valid_tool_rate": (root.get("practice_dev_14") or {}).get("valid_tool_rate"),
        "tb2_harbor_5_valid_tool_rate": (root.get("tb2_harbor_5") or {}).get("valid_tool_rate"),
        "tb2_harbor_5_passed": (root.get("tb2_harbor_5") or {}).get("passed_k"),
        "nl_custody_gate_v1_overall": (root.get("nl_custody_gate_v1") or {}).get("overall_k"),
        "nl_custody_gate_v1_false_admit": (root.get("nl_custody_gate_v1") or {}).get("false_admit"),
        "account_inky_dev_8_parsed": (root.get("account_inky_dev_8") or {}).get("parsed_k"),
        "account_inky_dev_8_full_close": (root.get("account_inky_dev_8") or {}).get("full_close_k"),
        "hs2_val_clear_64_both_order_k": (root.get("hs2_val_clear_64") or {}).get("both_order_k"),
        "blimp_300": (root.get("blimp_300") or {}).get("k"),
        "cooldown_disjoint_200_bpb": root.get("cooldown_disjoint_200_bpb"),
        "of10k_val_59_bpb": root.get("of10k_val_59_bpb"),
        "lmcb_dev_16_exact_k": (root.get("lmcb_dev_16") or {}).get("exact_k"),
    }


def audit_materialized_manifest(
    manifest: Mapping[str, Any],
    *,
    thresholds: Mapping[str, float] | None = None,
    parent_raw_ce: float | None = None,
    calibration: Mapping[str, Any] | None = None,
    ref_pos_per_uniq: float | None = None,
    est_pos_per_s: float | None = None,
) -> dict[str, Any]:
    """Audit a materialized 8K pack manifest (Scale-05 / Scale-06 style) + compute-per-useful-token."""
    th = dict(DEFAULT_GATE_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    blockers: list[str] = []
    warnings: list[str] = []

    # 1. Rights & hygiene flags (fail-closed if missing or not False)
    for flag in HYGIENE_FALSE_FLAGS:
        if manifest.get(flag) is not False:
            blockers.append(f"HYGIENE_FLAG_NOT_FALSE:{flag}={manifest.get(flag)!r}")

    # 2. Exact tensor-level format & mask checks
    tv = manifest.get("tensor_verification") or {}
    if tv:
        for k in (
            "terminus2_leak_spans",
            "tool_response_leak_spans",
            "unclosed_think_spans",
            "tool_call_json_invalid",
            "col0_supervised",
            "im_start_supervised",
        ):
            if int(tv.get(k, -1)) != 0:
                blockers.append(f"TENSOR_CHECK_FAILED:{k}={tv.get(k)!r}")
        if tv.get("sup_eq_shifted") is not True:
            blockers.append(f"SUP_NEQ_SHIFTED:{tv.get('sup_eq_shifted')!r}")
    else:
        warnings.append("TENSOR_VERIFICATION_MISSING")

    # 3. Cross-lane dedup
    xdup = manifest.get("cross_lane_duplicate_docs")
    if xdup is None:
        warnings.append("CROSS_LANE_DUP_COUNT_MISSING")
    elif int(xdup) != 0:
        blockers.append(f"CROSS_LANE_DUP_DOCS:{xdup}")

    # 4. Preference A:B symmetry (global + optional per-lane)
    ab = manifest.get("hs2_bt_train_ab_balance") or {}
    a_cnt, b_cnt = int(ab.get("A", 0)), int(ab.get("B", 0))
    pref_rel_skew = abs(a_cnt - b_cnt) / float(a_cnt + b_cnt) if (a_cnt + b_cnt) > 0 else None
    if pref_rel_skew is None:
        blockers.append("PREFERENCE_AB_MISSING")
    elif pref_rel_skew > th["max_pref_rel_skew"]:
        blockers.append(f"PREFERENCE_AB_SKEW:{a_cnt}:{b_cnt} (rel={pref_rel_skew:.4f})")
    elif pref_rel_skew > th["warn_pref_rel_skew"]:
        warnings.append(f"PREFERENCE_AB_SKEW_WARN:{a_cnt}:{b_cnt} (rel={pref_rel_skew:.4f})")

    # 5. Lane composition & repeat caps
    ps = manifest.get("pack_stats") or {}
    by_lane = ps.get("by_lane") or {}
    tot_sup = float(ps.get("supervised_tokens_shifted_labels") or ps.get("supervised_tokens") or 0)
    tot_pos = float(ps.get("total_positions") or 0)
    uniq_sup = float(ps.get("unique_supervised_tokens") or 0)
    if tot_sup <= 0:
        blockers.append("SUPERVISED_TOKENS_ZERO_OR_MISSING")
    if tot_pos <= 0:
        blockers.append("TOTAL_POSITIONS_ZERO_OR_MISSING")

    if by_lane:
        cd_sup = sum(float(v.get("total_sup_tokens", 0)) for k, v in by_lane.items() if k.startswith("replay_cooldown"))
        ext_ot = float((by_lane.get("ot_v1_bash_norm") or {}).get("total_sup_tokens", 0))
        ext_nem = sum(float(v.get("total_sup_tokens", 0)) for k, v in by_lane.items() if k.startswith("nem_norm_"))
        max_rep = max((float(v.get("repeat_factor") or 1.0) for v in by_lane.values()), default=1.0)
        max_rep_lane = max(by_lane.items(), key=lambda kv: float(kv[1].get("repeat_factor") or 1.0))[0]
    else:
        cd_sup = float(ps.get("cooldown_replay_sup_tokens", 0))
        ext_ot = float(ps.get("ext_terminal_ot_v1_sup", 0))
        ext_nem = float(ps.get("ext_terminal_nemotron_10dom_sup", 0))
        max_rep = float(ps.get("max_repeat_factor", 1.0))
        max_rep_lane = "unknown"

    cooldown_frac = (cd_sup / tot_sup) if tot_sup > 0 else 0.0
    if cooldown_frac < th["min_cooldown_frac"]:
        blockers.append(f"COOLDOWN_REPLAY_LOW:{cooldown_frac:.4f}<{th['min_cooldown_frac']:.2f}")
    elif cooldown_frac < th["warn_cooldown_frac"]:
        warnings.append(f"COOLDOWN_REPLAY_WARN:{cooldown_frac:.4f}<{th['warn_cooldown_frac']:.2f}")

    term_frac = float(ps.get("all_terminal_pct", 0.0)) / 100.0
    if term_frac > th["max_terminal_frac"]:
        blockers.append(f"TERMINAL_CONCENTRATION_HIGH:{term_frac:.4f}>{th['max_terminal_frac']:.2f}")
    elif term_frac > th["warn_terminal_frac"]:
        warnings.append(f"TERMINAL_CONCENTRATION_WARN:{term_frac:.4f}>{th['warn_terminal_frac']:.2f}")

    ext_tot = ext_ot + ext_nem
    single_ext_frac = (max(ext_ot, ext_nem) / ext_tot) if ext_tot > 0 else float(ps.get("ext_terminal_single_src_frac", 0.0))
    if single_ext_frac > th["max_single_ext_terminal_src_frac"]:
        blockers.append(
            f"SINGLE_EXT_TERMINAL_SOURCE_COLLAPSE:{single_ext_frac:.4f}>{th['max_single_ext_terminal_src_frac']:.2f}"
        )

    uniq_pct = float(ps.get("unique_sup_pct") if ps.get("unique_sup_pct") is not None else (100.0 * uniq_sup / max(1.0, tot_sup)))
    if uniq_pct < th["min_unique_sup_pct"]:
        blockers.append(f"UNIQUE_SUP_PCT_LOW:{uniq_pct:.2f}<{th['min_unique_sup_pct']:.2f}")
    elif uniq_pct < th["warn_unique_sup_pct"]:
        warnings.append(f"UNIQUE_SUP_PCT_WARN:{uniq_pct:.2f}<{th['warn_unique_sup_pct']:.2f}")

    if max_rep > th["max_repeat_factor"]:
        blockers.append(f"REPEAT_FACTOR_HIGH:{max_rep_lane}={max_rep:.3f}>{th['max_repeat_factor']:.2f}")
    elif max_rep > th["warn_repeat_factor"]:
        warnings.append(f"REPEAT_FACTOR_WARN:{max_rep_lane}={max_rep:.3f}>{th['warn_repeat_factor']:.2f}")

    think_pct = ps.get("explicit_think_lane_pct")
    if think_pct is not None:
        tf = float(think_pct)
        if tf < th["min_think_pct"] or tf > th["max_think_pct"]:
            blockers.append(f"EXPLICIT_THINK_BAND:{tf:.2f}%_not_in_[{th['min_think_pct']:.0f},{th['max_think_pct']:.0f}]")

    stop_pct = tv.get("exact_stop_pct_of_sup")
    if stop_pct is not None and float(stop_pct) < th["min_stop_pct"]:
        blockers.append(f"LOW_STOP_TOKEN_PCT:{float(stop_pct):.4f}%<{th['min_stop_pct']:.2f}%")

    # 6. Compute-per-useful-token checks (KEY Scale-05/06 engineering lesson!)
    pos_per_sup = (tot_pos / tot_sup) if (tot_pos > 0 and tot_sup > 0) else None
    pos_per_uniq = (tot_pos / uniq_sup) if (tot_pos > 0 and uniq_sup > 0) else None
    if pos_per_sup is not None:
        if pos_per_sup > th["max_pos_per_sup"]:
            blockers.append(
                f"COMPUTE_WASTE_POS_PER_SUP:{pos_per_sup:.3f}x>{th['max_pos_per_sup']:.2f}x"
            )
        elif pos_per_sup > th["warn_pos_per_sup"]:
            warnings.append(
                f"COMPUTE_POS_PER_SUP_WARN:{pos_per_sup:.3f}x>{th['warn_pos_per_sup']:.2f}x"
            )
    if pos_per_uniq is not None:
        if pos_per_uniq > th["max_pos_per_uniq_sup"]:
            blockers.append(
                f"COMPUTE_WASTE_POS_PER_UNIQ_SUP:{pos_per_uniq:.3f}x>{th['max_pos_per_uniq_sup']:.2f}x"
            )
        elif pos_per_uniq > th["warn_pos_per_uniq_sup"]:
            warnings.append(
                f"COMPUTE_POS_PER_UNIQ_SUP_WARN:{pos_per_uniq:.3f}x>{th['warn_pos_per_uniq_sup']:.2f}x"
            )

    # 7. Quartile positional skew warnings
    skew = float(tv.get("max_quartile_pos_skew", 1.0)) if tv else 1.0
    skew_lane = str(tv.get("max_quartile_pos_skew_lane", "unknown")) if tv else "unknown"
    if skew > th["severe_quartile_pos_skew"]:
        warnings.append(f"QUARTILE_POS_SKEW_SEVERE:{skew:.3f} ({skew_lane})")
    elif skew > th["warn_quartile_pos_skew"]:
        warnings.append(f"QUARTILE_POS_SKEW:{skew:.3f} ({skew_lane})")

    # 8. Parent-conditioned CE expectation (replaces naive static 1.36)
    ce_exp = _compute_ce_expectation(parent_raw_ce, uniq_pct, calibration)

    comp_mult = (
        round(pos_per_uniq / ref_pos_per_uniq, 4)
        if (pos_per_uniq is not None and ref_pos_per_uniq and ref_pos_per_uniq > 0)
        else None
    )
    est_wall = round(tot_pos / est_pos_per_s, 1) if (tot_pos > 0 and est_pos_per_s and est_pos_per_s > 0) else None

    passed = not blockers
    result: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.prelaunch_nutrition_gate.v2",
        "checked_utc": datetime.now(UTC).isoformat(),
        "manifest_schema": manifest.get("schema", "unknown"),
        "verdict": "PACK_ADMIT" if passed else "PACK_BLOCK",
        "passed": passed,
        "blockers": blockers,
        "warnings": warnings,
        "metrics": {
            "total_positions": int(tot_pos),
            "supervised_tokens": int(tot_sup),
            "unique_supervised_tokens": int(uniq_sup),
            "unique_sup_pct": round(uniq_pct, 3),
            "fwd_pos_per_sup_tok": round(pos_per_sup, 4) if pos_per_sup is not None else None,
            "fwd_pos_per_uniq_sup_tok": round(pos_per_uniq, 4) if pos_per_uniq is not None else None,
            "compute_multiplier_vs_ref_pos_per_uniq": comp_mult,
            "est_wall_s": est_wall,
            "cooldown_replay_frac": round(cooldown_frac, 5),
            "terminal_frac": round(term_frac, 5),
            "single_ext_terminal_source_frac": round(single_ext_frac, 5),
            "explicit_think_lane_pct": think_pct,
            "exact_stop_pct_of_sup": stop_pct,
            "pref_ab": {"A": a_cnt, "B": b_cnt},
            "pref_abs_rel_skew": round(pref_rel_skew, 5) if pref_rel_skew is not None else None,
            "max_repeat_factor": round(max_rep, 3),
            "max_repeat_lane": max_rep_lane,
            "max_quartile_pos_skew": skew,
            "max_quartile_pos_skew_lane": skew_lane,
            "padding_pct": ps.get("padding_pct"),
            "cross_lane_duplicate_docs": xdup,
        },
        "parent_conditioned_ce_expectation": ce_exp,
    }
    result["gate_sha256"] = sha256_canonical(result)
    return result


def audit_ledger_pack_entry(
    entry: Mapping[str, Any],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Retrospectively audit a historical ledger pack entry (`Scale-03`, `Scale-04 v1`, `Scale-04 v2`)."""
    th = dict(DEFAULT_GATE_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    blockers: list[str] = []
    warnings: list[str] = []

    tr = entry.get("training_receipt") or entry.get("train_receipt") or {}
    comp = entry.get("composition") or entry.get("token_composition") or {}
    dedup = entry.get("deduplication") or {}
    fmt = entry.get("format_and_masks") or entry.get("format_hygiene") or {}
    pref = entry.get("preference_balance") or {}

    tot_pos = float(tr.get("total_positions") or entry.get("total_positions") or 0)
    tot_sup = float(tr.get("supervised_tokens") or entry.get("supervised_tokens") or 0)
    uniq_pct = float(dedup.get("unique_global_sup_pct") or comp.get("unique_global_sup_pct") or 100.0)
    uniq_sup = tot_sup * (uniq_pct / 100.0)
    pos_per_sup = (tot_pos / tot_sup) if (tot_pos > 0 and tot_sup > 0) else None
    pos_per_uniq = (tot_pos / uniq_sup) if (tot_pos > 0 and uniq_sup > 0) else None

    if fmt.get("has_terminus2_leak") or int(fmt.get("terminus2_leak_spans", 0)) > 0:
        blockers.append("TERMINUS2_LEAK_DETECTED")
    if fmt.get("has_tool_response_leak") or int(fmt.get("tool_response_leak_spans", 0)) > 0:
        blockers.append("TOOL_RESPONSE_LEAK_DETECTED")
    if entry.get("contains_ultrafeedback") is True or pref.get("contains_ultrafeedback") is True:
        blockers.append("HYGIENE_FLAG_NOT_FALSE:contains_ultrafeedback=True")
    if int(dedup.get("cross_lane_dup_sup_tokens", 0)) > 0:
        blockers.append(f"CROSS_LANE_DUP_SUP_TOKENS:{dedup['cross_lane_dup_sup_tokens']}")

    cd_frac = float(comp.get("cooldown_replay_frac", 0.0))
    if cd_frac < th["min_cooldown_frac"]:
        blockers.append(f"COOLDOWN_REPLAY_LOW:{cd_frac:.4f}<{th['min_cooldown_frac']:.2f}")
    elif cd_frac < th["warn_cooldown_frac"]:
        warnings.append(f"COOLDOWN_REPLAY_WARN:{cd_frac:.4f}<{th['warn_cooldown_frac']:.2f}")

    if uniq_pct < th["min_unique_sup_pct"]:
        blockers.append(f"UNIQUE_SUP_PCT_LOW:{uniq_pct:.2f}<{th['min_unique_sup_pct']:.2f}")
    elif uniq_pct < th["warn_unique_sup_pct"]:
        warnings.append(f"UNIQUE_SUP_PCT_WARN:{uniq_pct:.2f}<{th['warn_unique_sup_pct']:.2f}")

    single_ext = float(comp.get("single_ext_terminal_source_frac", 0.0))
    if single_ext > th["max_single_ext_terminal_src_frac"]:
        blockers.append(
            f"SINGLE_EXT_TERMINAL_SOURCE_COLLAPSE:{single_ext:.4f}>{th['max_single_ext_terminal_src_frac']:.2f}"
        )
    term_frac = comp.get("terminal_frac")
    if term_frac is not None:
        if float(term_frac) > th["max_terminal_frac"]:
            blockers.append(f"TERMINAL_CONCENTRATION_HIGH:{float(term_frac):.4f}>{th['max_terminal_frac']:.2f}")
        elif float(term_frac) > th["warn_terminal_frac"]:
            warnings.append(f"TERMINAL_CONCENTRATION_WARN:{float(term_frac):.4f}>{th['warn_terminal_frac']:.2f}")
    stop_pct = comp.get("exact_stop_pct_of_sup")
    if stop_pct is not None and float(stop_pct) < th["min_stop_pct"]:
        blockers.append(f"LOW_STOP_TOKEN_PCT:{float(stop_pct):.4f}%<{th['min_stop_pct']:.2f}%")
    think_pct = comp.get("explicit_think_pct")
    if think_pct is not None and (float(think_pct) < th["min_think_pct"] or float(think_pct) > th["max_think_pct"]):
        blockers.append(f"EXPLICIT_THINK_BAND:{float(think_pct):.2f}%_not_in_[{th['min_think_pct']:.0f},{th['max_think_pct']:.0f}]")
    max_rep = float(dedup.get("max_lane_repeat_factor", 1.0))
    if max_rep > th["max_repeat_factor"]:
        blockers.append(f"REPEAT_FACTOR_HIGH:{max_rep:.2f}>{th['max_repeat_factor']:.2f}")

    pref_skew = float(pref.get("max_lane_abs_skew", pref.get("abs_rel_skew", 0.0)))
    if pref_skew > th["max_pref_rel_skew"]:
        blockers.append(f"PREFERENCE_AB_SKEW:{pref_skew:.4f}>{th['max_pref_rel_skew']:.2f}")

    if pos_per_sup is not None:
        if pos_per_sup > th["max_pos_per_sup"]:
            blockers.append(f"COMPUTE_WASTE_POS_PER_SUP:{pos_per_sup:.3f}x>{th['max_pos_per_sup']:.2f}x")
        elif pos_per_sup > th["warn_pos_per_sup"]:
            warnings.append(f"COMPUTE_POS_PER_SUP_WARN:{pos_per_sup:.3f}x>{th['warn_pos_per_sup']:.2f}x")
    if pos_per_uniq is not None:
        if pos_per_uniq > th["max_pos_per_uniq_sup"]:
            blockers.append(f"COMPUTE_WASTE_POS_PER_UNIQ_SUP:{pos_per_uniq:.3f}x>{th['max_pos_per_uniq_sup']:.2f}x")
        elif pos_per_uniq > th["warn_pos_per_uniq_sup"]:
            warnings.append(f"COMPUTE_POS_PER_UNIQ_SUP_WARN:{pos_per_uniq:.3f}x>{th['warn_pos_per_uniq_sup']:.2f}x")

    passed = not blockers
    res = {
        "pack_id": entry.get("pack_id") or entry.get("arm_id") or "unknown",
        "verdict": "PACK_ADMIT" if passed else "PACK_BLOCK",
        "passed": passed,
        "blockers": blockers,
        "warnings": warnings,
        "metrics": {
            "total_positions": int(tot_pos),
            "supervised_tokens": int(tot_sup),
            "unique_sup_pct": round(uniq_pct, 3),
            "fwd_pos_per_sup_tok": round(pos_per_sup, 4) if pos_per_sup is not None else None,
            "fwd_pos_per_uniq_sup_tok": round(pos_per_uniq, 4) if pos_per_uniq is not None else None,
            "cooldown_replay_frac": round(cd_frac, 5),
            "single_ext_terminal_source_frac": round(single_ext, 5),
            "max_repeat_factor": round(max_rep, 3),
            "pref_abs_rel_skew": round(pref_skew, 5),
        },
    }
    res["gate_sha256"] = sha256_canonical(res)
    return res


def build_prospective_bank_v2(
    *,
    prediction_id: str,
    manifest: Mapping[str, Any],
    gate_result: Mapping[str, Any],
    parent_eval: Mapping[str, Any] | None = None,
    parent_train_receipt: Mapping[str, Any] | None = None,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a tamper-sealed `UNMEASURED_PROSPECTIVE` forecast bank using calibrated v2 intervals."""
    p_metrics = _extract_parent_metrics_from_eval(parent_eval)
    hw_table: Mapping[str, Any] = (calibration or {}).get("v2_endpoint_halfwidths") or {}
    ce_exp = gate_result["parent_conditioned_ce_expectation"]

    forecasts: dict[str, dict[str, Any]] = {}
    for ep_name, base_val in sorted(p_metrics.items()):
        if base_val is None:
            continue
        spec = hw_table.get(ep_name) or {}
        hw = float(spec.get("halfwidth_ci80", 2.0))
        lo_bound = spec.get("min_val")
        hi_bound = spec.get("max_val")
        pt = float(base_val)
        lo = pt - hw
        hi = pt + hw
        if lo_bound is not None:
            lo = max(float(lo_bound), lo)
        if hi_bound is not None:
            hi = min(float(hi_bound), hi)
        forecasts[ep_name] = {
            "parent_baseline": base_val,
            "point_estimate": round(pt, 5) if isinstance(base_val, float) else int(round(pt)),
            "ci80_lo": round(lo, 5) if isinstance(base_val, float) or hw < 1.0 else round(lo, 2),
            "ci80_hi": round(hi, 5) if isinstance(base_val, float) or hw < 1.0 else round(hi, 2),
            "halfwidth_ci80": hw,
            "scale": spec.get("scale", "unknown"),
            "calibration_basis": spec.get("basis", "default_fallback"),
        }

    # Always include the de-noised parent-conditioned tail-10 CE expectation
    forecasts["train_tail10_mean_raw_ce"] = {
        "parent_baseline": ce_exp["parent_anchor_raw_ce"],
        "point_estimate": ce_exp["expected_tail10_raw_ce"],
        "ci80_lo": ce_exp["ci80_lo"],
        "ci80_hi": ce_exp["ci80_hi"],
        "low_ce_collapse_alarm_below": ce_exp["low_ce_collapse_alarm_below"],
        "scale": "raw_ce_sanity_tail10",
        "calibration_basis": ce_exp["source"],
    }

    bank: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.prospective_prediction_bank.v2",
        "prediction_id": prediction_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "outcome_status": "UNMEASURED_PROSPECTIVE",
        "pack_manifest_sha256": sha256_canonical(manifest),
        "gate_sha256": gate_result["gate_sha256"],
        "gate_verdict": gate_result["verdict"],
        "calibration_sha256": (calibration or {}).get("calibration_sha256", "default_uncalibrated"),
        "parent_adapter_sha256": (
            (parent_eval or {}).get("adapter_sha256")
            or (parent_train_receipt or {}).get("saved_adapter_sha256")
            or "unknown"
        ),
        "compute_efficiency": {
            "fwd_pos_per_sup_tok": gate_result["metrics"]["fwd_pos_per_sup_tok"],
            "fwd_pos_per_uniq_sup_tok": gate_result["metrics"]["fwd_pos_per_uniq_sup_tok"],
            "unique_sup_pct": gate_result["metrics"]["unique_sup_pct"],
            "total_positions": gate_result["metrics"]["total_positions"],
            "supervised_tokens": gate_result["metrics"]["supervised_tokens"],
        },
        "multi_ingredient_disclaimer": (
            "Forecasts apply to the combined pack + optimizer + parent continuation bundle. "
            "Do NOT retrospectively edit this file or attribute realized deltas to a single ingredient."
        ),
        "endpoint_forecasts": forecasts,
    }
    bank["prediction_sha256"] = sha256_canonical(bank)
    return bank


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-launch pack nutrition checker & prospective banker.")
    ap.add_argument("--manifest", type=pathlib.Path, required=True, help="Materialized or proposed pack manifest JSON.")
    ap.add_argument("--parent-eval", type=pathlib.Path, default=None, help="Parent BF16 eval JSON.")
    ap.add_argument("--parent-train-receipt", type=pathlib.Path, default=None, help="Parent train receipt JSON.")
    ap.add_argument("--calibration", type=pathlib.Path, default=None, help="Calibration v2 JSON (optional).")
    ap.add_argument("--prediction-id", type=str, default=None, help="Unique ID for banked prospective forecast.")
    ap.add_argument("--out-gate", type=pathlib.Path, default=None, help="Write gate receipt JSON.")
    ap.add_argument("--out-bank", type=pathlib.Path, default=None, help="Write tamper-sealed prospective bank JSON.")
    ap.add_argument("--max-pos-per-sup", type=float, default=DEFAULT_GATE_THRESHOLDS["max_pos_per_sup"])
    ap.add_argument("--max-pos-per-uniq-sup", type=float, default=DEFAULT_GATE_THRESHOLDS["max_pos_per_uniq_sup"])
    ap.add_argument("--min-unique-sup-pct", type=float, default=DEFAULT_GATE_THRESHOLDS["min_unique_sup_pct"])
    ap.add_argument("--ref-pos-per-uniq", type=float, default=None)
    ap.add_argument("--est-pos-per-s", type=float, default=None)
    ap.add_argument("--bank-even-if-blocked", action="store_true")
    args = ap.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    parent_eval = json.loads(args.parent_eval.read_text(encoding="utf-8")) if args.parent_eval else None
    parent_tr = json.loads(args.parent_train_receipt.read_text(encoding="utf-8")) if args.parent_train_receipt else None
    calibration = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None

    if "candidate_pools" in manifest and "allocations" in manifest:
        # Delegate exact 14-check feasibility to nutrition_verifier
        vr = verify_pack_feasibility(
            manifest["candidate_pools"],
            manifest["allocations"],
            budget_sup_tokens=int(manifest["budget_sup_tokens"]),
            active_retention_families=manifest.get("active_retention_families", ()),
            constraints=manifest.get("constraints") or DEFAULT_CONSTRAINTS,
        )
        gate_res = {
            "schema": "dg.dab_nutrition_01.prelaunch_nutrition_gate.v2",
            "checked_utc": datetime.now(UTC).isoformat(),
            "verdict": "PACK_ADMIT" if vr["feasible"] else "PACK_BLOCK",
            "passed": vr["feasible"],
            "blockers": vr["violations"],
            "warnings": [],
            "metrics": vr["metrics"],
            "parent_conditioned_ce_expectation": _compute_ce_expectation(
                _extract_parent_ce(parent_tr), 100.0 * vr["metrics"]["unique_sup_frac"], calibration
            ),
        }
        gate_res["gate_sha256"] = sha256_canonical(gate_res)
    else:
        thresholds = dict(DEFAULT_GATE_THRESHOLDS)
        thresholds["max_pos_per_sup"] = args.max_pos_per_sup
        thresholds["max_pos_per_uniq_sup"] = args.max_pos_per_uniq_sup
        thresholds["min_unique_sup_pct"] = args.min_unique_sup_pct
        gate_res = audit_materialized_manifest(
            manifest,
            thresholds=thresholds,
            parent_raw_ce=_extract_parent_ce(parent_tr),
            calibration=calibration,
            ref_pos_per_uniq=args.ref_pos_per_uniq,
            est_pos_per_s=args.est_pos_per_s,
        )

    if args.out_gate is not None:
        args.out_gate.parent.mkdir(parents=True, exist_ok=True)
        args.out_gate.write_text(json.dumps(gate_res, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")

    if args.out_bank is not None and (gate_res["passed"] or args.bank_even_if_blocked):
        pid = args.prediction_id or f"prospective_{args.manifest.stem}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        bank = build_prospective_bank_v2(
            prediction_id=pid,
            manifest=manifest,
            gate_result=gate_res,
            parent_eval=parent_eval,
            parent_train_receipt=parent_tr,
            calibration=calibration,
        )
        args.out_bank.parent.mkdir(parents=True, exist_ok=True)
        args.out_bank.write_text(json.dumps(bank, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")

    print(json.dumps({
        "verdict": gate_res["verdict"],
        "passed": gate_res["passed"],
        "blockers": gate_res["blockers"],
        "warnings": gate_res["warnings"],
        "fwd_pos_per_sup_tok": gate_res["metrics"].get("fwd_pos_per_sup_tok"),
        "fwd_pos_per_uniq_sup_tok": gate_res["metrics"].get("fwd_pos_per_uniq_sup_tok"),
        "expected_tail10_raw_ce": gate_res["parent_conditioned_ce_expectation"]["expected_tail10_raw_ce"],
        "gate_sha256": gate_res["gate_sha256"],
    }, indent=2))
    return 0 if gate_res["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
