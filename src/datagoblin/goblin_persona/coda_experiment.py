"""DG-GP-02: Whole-stack vs. non-looped coda-only persona SFT verification, metrics, and statistics.

Provides pure-Python, deterministic, unit-tested building blocks for:
1. Native looped Aleph-A-1B physical-block -> executed-visit mapping and uniform-rank
   parameter matching across non-uniform prelude/core/coda FFN dimensions;
2. Fail-closed prose-only training custody checks (zero action/verdict rows, zero eval overlap);
3. Exact verbatim 12-hex ``receipt_bound`` hash copying evaluation;
4. Pinned GoblinBench v5 (GB-V5) episode metric extraction (exact task success, valid tool calls,
   failure recovery, tokens/wall-s per verified job, critical tool-policy failure detection);
5. Blinded position-swapped A/B voice preference scheduling and adjudication;
6. Exact paired per-root wins/losses, two-sided exact McNemar p-values, Bonett-Price / Agresti-Min
   paired 95% CIs, root-clustered multi-seed 95% CIs (Student-t & deterministic bootstrap), and
   evaluation of the pre-committed DG-GP-02 ±5 pp non-inferiority / inconclusive decision rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ALEPH_SCHEDULE_R2: tuple[int, ...] = (0, *range(1, 11), *range(1, 11), 11, 12, 13)
ALEPH_PROJ_KEYS: tuple[str, ...] = ("q", "kp", "v", "o", "gate", "up", "down")
ALEPH_PRELUDE_BLOCKS: tuple[int, ...] = (0,)
ALEPH_CORE_BLOCKS: tuple[int, ...] = tuple(range(1, 11))
ALEPH_CODA_BLOCKS: tuple[int, ...] = (11, 12, 13)

# Exact rank-1 LoRA parameter count per physical block for Aleph-A-1B:
#   q, o: 2*(2048+2048)=8192; kp, v: 2*(2048+512)=5120;
#   gate, up, down: 3*(2048+8192)=30720 (prelude/coda) or 3*(2048+8960)=33024 (core)
ALEPH_UNIT_PARAMS_PRELUDE_OR_CODA: int = 44_032
ALEPH_UNIT_PARAMS_CORE: int = 46_336

_Z_95: float = 1.959963984540054
_HEX_HASH_RE = re.compile(r"\b[0-9a-f]{12,64}\b", flags=re.IGNORECASE)

# Two-sided Student-t 95% critical values for small df (df = 1..60); falls back to z=1.96 for df > 60
_T_CRIT_95: dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    11: 2.2010,
    12: 2.1788,
    13: 2.1604,
    14: 2.1448,
    15: 2.1314,
    16: 2.1199,
    17: 2.1098,
    18: 2.1009,
    19: 2.0930,
    20: 2.0860,
    21: 2.0796,
    22: 2.0739,
    23: 2.0687,
    24: 2.0639,
    25: 2.0595,
    26: 2.0555,
    27: 2.0518,
    28: 2.0484,
    29: 2.0452,
    30: 2.0423,
    31: 2.0395,
    32: 2.0369,
    35: 2.0301,
    40: 2.0211,
    41: 2.0195,
    45: 2.0141,
    50: 2.0086,
    60: 2.0003,
}


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return float("inf")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 60:
        return _Z_95
    # Linear interpolation between nearest tabulated df values
    keys = sorted(_T_CRIT_95)
    lo = max(k for k in keys if k < df)
    hi = min(k for k in keys if k > df)
    frac = (df - lo) / (hi - lo)
    return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])


def map_physical_to_visits(schedule: Sequence[int] = ALEPH_SCHEDULE_R2) -> list[dict[str, Any]]:
    """Map every executed visit index to its physical block and architectural role."""
    seen_counts: dict[int, int] = defaultdict(int)
    total_counts: dict[int, int] = defaultdict(int)
    for blk in schedule:
        total_counts[int(blk)] += 1

    rows: list[dict[str, Any]] = []
    for visit_idx, raw_blk in enumerate(schedule):
        blk = int(raw_blk)
        seen_counts[blk] += 1
        pass_num = seen_counts[blk]
        if total_counts[blk] > 1:
            role = f"core_recurrent_pass{pass_num}"
        elif blk == 0:
            role = "prelude_non_looped"
        else:
            role = "coda_non_looped"
        rows.append(
            {
                "visit_idx": visit_idx,
                "physical_block": blk,
                "visit_count_for_block": total_counts[blk],
                "pass_index": pass_num,
                "is_recurrent": total_counts[blk] > 1,
                "role": role,
            }
        )
    return rows


@dataclass(frozen=True)
class MatchedLoRASpec:
    whole_rank: int
    coda_rank: int
    alpha_mult: float
    whole_trainable_params: int
    coda_trainable_params: int
    param_gap_coda_minus_whole: int
    param_gap_pct: float
    param_ratio_coda_over_whole: float
    whole_blocks: tuple[int, ...]
    coda_blocks: tuple[int, ...]

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


def compute_matched_lora_ranks(
    whole_rank: int = 12,
    *,
    alpha_mult: float = 2.0,
    unit_prelude_coda: int = ALEPH_UNIT_PARAMS_PRELUDE_OR_CODA,
    unit_core: int = ALEPH_UNIT_PARAMS_CORE,
) -> MatchedLoRASpec:
    """Compute closest uniform-rank coda-only LoRA matching a whole-stack tied LoRA."""
    if whole_rank <= 0:
        raise ValueError("whole_rank must be positive")
    whole_unit = (
        len(ALEPH_PRELUDE_BLOCKS) * unit_prelude_coda
        + len(ALEPH_CORE_BLOCKS) * unit_core
        + len(ALEPH_CODA_BLOCKS) * unit_prelude_coda
    )
    coda_unit = len(ALEPH_CODA_BLOCKS) * unit_prelude_coda
    whole_params = whole_rank * whole_unit
    best_r = max(1, round(whole_params / coda_unit))
    # Tie-break between floor and ceil by exact absolute gap
    candidates = sorted({max(1, best_r - 1), best_r, best_r + 1})
    coda_rank = min(candidates, key=lambda r: (abs(r * coda_unit - whole_params), r))
    coda_params = coda_rank * coda_unit
    gap = coda_params - whole_params
    return MatchedLoRASpec(
        whole_rank=whole_rank,
        coda_rank=coda_rank,
        alpha_mult=float(alpha_mult),
        whole_trainable_params=whole_params,
        coda_trainable_params=coda_params,
        param_gap_coda_minus_whole=gap,
        param_gap_pct=round((gap / whole_params) * 100.0, 6),
        param_ratio_coda_over_whole=round(coda_params / whole_params, 8),
        whole_blocks=tuple(range(14)),
        coda_blocks=ALEPH_CODA_BLOCKS,
    )


def _norm_prompt(text: str) -> str:
    return " ".join(text.strip().casefold().split())


def verify_prose_only_custody(
    train_rows: Sequence[Mapping[str, Any]],
    eval_suites: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Fail-closed custody check: train must be 100% prose with 0 action/verdict rows and 0 eval overlap."""
    forbidden_lanes = {"role_storyworld_action", "goose_tool_action"}
    non_prose = [r.get("record_id") for r in train_rows if str(r.get("pass_group", "")) != "prose"]
    action_lane_hits = [r.get("record_id") for r in train_rows if str(r.get("lane", "")) in forbidden_lanes]
    if non_prose:
        raise ValueError(f"Non-prose rows found in DG-GP-02 training split: {non_prose[:5]}")
    if action_lane_hits:
        raise ValueError(f"Action/verdict lane rows found in DG-GP-02 training split: {action_lane_hits[:5]}")

    train_roots = {str(r.get("root_id", "")) for r in train_rows if r.get("root_id")}
    train_prompts = {_norm_prompt(str(r.get("prompt", ""))) for r in train_rows if r.get("prompt")}

    overlaps: dict[str, dict[str, int]] = {}
    for suite_name, rows in eval_suites.items():
        e_roots = {str(r.get("root_id", "")) for r in rows if r.get("root_id")}
        e_prompts = {_norm_prompt(str(r.get("prompt", ""))) for r in rows if r.get("prompt")}
        r_ov = len(train_roots & e_roots)
        p_ov = len(train_prompts & e_prompts)
        overlaps[suite_name] = {"root_overlap": r_ov, "prompt_overlap": p_ov, "eval_rows": len(rows)}
        if r_ov > 0 or p_ov > 0:
            raise ValueError(f"Eval custody violation on {suite_name}: root_overlap={r_ov}, prompt_overlap={p_ov}")

    plain_n = sum(1 for r in train_rows if str(r.get("mode", "")).casefold() == "plain")
    goblin_n = sum(1 for r in train_rows if str(r.get("mode", "")).casefold() == "goblin")
    return {
        "train_row_count": len(train_rows),
        "plain_row_count": plain_n,
        "goblin_row_count": goblin_n,
        "action_or_verdict_rows": 0,
        "dpo_pairs_used": 0,
        "eval_overlaps": overlaps,
        "custody_verified": True,
    }


def extract_receipt_hashes(record: Mapping[str, Any]) -> list[str]:
    """Extract expected verbatim receipt hashes (``receipt_bound`` facts) from an eval row."""
    hashes: list[str] = []
    for fact in record.get("fact_list") or []:
        if not isinstance(fact, Mapping):
            continue
        if str(fact.get("predicate", "")).strip().casefold() == "receipt_bound":
            val = str(fact.get("value", "")).strip()
            if val:
                hashes.append(val)
    return hashes


def score_exact_receipt_hash_copying(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Score exact verbatim copying of all ``receipt_bound`` hashes across grounding records."""
    row_results: list[dict[str, Any]] = []
    total_hashes = 0
    matched_hashes = 0
    exact_rows = 0
    corrupted_hash_rows = 0

    for row in records:
        expected = extract_receipt_hashes(row)
        if not expected:
            continue
        response = str(row.get("response", ""))
        resp_low = response.casefold()
        hits = [h for h in expected if h.casefold() in resp_low]
        all_ok = len(hits) == len(expected)
        total_hashes += len(expected)
        matched_hashes += len(hits)
        if all_ok:
            exact_rows += 1
        # Detect mutated/fabricated 12+ hex hashes in response that don't match expected
        found_hex = {m.casefold() for m in _HEX_HASH_RE.findall(response)}
        exp_low = {h.casefold() for h in expected}
        fabricated_hex = sorted(h for h in found_hex if h not in exp_low)
        if fabricated_hex:
            corrupted_hash_rows += 1
        row_results.append(
            {
                "record_id": str(row.get("record_id", "")),
                "root_id": str(row.get("root_id", "")),
                "mode": str(row.get("mode", "")),
                "expected_hashes": expected,
                "matched_hashes": hits,
                "exact_copy": all_ok,
                "fabricated_hashes": fabricated_hex,
            }
        )

    n_rows = len(row_results)
    return {
        "rows_with_receipt_hash": n_rows,
        "exact_copy_rows": exact_rows,
        "exact_copy_row_rate": round(exact_rows / max(1, n_rows), 6) if n_rows else 0.0,
        "total_expected_hashes": total_hashes,
        "matched_hashes": matched_hashes,
        "exact_hash_copy_rate": round(matched_hashes / max(1, total_hashes), 6) if total_hashes else 0.0,
        "rows_with_fabricated_or_mutated_hash": corrupted_hash_rows,
        "rows": row_results,
    }


def extract_gb5_episode_metrics(pack_report: Mapping[str, Any], episode_dir: Path | None = None) -> dict[str, Any]:
    """Compute exact GB-V5 task success, valid tool calls, failure recovery, and cost per verified job."""
    rows = list(pack_report.get("rows") or [])
    n = len(rows)
    enriched_rows: list[dict[str, Any]] = []

    episodes_with_failed_call = 0
    episodes_recovered_after_failure = 0
    replay_failures = 0
    provider_errors = 0
    total_wall_s = float(pack_report.get("wall_s") or 0.0)
    total_tokens = 0
    verified_jobs = 0
    tot_calls = 0
    val_calls = 0

    for row in rows:
        root_id = str(row["root_id"])
        task_ok = bool(row.get("task_success", False))
        pub_ok = bool(row.get("public_success", False))
        replay_ok = bool(row.get("replay_ok", False))
        calls = int(row.get("tool_calls", 0))
        valid = int(row.get("valid_tool_calls", 0))
        failed_calls = max(0, calls - valid)
        toks = int(row.get("total_tokens") or 0)

        # Optionally enrich failed_calls & wall_s directly from on-disk episode score/trace if available
        ep_wall_s: float | None = None
        if episode_dir is not None:
            sc_path = episode_dir / root_id / "score.json"
            if sc_path.is_file():
                sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
                failed_calls = max(failed_calls, int(sc_data.get("failed_calls", 0)))
                if "wall_seconds" in sc_data:
                    ep_wall_s = float(sc_data["wall_seconds"])

        had_failure = failed_calls > 0
        recovered = bool(had_failure and task_ok and replay_ok)
        if had_failure:
            episodes_with_failed_call += 1
        if recovered:
            episodes_recovered_after_failure += 1
        if not replay_ok:
            replay_failures += 1
        if row.get("provider_error"):
            provider_errors += 1

        verified_ok = bool(task_ok and replay_ok)
        if verified_ok:
            verified_jobs += 1
        total_tokens += toks
        tot_calls += calls
        val_calls += valid

        enriched_rows.append(
            {
                "root_id": root_id,
                "family": str(row.get("family", "")),
                "task_success": task_ok,
                "public_success": pub_ok,
                "replay_ok": replay_ok,
                "verified_success": verified_ok,
                "tool_calls": calls,
                "valid_tool_calls": valid,
                "failed_tool_calls": failed_calls,
                "recovered_after_failure": recovered,
                "total_tokens": toks,
                "wall_s": round(ep_wall_s, 3) if ep_wall_s is not None else None,
                "terminal_reason": row.get("terminal_reason"),
                "provider_error": row.get("provider_error"),
            }
        )

    return {
        "split": str(pack_report.get("split", "")),
        "mode": str(pack_report.get("mode", "")),
        "roots_sha256": str(pack_report.get("roots_sha256", "")),
        "root_count": n,
        "task_success": sum(1 for r in enriched_rows if r["task_success"]),
        "task_success_rate": round(sum(1 for r in enriched_rows if r["task_success"]) / max(1, n), 6),
        "verified_success": verified_jobs,
        "verified_success_rate": round(verified_jobs / max(1, n), 6),
        "public_success": sum(1 for r in enriched_rows if r["public_success"]),
        "public_success_rate": round(sum(1 for r in enriched_rows if r["public_success"]) / max(1, n), 6),
        "tool_calls_total": tot_calls,
        "valid_tool_calls_total": val_calls,
        "valid_tool_call_rate": round(val_calls / max(1, tot_calls), 6) if tot_calls else 0.0,
        "episodes_with_failed_call": episodes_with_failed_call,
        "episodes_recovered_after_failure": episodes_recovered_after_failure,
        "failure_recovery_rate": (
            round(episodes_recovered_after_failure / episodes_with_failed_call, 6)
            if episodes_with_failed_call > 0
            else None
        ),
        "total_tokens": total_tokens,
        "wall_s_total": round(total_wall_s, 3),
        "tokens_per_verified_job": round(total_tokens / verified_jobs, 2) if verified_jobs > 0 else None,
        "wall_s_per_verified_job": round(total_wall_s / verified_jobs, 3) if verified_jobs > 0 else None,
        "replay_failures": replay_failures,
        "provider_errors": provider_errors,
        "rows": enriched_rows,
    }


def exact_mcnemar_p(wins_b: int, wins_a: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (b-only vs a-only)."""
    k = wins_b + wins_a
    if k <= 0:
        return 1.0
    m = min(wins_b, wins_a)
    tail = sum(math.comb(k, j) for j in range(m + 1)) / (2.0**k)
    return min(1.0, 2.0 * tail)


def paired_binary_stats(
    arm_a: Mapping[str, bool | int],
    arm_b: Mapping[str, bool | int],
    *,
    label_a: str = "arm_a",
    label_b: str = "arm_b",
) -> dict[str, Any]:
    """Exact paired binary statistics for ``arm_b - arm_a`` over identical root keys.

    Computes per-root wins/losses/ties, exact two-sided McNemar p-value, and both
    Bonett-Price (2012, +1/cell) and Agresti-Min (2005, +0.5/cell) paired 95% CIs.
    """
    keys_a = set(arm_a.keys())
    keys_b = set(arm_b.keys())
    if keys_a != keys_b:
        raise ValueError(f"Mismatched root sets: {len(keys_a)} vs {len(keys_b)}")
    keys = sorted(keys_a)
    n = len(keys)
    if n == 0:
        raise ValueError("Cannot compute paired statistics on empty root set")

    n11 = n01 = n10 = n00 = 0
    b_win_roots: list[str] = []
    a_win_roots: list[str] = []
    for k in keys:
        va = 1 if bool(arm_a[k]) else 0
        vb = 1 if bool(arm_b[k]) else 0
        if va == 1 and vb == 1:
            n11 += 1
        elif va == 0 and vb == 1:
            n01 += 1
            b_win_roots.append(k)
        elif va == 1 and vb == 0:
            n10 += 1
            a_win_roots.append(k)
        else:
            n00 += 1

    rate_a = (n11 + n10) / n
    rate_b = (n11 + n01) / n
    delta = rate_b - rate_a

    def _adj_wald(add: float) -> tuple[float, float]:
        n_adj = n + 4.0 * add
        p01 = (n01 + add) / n_adj
        p10 = (n10 + add) / n_adj
        d_adj = p01 - p10
        se = math.sqrt(max(0.0, (p01 + p10 - d_adj * d_adj) / n_adj))
        return (round(max(-1.0, d_adj - _Z_95 * se), 6), round(min(1.0, d_adj + _Z_95 * se), 6))

    bp_lo, bp_hi = _adj_wald(1.0)
    am_lo, am_hi = _adj_wald(0.5)
    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_roots": n,
        "rate_a": round(rate_a, 6),
        "rate_b": round(rate_b, 6),
        "delta_b_minus_a": round(delta, 6),
        "delta_pp": round(delta * 100.0, 3),
        "both_pass": n11,
        "b_only_wins": n01,
        "a_only_wins": n10,
        "both_fail": n00,
        "b_win_roots": b_win_roots,
        "a_win_roots": a_win_roots,
        "mcnemar_exact_p": round(exact_mcnemar_p(n01, n10), 6),
        "ci95_bonett_price": [bp_lo, bp_hi],
        "ci95_agresti_min": [am_lo, am_hi],
    }


def paired_root_clustered_stats(
    per_seed_diffs: Mapping[str, Sequence[float]],
    *,
    label_a: str = "arm_a",
    label_b: str = "arm_b",
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 20261219,
) -> dict[str, Any]:
    """Root-clustered paired difference inference across independent roots (never pseudo-replicating seeds).

    ``per_seed_diffs`` maps each independent ``root_id`` to its paired difference(s)
    ``b - a`` (in ``[-1.0, 1.0]``) across one or more paired seeds. Computes:
    - Mean root-level difference ``delta = mean_r(mean_s(d_{r,s}))``;
    - Root-level win/loss/tie counts (``mean_d > 0``, ``mean_d < 0``, ``mean_d == 0``);
    - Exact two-sided Student-t 95% CI over the ``N`` independent roots;
    - Deterministic root-cluster percentile bootstrap 95% CI (``n_bootstrap`` resamples);
    - Conservative finite-sample 95% CI combining Student-t with Bonett-Price floor when variance is zero.
    """
    roots = sorted(per_seed_diffs.keys())
    n = len(roots)
    if n == 0:
        raise ValueError("Cannot compute root-clustered stats on empty roots")

    root_means = [sum(per_seed_diffs[r]) / len(per_seed_diffs[r]) for r in roots]
    mean_d = sum(root_means) / n
    wins_b = sum(1 for d in root_means if d > 1e-12)
    wins_a = sum(1 for d in root_means if d < -1e-12)
    ties = n - wins_b - wins_a

    if n > 1:
        var = sum((d - mean_d) ** 2 for d in root_means) / (n - 1)
        se = math.sqrt(var / n)
        t_crit = _t_crit_95(n - 1)
        t_lo = max(-1.0, mean_d - t_crit * se)
        t_hi = min(1.0, mean_d + t_crit * se)
    else:
        se = float("nan")
        t_lo, t_hi = -1.0, 1.0

    # Conservative finite-sample uncertainty floor (Bonett-Price 0-discordant se = sqrt(2)/(n+4))
    # so zero-variance samples on small N never claim artificially tight 0-width CIs!
    bp_floor_se = math.sqrt(2.0 / ((n + 4.0) ** 2))
    eff_se = max(se if not math.isnan(se) else 0.0, bp_floor_se)
    cons_lo = max(-1.0, mean_d - _Z_95 * eff_se)
    cons_hi = min(1.0, mean_d + _Z_95 * eff_se)

    rng = random.Random(bootstrap_seed)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        s = 0.0
        for _ in range(n):
            s += root_means[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    b_lo = boot_means[int(0.025 * n_bootstrap)]
    b_hi = boot_means[min(n_bootstrap - 1, int(0.975 * n_bootstrap))]

    # Primary conservative interval: widest lower/upper envelope of Student-t and floor-protected CI
    primary_lo = min(t_lo, cons_lo)
    primary_hi = max(t_hi, cons_hi)

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_independent_roots": n,
        "mean_delta_b_minus_a": round(mean_d, 6),
        "mean_delta_pp": round(mean_d * 100.0, 3),
        "root_wins_b": wins_b,
        "root_wins_a": wins_a,
        "root_ties": ties,
        "se_root_clustered": round(se, 6) if not math.isnan(se) else None,
        "ci95_student_t": [round(t_lo, 6), round(t_hi, 6)],
        "ci95_bootstrap": [round(b_lo, 6), round(b_hi, 6)],
        "ci95_conservative_primary": [round(primary_lo, 6), round(primary_hi, 6)],
        "mcnemar_exact_p_root_sign": round(exact_mcnemar_p(wins_b, wins_a), 6),
        "b_win_roots": [r for r, d in zip(roots, root_means, strict=True) if d > 1e-12],
        "a_win_roots": [r for r, d in zip(roots, root_means, strict=True) if d < -1e-12],
    }


def blinded_preference_schedule(
    item_ids: Sequence[str],
    *,
    arm_left: str = "whole_stack",
    arm_right: str = "coda_only",
    salt: str = "dg-gp-02-blinded-v1",
) -> list[dict[str, Any]]:
    """Build a deterministic blinded + position-swapped A/B evaluation schedule.

    Each item is evaluated TWICE:
      - ``order=0``: deterministic coin flip assigns ``arm_left`` or ``arm_right`` to Response A
      - ``order=1``: exact opposite slot assignment (swapped A/B) to neutralize position bias.
    """
    schedule: list[dict[str, Any]] = []
    for item_id in item_ids:
        digest = hashlib.sha256(f"{salt}:{item_id}".encode()).digest()
        first_is_left = (digest[0] % 2) == 0
        slot0 = (arm_left, arm_right) if first_is_left else (arm_right, arm_left)
        slot1 = (slot0[1], slot0[0])
        for order_idx, (resp_a_arm, resp_b_arm) in enumerate((slot0, slot1)):
            pair_hash = hashlib.sha256(f"{salt}:{item_id}:{order_idx}".encode()).hexdigest()[:12]
            schedule.append(
                {
                    "pair_id": f"blind_{pair_hash}",
                    "item_id": item_id,
                    "swap_order": order_idx,
                    "response_a_arm": resp_a_arm,
                    "response_b_arm": resp_b_arm,
                }
            )
    return schedule


def adjudicate_position_swapped_preferences(
    judgments: Sequence[Mapping[str, Any]],
    *,
    arm_a: str = "whole_stack",
    arm_b: str = "coda_only",
) -> dict[str, Any]:
    """Adjudicate blinded position-swapped judgments into consistent arm wins vs. ties.

    Each item has two blinded judgments (``swap_order = 0`` and ``swap_order = 1``), each
    returning ``winner`` in ``{"A", "B", "TIE"}``. Mapping ``A/B`` back to arm names:
      - If both orders prefer the same arm -> consistent win
        (``diff = +1`` for ``arm_b``, ``-1`` for ``arm_a``).
      - If one prefers ``arm_b`` and the other is ``TIE`` -> weak win? NO — strict position-swap
        consistency treats discordant / half-tie pairs as ``TIE`` (0.0) to prevent position bias!
        We ALSO report soft score (mean of the two orders in {-1, -0.5, 0, +0.5, +1}) as a secondary diagnostic.
    """
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for j in judgments:
        by_item[str(j["item_id"])].append(dict(j))

    strict_wins_b = 0
    strict_wins_a = 0
    strict_ties = 0
    position_inconsistent = 0
    item_outcomes: list[dict[str, Any]] = []
    per_root_diffs: dict[str, list[float]] = defaultdict(list)
    per_root_soft_diffs: dict[str, list[float]] = defaultdict(list)

    for item_id in sorted(by_item):
        pair = sorted(by_item[item_id], key=lambda x: int(x.get("swap_order", 0)))
        if len(pair) != 2:
            raise ValueError(f"Expected exactly 2 position-swapped judgments for {item_id}, got {len(pair)}")
        resolved_arms: list[str] = []
        for entry in pair:
            w = str(entry.get("winner", "TIE")).strip().upper()
            if w == "A":
                resolved_arms.append(str(entry["response_a_arm"]))
            elif w == "B":
                resolved_arms.append(str(entry["response_b_arm"]))
            else:
                resolved_arms.append("TIE")

        if resolved_arms[0] == resolved_arms[1] == arm_b:
            strict_winner = arm_b
            strict_diff = 1.0
            strict_wins_b += 1
        elif resolved_arms[0] == resolved_arms[1] == arm_a:
            strict_winner = arm_a
            strict_diff = -1.0
            strict_wins_a += 1
        else:
            strict_winner = "TIE"
            strict_diff = 0.0
            strict_ties += 1
            if resolved_arms[0] != resolved_arms[1] and "TIE" not in resolved_arms:
                position_inconsistent += 1

        # Soft preference score: average across both positions (+1 arm_b, -1 arm_a, 0 tie)
        vals = [1.0 if r == arm_b else (-1.0 if r == arm_a else 0.0) for r in resolved_arms]
        soft_diff = sum(vals) / 2.0

        root_key = str(pair[0].get("root_id") or item_id)
        # Note: converting preference diff in {-1, 0, +1} to win-rate delta (Pref(b) - Pref(a)) with ties split 0.5/0.5:
        #   Pref(b) = (1 + strict_diff) / 2, Pref(a) = (1 - strict_diff) / 2  =>  Pref(b) - Pref(a) = strict_diff!
        per_root_diffs[root_key].append(strict_diff)
        per_root_soft_diffs[root_key].append(soft_diff)
        item_outcomes.append(
            {
                "item_id": item_id,
                "root_id": root_key,
                "resolved_orders": resolved_arms,
                "strict_winner": strict_winner,
                "strict_diff": strict_diff,
                "soft_diff": soft_diff,
            }
        )

    n = len(item_outcomes)
    pref_b_split_ties = (strict_wins_b + 0.5 * strict_ties) / max(1, n)
    pref_a_split_ties = (strict_wins_a + 0.5 * strict_ties) / max(1, n)
    decisive = strict_wins_b + strict_wins_a
    pref_b_no_ties = (strict_wins_b / decisive) if decisive > 0 else 0.5

    root_stats = paired_root_clustered_stats(per_root_diffs, label_a=arm_a, label_b=arm_b)
    root_stats_soft = paired_root_clustered_stats(per_root_soft_diffs, label_a=arm_a, label_b=arm_b)

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "total_items": n,
        "strict_wins_b": strict_wins_b,
        "strict_wins_a": strict_wins_a,
        "strict_ties": strict_ties,
        "position_inconsistent_pairs": position_inconsistent,
        "pref_rate_b_ties_split": round(pref_b_split_ties, 6),
        "pref_rate_a_ties_split": round(pref_a_split_ties, 6),
        "delta_pref_b_minus_a_ties_split": round(pref_b_split_ties - pref_a_split_ties, 6),
        "pref_rate_b_excluding_ties": round(pref_b_no_ties, 6),
        "root_clustered_strict": root_stats,
        "root_clustered_soft": root_stats_soft,
        "items": item_outcomes,
    }


def evaluate_dg_gp_02_decision(
    *,
    voice_delta: float,
    voice_ci95: tuple[float, float],
    gb5_delta: float,
    gb5_ci95: tuple[float, float],
    new_critical_tool_policy_failures: int,
    margin: float = 0.05,
) -> dict[str, Any]:
    """Apply the pre-committed DG-GP-02 decision rule strictly without post-hoc overrides.

    Parameters
    ----------
    voice_delta:
        ``Pref(coda_only) - Pref(whole_stack)`` in ``[-1, 1]`` (``-0.05`` = ``-5 pp``).
    voice_ci95:
        Two-sided 95% root-clustered confidence interval ``(lo, hi)`` for ``voice_delta``.
    gb5_delta:
        ``Success(coda_only) - Success(unchanged_armA)`` on pinned GB-V5 in ``[-1, 1]``.
    gb5_ci95:
        Two-sided 95% root-clustered confidence interval ``(lo, hi)`` for ``gb5_delta``.
    new_critical_tool_policy_failures:
        Count of new critical tool-policy regressions in ``coda_only`` vs. ``unchanged_armA``.
    margin:
        Non-inferiority tolerance (default ``0.05`` = ``5 pp``).
    """
    v_lo, v_hi = float(voice_ci95[0]), float(voice_ci95[1])
    g_lo, g_hi = float(gb5_ci95[0]), float(gb5_ci95[1])
    thresh = -abs(float(margin))

    reasons: list[str] = []
    if new_critical_tool_policy_failures > 0:
        reasons.append(f"new_critical_tool_policy_failures={new_critical_tool_policy_failures} (> 0)")
    if v_hi < thresh:
        reasons.append(f"voice_ci95_upper={v_hi:.4f} < {thresh:.4f} (statistically worse than -{margin * 100:.1f} pp)")
    if g_hi < thresh:
        reasons.append(f"gb5_ci95_upper={g_hi:.4f} < {thresh:.4f} (statistically worse than -{margin * 100:.1f} pp)")

    if reasons:
        verdict = "DO_NOT_ADVANCE"
    elif voice_delta >= thresh and v_lo >= thresh and gb5_delta >= thresh and g_lo >= thresh:
        verdict = "ADVANCE_CODA_ONLY_BETA_CANDIDATE"
        reasons.append(
            f"voice_ci95_lower={v_lo:.4f} >= {thresh:.4f}, gb5_ci95_lower={g_lo:.4f} >= {thresh:.4f}, "
            "and 0 new critical tool-policy failures"
        )
    else:
        verdict = "INCONCLUSIVE"
        if v_lo < thresh:
            reasons.append(
                f"voice_ci95=[{v_lo:.4f}, {v_hi:.4f}] crosses {thresh:.4f} "
                f"(cannot resolve ±{margin * 100:.1f} pp margin)"
            )
        if g_lo < thresh:
            reasons.append(
                f"gb5_ci95=[{g_lo:.4f}, {g_hi:.4f}] crosses {thresh:.4f} "
                f"(cannot resolve ±{margin * 100:.1f} pp margin)"
            )

    return {
        "schema_version": "datagoblin.dg_gp_02.decision.v1",
        "verdict": verdict,
        "margin_pp": round(abs(margin) * 100.0, 2),
        "voice_delta_pp": round(voice_delta * 100.0, 3),
        "voice_ci95_pp": [round(v_lo * 100.0, 3), round(v_hi * 100.0, 3)],
        "gb5_delta_pp": round(gb5_delta * 100.0, 3),
        "gb5_ci95_pp": [round(g_lo * 100.0, 3), round(g_hi * 100.0, 3)],
        "new_critical_tool_policy_failures": int(new_critical_tool_policy_failures),
        "alpha_promotion_authorized": False,
        "merge_authorized": False,
        "reasons": reasons,
    }
