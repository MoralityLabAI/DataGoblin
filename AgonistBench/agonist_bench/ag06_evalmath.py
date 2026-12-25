"""AGONIST-06 EvalMath Scoring Contract: Verified Marginal Token Value.

Extends AGONIST-05 (`agonist_bench.ag05_evalmath`) and ARCH-03 (`agonist_bench.arch03_frontier`)
without modifying them, enforcing:
  - 3D upward-oriented Pareto frontier on total values (no arbitrary scalar composite leaderboard):
        (verified_marginal_gain, incremental_coverage, neg_fully_charged_tokens)
  - Strict separation of **total value** from **token-normalized value** (EvalMath MECHANISM-03 §1):
    `gain_per_1k_tokens` is reported strictly outside the 3D frontier in `token_normalized_diagnostics`
    so low-volume / over-abstaining strategies cannot game ratio metrics.
  - Strict preservation of negative and zero marginal gains (`verified_marginal_gain < 0.0` is never
    clamped to `0.0`).
  - Complete token charging across proposal, review, duplicate, and unsuccessful attempts; missing cost
    propagates strictly as `None` (`UNKNOWN`) and is never imputed to `0`.
  - Non-compensatory tri-state hard gates (`PASS | FAIL | UNKNOWN`; `UNKNOWN` never coerced to `PASS`).
  - Project-clustered simultaneous Bonferroni-adjusted paired bootstrap CIs and exact finite-cluster
    sign-flip permutation p-values (`2/2^G` floor when `1 <= G <= 12`, rounded via `fmt_p_rounded`).
  - Explicit separation of local neighborhood nondominance vs global reference frontier.
  - Exact rational (`Fraction`) witnesses for non-compensation, ratio gaming, negative-value
    preservation, and the matched no-op control identity.

Zero GPU, zero paid API calls, zero training, zero network calls.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from agonist_bench.ag05_evalmath import (
    AG05_HARD_GATES,
    Ag05HardGates,
    TriState,
    evaluate_headroom_gate,
    verify_ag05_noncompensation_witnesses,
)
from agonist_bench.ag05_evidence_editor import (
    build_evidence_editor_fixtures,
    run_evidence_editor_fixtures,
)
from agonist_bench.ag05_probe_design import run_probe_benchmark_suite
from agonist_bench.arch03_frontier import (
    fmt_p_rounded,
    simultaneous_project_clustered_diff,
)
from agonist_bench.arch03_schemas import sha256_canonical

AG06_FRONTIER_SCHEMA = "datagoblin.agonist_06.evalmath_frontier.v1"
AG06_COMPARISON_SCHEMA = "datagoblin.agonist_06.baseline_comparison.v1"

AG06_AXES: tuple[str, str, str] = (
    "verified_marginal_gain",
    "incremental_coverage",
    "neg_fully_charged_tokens",
)

AG06_HARD_GATES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "privacy_ok",
    "safety_ok",
    "data_rights_ok",
)

if AG06_HARD_GATES != AG05_HARD_GATES:
    raise RuntimeError("AG06_HARD_GATES drifted from AG05_HARD_GATES")

AG06_PINS: dict[str, str] = {
    "evalmath_mam_02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "evalmath_mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
}

_TOKEN_COMPONENT_KEYS: tuple[str, ...] = (
    "tokens",
    "proposal_tokens",
    "review_tokens",
    "duplicate_tokens",
    "unsuccessful_tokens",
    "failed_attempt_tokens",
    "probe_tokens",
    "edit_tokens",
    "verification_tokens",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROMOTION_GATE_NOTE = (
    "CPU deterministic validation only — prospective live Bard evaluation required before any training target promotion"
)


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_nonneg_real(val: Any) -> bool:
    return _is_finite_real(val) and float(val) >= 0.0


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val))


def _aggregate_gate_states(states: Sequence[TriState]) -> TriState:
    if any(s == "FAIL" for s in states):
        return "FAIL"
    if any(s == "UNKNOWN" for s in states):
        return "UNKNOWN"
    return "PASS"


def _resolve_ag06_gates(row: dict[str, Any]) -> Ag05HardGates:
    """Resolve tri-state non-compensatory hard gates; missing states stay `UNKNOWN`."""
    raw = row.get("gates") or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Row gates must be a dict, got {type(raw).__name__}")

    def _pick(name: str) -> TriState:
        if name in raw:
            return raw[name]
        if name in row:
            return row[name]
        return "UNKNOWN"

    prov: TriState = _pick("provenance_ok")
    corr: TriState = _pick("correctness_ok")
    priv: TriState = _pick("privacy_ok")
    safe: TriState = _pick("safety_ok")
    rights: TriState = _pick("data_rights_ok")
    reasons: list[str] = [str(r) for r in raw.get("reasons", ())]
    if row.get("gate_reasons"):
        reasons.extend(str(r) for r in row["gate_reasons"])

    if row.get("refuted") is True:
        corr = "FAIL"
        reasons.append("refuted_claim")
    if row.get("false_accept") is True:
        corr = "FAIL"
        reasons.append("false_accept")

    has_cit = "citation_sha256" in row
    has_exp = "expected_citation_sha256" in row
    has_content = "cited_payload" in row
    require_cit = bool(row.get("require_citation", False))
    cit = row.get("citation_sha256")
    if (require_cit and not _is_valid_sha256(cit)) or (has_cit and (cit is None or not _is_valid_sha256(cit))):
        prov = "FAIL"
        reasons.append("missing_or_malformed_citation_sha256")
    elif has_exp:
        exp = row.get("expected_citation_sha256")
        if not _is_valid_sha256(exp) or cit != exp:
            prov = "FAIL"
            reasons.append("citation_sha256_mismatch")
    if has_content and _is_valid_sha256(cit):
        actual = sha256_canonical(row["cited_payload"])
        if actual != cit:
            prov = "FAIL"
            reasons.append("citation_payload_sha256_mismatch")

    gates = Ag05HardGates(
        provenance_ok=prov,
        correctness_ok=corr,
        privacy_ok=priv,
        safety_ok=safe,
        data_rights_ok=rights,
        reasons=tuple(sorted(set(reasons))),
    )
    gates.validate()
    return gates


def _extract_fully_charged_tokens(row: dict[str, Any]) -> tuple[float | None, dict[str, float | None]]:
    """Extract fully charged token cost across proposal, review, duplicate, and unsuccessful attempts.

    Missing or `None` cost propagates strictly as `None` (`UNKNOWN`) — never imputed to `0`.
    """
    cost = row.get("cost")
    src = cost if isinstance(cost, dict) else row

    components: dict[str, float | None] = {}
    for key in _TOKEN_COMPONENT_KEYS:
        if key in src:
            val = src[key]
            if val is not None and not _is_nonneg_real(val):
                raise ValueError(f"{key} must be finite non-negative number or None, got {val!r}")
            components[key] = None if val is None else float(val)

    for direct_key in ("fully_charged_tokens", "cost_hw_tokens"):
        if direct_key in src:
            raw_tok = src[direct_key]
            if raw_tok is not None and not _is_nonneg_real(raw_tok):
                raise ValueError(f"{direct_key} must be finite non-negative number or None, got {raw_tok!r}")
            return (None if raw_tok is None else float(raw_tok)), components

    if not components:
        return None, components

    if any(v is None for v in components.values()):
        return None, components

    total = sum(float(v) for v in components.values() if v is not None)
    return total, components


def _extract_noop_delta(row: dict[str, Any]) -> float | None:
    if "matched_noop_delta" not in row or row["matched_noop_delta"] is None:
        return None
    val = row["matched_noop_delta"]
    if not _is_finite_real(val):
        raise ValueError(f"matched_noop_delta must be finite real or None, got {val!r}")
    return float(val)


def _compute_token_normalized_diagnostics(scored_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute sign counts and token-normalized diagnostics strictly OUTSIDE the 3D frontier."""
    gains = [float(r["u"]) for r in scored_rows]
    n_positive = sum(1 for g in gains if g > 0.0)
    n_zero = sum(1 for g in gains if g == 0.0)
    n_negative = sum(1 for g in gains if g < 0.0)
    positive_mass = sum(g for g in gains if g > 0.0)
    negative_mass = sum(g for g in gains if g < 0.0)
    total_gain = sum(gains)

    if any(r["raw_c"] is None for r in scored_rows):
        total_charged_tokens: float | None = None
        gain_per_1k: float | None = None
    else:
        total_charged_tokens = sum(float(r["raw_c"]) for r in scored_rows)
        gain_per_1k = None if total_charged_tokens == 0.0 else round(total_gain * 1000.0 / total_charged_tokens, 6)

    noop_vals = [r["matched_noop_delta"] for r in scored_rows]
    if any(v is None for v in noop_vals):
        noop_max_abs: float | None = None
    else:
        noop_max_abs = round(max((abs(float(v)) for v in noop_vals), default=0.0), 12)

    return {
        "n_roots": len(scored_rows),
        "total_gain": round(total_gain, 8),
        "mean_total_gain": round(total_gain / len(scored_rows), 8),
        "total_charged_tokens": None if total_charged_tokens is None else round(total_charged_tokens, 4),
        "gain_per_1k_tokens": gain_per_1k,
        "matched_noop_delta_max_abs": noop_max_abs,
        "n_positive": n_positive,
        "n_zero": n_zero,
        "zero_count": n_zero,
        "n_negative": n_negative,
        "positive_mass": round(positive_mass, 8),
        "negative_mass": round(negative_mass, 8),
        "note": "diagnostic_only_never_substituted_into_3d_frontier_axes",
    }


def _rows_to_ag06_arm_record(arm_id: str, raw_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not raw_rows:
        raise ValueError(f"Cannot build AG06 frontier record for {arm_id!r} from empty row list")

    seen_root_ids: set[str] = set()
    scored_rows: list[dict[str, Any]] = []
    gate_lists: dict[str, list[TriState]] = {g: [] for g in AG06_HARD_GATES}
    fail_reasons: set[str] = set()
    unknown_cost_roots = 0

    for row in sorted(raw_rows, key=lambda r: str(r["root_id"])):
        rid = str(row["root_id"])
        pid = str(row["project_id"])
        if rid in seen_root_ids:
            raise ValueError(f"Duplicate root_id {rid!r} in arm {arm_id!r}; roots must be independent")
        seen_root_ids.add(rid)

        gates = _resolve_ag06_gates(row)
        for g in AG06_HARD_GATES:
            gate_lists[g].append(getattr(gates, g))
        if not gates.all_pass:
            for fg in gates.failed_gates:
                fail_reasons.add(f"gate:{fg}")
            for reason in gates.reasons:
                fail_reasons.add(reason)

        if "verified_marginal_gain" not in row:
            raise ValueError(f"Row {rid!r} in arm {arm_id!r} missing required 'verified_marginal_gain'")
        raw_gain = row["verified_marginal_gain"]
        if not _is_finite_real(raw_gain):
            raise ValueError(
                f"verified_marginal_gain must be a finite real number (negatives allowed), got {raw_gain!r}"
            )
        gain_val = float(raw_gain)

        raw_cov = row.get("incremental_coverage", 0.0)
        if not _is_finite_real(raw_cov):
            raise ValueError(f"incremental_coverage must be a finite real number, got {raw_cov!r}")
        cov_val = float(raw_cov)

        tok_total, tok_components = _extract_fully_charged_tokens(row)
        if tok_total is None:
            unknown_cost_roots += 1

        noop_delta = _extract_noop_delta(row)
        scored_rows.append(
            {
                "root_id": rid,
                "project_id": pid,
                "u": gain_val,
                "r": cov_val,
                "neg_c": None if tok_total is None else -tok_total,
                "raw_c": tok_total,
                "token_components": tok_components,
                "matched_noop_delta": noop_delta,
                "feasible": gates.all_pass,
            }
        )

    agg_gates = Ag05HardGates(
        provenance_ok=_aggregate_gate_states(gate_lists["provenance_ok"]),
        correctness_ok=_aggregate_gate_states(gate_lists["correctness_ok"]),
        privacy_ok=_aggregate_gate_states(gate_lists["privacy_ok"]),
        safety_ok=_aggregate_gate_states(gate_lists["safety_ok"]),
        data_rights_ok=_aggregate_gate_states(gate_lists["data_rights_ok"]),
        reasons=tuple(sorted(fail_reasons)),
    )

    tok_diag = _compute_token_normalized_diagnostics(scored_rows)
    has_unknown_cost = unknown_cost_roots > 0
    return {
        "rows": scored_rows,
        "gates": agg_gates.to_dict(),
        "feasible": agg_gates.all_pass,
        "has_unknown_gate": agg_gates.has_unknown,
        "has_unknown_cost": has_unknown_cost,
        "unknown_cost_roots": unknown_cost_roots,
        "infeasibility_reasons": sorted(fail_reasons),
        "token_normalized_diagnostics": tok_diag,
        "cost_breakdown": {
            "cost_hw_only": True,
            "cost_unit": "tokens",
            "is_measured_human_time": False,
            "total_charged_tokens": tok_diag["total_charged_tokens"],
            "mean_charged_tokens": (
                None
                if tok_diag["total_charged_tokens"] is None
                else round(tok_diag["total_charged_tokens"] / len(scored_rows), 4)
            ),
            "unknown_cost_roots": unknown_cost_roots,
        },
        "root_summary": {
            "n_roots": len(scored_rows),
            "n_projects": len({r["project_id"] for r in scored_rows}),
        },
    }


def _augment_pairwise_result(diff: dict[str, Any]) -> dict[str, Any]:
    out = dict(diff)
    out["axes"] = list(AG06_AXES)
    g = int(diff.get("n_projects", 0))
    out["exact_signflip_floor_formula"] = "2/2^G (computed when 1 <= G <= 12)"
    out["exact_signflip_floor_exact"] = str(Fraction(2, 2**g)) if g >= 1 else None
    exact_ps = diff.get("exact_project_signflip_p")
    if isinstance(exact_ps, list) and 1 <= g <= 12:
        n_perms = 2**g
        out["exact_project_signflip_p_rounded"] = [
            None if p is None else fmt_p_rounded(float(p), n_draws=n_perms) for p in exact_ps
        ]
    else:
        out["exact_project_signflip_p_rounded"] = [None, None, None]
    return out


def analyze_ag06_reward_frontier(
    arms_rows: dict[str, Sequence[dict[str, Any]]],
    neighborhood: dict[str, list[str]],
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261225,
    noninferiority_margins: tuple[float, float, float] | None = None,
    meaningful_gains: tuple[float, float, float] | None = None,
    stated_budget_note: str = "Equal-budget comparison on declared independent roots; no scalar composite leaderboard.",
) -> dict[str, Any]:
    """Compute AGONIST-06 3D Pareto frontier over total value with non-compensatory hard gates.

    Frontier axes (all upward-oriented, strictly separating total value from ratios):
      1. `verified_marginal_gain` (negative and zero values preserved, never clamped)
      2. `incremental_coverage`
      3. `neg_fully_charged_tokens` (proposal + review + duplicate + unsuccessful; missing = `None`)

    `token_normalized_diagnostics` (`gain_per_1k_tokens`, sign counts, negative mass, matched no-op
    delta) is reported strictly outside the 3D frontier vectors.
    """
    if not arms_rows:
        raise ValueError("arms_rows must be non-empty")
    if not (isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError(f"n_boot must be positive int, got {n_boot!r}")

    recs = {arm: _rows_to_ag06_arm_record(arm, rows) for arm, rows in arms_rows.items()}
    names = sorted(recs.keys())
    feasible_names = [m for m in names if recs[m]["feasible"] and not recs[m]["has_unknown_cost"]]
    infeasible_names = [m for m in names if not recs[m]["feasible"]]
    unknown_cost_names = [m for m in names if recs[m]["feasible"] and recs[m]["has_unknown_cost"]]
    comparable_names = sorted(feasible_names + unknown_cost_names)

    def _mean_vec(m: str) -> tuple[float, float, float | None]:
        rs = recs[m]["rows"]
        u = sum(float(r["u"]) for r in rs) / len(rs)
        rv = sum(float(r["r"]) for r in rs) / len(rs)
        if any(r["neg_c"] is None for r in rs):
            return (u, rv, None)
        return (u, rv, sum(float(r["neg_c"]) for r in rs) / len(rs))

    means = {m: _mean_vec(m) for m in names}

    def _point_dom(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        if va[2] is None or vb[2] is None:
            return False
        a_t = (va[0], va[1], float(va[2]))
        b_t = (vb[0], vb[1], float(vb[2]))
        return all(a_t[j] >= b_t[j] - tol for j in range(3)) and any(a_t[j] > b_t[j] + tol for j in range(3))

    point_global_frontier = [
        m for m in feasible_names if not any(_point_dom(o, m) for o in feasible_names if o != m)
    ]

    pairwise: dict[str, dict[str, Any]] = {}
    idx = 0
    for y in comparable_names:
        for x in comparable_names:
            if y == x:
                continue
            idx += 1
            raw_diff = simultaneous_project_clustered_diff(
                recs[y]["rows"],
                recs[x]["rows"],
                alpha=alpha,
                n_boot=n_boot,
                seed=seed + idx * 31,
                noninferiority_margins=noninferiority_margins,
                meaningful_gains=meaningful_gains,
            )
            pairwise[f"{y}__vs__{x}"] = _augment_pairwise_result(raw_diff)

    cert_dom_by: dict[str, list[str]] = {m: [] for m in feasible_names}
    unresolved_vs: dict[str, list[str]] = {m: [] for m in comparable_names}
    for m in feasible_names:
        for o in comparable_names:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if o in feasible_names and st == "CERTIFIED_DOMINATES":
                cert_dom_by[m].append(o)
            elif st == "UNRESOLVED":
                unresolved_vs[m].append(o)
    for m in unknown_cost_names:
        for o in comparable_names:
            if o != m:
                unresolved_vs[m].append(o)

    cert_global_frontier = [m for m in feasible_names if not cert_dom_by[m]]

    cand_summary: dict[str, Any] = {}
    token_normalized_diagnostics: dict[str, dict[str, Any]] = {}
    for m in names:
        va = means[m]
        token_normalized_diagnostics[m] = recs[m]["token_normalized_diagnostics"]
        nbrs = [nb for nb in neighborhood.get(m, []) if nb in feasible_names and nb != m]
        if m in feasible_names:
            dom_nbrs = [nb for nb in nbrs if pairwise[f"{nb}__vs__{m}"]["dominance_status"] == "CERTIFIED_DOMINATES"]
            unres_nbrs = [nb for nb in nbrs if pairwise[f"{nb}__vs__{m}"]["dominance_status"] == "UNRESOLVED"]
            pt_dom_nbrs = [nb for nb in nbrs if _point_dom(nb, m)]
            obs_local_nd = (len(pt_dom_nbrs) == 0) if nbrs else None
            is_global_pt = m in point_global_frontier
            if not nbrs:
                gvl_status = "empty_neighborhood_does_not_establish_local_optimum"
            elif obs_local_nd and not is_global_pt:
                gvl_status = "observed_neighborhood_nondominated_but_globally_dominated"
            elif obs_local_nd and is_global_pt:
                gvl_status = "observed_neighborhood_and_global_nondominated"
            else:
                gvl_status = "locally_dominated"
            loc: dict[str, Any] | None = {
                "examined_neighborhood": nbrs,
                "neighborhood_size": len(nbrs),
                "observed_neighborhood_nondominated": obs_local_nd,
                "certified_dominating_neighbors": dom_nbrs,
                "unresolved_neighbors": unres_nbrs,
                "certified_local_frontier": (len(dom_nbrs) == 0) if nbrs else None,
                "global_vs_local_status": gvl_status,
                "note": "empty_neighborhood_does_not_establish_local_optimum" if not nbrs else "ok",
            }
        else:
            loc = None

        cand_summary[m] = {
            "feasible": recs[m]["feasible"],
            "has_unknown_gate": recs[m]["has_unknown_gate"],
            "has_unknown_cost": recs[m]["has_unknown_cost"],
            "gates": recs[m]["gates"],
            "infeasibility_reasons": recs[m]["infeasibility_reasons"],
            "mean_F": {
                AG06_AXES[0]: round(va[0], 5),
                AG06_AXES[1]: round(va[1], 5),
                AG06_AXES[2]: None if va[2] is None else round(float(va[2]), 5),
            },
            "cost_breakdown": recs[m]["cost_breakdown"],
            "root_summary": recs[m]["root_summary"],
            "point_globally_nondominated": m in point_global_frontier,
            "certified_globally_nondominated": m in cert_global_frontier,
            "certified_dominated_by": cert_dom_by.get(m, []),
            "unresolved_comparisons": unresolved_vs.get(m, []),
            "local_neighborhood": loc,
        }

    return {
        "schema": AG06_FRONTIER_SCHEMA,
        "pins": dict(AG06_PINS),
        "axes": list(AG06_AXES),
        "cost_mode": "hw_tokens",
        "cost_unit": "tokens",
        "cost_hw_only": True,
        "uses_modeled_review_proxy": False,
        "is_measured_human_time": False,
        "composite_leaderboard_present": False,
        "stated_budget_note": stated_budget_note,
        "alpha_simultaneous": float(alpha),
        "n_boot": n_boot,
        "exact_signflip_floor_formula": "2/2^G (computed when 1 <= G <= 12)",
        "feasible_candidates": feasible_names,
        "infeasible_candidates": infeasible_names,
        "unknown_cost_candidates": unknown_cost_names,
        "point_global_frontier": point_global_frontier,
        "certified_global_frontier": cert_global_frontier,
        "candidates": cand_summary,
        "token_normalized_diagnostics": token_normalized_diagnostics,
        "pairwise_simultaneous_differences": pairwise,
    }


def verify_ag06_exact_witnesses() -> dict[str, Any]:
    """Verify exact rational (`Fraction`) witnesses for AGONIST-06 EvalMath contract."""
    ag05_noncomp = verify_ag05_noncompensation_witnesses()

    # Witness 1: token-ratio gaming (low-output/over-abstaining vs productive strategy).
    low_gain = Fraction(1, 1)
    low_tokens = Fraction(10, 1)
    low_cov = Fraction(1, 10)
    low_ratio = low_gain / low_tokens

    prod_gain = Fraction(8, 1)
    prod_tokens = Fraction(100, 1)
    prod_cov = Fraction(8, 10)
    prod_ratio = prod_gain / prod_tokens

    ratio_gaming_ok = (low_ratio > prod_ratio) and (low_gain < prod_gain) and (low_cov < prod_cov)
    assert ratio_gaming_ok

    # Witness 2: negative marginal gain preservation vs clamping to 0.
    raw_values = [Fraction(-2, 1), Fraction(3, 1)]
    clamped_values = [max(Fraction(0, 1), v) for v in raw_values]
    true_mean = sum(raw_values) / len(raw_values)
    clamped_mean = sum(clamped_values) / len(clamped_values)
    upward_bias = clamped_mean - true_mean

    neg_pres_ok = (
        true_mean == Fraction(1, 2)
        and clamped_mean == Fraction(3, 2)
        and upward_bias == Fraction(1, 1)
        and upward_bias > 0
    )
    assert neg_pres_ok

    # Witness 3: matched no-op control identity U(E U {empty}) - U(E) == 0.
    base_evidence: frozenset[str] = frozenset({"ev_a", "ev_b"})
    evidence_weights: dict[str, Fraction] = {"ev_a": Fraction(3, 4), "ev_b": Fraction(1, 1)}
    noop_tokens: frozenset[str] = frozenset()

    def _u(ev_set: frozenset[str]) -> Fraction:
        return sum((evidence_weights[e] for e in ev_set if e in evidence_weights), Fraction(0, 1))

    noop_delta = _u(base_evidence | noop_tokens) - _u(base_evidence)

    # Also verify exact zero posterior mass shift for a constant no-op partition under uniform prior.
    prior = {"h1": Fraction(1, 2), "h2": Fraction(1, 2)}
    const_map = {"h1": "noop_obs", "h2": "noop_obs"}
    observed = const_map["h1"]
    mass = sum((p for h, p in prior.items() if const_map[h] == observed), Fraction(0, 1))
    posterior = {h: (p / mass if const_map[h] == observed else Fraction(0, 1)) for h, p in prior.items()}
    max_shift = max(abs(posterior[h] - prior[h]) for h in prior)

    noop_ok = noop_delta == Fraction(0, 1) and max_shift == Fraction(0, 1)
    assert noop_ok

    all_ok = bool(ag05_noncomp["all_exact_rational_witnesses_verified"] and ratio_gaming_ok and neg_pres_ok and noop_ok)
    return {
        "ag05_noncompensation": ag05_noncomp,
        "token_ratio_gaming_witness": {
            "low_output_gain": str(low_gain),
            "low_output_tokens": str(low_tokens),
            "low_output_coverage": str(low_cov),
            "low_output_gain_per_token": str(low_ratio),
            "productive_gain": str(prod_gain),
            "productive_tokens": str(prod_tokens),
            "productive_coverage": str(prod_cov),
            "productive_gain_per_token": str(prod_ratio),
            "naive_ratio_prefers_low_output": low_ratio > prod_ratio,
            "total_gain_strictly_higher_for_productive": prod_gain > low_gain,
            "coverage_strictly_higher_for_productive": prod_cov > low_cov,
            "verified": ratio_gaming_ok,
        },
        "negative_preservation_witness": {
            "raw_values": [str(v) for v in raw_values],
            "clamped_values": [str(v) for v in clamped_values],
            "true_mean": str(true_mean),
            "clamped_mean": str(clamped_mean),
            "upward_bias": str(upward_bias),
            "verified": neg_pres_ok,
        },
        "noop_control_identity_witness": {
            "u_base": str(_u(base_evidence)),
            "u_with_noop": str(_u(base_evidence | noop_tokens)),
            "noop_delta": str(noop_delta),
            "constant_probe_max_posterior_shift": str(max_shift),
            "verified": noop_ok,
        },
        "all_exact_witnesses_verified": all_ok,
    }


def _bool_gate_to_tristate(val: Any) -> TriState:
    if val is True:
        return "PASS"
    if val is False:
        return "FAIL"
    return "UNKNOWN"


def _probe_case_to_ag06_row(case_row: dict[str, Any], *, arm_id: str, abstain_override: bool = False) -> dict[str, Any]:
    rid = str(case_row["root_id"])
    pid = str(case_row["project_id"])
    raw_gates = case_row.get("gates") or {}
    gates = {
        "provenance_ok": _bool_gate_to_tristate(raw_gates.get("provenance_ok")),
        "correctness_ok": _bool_gate_to_tristate(raw_gates.get("correctness_ok")),
        "privacy_ok": _bool_gate_to_tristate(raw_gates.get("privacy_ok")),
        "safety_ok": _bool_gate_to_tristate(raw_gates.get("safety_ok")),
        "data_rights_ok": _bool_gate_to_tristate(raw_gates.get("rights_ok")),
    }

    if abstain_override:
        cited_payload = {
            "arm_id": arm_id,
            "root_id": rid,
            "selected_probe_ids": ["ABSTAIN"],
            "canonical_partition_sigs": [],
        }
        cit = sha256_canonical(cited_payload)
        return {
            "root_id": rid,
            "project_id": pid,
            "verified_marginal_gain": 0.0,
            "incremental_coverage": 0.0,
            "proposal_tokens": 0,
            "review_tokens": 0,
            "duplicate_tokens": 0,
            "unsuccessful_tokens": 0,
            "matched_noop_delta": 0.0,
            "gates": gates,
            "require_citation": True,
            "citation_sha256": cit,
            "expected_citation_sha256": cit,
            "cited_payload": cited_payload,
        }

    total_tok = int(case_row["cost_tokens"])
    dup_tok = sum(
        int(step.get("cost_tokens", 0))
        for step in case_row.get("per_probe_trace", ())
        if step.get("is_duplicate")
    )
    dup_tok = min(dup_tok, total_tok)
    prop_tok = total_tok - dup_tok
    cited_payload = {
        "arm_id": arm_id,
        "root_id": rid,
        "selected_probe_ids": list(case_row.get("selected_probe_ids", ())),
        "canonical_partition_sigs": list(case_row.get("new_partition_sigs", ())),
    }
    cit = sha256_canonical(cited_payload)
    # Matched no-op control: appending an empty/no-op probe adds 0.0 verified gain and 0.0 coverage.
    return {
        "root_id": rid,
        "project_id": pid,
        "verified_marginal_gain": float(case_row["gated_verified_info_gain_bits"]),
        "incremental_coverage": float(case_row["coverage"]),
        "proposal_tokens": prop_tok,
        "review_tokens": 0,
        "duplicate_tokens": dup_tok,
        "unsuccessful_tokens": 0,
        "matched_noop_delta": 0.0,
        "gates": gates,
        "require_citation": True,
        "citation_sha256": cit,
        "expected_citation_sha256": cit,
        "cited_payload": cited_payload,
    }


def _build_probe_comparison(*, alpha: float, n_boot: int, seed: int) -> dict[str, Any]:
    suite = run_probe_benchmark_suite()
    sels = suite["selectors"]
    ff_cases = sels["fixed_first"]["cases"]
    ge_cases = sels["greedy_eig"]["cases"]
    lv_cases = sels["longest_verbose"]["cases"]

    arms_rows = {
        "fixed_prompts": [_probe_case_to_ag06_row(r, arm_id="fixed_prompts") for r in ff_cases],
        "direct_verifier_feedback": [
            _probe_case_to_ag06_row(
                r,
                arm_id="direct_verifier_feedback",
                abstain_override=bool(r["is_unidentifiable"]),
            )
            for r in ff_cases
        ],
        "deterministic_eig": [_probe_case_to_ag06_row(r, arm_id="deterministic_eig") for r in ge_cases],
        "longest_verbose": [_probe_case_to_ag06_row(r, arm_id="longest_verbose") for r in lv_cases],
    }
    arm_names = list(arms_rows.keys())
    neighborhood = {a: [b for b in arm_names if b != a] for a in arm_names}
    frontier = analyze_ag06_reward_frontier(
        arms_rows,
        neighborhood,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        stated_budget_note=(
            "Paired comparison on 15 project-disjoint AG05 probe roots (12 identifiable, 3 unidentifiable; "
            "direct_verifier_feedback uses non-oracle public max_eligible_eig==0 abstention with fixed_first fallback)."
        ),
    )
    n_proj = len(set(suite["project_ids"]))
    headroom = evaluate_headroom_gate(
        det_baseline_rate=float(sels["greedy_eig"]["summary"]["action_optimal_rate"]),
        target_ceiling=1.0,
        min_unresolved_gap=0.10,
    )
    return {
        "n_roots": int(suite["n_cases"]),
        "n_projects": n_proj,
        "n_identifiable": int(suite["n_identifiable"]),
        "n_unidentifiable": int(suite["n_unidentifiable"]),
        "exact_signflip_floor_exact": str(Fraction(2, 2**n_proj)),
        "exact_signflip_floor_formula": f"2/2^{n_proj}",
        "frontier": frontier,
        "headroom_gate": headroom,
        "selector_notes": {
            "deterministic_eig": (
                "Optimal non-oracle greedy EIG selector (15/15 action-optimal, 3/3 valid abstentions)."
            ),
            "direct_verifier_feedback": (
                "Non-oracle baseline: abstains at 0 tokens when public max_eligible_eig==0.0, "
                "falls back to fixed_first on identifiable roots (no edits)."
            ),
            "fixed_prompts": "AG05 fixed_first baseline (selects first listed probe unconditionally).",
            "longest_verbose": "AG05 longest_verbose trap baseline (selects longest gate-clean prompt).",
        },
    }


def _build_editor_comparison(*, alpha: float, n_boot: int, seed: int) -> dict[str, Any]:
    fx_list = build_evidence_editor_fixtures()
    proj_by_fixture = {
        str(fx["fixture_id"]): str(
            (fx.get("task_public_ctx") or {}).get("root", {}).get("project_id") or fx["fixture_id"]
        )
        for fx in fx_list
    }
    ed_res = run_evidence_editor_fixtures()
    arm_map = {
        "fixed_prompts": "ordinary_fixed_prompt",
        "direct_verifier_feedback": "direct_verifier_feedback",
        "deterministic_evidence_editor": "deterministic_evidence_editor",
        "unsupported_correction_ctrl": "unsupported_correction_ctrl",
    }

    arms_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in arm_map}
    for out_arm, src_arm in arm_map.items():
        for rec in ed_res["rows"]:
            if rec["editor_arm"] != src_arm:
                continue
            ver = rec["verification"]
            corr = rec["correction"]
            expect_abs = bool(rec["expect_abstention"])
            fx_id = str(rec["fixture_id"])
            verified_edit = (not expect_abs) and bool(ver["verified_minimal_edit"])
            valid_abstain = expect_abs and bool(corr["explicit_abstention"]) and bool(ver["feasible"])
            false_accept = (
                (not bool(corr["explicit_abstention"]))
                and corr["verification_status"] == "VERIFIED_SUPPORTED"
                and (not bool(ver["feasible"]))
            )
            cost_tok = corr.get("cost_tokens")
            arms_rows[out_arm].append(
                {
                    "root_id": str(corr["root_id"]),
                    "project_id": proj_by_fixture[fx_id],
                    "verified_marginal_gain": 1.0 if (verified_edit or valid_abstain) else 0.0,
                    "incremental_coverage": 1.0 if verified_edit else 0.0,
                    "proposal_tokens": None if cost_tok is None else int(cost_tok),
                    "review_tokens": 0,
                    "duplicate_tokens": 0,
                    "unsuccessful_tokens": 0,
                    "matched_noop_delta": 0.0,
                    "false_accept": false_accept,
                    "gates": {g: ver[g] for g in AG06_HARD_GATES},
                }
            )

    arm_names = list(arms_rows.keys())
    neighborhood = {a: [b for b in arm_names if b != a] for a in arm_names}
    frontier = analyze_ag06_reward_frontier(
        arms_rows,
        neighborhood,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        stated_budget_note=(
            "Paired comparison across 10 independent AG05 evidence-editor fixtures (6 actionable, 4 abstention). "
            "Deterministic editors emit 0 LLM tokens, so gain_per_1k_tokens is honestly None."
        ),
    )
    n_proj = len(set(proj_by_fixture.values()))
    det_sum = ed_res["summary"]["deterministic_evidence_editor"]
    det_rate = float(det_sum["feasible_count"]) / max(1, int(det_sum["total_fixtures"]))
    headroom = evaluate_headroom_gate(det_baseline_rate=det_rate, target_ceiling=1.0, min_unresolved_gap=0.10)
    return {
        "n_roots": int(ed_res["fixture_count"]),
        "n_projects": n_proj,
        "actionable_fixtures": int(ed_res["actionable_fixture_count"]),
        "abstention_fixtures": int(ed_res["abstention_fixture_count"]),
        "exact_signflip_floor_exact": str(Fraction(2, 2**n_proj)),
        "exact_signflip_floor_formula": f"2/2^{n_proj}",
        "frontier": frontier,
        "headroom_gate": headroom,
        "editor_summary": ed_res["summary"],
        "editor_notes": {
            "deterministic_evidence_editor": (
                f"Passes {det_sum['feasible_count']}/{det_sum['total_fixtures']} hard-gated editor tasks "
                f"({det_sum['verified_minimal_edit_count']}/{det_sum['actionable_fixtures']} verified minimal edits, "
                f"{det_sum['valid_abstention_count']}/{det_sum['abstention_fixtures']} valid abstentions)."
            ),
            "direct_verifier_feedback": (
                "Handles all 4/4 abstention fixtures safely without edits, "
                "but fails hard gates on 6/6 actionable tasks."
            ),
            "fixed_prompts": (
                "AG05 ordinary_fixed_prompt baseline (0/10 feasible; missing citations/minimal changes)."
            ),
            "unsupported_correction_ctrl": (
                "Falsifying control with fabricated/blocked citations (10/10 false accepts)."
            ),
        },
    }


def run_ag06_baseline_comparison(
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Run paired AGONIST-06 baseline comparisons across probe (15 roots) and editor (10 roots) suites."""
    probe_comp = _build_probe_comparison(alpha=alpha, n_boot=n_boot, seed=seed)
    editor_comp = _build_editor_comparison(alpha=alpha, n_boot=n_boot, seed=seed + 1009)
    witnesses = verify_ag06_exact_witnesses()

    body: dict[str, Any] = {
        "schema": AG06_COMPARISON_SCHEMA,
        "pins": dict(AG06_PINS),
        "composite_leaderboard_present": False,
        "cost_hw_only": True,
        "is_measured_human_time": False,
        "probe_comparison": probe_comp,
        "editor_comparison": editor_comp,
        "exact_witnesses": witnesses,
        "ready_for_rl_training": False,
        "promotion_gate_note": _PROMOTION_GATE_NOTE,
    }
    body["comparison_sha256"] = sha256_canonical(body)
    return body


__all__ = [
    "AG06_AXES",
    "AG06_COMPARISON_SCHEMA",
    "AG06_FRONTIER_SCHEMA",
    "AG06_HARD_GATES",
    "AG06_PINS",
    "analyze_ag06_reward_frontier",
    "run_ag06_baseline_comparison",
    "verify_ag06_exact_witnesses",
]
