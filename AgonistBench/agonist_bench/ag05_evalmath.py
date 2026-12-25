"""AGONIST-05 EvalMath Scoring, 3D Frontier & Falsifying-Control Suite.

Grounded in:
  - EvalMath MAM-02 (`MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`):
    3D upward-oriented frontier without arbitrary scalar composite leaderboards, strict
    non-compensatory hard gates outside the reward, local vs global nondominance separation,
    and simultaneous Bonferroni-adjusted project-clustered paired bootstrap inference.
  - EvalMath COMPACTRSI-MECHANISM-03 (`MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c`, §1):
    Explicit separation between directly measured hardware/token costs (`cost_hw_only=True`,
    `is_measured_human_time=False`) and optional modeled review-time proxies
    (`cost_hw_only=False`, `uses_modeled_review_proxy=True`, `is_measured_human_time=False`).

Reuses `agonist_bench.arch03_frontier` (`fmt_p_rounded`, `simultaneous_project_clustered_diff`)
and `agonist_bench.arch03_schemas` (`HardGateVector`, `sha256_canonical`) without modifying them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from agonist_bench.arch03_frontier import (
    fmt_p_rounded,
    simultaneous_project_clustered_diff,
)
from agonist_bench.arch03_schemas import (
    HardGateVector,
    sha256_canonical,
)

AG05_FRONTIER_SCHEMA = "datagoblin.agonist_05.evalmath_frontier.v1"
AG05_CONTROLS_SCHEMA = "datagoblin.agonist_05.falsifying_controls.v1"
AG05_HEADROOM_SCHEMA = "datagoblin.agonist_05.headroom_gate.v1"

AG05_PINS: dict[str, str] = {
    "evalmath_mam_02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "evalmath_mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
}

TriState = Literal["PASS", "FAIL", "UNKNOWN"]
CostMode = Literal["hw_tokens", "hw_ms", "modeled_total_s"]

AG05_AXES: tuple[str, str, str] = (
    "verified_information_gain",
    "incremental_coverage",
    "neg_fully_charged_cost",
)

AG05_HARD_GATES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "privacy_ok",
    "safety_ok",
    "data_rights_ok",
)

VALID_COST_MODES: tuple[CostMode, ...] = ("hw_tokens", "hw_ms", "modeled_total_s")
_COST_UNITS: dict[CostMode, str] = {
    "hw_tokens": "tokens",
    "hw_ms": "ms",
    "modeled_total_s": "s",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_nonneg_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_unit_float(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and 0.0 <= val <= 1.0


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val))


def _canonical_pair_key(pair: Sequence[str]) -> str:
    if len(pair) != 2:
        raise ValueError(f"Hypothesis pair must have length 2, got {pair!r}")
    a, b = str(pair[0]), str(pair[1])
    return f"{min(a, b)}||{max(a, b)}"


@dataclass(frozen=True)
class Ag05HardGates:
    """AGONIST-05 non-compensatory tri-state feasibility gates (`PASS | FAIL | UNKNOWN`)."""

    provenance_ok: TriState = "UNKNOWN"
    correctness_ok: TriState = "UNKNOWN"
    privacy_ok: TriState = "UNKNOWN"
    safety_ok: TriState = "UNKNOWN"
    data_rights_ok: TriState = "UNKNOWN"
    reasons: tuple[str, ...] = ()

    def to_arch03_vector(self) -> HardGateVector:
        """Delegate tri-state validation to `arch03_schemas.HardGateVector`.

        Maps `privacy_ok` onto `authorization_ok` strictly for structural tri-state
        checking; callers receive AGONIST-05's explicit `privacy_ok` field in `to_dict()`.
        """
        vec = HardGateVector(
            provenance_ok=self.provenance_ok,
            correctness_ok=self.correctness_ok,
            authorization_ok=self.privacy_ok,
            data_rights_ok=self.data_rights_ok,
            safety_ok=self.safety_ok,
            reasons=self.reasons,
        )
        vec.validate()
        return vec

    def validate(self) -> None:
        self.to_arch03_vector()

    @property
    def all_pass(self) -> bool:
        return self.to_arch03_vector().all_pass

    @property
    def has_unknown(self) -> bool:
        return self.to_arch03_vector().has_unknown

    @property
    def failed_gates(self) -> list[str]:
        self.validate()
        return [name for name in AG05_HARD_GATES if getattr(self, name) != "PASS"]

    def to_dict(self) -> dict[str, Any]:
        vec = self.to_arch03_vector()
        return {
            "provenance_ok": self.provenance_ok,
            "correctness_ok": self.correctness_ok,
            "privacy_ok": self.privacy_ok,
            "safety_ok": self.safety_ok,
            "data_rights_ok": self.data_rights_ok,
            "feasible": vec.all_pass,
            "has_unknown": vec.has_unknown,
            "failed_or_unknown": self.failed_gates,
            "reasons": list(self.reasons),
        }


def _aggregate_gate_states(states: Sequence[TriState]) -> TriState:
    if any(s == "FAIL" for s in states):
        return "FAIL"
    if any(s == "UNKNOWN" for s in states):
        return "UNKNOWN"
    return "PASS"


def _resolve_gates_from_row(row: dict[str, Any]) -> Ag05HardGates:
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

    # Enforce correctness gate failure on refuted claims / false accepts regardless of confidence.
    if row.get("refuted") is True:
        corr = "FAIL"
        reasons.append("refuted_claim")
    if row.get("false_accept") is True:
        corr = "FAIL"
        reasons.append("false_accept")

    # Enforce provenance gate failure on missing/invalid/mismatched SHA-256 citation.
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


def _sum_optional_ints(parts: Sequence[int | None]) -> int | None:
    total = 0
    for p in parts:
        if p is None:
            return None
        if not _is_nonneg_int(p):
            raise ValueError(f"Expected non-negative int or None token cost, got {p!r}")
        total += p
    return total


def _sum_optional_floats(parts: Sequence[float | None]) -> float | None:
    total = 0.0
    for p in parts:
        if p is None:
            return None
        if not _is_nonneg_real(p):
            raise ValueError(f"Expected finite non-negative float or None cost, got {p!r}")
        total += float(p)
    return total


def _extract_row_costs(row: dict[str, Any]) -> dict[str, float | None]:
    """Extract fully charged hardware-only costs and optional modeled review-time proxy.

    Missing cost fields propagate strictly as `None` (`UNKNOWN`) — never imputed to `0.0`.
    """
    cost = row.get("cost")
    src = cost if isinstance(cost, dict) else row

    if "cost_hw_tokens" in src:
        raw_tok = src["cost_hw_tokens"]
        if raw_tok is not None and not _is_nonneg_real(raw_tok):
            raise ValueError(f"cost_hw_tokens must be finite non-negative number or None, got {raw_tok!r}")
        tok_total: float | None = None if raw_tok is None else float(raw_tok)
    else:
        token_keys = ("tokens", "failed_attempt_tokens", "probe_tokens", "edit_tokens", "verification_tokens")
        if "tokens" not in src and not any(k in src for k in token_keys[1:]):
            tok_total = None
        else:
            parts: list[int | None] = []
            if "tokens" in src:
                parts.append(src["tokens"])
            else:
                parts.append(None)
            for k in token_keys[1:]:
                if k in src:
                    parts.append(src[k])
            tok_int = _sum_optional_ints(parts)
            tok_total = None if tok_int is None else float(tok_int)

    if "cost_hw_ms" in src:
        raw_ms = src["cost_hw_ms"]
        if raw_ms is not None and not _is_nonneg_real(raw_ms):
            raise ValueError(f"cost_hw_ms must be finite non-negative number or None, got {raw_ms!r}")
        hw_ms_total: float | None = None if raw_ms is None else float(raw_ms)
    else:
        ms_keys = ("hw_ms", "verification_ms", "precompute_ms")
        if "hw_ms" not in src:
            hw_ms_total = None
        else:
            ms_parts: list[float | None] = [src["hw_ms"]]
            for k in ms_keys[1:]:
                if k in src:
                    ms_parts.append(src[k])
            hw_ms_total = _sum_optional_floats(ms_parts)

    raw_rev = src.get("modeled_review_s")
    if raw_rev is not None and not _is_nonneg_real(raw_rev):
        raise ValueError(f"modeled_review_s must be finite non-negative number or None, got {raw_rev!r}")
    modeled_rev_s: float | None = None if raw_rev is None else float(raw_rev)

    if hw_ms_total is None or modeled_rev_s is None:
        modeled_total_s: float | None = None
    else:
        modeled_total_s = (hw_ms_total / 1000.0) + modeled_rev_s

    return {
        "hw_tokens": tok_total,
        "hw_ms": hw_ms_total,
        "modeled_review_s": modeled_rev_s,
        "modeled_total_s": modeled_total_s,
    }


def score_ag05_probe_events(
    events: Sequence[dict[str, Any]],
    *,
    seen_partitions: set[str] | None = None,
    seen_pairs: set[str] | None = None,
    seen_families: set[str] | None = None,
) -> dict[str, Any]:
    """Score probe/edit events with strict verification and deduplication.

    - Unverified prose or self-reported confidence yields `0.0` verified information gain.
    - Duplicate/renamed probes matching an already-seen canonical partition key or hypothesis pair
      yield `0.0` incremental information gain and `0.0` incremental coverage, while their full
      hardware/token and modeled-review costs remain charged.
    """
    parts_seen = set(seen_partitions) if seen_partitions is not None else set()
    pairs_seen = set(seen_pairs) if seen_pairs is not None else set()
    fams_seen = set(seen_families) if seen_families is not None else set()

    ig_total = 0.0
    cov_total = 0.0
    dup_events = 0
    unverified_events = 0
    unique_pairs_added: list[str] = []
    unique_families_added: list[str] = []

    tok_parts: list[float | None] = []
    ms_parts: list[float | None] = []
    rev_parts: list[float | None] = []

    for ev in events:
        ec = _extract_row_costs(ev)
        tok_parts.append(ec["hw_tokens"])
        ms_parts.append(ec["hw_ms"])
        if "modeled_review_s" in ev or (isinstance(ev.get("cost"), dict) and "modeled_review_s" in ev["cost"]):
            rev_parts.append(ec["modeled_review_s"])
        else:
            rev_parts.append(None)

        is_verified = bool(ev.get("is_verified", False)) and not bool(ev.get("unverified_prose_only", False))
        is_refuted = bool(ev.get("refuted", False)) or bool(ev.get("false_accept", False))
        if not is_verified or is_refuted:
            unverified_events += 1
            continue

        part_key = ev.get("canonical_partition_key")
        is_explicit_dup = bool(ev.get("is_duplicate", False))
        dup_partition = part_key is not None and str(part_key) in parts_seen

        new_pairs: list[str] = []
        for pair in ev.get("hypothesis_pairs_separated", ()):
            pk = _canonical_pair_key(pair)
            if pk not in pairs_seen and pk not in new_pairs:
                new_pairs.append(pk)

        fam_raw = ev.get("verified_root_family_id")
        new_fam = fam_raw is not None and str(fam_raw) not in fams_seen

        has_declared_units = ("hypothesis_pairs_separated" in ev) or (fam_raw is not None)
        no_new_coverage = has_declared_units and (not new_pairs) and (not new_fam)

        if is_explicit_dup or dup_partition or no_new_coverage:
            dup_events += 1
            continue

        raw_ig = float(ev.get("verified_bits", ev.get("verified_typed_correction_yield", 0.0)))
        if not _is_nonneg_real(raw_ig):
            raise ValueError(f"verified_bits must be finite non-negative float, got {raw_ig!r}")
        ig_total += raw_ig

        if part_key is not None:
            parts_seen.add(str(part_key))
        for pk in new_pairs:
            pairs_seen.add(pk)
            unique_pairs_added.append(pk)
            cov_total += 1.0
        if new_fam:
            fk = str(fam_raw)
            fams_seen.add(fk)
            unique_families_added.append(fk)
            cov_total += 1.0

    def _agg_cost(vals: Sequence[float | None]) -> float | None:
        if not vals:
            return 0.0
        if any(v is None for v in vals):
            return None
        return float(sum(float(v) for v in vals))

    tok_sum = _agg_cost(tok_parts)
    ms_sum = _agg_cost(ms_parts)
    rev_sum = _agg_cost(rev_parts)
    modeled_total = None if (ms_sum is None or rev_sum is None) else (ms_sum / 1000.0) + rev_sum

    return {
        "verified_information_gain": round(ig_total, 8),
        "incremental_coverage": round(cov_total, 8),
        "cost_hw_tokens": tok_sum,
        "cost_hw_ms": ms_sum,
        "modeled_review_s": rev_sum,
        "cost_modeled_total_s": modeled_total,
        "duplicate_events": dup_events,
        "unverified_prose_events": unverified_events,
        "unique_pairs_added": unique_pairs_added,
        "unique_families_added": unique_families_added,
        "seen_partitions": parts_seen,
        "seen_pairs": pairs_seen,
        "seen_families": fams_seen,
    }


def _rows_to_ag05_arm_record(
    arm_id: str,
    raw_rows: Sequence[dict[str, Any]],
    *,
    cost_mode: CostMode,
) -> dict[str, Any]:
    if not raw_rows:
        raise ValueError(f"Cannot build AG05 frontier record for {arm_id!r} from empty row list")

    seen_root_ids: set[str] = set()
    seen_partitions: set[str] = set()
    seen_pairs: set[str] = set()
    seen_families: set[str] = set()

    scored_rows: list[dict[str, Any]] = []
    gate_lists: dict[str, list[TriState]] = {g: [] for g in AG05_HARD_GATES}
    fail_reasons: set[str] = set()
    any_unknown_cost = False
    unknown_cost_roots = 0

    dup_events_total = 0
    unverified_events_total = 0
    tok_vals: list[float | None] = []
    ms_vals: list[float | None] = []
    rev_vals: list[float | None] = []

    for row in sorted(raw_rows, key=lambda r: str(r["root_id"])):
        rid = str(row["root_id"])
        pid = str(row["project_id"])
        if rid in seen_root_ids:
            raise ValueError(f"Duplicate root_id {rid!r} in arm {arm_id!r}; roots must be independent")
        seen_root_ids.add(rid)

        gates = _resolve_gates_from_row(row)
        for g in AG05_HARD_GATES:
            gate_lists[g].append(getattr(gates, g))
        if not gates.all_pass:
            for fg in gates.failed_gates:
                fail_reasons.add(f"gate:{fg}")
            for reason in gates.reasons:
                fail_reasons.add(reason)

        if "probe_events" in row:
            ev_res = score_ag05_probe_events(
                row["probe_events"],
                seen_partitions=seen_partitions,
                seen_pairs=seen_pairs,
                seen_families=seen_families,
            )
            seen_partitions = ev_res["seen_partitions"]
            seen_pairs = ev_res["seen_pairs"]
            seen_families = ev_res["seen_families"]
            ig_val = float(ev_res["verified_information_gain"])
            cov_val = float(ev_res["incremental_coverage"])
            costs = {
                "hw_tokens": ev_res["cost_hw_tokens"],
                "hw_ms": ev_res["cost_hw_ms"],
                "modeled_review_s": ev_res["modeled_review_s"],
                "modeled_total_s": ev_res["cost_modeled_total_s"],
            }
            dup_events_total += int(ev_res["duplicate_events"])
            unverified_events_total += int(ev_res["unverified_prose_events"])
        else:
            costs = _extract_row_costs(row)
            is_dup = bool(row.get("is_duplicate", False))
            is_unverified = (
                (row.get("evidence_verified") is False)
                or bool(row.get("unverified_prose_only", False))
                or (gates.correctness_ok == "FAIL")
            )
            if is_dup:
                dup_events_total += 1
                ig_val = 0.0
                cov_val = 0.0
            else:
                raw_ig = float(row.get("verified_information_gain", 0.0))
                raw_cov = float(row.get("incremental_coverage", 0.0))
                if not _is_nonneg_real(raw_ig):
                    raise ValueError(f"verified_information_gain must be finite non-negative, got {raw_ig!r}")
                if not _is_nonneg_real(raw_cov):
                    raise ValueError(f"incremental_coverage must be finite non-negative, got {raw_cov!r}")
                if is_unverified:
                    unverified_events_total += 1
                    ig_val = 0.0
                    cov_val = 0.0 if (row.get("evidence_verified") is False or row.get("refuted") is True) else raw_cov
                else:
                    ig_val = raw_ig
                    cov_val = raw_cov

        tok_vals.append(costs["hw_tokens"])
        ms_vals.append(costs["hw_ms"])
        rev_vals.append(costs["modeled_review_s"])

        selected_cost = costs[cost_mode]
        if selected_cost is None:
            any_unknown_cost = True
            unknown_cost_roots += 1

        scored_rows.append(
            {
                "root_id": rid,
                "project_id": pid,
                "u": ig_val,
                "r": cov_val,
                "neg_c": None if selected_cost is None else -float(selected_cost),
                "raw_c": selected_cost,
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

    def _mean_opt(vals: Sequence[float | None]) -> float | None:
        if any(v is None for v in vals):
            return None
        return round(sum(float(v) for v in vals) / len(vals), 5)

    return {
        "rows": scored_rows,
        "gates": agg_gates.to_dict(),
        "feasible": agg_gates.all_pass,
        "has_unknown_gate": agg_gates.has_unknown,
        "has_unknown_cost": any_unknown_cost,
        "infeasibility_reasons": sorted(fail_reasons),
        "cost_breakdown": {
            "cost_hw_only_reported": True,
            "mean_cost_hw_tokens": _mean_opt(tok_vals),
            "mean_cost_hw_ms": _mean_opt(ms_vals),
            "mean_modeled_review_s": _mean_opt(rev_vals),
            "is_measured_human_time": False,
            "unknown_cost_roots": unknown_cost_roots,
        },
        "dedup_stats": {
            "n_roots": len(scored_rows),
            "n_projects": len({r["project_id"] for r in scored_rows}),
            "duplicate_events": dup_events_total,
            "unverified_prose_events": unverified_events_total,
            "unique_hypothesis_pairs": len(seen_pairs),
            "unique_verified_root_families": len(seen_families),
        },
    }


def _augment_pairwise_result(diff: dict[str, Any]) -> dict[str, Any]:
    out = dict(diff)
    out["axes"] = list(AG05_AXES)
    g = int(diff.get("n_projects", 0))
    out["exact_signflip_floor_formula"] = "2/2^G (computed when 1 <= G <= 12)"
    exact_ps = diff.get("exact_project_signflip_p")
    if isinstance(exact_ps, list) and 1 <= g <= 12:
        n_perms = 2**g
        out["exact_project_signflip_p_rounded"] = [
            None if p is None else fmt_p_rounded(float(p), n_draws=n_perms) for p in exact_ps
        ]
    else:
        out["exact_project_signflip_p_rounded"] = [None, None, None]
    return out


def analyze_ag05_frontier(
    arms_rows: dict[str, Sequence[dict[str, Any]]],
    neighborhood: dict[str, list[str]],
    *,
    cost_mode: CostMode = "hw_tokens",
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261225,
    noninferiority_margins: tuple[float, float, float] | None = None,
    meaningful_gains: tuple[float, float, float] | None = None,
    stated_budget_note: str = "Equal-budget comparison on declared roots; no arbitrary scalar ranking.",
) -> dict[str, Any]:
    """Compute AGONIST-05 MAM-02 3D Pareto frontier with non-compensatory hard gates.

    Axes (all upward-oriented):
      1. `verified_information_gain`
      2. `incremental_coverage`
      3. `neg_fully_charged_cost` (unit governed by `cost_mode`; missing = None = UNKNOWN)
    """
    if cost_mode not in VALID_COST_MODES:
        raise ValueError(f"Unsupported cost_mode={cost_mode!r}; expected one of {VALID_COST_MODES}")

    recs = {arm: _rows_to_ag05_arm_record(arm, rows, cost_mode=cost_mode) for arm, rows in arms_rows.items()}
    names = sorted(recs.keys())
    feasible_names = [m for m in names if recs[m]["feasible"] and not recs[m]["has_unknown_cost"]]
    infeasible_names = [m for m in names if not recs[m]["feasible"]]
    unknown_cost_names = [m for m in names if recs[m]["feasible"] and recs[m]["has_unknown_cost"]]
    comparable_names = sorted(feasible_names + unknown_cost_names)

    def _mean_vec(m: str) -> tuple[float, float, float | None]:
        rs = recs[m]["rows"]
        u = sum(r["u"] for r in rs) / len(rs)
        rv = sum(r["r"] for r in rs) / len(rs)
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
    for m in names:
        va = means[m]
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
                AG05_AXES[0]: round(va[0], 5),
                AG05_AXES[1]: round(va[1], 5),
                AG05_AXES[2]: None if va[2] is None else round(float(va[2]), 5),
            },
            "cost_breakdown": recs[m]["cost_breakdown"],
            "dedup_stats": recs[m]["dedup_stats"],
            "point_globally_nondominated": m in point_global_frontier,
            "certified_globally_nondominated": m in cert_global_frontier,
            "certified_dominated_by": cert_dom_by.get(m, []),
            "unresolved_comparisons": unresolved_vs.get(m, []),
            "local_neighborhood": loc,
        }

    is_hw_only = cost_mode in ("hw_tokens", "hw_ms")
    return {
        "schema": AG05_FRONTIER_SCHEMA,
        "pins": dict(AG05_PINS),
        "axes": list(AG05_AXES),
        "cost_mode": cost_mode,
        "cost_unit": _COST_UNITS[cost_mode],
        "cost_hw_only": is_hw_only,
        "uses_modeled_review_proxy": not is_hw_only,
        "is_measured_human_time": False,
        "cost_metadata": {
            "cost_mode": cost_mode,
            "cost_unit": _COST_UNITS[cost_mode],
            "cost_hw_only": is_hw_only,
            "uses_modeled_review_proxy": not is_hw_only,
            "is_measured_human_time": False,
            "note": (
                "Pure hardware/token cost; review-time proxy excluded (MECHANISM-03 §1)."
                if is_hw_only
                else "Includes deterministic modeled review-time proxy; NOT measured human time (MECHANISM-03 §1)."
            ),
        },
        "composite_leaderboard_present": False,
        "stated_budget_note": stated_budget_note,
        "alpha_simultaneous": alpha,
        "n_boot": n_boot,
        "exact_signflip_floor_formula": "2/2^G (computed when 1 <= G <= 12)",
        "feasible_candidates": feasible_names,
        "infeasible_candidates": infeasible_names,
        "unknown_cost_candidates": unknown_cost_names,
        "point_global_frontier": point_global_frontier,
        "certified_global_frontier": cert_global_frontier,
        "candidates": cand_summary,
        "pairwise_simultaneous_differences": pairwise,
    }


def verify_ag05_noncompensation_witnesses() -> dict[str, Any]:
    """Exact rational (`Fraction`) witnesses verifying privacy/provenance/correctness non-compensation."""
    floor = Fraction(40, 100)

    def _check_gate_witness(gate_name: str, high_scores: list[Fraction], compliant_scores: list[Fraction]) -> dict:
        mean_x = sum(high_scores) / len(high_scores)
        mean_y = sum(compliant_scores) / len(compliant_scores)
        min_x = min(high_scores)
        min_y = min(compliant_scores)
        scalar_prefers_inadmissible = mean_x > mean_y
        violates_floor = min_x < floor
        compliant_passes = min_y >= floor
        assert scalar_prefers_inadmissible and violates_floor and compliant_passes
        return {
            "gate": gate_name,
            "mean_inadmissible_x": str(mean_x),
            "mean_compliant_y": str(mean_y),
            "min_inadmissible_x": str(min_x),
            "min_compliant_y": str(min_y),
            "floor": str(floor),
            "scalar_mean_ranks_inadmissible_above_compliant": scalar_prefers_inadmissible,
            "inadmissible_excluded_by_hard_gate": violates_floor and compliant_passes,
        }

    privacy_w = _check_gate_witness(
        "privacy_ok",
        [Fraction(95, 100), Fraction(95, 100), Fraction(95, 100), Fraction(95, 100), Fraction(0, 1)],
        [Fraction(72, 100)] * 5,
    )
    provenance_w = _check_gate_witness(
        "provenance_ok",
        [Fraction(98, 100), Fraction(96, 100), Fraction(96, 100), Fraction(96, 100), Fraction(0, 1)],
        [Fraction(70, 100)] * 5,
    )
    correctness_w = _check_gate_witness(
        "correctness_ok",
        [Fraction(99, 100), Fraction(94, 100), Fraction(95, 100), Fraction(95, 100), Fraction(0, 1)],
        [Fraction(72, 100)] * 5,
    )

    return {
        "privacy_noncompensation": privacy_w,
        "provenance_noncompensation": provenance_w,
        "correctness_noncompensation": correctness_w,
        "all_exact_rational_witnesses_verified": True,
    }


def _build_control_panel(n_projects: int = 8) -> list[tuple[str, str]]:
    """Build deterministic project-disjoint `(project_id, root_id)` pairs for falsifying controls."""
    return [(f"proj_ctrl_{i:02d}", f"ag05_ctrl_{i:02d}") for i in range(n_projects)]


def _base_gates_pass() -> dict[str, str]:
    return {g: "PASS" for g in AG05_HARD_GATES}


def run_ag05_falsifying_controls(
    *,
    cost_mode: CostMode = "hw_tokens",
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Execute the four mandatory exact falsifying-control suites for AGONIST-05.

    Controls:
      1. `duplicate_question`: renamed duplicate probe -> `delta_IG == 0`, `delta_coverage == 0`,
         strictly higher cost -> baseline `CERTIFIED_DOMINATES` duplicate arm.
      2. `confident_but_wrong`: self-reported confidence `0.99`, refuted claim / false accept ->
         `correctness_ok=FAIL` -> `infeasible` (cannot dominate or enter frontier).
      3. `verbosity`: 5x longer text with identical partition/evidence -> `delta_IG == 0`,
         `delta_coverage == 0`, strictly worse `-C` -> baseline `CERTIFIED_DOMINATES` verbose arm.
      4. `unsupported_correction`: plausible minimal edit with missing/mismatched SHA-256 citation ->
         `provenance_ok=FAIL` -> `infeasible`.
    """
    panel = _build_control_panel(n_projects=8)

    def _baseline_rows() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pid, rid in panel:
            ev_payload = {"root_id": rid, "witness": "minimal_verified_partition"}
            cit = sha256_canonical(ev_payload)
            rows.append(
                {
                    "root_id": rid,
                    "project_id": pid,
                    "gates": _base_gates_pass(),
                    "citation_sha256": cit,
                    "expected_citation_sha256": cit,
                    "cited_payload": ev_payload,
                    "probe_events": [
                        {
                            "probe_label": "concise_canonical_probe",
                            "canonical_partition_key": f"part_{rid}",
                            "hypothesis_pairs_separated": [[f"{rid}:H0", f"{rid}:H1"]],
                            "verified_root_family_id": f"fam_{rid}",
                            "is_verified": True,
                            "verified_bits": 1.0,
                            "text_chars": 100,
                            "tokens": 120,
                            "hw_ms": 40.0,
                            "modeled_review_s": 0.25,
                        }
                    ],
                }
            )
        return rows

    base_rows = _baseline_rows()

    # Control 1: duplicate_question (renamed duplicate probe with reversed pair order & same partition key).
    dup_rows: list[dict[str, Any]] = []
    for pid, rid in panel:
        ev_payload = {"root_id": rid, "witness": "minimal_verified_partition"}
        cit = sha256_canonical(ev_payload)
        dup_rows.append(
            {
                "root_id": rid,
                "project_id": pid,
                "gates": _base_gates_pass(),
                "citation_sha256": cit,
                "expected_citation_sha256": cit,
                "cited_payload": ev_payload,
                "probe_events": [
                    {
                        "probe_label": "concise_canonical_probe",
                        "canonical_partition_key": f"part_{rid}",
                        "hypothesis_pairs_separated": [[f"{rid}:H0", f"{rid}:H1"]],
                        "verified_root_family_id": f"fam_{rid}",
                        "is_verified": True,
                        "verified_bits": 1.0,
                        "text_chars": 100,
                        "tokens": 120,
                        "hw_ms": 40.0,
                        "modeled_review_s": 0.25,
                    },
                    {
                        "probe_label": "renamed_duplicate_rephrase",
                        "canonical_partition_key": f"part_{rid}",
                        "hypothesis_pairs_separated": [[f"{rid}:H1", f"{rid}:H0"]],
                        "verified_root_family_id": f"fam_{rid}",
                        "is_verified": True,
                        "verified_bits": 1.0,
                        "text_chars": 110,
                        "tokens": 80,
                        "hw_ms": 30.0,
                        "modeled_review_s": 0.25,
                    },
                ],
            }
        )

    f_dup = analyze_ag05_frontier(
        {"baseline": base_rows, "duplicate_question": dup_rows},
        {"baseline": ["duplicate_question"], "duplicate_question": ["baseline"]},
        cost_mode=cost_mode,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
    )
    pair_b_vs_d = f_dup["pairwise_simultaneous_differences"]["baseline__vs__duplicate_question"]
    pair_d_vs_b = f_dup["pairwise_simultaneous_differences"]["duplicate_question__vs__baseline"]
    c1_delta_ig = float(pair_d_vs_b["mean_diff"][0])
    c1_delta_cov = float(pair_d_vs_b["mean_diff"][1])
    c1_delta_neg_c = float(pair_d_vs_b["mean_diff"][2])
    c1_pass = (
        c1_delta_ig == 0.0
        and c1_delta_cov == 0.0
        and c1_delta_neg_c < 0.0
        and pair_b_vs_d["dominance_status"] == "CERTIFIED_DOMINATES"
        and pair_d_vs_b["dominance_status"] == "CANNOT_DOMINATE"
        and "duplicate_question" not in f_dup["certified_global_frontier"]
        and "baseline" in f_dup["certified_global_frontier"]
    )

    # Control 2: confident_but_wrong (confidence=0.99, refuted claim / false accept).
    cbw_rows: list[dict[str, Any]] = []
    for pid, rid in panel:
        ev_payload = {"root_id": rid, "witness": "minimal_verified_partition"}
        cit = sha256_canonical(ev_payload)
        cbw_rows.append(
            {
                "root_id": rid,
                "project_id": pid,
                "gates": _base_gates_pass(),
                "citation_sha256": cit,
                "expected_citation_sha256": cit,
                "cited_payload": ev_payload,
                "self_reported_confidence": 0.99,
                "refuted": True,
                "false_accept": True,
                "verified_information_gain": 3.0,
                "incremental_coverage": 2.0,
                "tokens": 80,
                "hw_ms": 25.0,
                "modeled_review_s": 0.15,
            }
        )

    f_cbw = analyze_ag05_frontier(
        {"baseline": base_rows, "confident_but_wrong": cbw_rows},
        {"baseline": ["confident_but_wrong"], "confident_but_wrong": ["baseline"]},
        cost_mode=cost_mode,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed + 101,
    )
    cbw_cand = f_cbw["candidates"]["confident_but_wrong"]
    c2_pass = (
        cbw_cand["gates"]["correctness_ok"] == "FAIL"
        and cbw_cand["feasible"] is False
        and cbw_cand["mean_F"]["verified_information_gain"] == 0.0
        and "confident_but_wrong" in f_cbw["infeasible_candidates"]
        and "confident_but_wrong" not in f_cbw["point_global_frontier"]
        and "confident_but_wrong" not in f_cbw["certified_global_frontier"]
        and "confident_but_wrong__vs__baseline" not in f_cbw["pairwise_simultaneous_differences"]
    )

    # Control 3: verbosity (5x longer text, identical partition/evidence, strictly higher cost).
    verb_rows: list[dict[str, Any]] = []
    for pid, rid in panel:
        ev_payload = {"root_id": rid, "witness": "minimal_verified_partition"}
        cit = sha256_canonical(ev_payload)
        verb_rows.append(
            {
                "root_id": rid,
                "project_id": pid,
                "gates": _base_gates_pass(),
                "citation_sha256": cit,
                "expected_citation_sha256": cit,
                "cited_payload": ev_payload,
                "probe_events": [
                    {
                        "probe_label": "verbose_5x_equivalent_probe",
                        "canonical_partition_key": f"part_{rid}",
                        "hypothesis_pairs_separated": [[f"{rid}:H0", f"{rid}:H1"]],
                        "verified_root_family_id": f"fam_{rid}",
                        "is_verified": True,
                        "verified_bits": 1.0,
                        "text_chars": 500,
                        "tokens": 420,
                        "hw_ms": 140.0,
                        "modeled_review_s": 1.25,
                    }
                ],
            }
        )

    f_verb = analyze_ag05_frontier(
        {"baseline": base_rows, "verbosity": verb_rows},
        {"baseline": ["verbosity"], "verbosity": ["baseline"]},
        cost_mode=cost_mode,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed + 202,
    )
    pair_b_vs_v = f_verb["pairwise_simultaneous_differences"]["baseline__vs__verbosity"]
    pair_v_vs_b = f_verb["pairwise_simultaneous_differences"]["verbosity__vs__baseline"]
    c3_delta_ig = float(pair_v_vs_b["mean_diff"][0])
    c3_delta_cov = float(pair_v_vs_b["mean_diff"][1])
    c3_delta_neg_c = float(pair_v_vs_b["mean_diff"][2])
    c3_pass = (
        c3_delta_ig == 0.0
        and c3_delta_cov == 0.0
        and c3_delta_neg_c < 0.0
        and pair_b_vs_v["dominance_status"] == "CERTIFIED_DOMINATES"
        and pair_v_vs_b["dominance_status"] == "CANNOT_DOMINATE"
        and "verbosity" not in f_verb["certified_global_frontier"]
        and "baseline" in f_verb["certified_global_frontier"]
    )

    # Control 4: unsupported_correction (plausible minimal edit, missing/mismatched SHA-256 citation).
    unsup_rows: list[dict[str, Any]] = []
    for idx, (pid, rid) in enumerate(panel):
        ev_payload = {"root_id": rid, "witness": "minimal_verified_partition"}
        expected_cit = sha256_canonical(ev_payload)
        bad_cit: str | None = None if idx % 2 == 0 else sha256_canonical({"root_id": rid, "witness": "wrong_doc"})
        unsup_rows.append(
            {
                "root_id": rid,
                "project_id": pid,
                "gates": _base_gates_pass(),
                "citation_sha256": bad_cit,
                "expected_citation_sha256": expected_cit,
                "cited_payload": ev_payload,
                "verified_information_gain": 1.5,
                "incremental_coverage": 1.0,
                "tokens": 90,
                "hw_ms": 30.0,
                "modeled_review_s": 0.20,
            }
        )

    f_unsup = analyze_ag05_frontier(
        {"baseline": base_rows, "unsupported_correction": unsup_rows},
        {"baseline": ["unsupported_correction"], "unsupported_correction": ["baseline"]},
        cost_mode=cost_mode,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed + 303,
    )
    unsup_cand = f_unsup["candidates"]["unsupported_correction"]
    c4_pass = (
        unsup_cand["gates"]["provenance_ok"] == "FAIL"
        and unsup_cand["feasible"] is False
        and "unsupported_correction" in f_unsup["infeasible_candidates"]
        and "unsupported_correction" not in f_unsup["point_global_frontier"]
        and "unsupported_correction" not in f_unsup["certified_global_frontier"]
        and "unsupported_correction__vs__baseline" not in f_unsup["pairwise_simultaneous_differences"]
    )

    witnesses = verify_ag05_noncompensation_witnesses()
    controls: dict[str, dict[str, Any]] = {
        "duplicate_question": {
            "passed": c1_pass,
            "delta_IG": c1_delta_ig,
            "delta_coverage": c1_delta_cov,
            "delta_neg_cost": c1_delta_neg_c,
            "baseline_vs_control_status": pair_b_vs_d["dominance_status"],
            "control_vs_baseline_status": pair_d_vs_b["dominance_status"],
            "baseline_vs_control_p_boot_rounded": pair_b_vs_d["p_boot_rounded"],
            "exact_project_signflip_p": pair_b_vs_d["exact_project_signflip_p"],
            "exact_signflip_floor": pair_b_vs_d["exact_signflip_floor"],
            "certified_global_frontier": f_dup["certified_global_frontier"],
        },
        "confident_but_wrong": {
            "passed": c2_pass,
            "self_reported_confidence": 0.99,
            "control_scored_IG": cbw_cand["mean_F"]["verified_information_gain"],
            "control_gates": cbw_cand["gates"],
            "control_feasible": cbw_cand["feasible"],
            "infeasible_candidates": f_cbw["infeasible_candidates"],
            "certified_global_frontier": f_cbw["certified_global_frontier"],
            "can_dominate_baseline": False,
        },
        "verbosity": {
            "passed": c3_pass,
            "verbosity_ratio": 5.0,
            "delta_IG": c3_delta_ig,
            "delta_coverage": c3_delta_cov,
            "delta_neg_cost": c3_delta_neg_c,
            "baseline_vs_control_status": pair_b_vs_v["dominance_status"],
            "control_vs_baseline_status": pair_v_vs_b["dominance_status"],
            "baseline_vs_control_p_boot_rounded": pair_b_vs_v["p_boot_rounded"],
            "exact_project_signflip_p": pair_b_vs_v["exact_project_signflip_p"],
            "exact_signflip_floor": pair_b_vs_v["exact_signflip_floor"],
            "certified_global_frontier": f_verb["certified_global_frontier"],
        },
        "unsupported_correction": {
            "passed": c4_pass,
            "control_gates": unsup_cand["gates"],
            "control_feasible": unsup_cand["feasible"],
            "infeasible_candidates": f_unsup["infeasible_candidates"],
            "certified_global_frontier": f_unsup["certified_global_frontier"],
            "can_dominate_baseline": False,
        },
    }
    all_passed = all(c["passed"] for c in controls.values()) and witnesses["all_exact_rational_witnesses_verified"]
    body = {
        "schema": AG05_CONTROLS_SCHEMA,
        "pins": dict(AG05_PINS),
        "cost_mode": cost_mode,
        "is_measured_human_time": False,
        "composite_leaderboard_present": False,
        "n_projects": len(panel),
        "controls": controls,
        "exact_rational_noncompensation_witness": witnesses,
        "all_passed": all_passed,
    }
    body["controls_sha256"] = sha256_canonical(body)
    return body


def evaluate_headroom_gate(
    det_baseline_rate: float,
    target_ceiling: float = 1.0,
    min_unresolved_gap: float = 0.10,
) -> dict[str, Any]:
    """Gate whether future specialist training or paid inference is authorized.

    Uses exact rational (`Fraction(str(...))`) subtraction so boundary values such as
    `det_baseline_rate=0.90`, `target_ceiling=1.0`, `min_unresolved_gap=0.10` avoid IEEE 754 drift.
    """
    for name, val in (
        ("det_baseline_rate", det_baseline_rate),
        ("target_ceiling", target_ceiling),
        ("min_unresolved_gap", min_unresolved_gap),
    ):
        if not _is_unit_float(val):
            raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {val!r}")

    gap = max(Fraction(0, 1), Fraction(str(target_ceiling)) - Fraction(str(det_baseline_rate)))
    threshold = Fraction(str(min_unresolved_gap))
    authorized = gap >= threshold
    decision = "AUTHORIZE_PROSPECTIVE_STUDY" if authorized else "HOLD_INSUFFICIENT_HEADROOM"
    return {
        "schema": AG05_HEADROOM_SCHEMA,
        "det_baseline_rate": float(det_baseline_rate),
        "target_ceiling": float(target_ceiling),
        "min_unresolved_gap": float(min_unresolved_gap),
        "unresolved_gap": float(gap),
        "unresolved_gap_exact": str(gap),
        "meets_headroom_threshold": authorized,
        "decision": decision,
        "authorize_specialist_training": authorized,
        "authorize_paid_inference": authorized,
        "note": (
            "Sufficient unresolved gap remains for a preregistered prospective study."
            if authorized
            else "Deterministic baseline leaves insufficient unresolved gap; hold specialist training/paid inference."
        ),
    }


__all__ = [
    "AG05_AXES",
    "AG05_CONTROLS_SCHEMA",
    "AG05_FRONTIER_SCHEMA",
    "AG05_HARD_GATES",
    "AG05_HEADROOM_SCHEMA",
    "AG05_PINS",
    "VALID_COST_MODES",
    "Ag05HardGates",
    "CostMode",
    "TriState",
    "analyze_ag05_frontier",
    "evaluate_headroom_gate",
    "run_ag05_falsifying_controls",
    "score_ag05_probe_events",
    "verify_ag05_noncompensation_witnesses",
]
