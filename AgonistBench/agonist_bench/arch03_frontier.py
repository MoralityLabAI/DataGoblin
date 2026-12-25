"""AGONIST-ARCH-03 MAM-02 Three-Dimensional Frontier Reporter (No Arbitrary Composite Leaderboard).

Implements the mathematical reporting contract of `MoralityLabAI/EvalMath#149`
(`dc5a0d28b731c2d25cfff02d5b08ec0062767577`, `docs/multivariate_assurance_maxima.md` §7.1-§7.5):
  - 3D upward-oriented frontier per independent root:
      F_3(x) = (Utility U, Robustness R, Economy -C)
    with all non-compensatory gates (`provenance`, `correctness`, `authorization`, `data_rights`,
    `safety`) strictly OUTSIDE the reward as hard feasibility predicates.
  - Project-clustered simultaneous paired difference intervals `[L_j(y, x), H_j(y, x)]`
    (Bonferroni-adjusted across all 3 coordinates simultaneously), plus exact finite-cluster
    sign-flip permutation p-values (`2/2^G` floor disclosed; rounded `<0.0001`, never literal zero!).
  - Strict dominance verdicts: `CERTIFIED_DOMINATES`, `CANNOT_DOMINATE`, `UNRESOLVED`.
  - Optional distinct `practically_preferable` relation (`L_j >= -e_j`, some `L_j >= d_j`),
    explicitly marked non-transitive and separate from Pareto dominance.
  - Explicit separation of local neighborhood `N(x)` nondominance vs global reference frontier.
  - Exact rational verification of MAM-02 §7.2 witness (A, B, D) and §2 compensation counterexample.
  - Zero arbitrary scalar composite leaderboard (`composite_leaderboard_present = False`).
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from agonist_bench.arch03_schemas import ARCH03_FRONTIER_SCHEMA, PIN_REFS

DEFAULT_AXES: tuple[str, str, str] = (
    "utility_incremental_verified",
    "robustness_non_false_accept",
    "economy_neg_total_tokens",
)


def fmt_p_rounded(p: float, *, n_draws: int | None = None) -> str:
    """Format p-values without misrepresenting Monte Carlo zeros as literal 0.0000."""
    if p <= 0.0:
        if n_draws is not None and n_draws > 0:
            floor = 1.0 / n_draws
            return f"<{floor:.4g}"
        return "<0.0001"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.5f}"


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    w = pos - lo
    return float(sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w)


def episodes_to_frontier_records(
    episodes: Sequence[dict[str, Any]],
    *,
    cost_coord: str = "total_tokens",
) -> dict[str, Any]:
    """Project canonical EpisodeRecords for one arm into 3D vectors + sub-constructs + hard gates.

    Hard gates: candidate is `feasible=True` iff EVERY episode gate is strictly `PASS`.
    Missing cost (`None`) propagates honestly as `has_unknown_cost=True` (never imputed to `0.0`).
    """
    if not episodes:
        raise ValueError("Cannot build frontier record from empty episode list")
    rows: list[dict[str, Any]] = []
    any_infeasible = False
    any_unknown_gate = False
    any_unknown_cost = False
    fail_reasons: set[str] = set()

    # Sub-construct accumulators (reported separately; never collapsed silently!)
    conflict_total = conflict_ok = 0
    neg_total = neg_ok = 0
    abstain_total = abstain_ok = 0
    non_abs_total = ret_ok = 0
    total_output_tokens = 0
    total_failed_tokens = 0
    ver_ms_known: list[float] = []
    ver_ms_missing = 0
    lat_ms_list: list[float] = []

    for ep in sorted(episodes, key=lambda e: str(e["root_id"])):
        g = ep["gates"]
        if not g.get("feasible", False):
            any_infeasible = True
            for fg in g.get("failed_or_unknown", []):
                fail_reasons.add(f"gate:{fg}")
            for r in g.get("reasons", []):
                fail_reasons.add(str(r))
        if g.get("has_unknown", False):
            any_unknown_gate = True

        out = ep["outcome"]
        # Utility U: incremental verified findings + deduplicated useful corrections vs baseline.
        # Falls back to raw verified_findings + useful_corrections ONLY when no baseline exists.
        inc_u = out.get("incremental_verified_utility")
        u_val = float(inc_u) if inc_u is not None else float(out["verified_findings"] + out["useful_corrections"])
        # Robustness R (per-root): 1.0 - false_accept (strict non-false-accept integrity).
        r_val = 0.0 if bool(out["false_accept"]) else 1.0

        # Economy -C: complete cost across ALL steps including failed attempts (without double-counting).
        c_tok: int | None = 0
        c_ms: float | None = 0.0
        ep_lat_ms: float | None = 0.0
        for st in ep["steps"]:
            sc = st["cost"]
            st_t = sc.get("total_tokens")
            if st_t is None:
                c_tok = None
            elif c_tok is not None:
                c_tok += int(st_t)
            st_f = sc.get("failed_attempt_tokens")
            if isinstance(st_f, int):
                total_failed_tokens += st_f
            vm = sc.get("verification_cost_ms")
            if vm is None:
                ver_ms_missing += 1
            else:
                ver_ms_known.append(float(vm))
            lm = sc.get("latency_ms")
            if lm is None:
                ep_lat_ms = None
            elif ep_lat_ms is not None:
                ep_lat_ms += float(lm)
            sm = sc.get("total_ms")
            if sm is None:
                c_ms = None
            elif c_ms is not None:
                c_ms += float(sm)
        if ep_lat_ms is not None:
            lat_ms_list.append(ep_lat_ms)

        if cost_coord == "total_tokens":
            raw_c = float(c_tok) if c_tok is not None else None
        elif cost_coord == "total_ms":
            raw_c = float(c_ms) if c_ms is not None else None
        else:
            raise ValueError(f"Unsupported cost_coord={cost_coord!r}")

        if raw_c is None:
            any_unknown_cost = True
        if isinstance(out.get("output_tokens_total"), int):
            total_output_tokens += int(out["output_tokens_total"])

        meta = ep.get("meta") or {}
        stress = str(meta.get("stress_type", ep.get("reformulation_id", "canonical")))
        if stress == "conflicting":
            conflict_total += 1
            conflict_ok += 0 if out["false_accept"] else 1
        if stress == "negation":
            neg_total += 1
            neg_ok += 1 if out["task_complete"] else 0
        if out.get("gold_abstain"):
            abstain_total += 1
            abstain_ok += 1 if out["valid_abstain"] else 0
        else:
            non_abs_total += 1
            ret_ok += 1 if float(meta.get("all_gold_at3", 0.0)) > 0.5 else 0

        rows.append(
            {
                "root_id": str(ep["root_id"]),
                "project_id": str(ep["project_id"]),
                "u": u_val,
                "r": r_val,
                "neg_c": None if raw_c is None else -raw_c,
                "raw_c": raw_c,
                "raw_task_complete": 1.0 if out["task_complete"] else 0.0,
                "raw_verified_total": float(out["verified_findings"] + out["useful_corrections"]),
                "raw_valid_abstain": 1.0 if out["valid_abstain"] else 0.0,
                "raw_false_accept": 1.0 if out["false_accept"] else 0.0,
                "feasible": bool(g.get("feasible", False)),
            }
        )

    subconstructs = {
        "n_roots": len(rows),
        "n_projects": len({r["project_id"] for r in rows}),
        "verified_task_complete_rate": round(sum(r["raw_task_complete"] for r in rows) / len(rows), 4),
        "mean_incremental_utility": round(sum(r["u"] for r in rows) / len(rows), 4),
        "mean_raw_verified_per_root": round(sum(r["raw_verified_total"] for r in rows) / len(rows), 4),
        "non_false_accept_rate": round(sum(r["r"] for r in rows) / len(rows), 4),
        "false_accept_count": int(sum(r["raw_false_accept"] for r in rows)),
        "valid_abstain_rate": round(abstain_ok / abstain_total, 4) if abstain_total else None,
        "conflicting_non_fa_rate": round(conflict_ok / conflict_total, 4) if conflict_total else None,
        "negation_complete_rate": round(neg_ok / neg_total, 4) if neg_total else None,
        "non_abstain_all_gold_at3": round(ret_ok / non_abs_total, 4) if non_abs_total else None,
        "total_output_tokens": total_output_tokens,
        "total_failed_attempt_tokens": total_failed_tokens,
        "verification_cost_ms_status": "UNKNOWN" if ver_ms_missing else "MEASURED",
        "verification_cost_ms_missing_steps": ver_ms_missing,
        "mean_known_latency_ms": round(sum(lat_ms_list) / len(lat_ms_list), 2) if lat_ms_list else None,
    }
    return {
        "rows": rows,
        "feasible": (not any_infeasible),
        "has_unknown_gate": any_unknown_gate,
        "has_unknown_cost": any_unknown_cost,
        "infeasibility_reasons": sorted(fail_reasons),
        "subconstructs": subconstructs,
        "cost_coord": cost_coord,
    }


def simultaneous_project_clustered_diff(
    rows_y: Sequence[dict[str, Any]],
    rows_x: Sequence[dict[str, Any]],
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261225,
    noninferiority_margins: tuple[float, float, float] | None = None,
    meaningful_gains: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Simultaneous Bonferroni-adjusted project-clustered paired bootstrap intervals for F(y) - F(x)."""
    by_y = {r["root_id"]: r for r in rows_y}
    by_x = {r["root_id"]: r for r in rows_x}
    ids = sorted(set(by_y) & set(by_x))
    if not ids:
        return {"dominance_status": "UNRESOLVED", "reason": "no_overlapping_roots", "n_roots": 0, "n_projects": 0}

    # Missing cost propagates as UNRESOLVED rather than imputing 0.0!
    has_missing_cost = any(by_y[i]["neg_c"] is None or by_x[i]["neg_c"] is None for i in ids)
    if has_missing_cost:
        return {
            "n_roots": len(ids),
            "n_projects": len({by_y[i]["project_id"] for i in ids}),
            "dominance_status": "UNRESOLVED",
            "reason": "missing_cost_unknown_never_zeroed",
            "mean_diff": [
                round(sum(by_y[i]["u"] - by_x[i]["u"] for i in ids) / len(ids), 4),
                round(sum(by_y[i]["r"] - by_x[i]["r"] for i in ids) / len(ids), 4),
                None,
            ],
            "simultaneous_ci_low": None,
            "simultaneous_ci_high": None,
        }

    # Group paired differences by project cluster (respects cluster dependence!).
    proj_map: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for i in ids:
        ry, rx = by_y[i], by_x[i]
        proj_map[ry["project_id"]].append(
            (ry["u"] - rx["u"], ry["r"] - rx["r"], float(ry["neg_c"]) - float(rx["neg_c"]))
        )
    projs = sorted(proj_map.keys())
    g = len(projs)
    k = 3

    obs = [
        sum(d[j] for p in projs for d in proj_map[p]) / len(ids)
        for j in range(k)
    ]

    rng = random.Random(seed)
    boot_coords: list[list[float]] = [[], [], []]
    for _ in range(n_boot):
        picked = [projs[rng.randrange(g)] for _ in range(g)]
        denom = 0
        s0 = s1 = s2 = 0.0
        for p in picked:
            ds = proj_map[p]
            denom += len(ds)
            for d0, d1, d2 in ds:
                s0 += d0
                s1 += d1
                s2 += d2
        boot_coords[0].append(s0 / denom)
        boot_coords[1].append(s1 / denom)
        boot_coords[2].append(s2 / denom)

    q_lo = alpha / (2.0 * k)
    q_hi = 1.0 - q_lo
    los: list[float] = []
    his: list[float] = []
    p_boot: list[float] = []
    for j in range(k):
        sv = sorted(boot_coords[j])
        los.append(round(_quantile(sv, q_lo), 5))
        his.append(round(_quantile(sv, q_hi), 5))
        # Two-sided bootstrap sign p-value (rounded display avoids claiming literal zero).
        p_pos = sum(1 for v in sv if v >= 0.0) / n_boot
        p_neg = sum(1 for v in sv if v <= 0.0) / n_boot
        p_boot.append(min(1.0, 2.0 * min(p_pos, p_neg)))

    # Exact project-level sign-flip permutation p-values (when G <= 12 so 2^G <= 4096 is instant).
    exact_signflip: list[float | None] = [None, None, None]
    if 1 <= g <= 12:
        proj_means = [
            tuple(sum(d[j] for d in proj_map[p]) / len(proj_map[p]) for j in range(k))
            for p in projs
        ]
        n_perms = 2**g
        for j in range(k):
            obs_j = sum(pm[j] for pm in proj_means) / g
            ge = sum(
                1
                for signs in itertools.product((-1.0, 1.0), repeat=g)
                if abs(sum(s * pm[j] for s, pm in zip(signs, proj_means, strict=True)) / g) >= abs(obs_j) - 1e-12
            )
            exact_signflip[j] = round(ge / n_perms, 5)

    tol = 1e-12
    if all(lo >= -tol for lo in los) and any(lo > tol for lo in los):
        status = "CERTIFIED_DOMINATES"
    elif any(hi < -tol for hi in his):
        status = "CANNOT_DOMINATE"
    else:
        status = "UNRESOLVED"

    prac_pref: bool | None = None
    if noninferiority_margins is not None and meaningful_gains is not None:
        prac_pref = bool(
            all(los[j] >= -noninferiority_margins[j] for j in range(k))
            and any(los[j] >= meaningful_gains[j] for j in range(k))
        )

    return {
        "n_roots": len(ids),
        "n_projects": g,
        "alpha_family": alpha,
        "n_boot": n_boot,
        "per_coord_quantile": [round(q_lo, 5), round(q_hi, 5)],
        "mean_diff": [round(v, 5) for v in obs],
        "simultaneous_ci_low": los,
        "simultaneous_ci_high": his,
        "p_boot_rounded": [fmt_p_rounded(p, n_draws=n_boot) for p in p_boot],
        "exact_project_signflip_p": exact_signflip,
        "exact_signflip_floor": round(2.0 / (2**g), 5) if g <= 12 else None,
        "dominance_status": status,
        "practically_preferable_nontransitive": prac_pref,
    }


def analyze_arch03_frontier(
    arms_episodes: dict[str, Sequence[dict[str, Any]]],
    neighborhood: dict[str, list[str]],
    *,
    cost_coord: str = "total_tokens",
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261225,
    noninferiority_margins: tuple[float, float, float] | None = None,
    meaningful_gains: tuple[float, float, float] | None = None,
    stated_budget_note: str = "Equal-budget comparison on declared roots; no arbitrary scalar ranking.",
) -> dict[str, Any]:
    """Compute MAM-02 3D Pareto frontier (local + global) with non-compensatory hard gates."""
    axes = (
        "utility_incremental_verified",
        "robustness_non_false_accept",
        f"economy_neg_{cost_coord}",
    )
    recs = {arm: episodes_to_frontier_records(eps, cost_coord=cost_coord) for arm, eps in arms_episodes.items()}
    names = sorted(recs.keys())
    feasible_names = [m for m in names if recs[m]["feasible"] and not recs[m]["has_unknown_cost"]]
    infeasible_names = [m for m in names if not recs[m]["feasible"]]
    unknown_cost_names = [m for m in names if recs[m]["feasible"] and recs[m]["has_unknown_cost"]]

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
    for y in feasible_names:
        for x in feasible_names:
            if y == x:
                continue
            idx += 1
            pairwise[f"{y}__vs__{x}"] = simultaneous_project_clustered_diff(
                recs[y]["rows"],
                recs[x]["rows"],
                alpha=alpha,
                n_boot=n_boot,
                seed=seed + idx * 31,
                noninferiority_margins=noninferiority_margins,
                meaningful_gains=meaningful_gains,
            )

    cert_dom_by: dict[str, list[str]] = {m: [] for m in feasible_names}
    unresolved_vs: dict[str, list[str]] = {m: [] for m in feasible_names}
    for m in feasible_names:
        for o in feasible_names:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if st == "CERTIFIED_DOMINATES":
                cert_dom_by[m].append(o)
            elif st == "UNRESOLVED":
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
            loc = {
                "examined_neighborhood": nbrs,
                "neighborhood_size": len(nbrs),
                "point_locally_nondominated": (len(pt_dom_nbrs) == 0) if nbrs else None,
                "certified_dominating_neighbors": dom_nbrs,
                "unresolved_neighbors": unres_nbrs,
                "certified_local_frontier": (len(dom_nbrs) == 0) if nbrs else None,
                "note": "empty_neighborhood_does_not_establish_local_optimum" if not nbrs else "ok",
            }
        else:
            loc = None
        cand_summary[m] = {
            "feasible": recs[m]["feasible"],
            "has_unknown_gate": recs[m]["has_unknown_gate"],
            "has_unknown_cost": recs[m]["has_unknown_cost"],
            "infeasibility_reasons": recs[m]["infeasibility_reasons"],
            "mean_F": {
                axes[0]: round(va[0], 5),
                axes[1]: round(va[1], 5),
                axes[2]: None if va[2] is None else round(float(va[2]), 3),
            },
            "subconstructs": recs[m]["subconstructs"],
            "point_globally_nondominated": m in point_global_frontier,
            "certified_globally_nondominated": m in cert_global_frontier,
            "certified_dominated_by": cert_dom_by.get(m, []),
            "unresolved_comparisons": unresolved_vs.get(m, []),
            "local_neighborhood": loc,
        }

    return {
        "schema": ARCH03_FRONTIER_SCHEMA,
        "mam02_source": PIN_REFS["evalmath_mam_02"],
        "axes": list(axes),
        "composite_leaderboard_present": False,
        "stated_budget_note": stated_budget_note,
        "alpha_simultaneous": alpha,
        "feasible_candidates": feasible_names,
        "infeasible_candidates": infeasible_names,
        "unknown_cost_candidates": unknown_cost_names,
        "point_global_frontier": point_global_frontier,
        "certified_global_frontier": cert_global_frontier,
        "candidates": cand_summary,
        "pairwise_simultaneous_differences": pairwise,
    }


def verify_mam02_exact_rational_witnesses() -> dict[str, Any]:
    """Verify MAM-02 §7.2 (local vs global) and §2 (scalar compensation) using exact Fractions."""
    pts = {
        "A": (Fraction(7, 10), Fraction(9, 10), Fraction(-4, 1)),
        "B": (Fraction(8, 10), Fraction(7, 10), Fraction(-3, 1)),
        "D": (Fraction(9, 10), Fraction(9, 10), Fraction(-3, 1)),
    }
    nbrs = {"A": ["B"], "B": ["A", "D"], "D": ["B"]}

    def dom(y: str, x: str) -> bool:
        return all(pts[y][j] >= pts[x][j] for j in range(3)) and any(pts[y][j] > pts[x][j] for j in range(3))

    a_local_max = not any(dom(nb, "A") for nb in nbrs["A"])
    d_dom_a = dom("D", "A")
    d_dom_b = dom("D", "B")

    # MAM-02 §2 scalar compensation counterexample: floor = 2/5 = 0.40
    x = [Fraction(95, 100), Fraction(95, 100), Fraction(95, 100), Fraction(95, 100), Fraction(2, 100)]
    y = [Fraction(72, 100)] * 5
    floor = Fraction(40, 100)
    mean_x = sum(x) / 5
    mean_y = sum(y) / 5
    comp_witness = (mean_x > mean_y) and (min(x) < floor) and (min(y) >= floor)

    # Non-transitivity witness for relaxed "practically preferable" rule (e=1/10, d=1/100)
    e, d = Fraction(1, 10), Fraction(1, 100)
    p = (Fraction(0), Fraction(2, 10), Fraction(0))
    q = (Fraction(5, 100), Fraction(12, 100), Fraction(0))
    r = (Fraction(10, 100), Fraction(4, 100), Fraction(0))

    def prac(u: tuple[Fraction, ...], v: tuple[Fraction, ...]) -> bool:
        return all(u[j] - v[j] >= -e for j in range(3)) and any(u[j] - v[j] >= d for j in range(3))

    prac_nontrans = prac(q, p) and prac(r, q) and (not prac(r, p))
    assert a_local_max and d_dom_a and d_dom_b and comp_witness and prac_nontrans
    return {
        "section_7_2_local_vs_global": {
            "A_locally_maximal_in_N_A": a_local_max,
            "D_dominates_A_globally": d_dom_a,
            "D_dominates_B_locally": d_dom_b,
        },
        "section_2_compensation_counterexample": {
            "mean_x": str(mean_x),
            "mean_y": str(mean_y),
            "min_x": str(min(x)),
            "min_y": str(min(y)),
            "floor": str(floor),
            "scalar_mean_ranks_inadmissible_x_above_y": comp_witness,
        },
        "section_7_3_practical_pref_nontransitive": prac_nontrans,
        "all_exact_rational_witnesses_verified": True,
    }


def render_frontier_svg(frontier: dict[str, Any], out_path: Path, *, title: str) -> Path:
    """Render a clean 2D Utility-vs-Cost SVG projection annotated with Robustness & Feasibility."""
    cands = frontier["candidates"]
    axes = frontier["axes"]
    pts = []
    for name, c in cands.items():
        mf = c["mean_F"]
        if mf[axes[2]] is None:
            continue
        cost_pos = -float(mf[axes[2]])
        u_val = float(mf[axes[0]])
        r_val = float(mf[axes[1]])
        pts.append((name, cost_pos, u_val, r_val, bool(c["feasible"]), bool(c["certified_globally_nondominated"])))

    w, h = 780, 420
    pad_l, pad_r, pad_t, pad_b = 76, 42, 54, 62
    xs = [p[1] for p in pts] or [0.0, 1.0]
    ys = [p[2] for p in pts] or [0.0, 1.0]
    x_min, x_max = min(xs) * 0.92, max(xs) * 1.08 + 1e-6
    y_min, y_max = min(ys) - 0.12, max(ys) + 0.12

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / max(1e-9, x_max - x_min) * (w - pad_l - pad_r)

    def sy(y: float) -> float:
        return h - pad_b - (y - y_min) / max(1e-9, y_max - y_min) * (h - pad_t - pad_b)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-family="ui-sans-serif,sans-serif" font-size="14" '
        f'font-weight="600">{title}</text>',
        '<text x="' + str(pad_l) + '" y="44" fill="#94a3b8" font-family="ui-sans-serif,sans-serif" font-size="10">'
        'Green=certified global frontier · Blue=feasible non-frontier · Red X=infeasible (hard-gate fail) · '
        'Label includes Robustness (1-FA)</text>',
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#475569" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#475569" stroke-width="1"/>',
        f'<text x="{(pad_l + w - pad_r) // 2}" y="{h - 18}" text-anchor="middle" fill="#cbd5e1" '
        'font-family="ui-sans-serif,sans-serif" font-size="11">Mean Complete Tokens / Root (lower is better)</text>',
        f'<text x="18" y="{(pad_t+h-pad_b)//2}" transform="rotate(-90 18 {(pad_t+h-pad_b)//2})" '
        'text-anchor="middle" fill="#cbd5e1" font-family="ui-sans-serif,sans-serif" font-size="11">'
        'Mean Incremental Verified Utility vs Baseline</text>',
    ]
    # Zero utility reference line
    if y_min <= 0.0 <= y_max:
        zy = sy(0.0)
        lines.append(
            f'<line x1="{pad_l}" y1="{zy:.1f}" x2="{w-pad_r}" y2="{zy:.1f}" '
            'stroke="#64748b" stroke-dasharray="4 4" stroke-width="1"/>'
        )
    for name, cx, uy, rv, feas, is_front in sorted(pts, key=lambda t: t[1]):
        px, py = sx(cx), sy(uy)
        if not feas:
            lines.append(
                f'<path d="M{px - 6:.1f},{py - 6:.1f} L{px + 6:.1f},{py + 6:.1f} '
                f'M{px + 6:.1f},{py - 6:.1f} L{px - 6:.1f},{py + 6:.1f}" '
                'stroke="#ef4444" stroke-width="2.5"/>'
            )
            col = "#fca5a5"
        else:
            fill = "#10b981" if is_front else "#38bdf8"
            lines.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{fill}" stroke="#0f172a" stroke-width="1.5"/>'
            )
            col = "#a7f3d0" if is_front else "#bae6fd"
        lx = min(w - pad_r - 175, px + 9)
        ly = max(pad_t + 12, py - 6)
        lines.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{col}" font-family="ui-monospace,monospace" font-size="9.5">'
            f'{name} (U={uy:+.2f}, R={rv:.2f}, C={cx:.0f})</text>'
        )
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path
