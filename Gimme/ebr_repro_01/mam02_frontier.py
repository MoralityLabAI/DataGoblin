#!/usr/bin/env python3
"""MAM-02 Multi-Objective Frontier Engine for BLC-16.

Implements the evaluation-reporting contract of `MoralityLabAI/EvalMath` PR #149
(`dc5a0d28b731c2d25cfff02d5b08ec0062767577`, `docs/multivariate_assurance_maxima.md` §7.1-§7.5):
  - 3D upward-oriented frontier F(m) = (Verified Solution Rate U, 1 - False-Consistency Error, -Complete Cost).
  - Simultaneous paired root-bootstrap difference intervals [L_j(y, x), H_j(y, x)] across
    independent roots (Bonferroni-adjusted across all 3 coordinates simultaneously).
  - Strict dominance classification: CERTIFIED_DOMINATES, CANNOT_DOMINATE, or UNRESOLVED
    (never inferring equivalence from overlapping intervals or missing measurements).
  - Explicit admissible neighborhood N(m), separating observed neighborhood (local) Pareto
    nondominance from global Pareto nondominance over the full candidate set.
  - Expected Calibration Error (ECE) & Brier score helpers, plus exact rational verification
    of MAM-02 §7.2's algebraic witness (A, B, D).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np


def compute_ece_and_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE, 10 equal-width bins)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else 0.0
    ece = 0.0
    n = len(y)
    if n > 0:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for bi in range(n_bins):
            lo, hi = edges[bi], edges[bi + 1]
            mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {"brier": brier, "ece": float(ece), "n_obs": int(n)}


def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,   # [N_roots, K_coords], upward-oriented
    x_mat: np.ndarray,   # [N_roots, K_coords], upward-oriented
    *,
    alpha: float = 0.05,
    n_boot: int = 20000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Simultaneous Bonferroni-adjusted paired root-bootstrap intervals for F_j(y) - F_j(x) (MAM-02 §7.3)."""
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)  # [n_boot, K]

    q_lo = (alpha / (2.0 * k))
    q_hi = 1.0 - q_lo
    los = np.quantile(boot_means, q_lo, axis=0)
    his = np.quantile(boot_means, q_hi, axis=0)
    means = diffs.mean(axis=0)

    # Exact MAM-02 §7.3 certified dominance rule:
    #   CERTIFIED_DOMINATES iff all L_j >= 0 and some L_j > 0
    #   CANNOT_DOMINATE iff some H_j < 0
    #   UNRESOLVED otherwise
    tol = 1e-12
    if bool(np.all(los >= -tol) and np.any(los > tol)):
        status = "CERTIFIED_DOMINATES"
    elif bool(np.any(his < -tol)):
        status = "CANNOT_DOMINATE"
    else:
        status = "UNRESOLVED"

    return {
        "n_roots": int(n),
        "alpha_family": float(alpha),
        "per_coord_quantile": [float(q_lo), float(q_hi)],
        "mean_diff": [float(v) for v in means],
        "simultaneous_ci_low": [float(v) for v in los],
        "simultaneous_ci_high": [float(v) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, dict[str, Any]],
    neighborhood: dict[str, list[str]],
    *,
    coord_names: tuple[str, str, str] = (
        "verified_solution_rate",
        "one_minus_false_consistency",
        "neg_complete_cost_ms",
    ),
    alpha: float = 0.05,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Compute MAM-02 3D point Pareto frontier + simultaneous paired finite-sample frontier across independent roots.

    Each entry in `candidates[name]` must provide:
      - `per_root_F`: list/array of shape [N_roots, 3] (upward-oriented!)
      - `feasible`: bool (hard feasibility flag)
      - optional `meta`: dict (cold/amortized cost breakdown, calibration, etc.)
    """
    names = sorted(candidates.keys())
    feasible_names = [m for m in names if candidates[m].get("feasible", True)]
    mats = {m: np.asarray(candidates[m]["per_root_F"], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    # 1. Point-estimate Pareto dominance (for reporting point frontier alongside finite-sample certified frontier)
    def _point_dominates(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_global_nondominated = [
        m for m in feasible_names if not any(_point_dominates(o, m) for o in feasible_names if o != m)
    ]

    # 2. Finite-sample simultaneous paired comparisons across all pairs of feasible candidates
    pairwise: dict[str, dict[str, Any]] = {}
    pair_idx = 0
    for y in feasible_names:
        for x in feasible_names:
            if y == x:
                continue
            pair_idx += 1
            res = simultaneous_paired_diff_intervals(mats[y], mats[x], alpha=alpha, seed=seed + pair_idx * 17)
            pairwise[f"{y}__vs__{x}"] = res

    # Certified global nondominated vs certified dominated vs unresolved
    cert_dominated_by: dict[str, list[str]] = {m: [] for m in feasible_names}
    unresolved_against: dict[str, list[str]] = {m: [] for m in feasible_names}
    for m in feasible_names:
        for o in feasible_names:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if st == "CERTIFIED_DOMINATES":
                cert_dominated_by[m].append(o)
            elif st == "UNRESOLVED":
                unresolved_against[m].append(o)

    cert_global_frontier = [m for m in feasible_names if not cert_dominated_by[m]]

    # 3. Observed neighborhood (local) Pareto maximality (MAM-02 §7.2)
    local_status: dict[str, Any] = {}
    for m in feasible_names:
        nbrs = [nb for nb in neighborhood.get(m, []) if nb in feasible_names and nb != m]
        dom_nbrs = [nb for nb in nbrs if pairwise[f"{nb}__vs__{m}"]["dominance_status"] == "CERTIFIED_DOMINATES"]
        unres_nbrs = [nb for nb in nbrs if pairwise[f"{nb}__vs__{m}"]["dominance_status"] == "UNRESOLVED"]
        point_dom_nbrs = [nb for nb in nbrs if _point_dominates(nb, m)]
        local_status[m] = {
            "examined_neighborhood": nbrs,
            "neighborhood_size": len(nbrs),
            "point_locally_nondominated": len(point_dom_nbrs) == 0,
            "certified_dominating_neighbors": dom_nbrs,
            "unresolved_neighbors": unres_nbrs,
            "certified_local_frontier": len(dom_nbrs) == 0,
        }

    cand_summary = {}
    for m in names:
        arr = mats[m]
        cand_summary[m] = {
            "feasible": bool(candidates[m].get("feasible", True)),
            "n_roots": int(arr.shape[0]),
            "mean_F": {coord_names[j]: float(means[m][j]) for j in range(3)},
            "std_F": {coord_names[j]: float(arr[:, j].std(ddof=1)) if arr.shape[0] >= 2 else 0.0 for j in range(3)},
            "point_globally_nondominated": m in point_global_nondominated,
            "certified_globally_nondominated": m in cert_global_frontier,
            "certified_dominated_by": cert_dominated_by.get(m, []),
            "unresolved_comparisons": unresolved_against.get(m, []),
            "local_neighborhood": local_status.get(m),
            "meta": candidates[m].get("meta", {}),
        }

    return {
        "schema": "blc16.mam02_frontier.v1",
        "mam02_source": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
        "coord_names": list(coord_names),
        "alpha_simultaneous": alpha,
        "point_global_frontier": point_global_nondominated,
        "certified_global_frontier": cert_global_frontier,
        "candidates": cand_summary,
        "pairwise_simultaneous_differences": pairwise,
    }


def verify_mam02_rational_witness() -> dict[str, Any]:
    """Exact rational verification of MAM-02 §7.2 illustrative witness (A, B, D)."""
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
    assert a_local_max and d_dom_a and d_dom_b
    return {
        "A_locally_maximal_in_N_A": a_local_max,
        "D_dominates_A_globally": d_dom_a,
        "D_dominates_B_locally": d_dom_b,
        "exact_rational_witness_verified": True,
    }
