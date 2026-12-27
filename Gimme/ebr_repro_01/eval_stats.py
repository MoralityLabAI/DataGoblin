#!/usr/bin/env python3
"""BLC-14 independent-root statistics and pinned EvalMath preflight runner.

All uncertainty intervals, sign tests, and EvalMath sham bounds operate strictly over
independent roots (never multiplying effective N by cells, steps, or puzzles within a root).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PREFLIGHT_SCRIPT = THIS_DIR / "evalmath_preflight.py"


def exact_two_sided_sign_p(diffs: list[float], tol: float = 1e-12) -> tuple[int, int, int, float]:
    """Return (wins, ties, losses, two_sided_exact_binomial_p)."""
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0**n)
    p = min(1.0, 2.0 * tail)
    return wins, ties, losses, float(p)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_root_bootstrap_ci(
    diffs: list[float], n_boot: int = 20000, seed: int = 20261224
) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def to_rational_str(x: float, denom_limit: int = 1000000) -> str:
    """Convert float in [-1, 1] to exact rational string accepted by EvalMath preflight.py."""
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC handling ties via midranks; returns 0.5 if single-class."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        mid = 0.5 * (i + 1 + j)
        ranks[i:j] = mid
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    pos_rank_sum = float(inv_ranks[y == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def summarize_paired_contrast(
    name: str,
    treatment_per_root: list[float],
    control_per_root: list[float],
    seed: int = 20261224,
) -> dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(treatment_per_root, control_per_root, strict=True)]
    wins, ties, losses, sign_p = exact_two_sided_sign_p(diffs)
    ci_lo, ci_hi = paired_root_bootstrap_ci(diffs, seed=seed)
    return {
        "contrast": name,
        "n_roots": len(diffs),
        "treatment_mean": float(np.mean(treatment_per_root)),
        "control_mean": float(np.mean(control_per_root)),
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0,
        "bootstrap_95_ci": [ci_lo, ci_hi],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "two_sided_sign_p": sign_p,
    }


def run_evalmath_preflight(
    experiment_id: str,
    independent_unit: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_pairs: list[list[float]],
    *,
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.10",
    measurement_resolution: str = "0.001",
    planned_comparisons: int = 3,
    confirm_units_planned: int = 64,
    out_dir: Path,
    slug: str,
) -> dict[str, Any]:
    """Build EvalMath pilot spec JSON and execute pinned preflight.py --strict --report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_rows = []
    for uid, eff, shams in zip(unit_ids, paired_effects, sham_pairs, strict=True):
        pilot_rows.append(
            {
                "unit_id": uid,
                "paired_effect": to_rational_str(eff),
                "sham_effects": [to_rational_str(z) for z in shams],
            }
        )
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": confirm_units_planned,
        "pilot": pilot_rows,
    }
    pilot_path = out_dir / f"{slug}_pilot.json"
    report_path = out_dir / f"{slug}_preflight.json"
    pilot_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    proc = subprocess.run(
        [
            sys.executable,
            str(PREFLIGHT_SCRIPT),
            "--pilot",
            str(pilot_path),
            "--strict",
            "--report",
            "--out",
            str(report_path),
        ],
        capture_output=True,
        text=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "pilot_file": pilot_path.name,
        "preflight_file": report_path.name,
        "strict_exit_code": int(proc.returncode),
        "verdict": report.get("verdict"),
        "pilot_observation": report.get("pilot_observation"),
        "statistical_gate": report.get("statistical_gate"),
        "compute_allocation_verdict": report.get("compute_allocation_verdict"),
        "mean_pilot_effect": report.get("mean_pilot_effect"),
        "pilot_world_sigma": report.get("pilot_world_sigma"),
        "upper_sham_quantile": report.get("upper_sham_quantile"),
        "order_statistic_rank": report.get("order_statistic_rank"),
        "mechanistic_variation_floor": report.get("mechanistic_variation_floor"),
        "approx_worlds_for_80pct_power": report.get("approx_worlds_for_80pct_power"),
        "reasons": report.get("reasons"),
        "confirmation_authorized": report.get("confirmation_authorized"),
    }
