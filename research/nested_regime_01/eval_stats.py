#!/usr/bin/env python3
"""Independent-root & seed-level statistics and pinned EvalMath preflight runner for NESTED-REGIME-01."""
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
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def bootstrap_mean_ci(
    values: list[float], n_boot: int = 10000, seed: int = 1309001
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def seed_level_summary(per_seed_values: list[float], seed: int = 1309017) -> dict[str, Any]:
    arr = np.asarray(per_seed_values, dtype=np.float64)
    lo, hi = bootstrap_mean_ci(per_seed_values, n_boot=5000, seed=seed)
    return {
        "n_seeds": int(len(arr)),
        "per_seed": [float(v) for v in arr],
        "mean": float(arr.mean()) if len(arr) else 0.0,
        "std": float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0,
        "min": float(arr.min()) if len(arr) else 0.0,
        "max": float(arr.max()) if len(arr) else 0.0,
        "seed_bootstrap_95_ci": [lo, hi],
    }


def to_rational_str(x: float, denom_limit: int = 1000000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def summarize_paired_contrast(
    name: str,
    treatment_per_root: list[float],
    control_per_root: list[float],
    *,
    treatment_per_seed: list[float] | None = None,
    control_per_seed: list[float] | None = None,
    seed: int = 1309001,
) -> dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(treatment_per_root, control_per_root, strict=True)]
    wins, ties, losses, sign_p = exact_two_sided_sign_p(diffs)
    ci_lo, ci_hi = bootstrap_mean_ci(diffs, n_boot=10000, seed=seed)
    out: dict[str, Any] = {
        "contrast": name,
        "n_roots": len(diffs),
        "treatment_mean": float(np.mean(treatment_per_root)),
        "control_mean": float(np.mean(control_per_root)),
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0,
        "world_bootstrap_95_ci": [ci_lo, ci_hi],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "two_sided_sign_p": sign_p,
    }
    if treatment_per_seed is not None and control_per_seed is not None:
        sdiffs = [float(a - b) for a, b in zip(treatment_per_seed, control_per_seed, strict=True)]
        out["seed_level_diff"] = seed_level_summary(sdiffs, seed=seed + 31)
    return out


def run_evalmath_preflight(
    experiment_id: str,
    independent_unit: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_pairs: list[list[float]],
    *,
    heldout_sealed: bool = True,
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.10",
    measurement_resolution: str = "0.005",
    planned_comparisons: int = 6,
    confirm_units_planned: int = 144,
    out_dir: Path,
    slug: str,
) -> dict[str, Any]:
    """Build EvalMath pilot spec JSON and execute unmodified pinned evalmath_preflight.py --report --strict."""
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
        "heldout_sealed": bool(heldout_sealed),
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
    raw_report = report_path.read_text(encoding="utf-8")
    # Normalize EvalMath CLI output newlines to LF for cross-platform git-blob parity (preflight.py itself remains unmodified)
    report_path.write_text(raw_report.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    report = json.loads(raw_report)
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
        "observed_worst_sham": report.get("observed_worst_sham"),
        "upper_sham_quantile": report.get("upper_sham_quantile"),
        "order_statistic_rank": report.get("order_statistic_rank"),
        "mechanistic_variation_floor": report.get("mechanistic_variation_floor"),
        "target_effect": report.get("target_effect"),
        "approx_worlds_for_80pct_power": report.get("approx_worlds_for_80pct_power"),
        "reasons": report.get("reasons"),
        "confirmation_authorized": report.get("confirmation_authorized"),
    }
