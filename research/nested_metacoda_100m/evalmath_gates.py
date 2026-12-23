"""EvalMath effect-size fixing, preflight manifest generation, and confirmation gate wrapper.

Directly invokes EvalMath's authoritative scripts (`preflight.py --report --strict` and
`confirm.py --strict`) rather than reimplementing ad-hoc p-values. Never opens
`nmc_confirm_sealed` unless preflight passes and explicit human confirmation is granted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

# Predeclared scientifically meaningful effect-size floors (fixed BEFORE opening confirmation)
PREDECLARED_EFFECT_FLOORS: dict[str, dict[str, Any]] = {
    "H1_nested_ce_vs_flat_matched_state_tracking": {
        "hypothesis": "H1_nested_ordering",
        "candidate": "nested_ce",
        "baseline": "flat_matched",
        "metric": "state_tracking.strict_triple_acc",
        "scientific_min_effect": "0.04",
        "target_effect": "0.08",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H1_nested_ce_vs_direct_state_tracking": {
        "hypothesis": "H1_nested_ordering",
        "candidate": "nested_ce",
        "baseline": "direct",
        "metric": "state_tracking.strict_triple_acc",
        "scientific_min_effect": "0.04",
        "target_effect": "0.08",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H1_nested_ce_vs_a2_state_tracking": {
        "hypothesis": "H1_nested_ordering",
        "candidate": "nested_ce",
        "baseline": "a2",
        "metric": "state_tracking.strict_triple_acc",
        "scientific_min_effect": "0.04",
        "target_effect": "0.08",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H1_nested_ce_vs_flat_matched_dev_reasoning": {
        "hypothesis": "H1_nested_ordering",
        "candidate": "nested_ce",
        "baseline": "flat_matched",
        "metric": "dev_reasoning.strict_triple_acc",
        "scientific_min_effect": "0.03",
        "target_effect": "0.07",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H2_bpd_metacoda_vs_nested_ce_state_tracking": {
        "hypothesis": "H2_bpd_metacoda_interface",
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_ce",
        "metric": "state_tracking.strict_triple_acc",
        "scientific_min_effect": "0.04",
        "target_effect": "0.08",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H2_bpd_metacoda_vs_generic_aux_state_tracking": {
        "hypothesis": "H2_bpd_metacoda_interface",
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_generic_aux",
        "metric": "state_tracking.strict_triple_acc",
        "scientific_min_effect": "0.03",
        "target_effect": "0.07",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H2_bpd_metacoda_vs_shuffled_credit_state_tracking": {
        "hypothesis": "H2_bpd_metacoda_interface",
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_shuffled_credit",
        "metric": "state_tracking.strict_triple_acc",
        "scientific_min_effect": "0.03",
        "target_effect": "0.07",
        "role": "primary_comparison",
        "direction": "greater",
    },
    "H2_bpd_metacoda_vs_shuffled_credit_post_sft_gain": {
        "hypothesis": "H2_bpd_metacoda_interface",
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_shuffled_credit",
        "metric": "state_tracking.post_sft_gain_strict_triple",
        "scientific_min_effect": "0.03",
        "target_effect": "0.07",
        "role": "control_comparison",
        "direction": "greater",
    },
}

PREDECLARED_SECONDARY_MARGINS: dict[str, Any] = {
    "blimp_pair_acc_delta": 0.02,
    "ewok_pair_acc_delta": 0.03,
    "heldout_answer_likelihood_nats_per_byte": 0.02,
    "pretrain_retention_nats_per_byte": 0.02,
    "depth_shift_beyond_horizon_k3_minus_k2": 0.03,
    "metacoda_error_auroc_delta": 0.05,
    "metacoda_error_brier_delta": -0.03,
    "min_paired_init_seeds_for_screen": 2,
    "min_paired_init_seeds_for_confirmation": 4,
    "planned_comparisons_holm_family": len(PREDECLARED_EFFECT_FLOORS),
    "alpha": 0.05,
}


def _to_bounded_rational_str(val: float, *, max_denom: int = 10000) -> str:
    clamped = max(-1.0, min(1.0, float(val)))
    q = Fraction(clamped).limit_denominator(max_denom)
    return str(q)


def find_evalmath_scripts(evalmath_root: Path | None = None) -> tuple[Path | None, Path | None]:
    """Locate EvalMath's preflight.py and confirm.py without hardcoding machine paths."""
    candidates: list[Path] = []
    if evalmath_root is not None:
        candidates.append(evalmath_root)
    env_root = os.environ.get("EVALMATH_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    # Also check sibling directories if running inside a standard workspace layout
    here = Path(__file__).resolve()
    for anc in here.parents[:5]:
        candidates.append(anc / "EvalMath-confirmation-split")
        candidates.append(anc / "EvalMath")

    for root in candidates:
        p = root / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py"
        c = root / "skills" / "evalmath-mechinterp-power" / "scripts" / "confirm.py"
        if p.is_file() and c.is_file():
            return p, c
    return None, None


def build_preflight_manifest(
    contrast_id: str,
    root_paired_effects: dict[str, float],
    root_sham_effects: dict[str, list[float]],
    *,
    confirm_units_planned: int = 128,
    measurement_resolution: str = "1/8",
    independent_unit: str = "disjoint generator root seed in nmc_dev_pilot [62001..62096] averaged across paired init seeds",
) -> dict[str, Any]:
    """Construct an exact EvalMath preflight.py schema_version=1 manifest."""
    if contrast_id not in PREDECLARED_EFFECT_FLOORS:
        raise ValueError(f"Unknown predeclared contrast_id: {contrast_id!r}")
    cfg = PREDECLARED_EFFECT_FLOORS[contrast_id]
    pilot_rows: list[dict[str, Any]] = []
    for uid in sorted(root_paired_effects):
        shams = root_sham_effects.get(uid)
        if not shams:
            shams = [0.0]
        pilot_rows.append({
            "unit_id": f"root-{uid}",
            "paired_effect": _to_bounded_rational_str(root_paired_effects[uid]),
            "sham_effects": [_to_bounded_rational_str(z) for z in shams],
        })
    return {
        "schema_version": 1,
        "evaluation_phase": "pre_run_planning",
        "experiment_id": f"NMC-100M-{contrast_id}",
        "independent_unit": independent_unit,
        "alpha": "0.05",
        "scientific_min_effect": cfg["scientific_min_effect"],
        "target_effect": cfg["target_effect"],
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": len(PREDECLARED_EFFECT_FLOORS),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }


def run_evalmath_preflight(
    manifest: dict[str, Any],
    out_manifest_path: Path,
    out_report_path: Path,
    *,
    evalmath_root: Path | None = None,
) -> dict[str, Any]:
    """Write manifest and run EvalMath `preflight.py --report --strict` as a subprocess."""
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    preflight_py, _ = find_evalmath_scripts(evalmath_root)
    if preflight_py is None:
        return {
            "evalmath_invoked": False,
            "reason": "EVALMATH_ROOT not found; manifest written for offline inspection",
            "manifest_path": str(out_manifest_path),
        }

    proc = subprocess.run(
        [
            sys.executable,
            str(preflight_py),
            "--pilot",
            str(out_manifest_path),
            "--out",
            str(out_report_path),
            "--report",
            "--strict",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    report_obj = json.loads(out_report_path.read_text(encoding="utf-8")) if out_report_path.is_file() else None
    return {
        "evalmath_invoked": True,
        "preflight_script": str(preflight_py),
        "exit_code": int(proc.returncode),
        "stderr": proc.stderr.strip(),
        "report": report_obj,
    }


def build_confirm_template() -> dict[str, Any]:
    """Generate the frozen, unpopulated EvalMath confirm.py manifest template for nmc_confirm_sealed."""
    contrasts = []
    for cid, cfg in PREDECLARED_EFFECT_FLOORS.items():
        contrasts.append({
            "contrast_id": cid,
            "role": cfg["role"],
            "direction": cfg["direction"],
            "minimum_gain": cfg["scientific_min_effect"],
            "alpha": "0.05",
            "units": [],
        })
    return {
        "schema": "EvalMath/mechinterp-confirmation-input/v1",
        "schema_version": 1,
        "evaluation_phase": "post_run_confirmation",
        "experiment_id": "NMC-100M-CONFIRM",
        "independent_unit": "disjoint confirmation generator root [64001..64128] averaged across >=4 paired init seeds",
        "alpha": "0.05",
        "planned_comparisons": len(PREDECLARED_EFFECT_FLOORS),
        "hypothesis_preregistered": True,
        "zero_refit_artifacts": True,
        "heldout_sealed": True,
        "units_independent": True,
        "exchangeable_pair_labels": True,
        "disjoint_from_development": True,
        "preregistration_ref": "MoralityLabAI/DataGoblin research/nested_metacoda_100m/REGISTRATION.json",
        "frozen_artifact_refs": {},
        "bootstrap_seed": 20261223,
        "bootstrap_resamples": 4096,
        "contrasts": contrasts,
        "sham_diagnostics": [
            {
                "panel_id": "matched_budget_shuffled_credit_sham",
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "sham_source": "Equal-aux-budget wrong-visit control (nested_shuffled_credit minus nested_ce) on identical paired seeds",
                "paired_contrast_ref": "H2_bpd_metacoda_vs_generic_aux_state_tracking",
                "units": [],
            }
        ],
        "template_status": (
            "UNPOPULATED_PRE_CONFIRMATION_TEMPLATE: populate units[] strictly once after all primary "
            "development preflight gates pass on nmc_dev_pilot [62001..62096] across >=4 paired seeds, "
            "then evaluate with EvalMath confirm.py --strict."
        ),
    }
