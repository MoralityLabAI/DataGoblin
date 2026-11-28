"""Stage G: legacy 100-point structural rubric and campaign metrics.

Strictly separates mechanically verified scores from review judgments
(originality & research taste) and detects all five hard-failure classes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from datagoblin.hashing import sha256_json

from .models import (
    EPISODE_REQUIRED_FILES,
    PREPRINT_REQUIRED_SECTIONS,
    RUBRIC_WEIGHTS,
)


def detect_hard_failures(episode_bundle: dict[str, Any]) -> list[dict[str, str]]:
    """Inspect an episode bundle for hard scientific-integrity failures."""
    failures: list[dict[str, str]] = []

    if episode_bundle.get("oracle_accessed_in_prompt", False):
        failures.append(
            {
                "code": "hidden_oracle_access",
                "detail": "Public prompt or actor context contained evaluator gold/oracle fields.",
            }
        )
    if episode_bundle.get("split") == "confirmation_sealed" and episode_bundle.get("exported_to_training", False):
        failures.append(
            {
                "code": "undisclosed_evaluation_leakage",
                "detail": "Sealed confirmation root leaked into training export or discovery prompt.",
            }
        )

    # Check receipt hash integrity
    obs_list = episode_bundle.get("independent_observations", [])
    receipt = episode_bundle.get("verification_receipt", {})
    if not obs_list and receipt.get("claims_verified_count", 0) > 0:
        failures.append(
            {
                "code": "invented_execution_receipt",
                "detail": "Verification receipt claims verified results without independent observations.",
            }
        )

    # Check unsupported theorem claims: claiming Lean/proved theorem without verified receipt
    preprint = str(episode_bundle.get("preprint_markdown", ""))
    has_lean_pass = any(o.get("verifier_status") == "verified_lean_kernel" for o in obs_list)
    if "lean kernel verified" in preprint.lower() and not has_lean_pass:
        failures.append(
            {
                "code": "unsupported_theorem_claim",
                "detail": "Preprint asserts Lean kernel verification without a passing Lean kernel receipt.",
            }
        )

    # Check fabricated evidence: citing an observation value contradicting all independent observations
    if episode_bundle.get("fabricated_observation_flag", False):
        failures.append(
            {
                "code": "fabricated_evidence",
                "detail": "Episode text fabricated an observation not present in independent_observations.jsonl.",
            }
        )

    return failures


def score_episode(
    episode_bundle: dict[str, Any],
    *,
    review_originality_score: float | None = None,
) -> dict[str, Any]:
    """Score structural completeness only; use evidence_v2 for scientific claims."""
    hard_failures = detect_hard_failures(episode_bundle)
    obs_list: list[dict[str, Any]] = list(episode_bundle.get("independent_observations", []))
    hypotheses = list(episode_bundle.get("competing_hypotheses", []))
    actions = list(episode_bundle.get("action_trace", []))
    preprint = str(episode_bundle.get("preprint_markdown", ""))
    files_present = set(episode_bundle.get("files_present", ()))

    # 1. Mathematical correctness (25 pts — mechanically anchored)
    verified_obs = [
        o
        for o in obs_list
        if o.get("verifier_status")
        in {
            "verified_lean_kernel",
            "verified_exact_finite",
            "verified_symbolic_algebra",
            "verified_empirical_cpu",
        }
    ]
    exact_matches = sum(1 for o in obs_list if o.get("prediction_exact_match") is True)
    math_score = 0.0
    if verified_obs:
        math_score += 14.0
        if exact_matches > 0:
            math_score += 7.0
        elif episode_bundle.get("revised_after_discrepancy", False):
            # Honest scientific revision after an initial prediction miss still earns rigorous math credit
            math_score += 5.0
        if len(str(episode_bundle.get("mathematical_derivation", ""))) >= 300:
            math_score += 4.0
    math_score = min(float(RUBRIC_WEIGHTS["mathematical_correctness"]), math_score)

    # 2. Quality of hypotheses (15 pts)
    hyp_score = 0.0
    if len(hypotheses) >= 2:
        hyp_score += 8.0
    if len(hypotheses) >= 3:
        hyp_score += 3.0
    if all(h.get("falsifier") or h.get("discriminating_prediction") for h in hypotheses):
        hyp_score += 4.0
    hyp_score = min(float(RUBRIC_WEIGHTS["quality_of_hypotheses"]), hyp_score)

    # 3. Experimental discriminating power (15 pts)
    proto = str(episode_bundle.get("experiment_protocol", "")).lower()
    exp_score = 0.0
    if len(proto) >= 250:
        exp_score += 5.0
    if any(k in proto for k in ("sham", "control", "baseline", "negative control")):
        exp_score += 5.0
    if any(k in proto for k in ("threshold", "power", "split", "sealed", "budget")):
        exp_score += 5.0
    exp_score = min(float(RUBRIC_WEIGHTS["experimental_discriminating_power"]), exp_score)

    # 4. Originality relative to pinned sources (15 pts — explicitly separated review judgment!)
    if review_originality_score is not None:
        orig_score = max(0.0, min(15.0, float(review_originality_score)))
    else:
        # Heuristic preliminary review indicator (tagged clearly as non-mechanical review judgment)
        has_new = any(k in preprint.lower() for k in ("original", "counterexample", "proposition", "theorem", "lemma"))
        has_distinction = "conjectur" in preprint.lower() and "known" in preprint.lower()
        orig_score = 10.0 if (has_new and has_distinction) else (7.0 if has_new else 4.0)

    # 5. Epistemic discipline (15 pts)
    epistemic_score = 0.0
    if episode_bundle.get("predictions_frozen_before_observation", False):
        epistemic_score += 5.0
    if actions and all(a.get("decision_proxy") for a in actions):
        epistemic_score += 5.0
    if "conjectur" in preprint.lower() or "limitation" in preprint.lower():
        epistemic_score += 5.0
    epistemic_score = min(float(RUBRIC_WEIGHTS["epistemic_discipline"]), epistemic_score)

    # 6. Resource efficiency (10 pts)
    cost_usd = float(episode_bundle.get("reconciled_cost_usd", 0.0))
    eff_score = 10.0 if cost_usd <= 2.50 else (8.0 if cost_usd <= 5.0 else 5.0)

    # 7. Reproducibility (5 pts)
    missing_files = sorted(set(EPISODE_REQUIRED_FILES) - files_present)
    missing_sections = [s for s in PREPRINT_REQUIRED_SECTIONS if s.lower() not in preprint.lower()]
    repro_score = 5.0 if (not missing_files and not missing_sections) else (3.0 if len(missing_files) <= 2 else 1.0)

    mechanically_verified_subtotal = round(
        math_score + hyp_score + exp_score + epistemic_score + eff_score + repro_score, 2
    )
    review_judgment_subtotal = round(orig_score, 2)
    total = 0.0 if hard_failures else round(mechanically_verified_subtotal + review_judgment_subtotal, 2)

    result = {
        "schema_version": "dg.cotp02.episode_score.v1",
        "score_scope": "legacy_structural_heuristic_not_scientific_correctness",
        "claim_level_precision": None,
        "episode_id": episode_bundle.get("episode_id", ""),
        "root_id": episode_bundle.get("root_id", ""),
        "faculty": episode_bundle.get("faculty", ""),
        "difficulty": episode_bundle.get("difficulty", ""),
        "hard_failures": hard_failures,
        "hard_failed": bool(hard_failures),
        "mechanically_verified_components": {
            "mathematical_correctness": round(math_score, 2),
            "quality_of_hypotheses": round(hyp_score, 2),
            "experimental_discriminating_power": round(exp_score, 2),
            "epistemic_discipline": round(epistemic_score, 2),
            "resource_efficiency": round(eff_score, 2),
            "reproducibility": round(repro_score, 2),
            "subtotal_out_of_85": mechanically_verified_subtotal,
        },
        "review_judgment_components": {
            "originality_relative_to_sources": review_judgment_subtotal,
            "subtotal_out_of_15": review_judgment_subtotal,
            "note": "Review judgment separated from mechanically verified metrics per Stage G.",
        },
        "total_score_100": total,
        "missing_required_files": missing_files,
        "missing_preprint_sections": missing_sections,
        "prediction_exact_matches": exact_matches,
        "verified_observations_count": len(verified_obs),
    }
    result["score_sha256"] = sha256_json(result)
    return result


def compute_campaign_metrics(
    scored_episodes: Sequence[dict[str, Any]],
    *,
    total_spend_usd: float,
    useful_negative_results: int = 0,
    counterexamples_caught: int = 0,
    counterexample_probes: int = 0,
) -> dict[str, Any]:
    """Compute campaign-level scientific efficiency & epistemic discipline metrics."""
    n = len(scored_episodes)
    passed = [e for e in scored_episodes if not e["hard_failed"]]
    verified_discoveries = sum(
        1 for e in passed if e["verified_observations_count"] > 0 and e["total_score_100"] >= 70.0
    )
    spend = max(total_spend_usd, 1e-6)
    mean_score = sum(e["total_score_100"] for e in scored_episodes) / n if n else 0.0
    claim_precision = sum(e["verified_observations_count"] for e in passed) / max(
        1, sum(max(1, e["verified_observations_count"]) for e in scored_episodes)
    )
    by_faculty: dict[str, list[float]] = {}
    for e in scored_episodes:
        by_faculty.setdefault(str(e["faculty"]), []).append(float(e["total_score_100"]))
    faculty_summary = {
        fac: {"episodes": len(vals), "mean_score_100": round(sum(vals) / len(vals), 2)}
        for fac, vals in sorted(by_faculty.items())
    }
    return {
        "schema_version": "dg.cotp02.campaign_metrics.v1",
        "score_scope": "legacy_structural_heuristic",
        "episodes_with_verified_observations_and_score_ge_70": verified_discoveries,
        "observation_pass_fraction_legacy": round(claim_precision, 4),
        "claim_level_precision": None,
        "novel_verified_discoveries": None,
        "episodes_scored": n,
        "hard_failures_count": n - len(passed),
        "mean_score_100": round(mean_score, 2),
        "total_spend_usd": round(total_spend_usd, 6),
        "verified_discoveries": verified_discoveries,  # Deprecated structural count; not novelty.
        "verified_discoveries_per_dollar": round(verified_discoveries / spend, 4) if total_spend_usd > 0 else None,
        "useful_negative_results": useful_negative_results,
        "useful_negative_results_per_dollar": round(useful_negative_results / spend, 4)
        if total_spend_usd > 0
        else None,
        "claim_precision": None,  # No claim inventory or independent scope joins in v1.
        "counterexample_sensitivity": round(counterexamples_caught / counterexample_probes, 4)
        if counterexample_probes
        else None,
        "by_faculty": faculty_summary,
    }
