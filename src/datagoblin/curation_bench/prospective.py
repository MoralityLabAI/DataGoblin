"""Sealed prospective forecast registry for unseen shards (shard_83..shard_101).

Implements BólèBench's renewable post-cutoff discipline: every curation scorer commits its
predictions (expected utility, Pareto-safety probability, and pairwise win probabilities
across shard_83..91 vs shard_92..101) with a canonical SHA-256 forecast digest BEFORE
training outcomes are observed. Once shard_83..101 evaluations land, score_prospective_manifest()
grades every committed scorer cleanly against realized 4-lane dev_panel_gold outcomes.
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from typing import Any

from .ledger import ShardLedger, ShardRecord
from .scorers import CurationScorer

SCHEMA = "datagoblin.curation_bench.prospective_forecasts.v1"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build_prospective_manifest(
    ledger: ShardLedger,
    scorers: list[CurationScorer],
) -> dict[str, Any]:
    """Commit pre-execution predictions for all prospective shards (s83..s101)."""
    unseen = list(ledger.prospective)
    blinded_scorers = [s for s in scorers if not s.is_confound_audit]

    shard_forecasts: dict[str, dict[str, Any]] = {}
    regime_summaries: dict[str, dict[str, dict[str, float]]] = {}
    cross_regime_pairs: dict[str, dict[str, float]] = {}

    for scorer in blinded_scorers:
        per_shard: dict[str, Any] = {}
        by_regime: dict[str, list[tuple[float, float]]] = {}
        for rec in unseen:
            pred_u, prob_safe = scorer.predict_shard(rec)
            per_shard[rec.shard_name] = {
                "regime": rec.regime,
                "profile_id": rec.profile.profile_id,
                "pred_utility_mnats": pred_u,
                "prob_pareto_safe": prob_safe,
            }
            by_regime.setdefault(rec.regime, []).append((pred_u, prob_safe))
        shard_forecasts[scorer.name] = per_shard
        regime_summaries[scorer.name] = {
            reg: {
                "n_shards": float(len(vals)),
                "mean_pred_utility_mnats": round(sum(u for u, _ in vals) / len(vals), 2),
                "mean_prob_pareto_safe": round(sum(p for _, p in vals) / len(vals), 4),
            }
            for reg, vals in sorted(by_regime.items())
        }

        # Commit pairwise forecasts on all cross-regime pairs (s83..91 vs s92..101)
        # plus within-regime pairs so both clear-gap and heuristic-silent foresight are tested!
        pair_probs: dict[str, float] = {}
        for a, b in combinations(unseen, 2):
            pred = scorer.compare_pair(a, b)
            pair_probs[f"{a.shard_name}_vs_{b.shard_name}"] = round(pred.prob_a_wins, 4)
        cross_regime_pairs[scorer.name] = pair_probs

    body = {
        "schema": SCHEMA,
        "status": "SEALED_PRE_EXECUTION",
        "source_index_sha256": ledger.source_sha256,
        "dev_panel_gold_sha256": ledger.dev_panel_gold_sha256,
        "prospective_shards": [
            {
                "shard": r.shard,
                "shard_name": r.shard_name,
                "regime": r.regime,
                "profile_id": r.profile.profile_id,
                "tier1_research_proof_m": r.profile.tier1_research_proof_m,
                "tier2_science_pdf_m": r.profile.tier2_science_pdf_m,
                "verifiable_swe_code_m": r.profile.verifiable_swe_code_m,
                "math_reasoning_floor_m": r.profile.math_reasoning_floor_m,
                "general_anchor_m": r.profile.general_anchor_m,
            }
            for r in unseen
        ],
        "regime_forecast_summary": regime_summaries,
        "shard_forecasts": shard_forecasts,
        "pairwise_forecasts": cross_regime_pairs,
    }
    digest = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
    return {**body, "commitment_sha256": digest}


def score_prospective_manifest(
    manifest: dict[str, Any],
    realized_records: list[ShardRecord],
    *,
    target: str = "pareto_utility",
    tie_floor_mnats: float = 5.0,
) -> dict[str, Any]:
    """Grade committed prospective forecasts once shard_83..101 execution outcomes arrive."""
    # Verify commitment integrity first (fail closed against tampering)
    body = {k: v for k, v in manifest.items() if k != "commitment_sha256"}
    expected_sha = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
    if expected_sha != manifest.get("commitment_sha256"):
        raise ValueError("Prospective forecast commitment_sha256 mismatch (tampered manifest)")

    by_name = {r.shard_name: r for r in realized_records if r.is_evaluated}
    results: dict[str, Any] = {}
    for scorer_name, pair_probs in manifest["pairwise_forecasts"].items():
        correct = 0
        total = 0
        brier_sum = 0.0
        for pair_key, prob_a in pair_probs.items():
            a_name, b_name = pair_key.split("_vs_", 1)
            if a_name not in by_name or b_name not in by_name:
                continue
            ra, rb = by_name[a_name], by_name[b_name]
            sa = ra.pareto_utility_mnats if target == "pareto_utility" else ra.gain_rttc_mnats
            sb = rb.pareto_utility_mnats if target == "pareto_utility" else rb.gain_rttc_mnats
            assert sa is not None and sb is not None
            if abs(sa - sb) < tie_floor_mnats:
                continue
            y = 1 if sa > sb else 0
            pick_a = prob_a >= 0.5
            if (pick_a and y == 1) or ((not pick_a) and y == 0):
                correct += 1
            brier_sum += (float(prob_a) - y) ** 2
            total += 1
        results[scorer_name] = {
            "n_realized_pairs": total,
            "accuracy": round(correct / total, 4) if total else None,
            "brier": round(brier_sum / total, 4) if total else None,
        }
    return {
        "commitment_sha256": manifest["commitment_sha256"],
        "target": target,
        "n_realized_shards": len(by_name),
        "scorer_results": results,
    }
