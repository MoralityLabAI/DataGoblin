"""IdeaTaste-inspired two-level population & mixture benchmark for data curation.

Adapts IdeaTaste (Zhong et al., arXiv:2611.03424v1) to pretraining corpus schedules:
- Level 1 (Source Selection — "What to read"):
    * MATCH-SOURCE: harmonic mean of J_{A->H} and J_{H->A} using weighted Ruzicka/Jaccard
      similarity over source token share vectors (plus binary active-source Jaccard).
    * DIVERSITY-SOURCE: Q * S, where Q is capped active-source sufficiency relative to
      reference mean tau and S is non-redundant active-source spread across the population.
- Level 2 (Concrete Recipe Formulation — "How to allocate functional slots"):
    * Five concrete recipe slots corresponding to IdeaTaste's slot-level decomposition:
        1. tier1_research_proof_present (>= 5.0M curated research / proof synthesis)
        2. tier2_science_pdf_band       (30.0M <= science/PDF <= 55.0M)
        3. verifiable_swe_code_floor    (>= 12.0M verifiable SWE/agentic code)
        4. math_reasoning_floor         (>= 10.0M math reasoning to protect openthoughts3)
        5. general_anchor_cap           (5.0M <= general anchor <= 25.0M; anti-dilution)
    * Rarity weights w_i = -log2(p_i) calibrated on reference population H (clipped cleanly
      when p_i in {0, 1}), producing MATCH-RECIPE, DIVERSITY-RECIPE, and per-slot coverage.
- Direction / Pair Coverage (IdeaTaste Fig. 3):
    * Marginal lane mass, marginal source mass, and joint lane:source pair mass covered
      relative to reference population H.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .ledger import BlindedShardProfile, ShardRecord

ACTIVE_SOURCE_MIN_M = 0.5

SLOT_NAMES: tuple[str, ...] = (
    "tier1_research_proof_present",
    "tier2_science_pdf_band",
    "verifiable_swe_code_floor",
    "math_reasoning_floor",
    "general_anchor_cap",
)


def extract_recipe_slots(profile: BlindedShardProfile) -> dict[str, bool]:
    """Evaluate the five concrete functional recipe slots for one shard profile."""
    return {
        "tier1_research_proof_present": profile.tier1_research_proof_m >= 5.0,
        "tier2_science_pdf_band": 30.0 <= profile.tier2_science_pdf_m <= 55.0,
        "verifiable_swe_code_floor": profile.verifiable_swe_code_m >= 12.0,
        "math_reasoning_floor": profile.math_reasoning_floor_m >= 10.0,
        "general_anchor_cap": 5.0 <= profile.general_anchor_m <= 25.0,
    }


def _active_sources(profile: BlindedShardProfile) -> set[str]:
    return {src for src, val in profile.sources_m.items() if val >= ACTIVE_SOURCE_MIN_M}


def weighted_jaccard(a: dict[str, float], b: dict[str, float]) -> float:
    """Ruzicka / weighted Jaccard similarity in [0, 1] over nonnegative token-count dicts."""
    keys = set(a) | set(b)
    if not keys:
        return 1.0
    num = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    den = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    return num / den if den > 0.0 else 0.0


def binary_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _harmonic(x: float, y: float) -> float:
    return (2.0 * x * y / (x + y)) if (x + y) > 0.0 else 0.0


def _normalized_shares(vec: dict[str, float]) -> dict[str, float]:
    total = sum(v for v in vec.values() if v > 0.0)
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in vec.items() if v > 0.0}


def _calibrate_slot_weights(reference: list[BlindedShardProfile]) -> dict[str, float]:
    """Compute IdeaTaste rarity weights w_i = -log2(p_i) using smoothed reference match rates."""
    n = len(reference)
    if n <= 1:
        return {slot: 1.0 for slot in SLOT_NAMES}
    slot_maps = [extract_recipe_slots(p) for p in reference]
    weights: dict[str, float] = {}
    for slot in SLOT_NAMES:
        # Fraction of reference shards whose slot value agrees with at least one peer
        # (and is satisfied, so rarer winning functional slots get higher weight!).
        sat_rate = sum(1 for sm in slot_maps if sm[slot]) / n
        # Laplace-smoothed rarity so p_i stays in (0.05, 0.95)
        p_i = min(0.95, max(0.05, sat_rate))
        weights[slot] = round(-math.log2(p_i), 4)
    return weights


@dataclass(frozen=True)
class PopulationReport:
    """Two-level IdeaTaste evaluation of a candidate corpus population against reference H."""

    population_name: str
    n_shards: int
    # Level 1: Source selection ("what to read")
    match_source_weighted: float
    match_source_binary: float
    j_a_to_h_weighted: float
    j_h_to_a_weighted: float
    diversity_source_qs: float
    source_sufficiency_q: float
    source_spread_s: float
    # Level 2: Concrete recipe slot formulation ("how to allocate")
    match_recipe_weighted: float
    diversity_recipe: float
    slot_satisfaction_rates: dict[str, float]
    slot_match_vs_ref: dict[str, float]
    # Direction / Pair coverage (IdeaTaste Fig. 3 analogue)
    lane_mass_covered: float
    source_mass_covered: float
    lane_source_pair_mass_covered: float
    # Normalized against empirical reference ceiling (H leave-one-out)
    pct_of_ref_match_source: float | None = None
    pct_of_ref_match_recipe: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "population_name": self.population_name,
            "n_shards": self.n_shards,
            "level1_source_selection": {
                "match_source_weighted": self.match_source_weighted,
                "match_source_binary": self.match_source_binary,
                "j_a_to_h_weighted": self.j_a_to_h_weighted,
                "j_h_to_a_weighted": self.j_h_to_a_weighted,
                "diversity_source_qs": self.diversity_source_qs,
                "sufficiency_q": self.source_sufficiency_q,
                "spread_s": self.source_spread_s,
                "pct_of_ref_match_source": self.pct_of_ref_match_source,
            },
            "level2_concrete_recipe": {
                "match_recipe_weighted": self.match_recipe_weighted,
                "diversity_recipe": self.diversity_recipe,
                "pct_of_ref_match_recipe": self.pct_of_ref_match_recipe,
                "slot_satisfaction_rates": self.slot_satisfaction_rates,
                "slot_match_vs_ref": self.slot_match_vs_ref,
            },
            "direction_pair_coverage": {
                "lane_mass_covered": self.lane_mass_covered,
                "source_mass_covered": self.source_mass_covered,
                "lane_source_pair_mass_covered": self.lane_source_pair_mass_covered,
            },
        }


def _mass_covered(
    ref_profiles: list[BlindedShardProfile],
    cand_profiles: list[BlindedShardProfile],
    attr: str,
) -> float:
    ref_totals: dict[str, float] = {}
    for p in ref_profiles:
        mapping: dict[str, float] = getattr(p, attr)
        for k, v in mapping.items():
            if v >= ACTIVE_SOURCE_MIN_M:
                ref_totals[k] = ref_totals.get(k, 0.0) + v
    cand_active: set[str] = set()
    for p in cand_profiles:
        mapping = getattr(p, attr)
        for k, v in mapping.items():
            if v >= ACTIVE_SOURCE_MIN_M:
                cand_active.add(k)
    total_mass = sum(ref_totals.values())
    if total_mass <= 0.0:
        return 0.0
    covered = sum(v for k, v in ref_totals.items() if k in cand_active)
    return round(covered / total_mass, 4)


def evaluate_population(
    population_name: str,
    candidates: list[BlindedShardProfile],
    reference: list[BlindedShardProfile],
    *,
    leave_one_out: bool = False,
    slot_weights: dict[str, float] | None = None,
) -> PopulationReport:
    """Compute IdeaTaste Level-1 + Level-2 + pair-coverage metrics for candidates vs reference."""
    if not candidates or not reference:
        raise ValueError("Both candidates and reference populations must be non-empty")

    weights = slot_weights or _calibrate_slot_weights(reference)
    total_w = sum(weights.values()) or 1.0

    cand_shares = [_normalized_shares(p.sources_m) for p in candidates]
    ref_shares = [_normalized_shares(p.sources_m) for p in reference]
    cand_active = [_active_sources(p) for p in candidates]
    ref_active = [_active_sources(p) for p in reference]

    # Level 1a: MATCH-SOURCE (weighted Ruzicka + binary Jaccard, IdeaTaste Eq. 1)
    a_to_h_w: list[float] = []
    a_to_h_b: list[float] = []
    for i, cs in enumerate(cand_shares):
        peers = [j for j in range(len(ref_shares)) if not (leave_one_out and i == j)]
        if not peers:
            peers = [i]
        a_to_h_w.append(max(weighted_jaccard(cs, ref_shares[j]) for j in peers))
        a_to_h_b.append(max(binary_jaccard(cand_active[i], ref_active[j]) for j in peers))

    h_to_a_w: list[float] = []
    h_to_a_b: list[float] = []
    for j, rs in enumerate(ref_shares):
        peers = [i for i in range(len(cand_shares)) if not (leave_one_out and i == j)]
        if not peers:
            peers = [j]
        h_to_a_w.append(max(weighted_jaccard(rs, cand_shares[i]) for i in peers))
        h_to_a_b.append(max(binary_jaccard(ref_active[j], cand_active[i]) for i in peers))

    mean_a_to_h_w = sum(a_to_h_w) / len(a_to_h_w)
    mean_h_to_a_w = sum(h_to_a_w) / len(h_to_a_w)
    match_src_w = _harmonic(mean_a_to_h_w, mean_h_to_a_w)
    match_src_b = _harmonic(sum(a_to_h_b) / len(a_to_h_b), sum(h_to_a_b) / len(h_to_a_b))

    # Level 1b: DIVERSITY-SOURCE = Q * S (IdeaTaste Eq. 2)
    tau = sum(len(s) for s in ref_active) / len(ref_active)
    q_val = sum(min(len(s) / max(1.0, tau), 1.0) for s in cand_active) / len(cand_active)
    union_size = len(set().union(*cand_active))
    denom_size = sum(len(s) for s in cand_active)
    s_val = (union_size / denom_size) if denom_size > 0 else 0.0
    div_src_qs = q_val * s_val

    # Level 2a: MATCH-RECIPE & Per-Slot Match (IdeaTaste Sec. 3.2.2)
    # Score positive active-slot coverage (matching only slots that the reference shard actually
    # activates, so a candidate never earns credit for BOTH lacking Tier-1 synthesis!).
    cand_slots = [extract_recipe_slots(p) for p in candidates]
    ref_slots = [extract_recipe_slots(p) for p in reference]

    slot_sat_rates = {
        slot: round(sum(1 for sm in cand_slots if sm[slot]) / len(cand_slots), 4)
        for slot in SLOT_NAMES
    }

    k_nn = min(5, len(candidates))
    slot_ref_active = {slot: 0 for slot in SLOT_NAMES}
    slot_covered_counts = {slot: 0 for slot in SLOT_NAMES}
    weighted_scores: list[float] = []
    for j, rslot in enumerate(ref_slots):
        peers = [i for i in range(len(candidates)) if not (leave_one_out and i == j)]
        if not peers:
            peers = [j]
        ranked = sorted(
            peers,
            key=lambda i: weighted_jaccard(ref_shares[j], cand_shares[i]),
            reverse=True,
        )[:k_nn]
        active_slots = [slot for slot in SLOT_NAMES if rslot[slot]]
        denom_w = sum(weights[slot] for slot in active_slots) or 1.0
        s_score = 0.0
        for slot in active_slots:
            slot_ref_active[slot] += 1
            if any(cand_slots[i][slot] for i in ranked):
                slot_covered_counts[slot] += 1
                s_score += weights[slot]
        weighted_scores.append(s_score / denom_w)

    match_recipe = sum(weighted_scores) / len(weighted_scores)
    slot_match_vs_ref = {
        slot: round(slot_covered_counts[slot] / max(1, slot_ref_active[slot]), 4)
        for slot in SLOT_NAMES
    }

    # Level 2b: DIVERSITY-RECIPE = 1 - mean weighted slot redundancy with nearest peers in A
    if len(candidates) <= 1:
        div_recipe = 0.0
    else:
        peer_redundancies: list[float] = []
        for i, cslot in enumerate(cand_slots):
            other = [m for m in range(len(candidates)) if m != i]
            top_peers = sorted(
                other,
                key=lambda m: weighted_jaccard(cand_shares[i], cand_shares[m]),
                reverse=True,
            )[: min(5, len(other))]
            r_score = 0.0
            for slot in SLOT_NAMES:
                if any(cand_slots[m][slot] == cslot[slot] for m in top_peers):
                    r_score += weights[slot]
            peer_redundancies.append(r_score / total_w)
        div_recipe = 1.0 - (sum(peer_redundancies) / len(peer_redundancies))

    return PopulationReport(
        population_name=population_name,
        n_shards=len(candidates),
        match_source_weighted=round(match_src_w, 4),
        match_source_binary=round(match_src_b, 4),
        j_a_to_h_weighted=round(mean_a_to_h_w, 4),
        j_h_to_a_weighted=round(mean_h_to_a_w, 4),
        diversity_source_qs=round(div_src_qs, 4),
        source_sufficiency_q=round(q_val, 4),
        source_spread_s=round(s_val, 4),
        match_recipe_weighted=round(match_recipe, 4),
        diversity_recipe=round(div_recipe, 4),
        slot_satisfaction_rates=slot_sat_rates,
        slot_match_vs_ref=slot_match_vs_ref,
        lane_mass_covered=_mass_covered(reference, candidates, "lanes_m"),
        source_mass_covered=_mass_covered(reference, candidates, "sources_m"),
        lane_source_pair_mass_covered=_mass_covered(reference, candidates, "sources_by_lane_m"),
    )


def evaluate_regime_populations(
    evaluated: tuple[ShardRecord, ...],
    prospective: tuple[ShardRecord, ...],
) -> dict[str, Any]:
    """Compare executed & upcoming corpus regimes against top-quartile Pareto-safe reference shards."""
    # Reference H: top-quartile Pareto-safe evaluated shards by pareto_utility_mnats.
    safe_eval = [r for r in evaluated if r.is_pareto_safe and r.pareto_utility_mnats is not None]
    safe_eval.sort(key=lambda r: float(r.pareto_utility_mnats or -1e9), reverse=True)
    ref_n = max(6, len(safe_eval) // 2)
    ref_records = safe_eval[:ref_n]
    ref_profiles = [r.profile for r in ref_records]
    weights = _calibrate_slot_weights(ref_profiles)

    ref_self = evaluate_population(
        "reference_top_pareto_safe_LOO",
        ref_profiles,
        ref_profiles,
        leave_one_out=True,
        slot_weights=weights,
    )

    groups: list[tuple[str, list[BlindedShardProfile]]] = [
        ("phase1_base_next6b (s32..76)", [r.profile for r in evaluated if r.regime == "phase1_base_next6b"]),
        (
            "phase2_science_pdf_swe (s77,s82..91)",
            [r.profile for r in evaluated if r.regime == "phase2_science_pdf_swe"],
        ),
        ("phase2_personal_sieve (s78..81)", [r.profile for r in evaluated if r.regime == "phase2_personal_sieve"]),
        ("dec2026_1b_anneal (s92..97)", [r.profile for r in evaluated if r.regime == "dec2026_1b_anneal"]),
        (
            "oaimath_twingold_lucid (s98..100)",
            [r.profile for r in evaluated if r.regime == "oaimath_twingold_lucid_anneal"],
        ),
        (
            "full_monty_neurips_tsinghua (s102..103)",
            [r.profile for r in evaluated if r.regime == "full_monty_neurips_tsinghua_anneal"],
        ),
        (
            "upcoming_s104_full_monty",
            [r.profile for r in prospective if r.shard == 104],
        ),
    ]

    reports: list[dict[str, Any]] = []
    for name, profs in groups:
        if not profs:
            continue
        rep = evaluate_population(name, profs, ref_profiles, slot_weights=weights)
        pct_src = round(rep.match_source_weighted / max(1e-6, ref_self.match_source_weighted), 4)
        pct_rec = round(rep.match_recipe_weighted / max(1e-6, ref_self.match_recipe_weighted), 4)
        enriched = PopulationReport(
            **{
                **rep.__dict__,
                "pct_of_ref_match_source": pct_src,
                "pct_of_ref_match_recipe": pct_rec,
            }
        )
        reports.append(enriched.to_dict())

    return {
        "reference_shards": [r.shard_name for r in ref_records],
        "slot_rarity_weights": weights,
        "reference_ceiling_loo": ref_self.to_dict(),
        "populations": reports,
    }
