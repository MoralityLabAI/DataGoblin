"""Four-lane deconfounded and stage-detrended shard ledger built from shard_gain_index.json.

Fixes two gaps in the v1 index:
1. Computes Phase-I Leg-1 SWA-unmerge bounce across ALL four dev_panel_gold lanes
   (research_taste_gold, teichai_frontier_gold, open_swe_resolved, openthoughts3_gold)
   so multi-lane Pareto tradeoffs (such as openthoughts3_gold regression when math
   reasoning is dropped) are observable on every shard.
2. Fits a monotone stage-slope baseline on phase1_base_next6b to produce
   stage-detrended residual gains, exposing and neutralizing the early-training slope
   confound where earlier shards systematically show larger raw NLL drops.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LANES: tuple[str, ...] = (
    "research_taste_gold",
    "teichai_frontier_gold",
    "open_swe_resolved",
    "openthoughts3_gold",
)

# Functional curation slots (IdeaTaste Level-2 recipe schema).
TIER1_RESEARCH_PROOF_SOURCES: frozenset[str] = frozenset({
    "personal_sieve_prose",
    "personal_sieve_lean",
    "personal_sieve_code",
    "dec2026_repos_prose",
    "dec2026_repos_code",
    "dec2026_chats_codex",
    "dec2026_chats_neon",
    "dec2026_owned_lean",
    "dec2026_dg_lean03",
    "oaimath_lucid_prose",
    "oaimath_twingold_lean",
    "frontier_curated_priority",
    "frontier_lean_s101_104",
})

TIER2_SCIENCE_PDF_SOURCES: frozenset[str] = frozenset({
    "common_pile_pes2o",
    "intellect3_science",
    "finepdfs_edu",
    "open_science_reasoning_2",
    "pes2o_v3",
    "proof_pile_2_arxiv",
    "proof_pile_2_arxiv_tensor_math",
    "neurips2026_arxiv",
    "tsinghua2026_arxiv",
})

VERIFIABLE_SWE_CODE_SOURCES: frozenset[str] = frozenset({
    "open_swe_traces",
    "swe_rebench",
    "swe_smith",
    "open_code_reasoning",
    "open_code_reasoning_2",
    "commitpackft",
    "common_pile_stackv2_edu",
    "dolmino_code_meta_reasoning",
    "dolmino_program_verifiable",
    "opc_annealing_qa",
    "lucid_computing_code",
})

MATH_REASONING_SOURCES: frozenset[str] = frozenset({
    "open_math_reasoning",
    "open_r1_math",
    "finemath_4plus",
    "infiwebmath_4plus",
    "proof_pile_2_owm",
    "proof_pile_2_algstack",
})

FORMAL_LEAN_SOURCES: frozenset[str] = frozenset({
    "numinamath_lean",
    "numinamath_lean_artifacts",
    "numinamath_lean_trajs",
    "goedel_lean_proofs",
    "goedel_pset",
    "herald_proofs",
    "herald_statements",
    "internlm_lean_workbook",
    "kimina_promptset",
    "deepseek_prover_v1",
    "gh_mathlib4",
    "gh_equational",
    "gh_flt",
    "gh_pnt",
    "gh_sphere_eversion",
    "gh_alerad_alpoge_lean",
    "gh_alpoge_rh_mirror",
    "personal_sieve_lean",
    "dec2026_owned_lean",
    "dec2026_dg_lean03",
    "oaimath_twingold_lean",
    "frontier_lean_s101_104",
})

GENERAL_ANCHOR_SOURCES: frozenset[str] = frozenset({
    "wikipedia_en",
    "fineweb_edu_100bt",
    "smollm_cosmopedia",
    "stackexchange_filtered",
    "common_pile_peps",
})


def _median(vals: list[float]) -> float:
    ordered = sorted(vals)
    n = len(ordered)
    if n == 0:
        return 0.0
    return ordered[n // 2] if n % 2 == 1 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _source_entropy(sources_m: dict[str, float]) -> float:
    vals = [v for v in sources_m.values() if v > 0.0]
    total = sum(vals)
    if total <= 0.0:
        return 0.0
    return -sum((v / total) * math.log2(v / total) for v in vals)


@dataclass(frozen=True)
class BlindedShardProfile:
    """Outcome-free, shard-index-blinded composition profile visible to curation scorers."""

    profile_id: str
    regime_hint: str
    total_tokens_m: float
    lanes_m: dict[str, float]
    sources_m: dict[str, float]
    sources_by_lane_m: dict[str, float]
    # Functional slot token counts (millions)
    tier1_research_proof_m: float
    tier2_science_pdf_m: float
    verifiable_swe_code_m: float
    math_reasoning_floor_m: float
    formal_lean_m: float
    general_anchor_m: float
    # Surface / diagnostic statistics
    personal_total_m: float
    personal_prose_m: float
    personal_lean_m: float
    science_pdf_m: float
    source_count: int
    active_source_count: int
    source_entropy_bits: float

    def slot_vector(self) -> dict[str, float]:
        return {
            "tier1_research_proof_m": self.tier1_research_proof_m,
            "tier2_science_pdf_m": self.tier2_science_pdf_m,
            "verifiable_swe_code_m": self.verifiable_swe_code_m,
            "math_reasoning_floor_m": self.math_reasoning_floor_m,
            "formal_lean_m": self.formal_lean_m,
            "general_anchor_m": self.general_anchor_m,
        }


@dataclass(frozen=True)
class ShardRecord:
    """Full record joining blinded composition with deconfounded 4-lane outcomes (if executed)."""

    shard: int
    shard_name: str
    regime: str
    signal_type: str | None
    worker: str | None
    profile: BlindedShardProfile
    # Deconfounded single-shard NLL gains in mnats (positive = NLL improved / dropped)
    gain_rt_mnats: float | None = None
    gain_tc_mnats: float | None = None
    gain_rttc_mnats: float | None = None
    gain_swe_mnats: float | None = None
    gain_ot3_mnats: float | None = None
    gain_overall_mnats: float | None = None
    # Stage-detrended residual gains (subtracting Phase-I power-law stage trend)
    stage_expected_rttc_mnats: float | None = None
    resid_rttc_mnats: float | None = None
    # Multi-lane Pareto safety utility: rttc minus downside penalty when any lane drops < -15 mnats
    pareto_utility_mnats: float | None = None
    resid_pareto_utility_mnats: float | None = None
    min_lane_gain_mnats: float | None = None
    is_pareto_safe: bool | None = None

    @property
    def is_evaluated(self) -> bool:
        return self.gain_rttc_mnats is not None


@dataclass(frozen=True)
class ShardLedger:
    """Immutable ledger of evaluated (s32..82) and sealed prospective (s83..101) shards."""

    source_path: str
    source_sha256: str
    dev_panel_gold_sha256: str
    phase1_bounce_mnats: dict[str, dict[str, float]]
    stage_trend_params: dict[str, Any]
    evaluated: tuple[ShardRecord, ...]
    prospective: tuple[ShardRecord, ...]

    def by_shard(self) -> dict[int, ShardRecord]:
        return {r.shard: r for r in (*self.evaluated, *self.prospective)}

    def mature_evaluated(self, min_shard: int = 54, max_shard: int | None = None) -> tuple[ShardRecord, ...]:
        return tuple(
            r
            for r in self.evaluated
            if r.shard >= min_shard and (max_shard is None or r.shard <= max_shard)
        )

    def constant_lr_evaluated(self, min_shard: int = 32, max_shard: int = 91) -> tuple[ShardRecord, ...]:
        return tuple(r for r in self.evaluated if min_shard <= r.shard <= max_shard)

    def all_source_names(self) -> tuple[str, ...]:
        names = {
            src
            for r in (*self.evaluated, *self.prospective)
            for src in r.profile.sources_m
        }
        return tuple(sorted(names))


def _build_profile(snum: int, comp: dict[str, Any]) -> BlindedShardProfile:
    sources_m = {str(k): float(v) for k, v in comp.get("sources_M", {}).items() if float(v) > 0.0}
    lanes_m = {str(k): float(v) for k, v in comp.get("lanes_M", {}).items() if float(v) > 0.0}
    sources_by_lane_m = {
        str(k): float(v) for k, v in comp.get("sources_by_lane_M", {}).items() if float(v) > 0.0
    }
    total_m = float(comp.get("total_positions", 0)) / 1e6
    if total_m <= 0.0:
        total_m = sum(sources_m.values())

    def _sum_group(group: frozenset[str]) -> float:
        return round(sum(v for k, v in sources_m.items() if k in group), 3)

    personal_prose_m = round(
        sources_m.get("personal_sieve_prose", 0.0)
        + sources_m.get("dec2026_repos_prose", 0.0)
        + sources_m.get("dec2026_chats_codex", 0.0)
        + sources_m.get("dec2026_chats_neon", 0.0)
        + sources_m.get("oaimath_lucid_prose", 0.0)
        + sources_m.get("frontier_curated_priority", 0.0),
        3,
    )
    personal_lean_m = round(
        sources_m.get("personal_sieve_lean", 0.0)
        + sources_m.get("dec2026_owned_lean", 0.0)
        + sources_m.get("dec2026_dg_lean03", 0.0)
        + sources_m.get("oaimath_twingold_lean", 0.0)
        + sources_m.get("frontier_lean_s101_104", 0.0),
        3,
    )
    # Deterministic blinded profile id (does not leak shard index in plaintext)
    digest = hashlib.sha256(
        json.dumps({"s": sorted(sources_m.items()), "l": sorted(lanes_m.items())}, sort_keys=True).encode()
    ).hexdigest()[:12]
    return BlindedShardProfile(
        profile_id=f"cand_{digest}",
        regime_hint=str(comp.get("regime", "unknown")),
        total_tokens_m=round(total_m, 3),
        lanes_m=lanes_m,
        sources_m=sources_m,
        sources_by_lane_m=sources_by_lane_m,
        tier1_research_proof_m=_sum_group(TIER1_RESEARCH_PROOF_SOURCES),
        tier2_science_pdf_m=_sum_group(TIER2_SCIENCE_PDF_SOURCES),
        verifiable_swe_code_m=_sum_group(VERIFIABLE_SWE_CODE_SOURCES),
        math_reasoning_floor_m=_sum_group(MATH_REASONING_SOURCES),
        formal_lean_m=_sum_group(FORMAL_LEAN_SOURCES),
        general_anchor_m=_sum_group(GENERAL_ANCHOR_SOURCES),
        personal_total_m=round(float(comp.get("personal_total_M", 0.0)), 3),
        personal_prose_m=personal_prose_m,
        personal_lean_m=personal_lean_m,
        science_pdf_m=round(float(comp.get("science_pdf_M", 0.0)), 3),
        source_count=len(sources_m),
        active_source_count=sum(1 for v in sources_m.values() if v >= 0.5),
        source_entropy_bits=round(_source_entropy(sources_m), 4),
    )


def _compute_pareto_utility(
    rt: float, tc: float, swe: float, ot3: float, floor_mnats: float = -15.0, penalty_weight: float = 0.5
) -> tuple[float, float, bool]:
    rttc = 0.5 * (rt + tc)
    min_lane = min(rt, tc, swe, ot3)
    # Penalize any lane falling below the -15 mnats anti-regression floor.
    deficit = sum(max(0.0, floor_mnats - val) for val in (rt, tc, swe, ot3))
    utility = round(rttc - penalty_weight * deficit, 2)
    is_safe = bool(rttc > 0.0 and min_lane >= floor_mnats)
    return utility, round(min_lane, 2), is_safe


def load_shard_ledger(index_path: Path) -> ShardLedger:
    """Load shard_gain_index.json and construct the deconfounded 4-lane ShardLedger."""
    raw_bytes = index_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))

    raw_comps = data.get("all_shard_compositions_s32_s104") or data["all_shard_compositions_s32_s101"]
    comps: dict[int, dict[str, Any]] = {int(k): v for k, v in raw_comps.items()}
    direct_map: dict[int, dict[str, Any]] = {
        int(r["shard"]): r for r in data["all_direct_single_shard"]
    }
    leg1_rows: list[dict[str, Any]] = list(data["all_leg1_anchor_normalized"])
    leg1_map: dict[int, dict[str, Any]] = {int(r["shard"]): r for r in leg1_rows}

    # 1. Compute 4-lane Phase-I median Leg-1 unmerge bounce per worker class (TPU vs GPU).
    bounce_raw: dict[str, dict[str, float]] = {}
    bounce_mnats: dict[str, dict[str, float]] = {}
    for wcls in ("TPU", "GPU"):
        sub = [
            r
            for r in leg1_rows
            if r["worker_class"] == wcls and r["regime"] == "phase1_base_next6b"
        ]
        bounce_raw[wcls] = {
            lane: _median([float(r[f"raw_delta_{lane}"]) for r in sub])
            for lane in ("rt", "tc", "swe", "ot3", "overall")
        }
        bounce_mnats[wcls] = {
            lane: round(val * 1000.0, 2) for lane, val in bounce_raw[wcls].items()
        }
        bounce_mnats[wcls]["n"] = float(len(sub))

    # 2. Gather raw deconfounded 4-lane outcomes for evaluated shards (LR-scaled bounce for anneal).
    prelim: list[dict[str, Any]] = []
    for snum in sorted(comps):
        comp = comps[snum]
        if snum in direct_map:
            r = direct_map[snum]
            prelim.append({
                "shard": snum,
                "regime": str(r["regime"]),
                "signal_type": str(r["transition_kind"]),
                "worker": str(r["worker"]),
                "rt": float(r["gain_rt_mnats"]),
                "tc": float(r["gain_tc_mnats"]),
                "rttc": float(r["gain_rttc_mnats"]),
                "swe": round(-1000.0 * float(r["delta_swe"]), 2),
                "ot3": round(-1000.0 * float(r["delta_ot3"]), 2),
                "overall": float(r["gain_overall_mnats"]),
            })
        elif snum in leg1_map:
            r = leg1_map[snum]
            b = bounce_raw[str(r["worker_class"])]
            lr_scale = float(r.get("end_lr", 2.5e-4)) / 2.5e-4
            div = float(r.get("n_leg_shards", 1))
            rt = round(-(float(r["raw_delta_rt"]) - lr_scale * b["rt"]) * 1000.0 / div, 2)
            tc = round(-(float(r["raw_delta_tc"]) - lr_scale * b["tc"]) * 1000.0 / div, 2)
            swe = round(-(float(r["raw_delta_swe"]) - lr_scale * b["swe"]) * 1000.0 / div, 2)
            ot3 = round(-(float(r["raw_delta_ot3"]) - lr_scale * b["ot3"]) * 1000.0 / div, 2)
            overall = round(-(float(r["raw_delta_overall"]) - lr_scale * b["overall"]) * 1000.0 / div, 2)
            prelim.append({
                "shard": snum,
                "regime": str(r["regime"]),
                "signal_type": f"leg1_excess_{r['worker_class']}",
                "worker": str(r["worker"]),
                "rt": rt,
                "tc": tc,
                "rttc": round(0.5 * (rt + tc), 2),
                "swe": swe,
                "ot3": ot3,
                "overall": overall,
            })

    # 3. Fit power-law stage trend g_base(s) = intercept + slope / (s - 29) on phase1_base_next6b
    #    (excluding shard_32 corpus-shift shock) to separate corpus quality from early-training slope.
    p1_rows = [r for r in prelim if r["regime"] == "phase1_base_next6b" and r["shard"] >= 33]
    x_inv = np.array([1.0 / (float(r["shard"]) - 29.0) for r in p1_rows], dtype=np.float64)
    y_rttc = np.array([float(r["rttc"]) for r in p1_rows], dtype=np.float64)
    design = np.column_stack([np.ones_like(x_inv), x_inv])
    beta, _, _, _ = np.linalg.lstsq(design, y_rttc, rcond=None)
    stage_intercept = float(beta[0])
    stage_inv_slope = float(beta[1])

    def _stage_expected(snum: int) -> float:
        return round(stage_intercept + stage_inv_slope / max(1.0, float(snum) - 29.0), 2)

    prelim_by_shard = {int(r["shard"]): r for r in prelim}
    evaluated: list[ShardRecord] = []
    prospective: list[ShardRecord] = []

    for snum in sorted(comps):
        comp = comps[snum]
        profile = _build_profile(snum, comp)
        expected = _stage_expected(snum)
        if snum in prelim_by_shard:
            r = prelim_by_shard[snum]
            pareto_u, min_lane, is_safe = _compute_pareto_utility(
                r["rt"], r["tc"], r["swe"], r["ot3"]
            )
            evaluated.append(
                ShardRecord(
                    shard=snum,
                    shard_name=f"shard_{snum:02d}",
                    regime=str(r["regime"]),
                    signal_type=str(r["signal_type"]),
                    worker=str(r["worker"]),
                    profile=profile,
                    gain_rt_mnats=r["rt"],
                    gain_tc_mnats=r["tc"],
                    gain_rttc_mnats=r["rttc"],
                    gain_swe_mnats=r["swe"],
                    gain_ot3_mnats=r["ot3"],
                    gain_overall_mnats=r["overall"],
                    stage_expected_rttc_mnats=expected,
                    resid_rttc_mnats=round(r["rttc"] - expected, 2),
                    pareto_utility_mnats=pareto_u,
                    resid_pareto_utility_mnats=round(pareto_u - expected, 2),
                    min_lane_gain_mnats=min_lane,
                    is_pareto_safe=is_safe,
                )
            )
        elif snum >= 83:
            prospective.append(
                ShardRecord(
                    shard=snum,
                    shard_name=f"shard_{snum:02d}",
                    regime=str(comp["regime"]),
                    signal_type=None,
                    worker=None,
                    profile=profile,
                    stage_expected_rttc_mnats=expected,
                )
            )

    return ShardLedger(
        source_path=str(index_path.name),
        source_sha256=source_sha256,
        dev_panel_gold_sha256=str(data["dev_panel_gold_index_sha256"]),
        phase1_bounce_mnats=bounce_mnats,
        stage_trend_params={
            "model": "rttc_base(s) = intercept + inv_slope / (s - 29)",
            "fit_regime": "phase1_base_next6b (s33..s76)",
            "intercept_mnats": round(stage_intercept, 4),
            "inv_slope_mnats": round(stage_inv_slope, 4),
        },
        evaluated=tuple(evaluated),
        prospective=tuple(prospective),
    )
