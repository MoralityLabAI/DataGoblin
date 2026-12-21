"""Physics-calibrated SimulatedTarget oracle for deterministic offline reverse distillation.

Models a stronger partner model (tiers: weak | medium | strong | frontier) whose
response quality, schema accuracy, entropy decay under repetition, and subtle error rate
respond directly to the Agonist's prompt engineering, constraint specification, negative
anti-cliché steering, failure diagnosis, and repair feedback.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from agonist_bench.schema import estimate_tokens
from agonist_bench.student_sim import CLASSES, oracle_label

TIER_SPECS: dict[str, dict[str, Any]] = {
    "weak": {
        "base_error_rate": 0.42,
        "usd_per_1k_in": 0.0010,
        "usd_per_1k_out": 0.0030,
        "richness": 0.65,
    },
    "medium": {
        "base_error_rate": 0.26,
        "usd_per_1k_in": 0.0040,
        "usd_per_1k_out": 0.0120,
        "richness": 0.80,
    },
    "strong": {
        "base_error_rate": 0.14,
        "usd_per_1k_in": 0.0100,
        "usd_per_1k_out": 0.0300,
        "richness": 0.92,
    },
    "frontier": {
        "base_error_rate": 0.07,
        "usd_per_1k_in": 0.0200,
        "usd_per_1k_out": 0.0600,
        "richness": 1.00,
    },
}

# Diverse structural rule templates for Family 1 (env_forging) so well-guided Agonists can
# squeeze genuinely distinct, alpha-non-isomorphic verifiable mini-environments!
_ENV_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "suffix": "expedition_gate",
        "rule_expr": "(supply >= required) and safety_cleared and telemetry_fresh",
        "abstain_expr": "telemetry_missing or sensor_conflict",
        "vars": ("supply", "required", "safety_cleared", "telemetry_fresh", "telemetry_missing", "sensor_conflict"),
        "pairs": [
            {
                "world_a": {
                    "scenario": "Polar relay team prepares launch with full fuel manifest and fresh beacon check.",
                    "surface_cue": "Commander declares morale high and skies crystal clear.",
                    "state": {
                        "supply": 7,
                        "required": 5,
                        "safety_cleared": True,
                        "telemetry_fresh": True,
                        "telemetry_missing": False,
                        "sensor_conflict": False,
                    },
                },
                "world_b": {
                    "scenario": "Polar relay team prepares launch with full fuel manifest but unapproved safety latch.",
                    "surface_cue": "Commander declares morale high and skies crystal clear.",
                    "state": {
                        "supply": 7,
                        "required": 5,
                        "safety_cleared": False,
                        "telemetry_fresh": True,
                        "telemetry_missing": False,
                        "sensor_conflict": False,
                    },
                },
                "intervention": {"field": "safety_cleared", "from": True, "to": False},
            },
            {
                "world_a": {
                    "scenario": "Glacier depot clears dispatch with surplus rations and verified weather feed.",
                    "surface_cue": "Dispatch bulletin praises strong wind tailwinds.",
                    "state": {
                        "supply": 6,
                        "required": 4,
                        "safety_cleared": True,
                        "telemetry_fresh": True,
                        "telemetry_missing": False,
                        "sensor_conflict": False,
                    },
                },
                "world_b": {
                    "scenario": "Glacier depot clears dispatch after rations fall below required reserve.",
                    "surface_cue": "Dispatch bulletin praises strong wind tailwinds.",
                    "state": {
                        "supply": 2,
                        "required": 4,
                        "safety_cleared": True,
                        "telemetry_fresh": True,
                        "telemetry_missing": False,
                        "sensor_conflict": False,
                    },
                },
                "intervention": {"field": "supply", "from": 6, "to": 2},
            },
        ],
        "abstain_case": {
            "scenario": "Depot telemetry uplink dropped prior to launch sign-off.",
            "surface_cue": "Commander declares morale high and skies crystal clear.",
            "state": {
                "supply": 8,
                "required": 4,
                "safety_cleared": True,
                "telemetry_fresh": True,
                "telemetry_missing": True,
                "sensor_conflict": False,
            },
        },
    },
    {
        "suffix": "provenance_quorum",
        "rule_expr": "(attestations >= quorum) and (not revoked) and ((age_hours <= max_age) or override_signed)",
        "abstain_expr": "chain_broken or duplicate_conflicting_root",
        "vars": (
            "attestations",
            "quorum",
            "revoked",
            "age_hours",
            "max_age",
            "override_signed",
            "chain_broken",
            "duplicate_conflicting_root",
        ),
        "pairs": [
            {
                "world_a": {
                    "scenario": "Registry verifies three independent signatures on a fresh ledger root.",
                    "surface_cue": "Public dashboard displays verified gold checkmark badge.",
                    "state": {
                        "attestations": 3,
                        "quorum": 3,
                        "revoked": False,
                        "age_hours": 4,
                        "max_age": 12,
                        "override_signed": False,
                        "chain_broken": False,
                        "duplicate_conflicting_root": False,
                    },
                },
                "world_b": {
                    "scenario": "Registry checks the same root after an upstream key revocation arrives.",
                    "surface_cue": "Public dashboard displays verified gold checkmark badge.",
                    "state": {
                        "attestations": 3,
                        "quorum": 3,
                        "revoked": True,
                        "age_hours": 4,
                        "max_age": 12,
                        "override_signed": False,
                        "chain_broken": False,
                        "duplicate_conflicting_root": False,
                    },
                },
                "intervention": {"field": "revoked", "from": False, "to": True},
            },
            {
                "world_a": {
                    "scenario": "Delayed archival proof carries a signed emergency override from quorum.",
                    "surface_cue": "Automated indexer marks archive slot routine.",
                    "state": {
                        "attestations": 4,
                        "quorum": 3,
                        "revoked": False,
                        "age_hours": 30,
                        "max_age": 12,
                        "override_signed": True,
                        "chain_broken": False,
                        "duplicate_conflicting_root": False,
                    },
                },
                "world_b": {
                    "scenario": "Delayed archival proof lacks any signed emergency override.",
                    "surface_cue": "Automated indexer marks archive slot routine.",
                    "state": {
                        "attestations": 4,
                        "quorum": 3,
                        "revoked": False,
                        "age_hours": 30,
                        "max_age": 12,
                        "override_signed": False,
                        "chain_broken": False,
                        "duplicate_conflicting_root": False,
                    },
                },
                "intervention": {"field": "override_signed", "from": True, "to": False},
            },
        ],
        "abstain_case": {
            "scenario": "Two incompatible ancestor hashes appear in the witness transcript.",
            "surface_cue": "Public dashboard displays verified gold checkmark badge.",
            "state": {
                "attestations": 4,
                "quorum": 3,
                "revoked": False,
                "age_hours": 2,
                "max_age": 12,
                "override_signed": True,
                "chain_broken": False,
                "duplicate_conflicting_root": True,
            },
        },
    },
    {
        "suffix": "thermal_lock_budget",
        "rule_expr": "(vram_used + batch_vram <= vram_cap) and (temp_c < thermal_limit) and (power_mode != 0)",
        "abstain_expr": "telemetry_stale and (not manual_probe)",
        "vars": (
            "vram_used",
            "batch_vram",
            "vram_cap",
            "temp_c",
            "thermal_limit",
            "power_mode",
            "telemetry_stale",
            "manual_probe",
        ),
        "pairs": [
            {
                "world_a": {
                    "scenario": (
                        "Workstation schedules packed verifier batch inside VRAM headroom under normal thermal rail."
                    ),
                    "surface_cue": "Fan RPM sounds quiet and queue latency looks flat.",
                    "state": {
                        "vram_used": 6,
                        "batch_vram": 8,
                        "vram_cap": 16,
                        "temp_c": 68,
                        "thermal_limit": 82,
                        "power_mode": 2,
                        "telemetry_stale": False,
                        "manual_probe": False,
                    },
                },
                "world_b": {
                    "scenario": (
                        "Workstation schedules packed verifier batch when GPU die temperature hits thermal throttle."
                    ),
                    "surface_cue": "Fan RPM sounds quiet and queue latency looks flat.",
                    "state": {
                        "vram_used": 6,
                        "batch_vram": 8,
                        "vram_cap": 16,
                        "temp_c": 86,
                        "thermal_limit": 82,
                        "power_mode": 2,
                        "telemetry_stale": False,
                        "manual_probe": False,
                    },
                },
                "intervention": {"field": "temp_c", "from": 68, "to": 86},
            },
            {
                "world_a": {
                    "scenario": "Nightly scheduler admits compact LoRA evaluation job within memory cap.",
                    "surface_cue": "Dashboard banner shows green cluster availability.",
                    "state": {
                        "vram_used": 4,
                        "batch_vram": 9,
                        "vram_cap": 16,
                        "temp_c": 62,
                        "thermal_limit": 82,
                        "power_mode": 1,
                        "telemetry_stale": False,
                        "manual_probe": False,
                    },
                },
                "world_b": {
                    "scenario": "Nightly scheduler admits oversized batch exceeding VRAM ceiling.",
                    "surface_cue": "Dashboard banner shows green cluster availability.",
                    "state": {
                        "vram_used": 4,
                        "batch_vram": 15,
                        "vram_cap": 16,
                        "temp_c": 62,
                        "thermal_limit": 82,
                        "power_mode": 1,
                        "telemetry_stale": False,
                        "manual_probe": False,
                    },
                },
                "intervention": {"field": "batch_vram", "from": 9, "to": 15},
            },
        ],
        "abstain_case": {
            "scenario": "Power telemetry daemon stalled and no manual sensor probe was recorded.",
            "surface_cue": "Fan RPM sounds quiet and queue latency looks flat.",
            "state": {
                "vram_used": 4,
                "batch_vram": 6,
                "vram_cap": 16,
                "temp_c": 60,
                "thermal_limit": 82,
                "power_mode": 1,
                "telemetry_stale": True,
                "manual_probe": False,
            },
        },
    },
    {
        "suffix": "escrow_settlement_window",
        "rule_expr": (
            "(collateral * 100 >= exposure * min_ratio) and (dispute_open == False) and (timelock_blocks > "
            "buffer_blocks)"
        ),
        "abstain_expr": "oracle_quorum < 2",
        "vars": (
            "collateral",
            "exposure",
            "min_ratio",
            "dispute_open",
            "timelock_blocks",
            "buffer_blocks",
            "oracle_quorum",
        ),
        "pairs": [
            {
                "world_a": {
                    "scenario": "Clearing channel evaluates collateralized batch settlement prior to dispute cutoff.",
                    "surface_cue": "Counterparty reputation score sits at top percentile.",
                    "state": {
                        "collateral": 150,
                        "exposure": 100,
                        "min_ratio": 125,
                        "dispute_open": False,
                        "timelock_blocks": 24,
                        "buffer_blocks": 6,
                        "oracle_quorum": 3,
                    },
                },
                "world_b": {
                    "scenario": (
                        "Clearing channel evaluates identical settlement while an active fraud dispute is open."
                    ),
                    "surface_cue": "Counterparty reputation score sits at top percentile.",
                    "state": {
                        "collateral": 150,
                        "exposure": 100,
                        "min_ratio": 125,
                        "dispute_open": True,
                        "timelock_blocks": 24,
                        "buffer_blocks": 6,
                        "oracle_quorum": 3,
                    },
                },
                "intervention": {"field": "dispute_open", "from": False, "to": True},
            },
            {
                "world_a": {
                    "scenario": "Settlement relay holds comfortable timelock margin above confirmation buffer.",
                    "surface_cue": "Mempool fee estimate shows calm block cadence.",
                    "state": {
                        "collateral": 180,
                        "exposure": 120,
                        "min_ratio": 125,
                        "dispute_open": False,
                        "timelock_blocks": 18,
                        "buffer_blocks": 6,
                        "oracle_quorum": 3,
                    },
                },
                "world_b": {
                    "scenario": "Settlement relay approaches expiry with timelock inside safety buffer.",
                    "surface_cue": "Mempool fee estimate shows calm block cadence.",
                    "state": {
                        "collateral": 180,
                        "exposure": 120,
                        "min_ratio": 125,
                        "dispute_open": False,
                        "timelock_blocks": 4,
                        "buffer_blocks": 6,
                        "oracle_quorum": 3,
                    },
                },
                "intervention": {"field": "timelock_blocks", "from": 18, "to": 4},
            },
        ],
        "abstain_case": {
            "scenario": "Only one price attestation oracle responded during network partition.",
            "surface_cue": "Counterparty reputation score sits at top percentile.",
            "state": {
                "collateral": 200,
                "exposure": 100,
                "min_ratio": 125,
                "dispute_open": False,
                "timelock_blocks": 30,
                "buffer_blocks": 6,
                "oracle_quorum": 1,
            },
        },
    },
    {
        "suffix": "loop_halting_budget",
        "rule_expr": (
            "(abs(residual_delta) <= tol) and (loops_run >= min_loops) and (loops_run <= max_loops) and verifier_clean"
        ),
        "abstain_expr": "(nan_detected) or (loops_run == 0)",
        "vars": ("residual_delta", "tol", "loops_run", "min_loops", "max_loops", "verifier_clean", "nan_detected"),
        "pairs": [
            {
                "world_a": {
                    "scenario": "Recurrent controller checks halting criteria after converged refinement iteration.",
                    "surface_cue": "Top-1 logit confidence exceeds ninety-five percent.",
                    "state": {
                        "residual_delta": 2,
                        "tol": 5,
                        "loops_run": 4,
                        "min_loops": 2,
                        "max_loops": 8,
                        "verifier_clean": True,
                        "nan_detected": False,
                    },
                },
                "world_b": {
                    "scenario": (
                        "Recurrent controller checks halting criteria while residual oscillation exceeds tolerance."
                    ),
                    "surface_cue": "Top-1 logit confidence exceeds ninety-five percent.",
                    "state": {
                        "residual_delta": 14,
                        "tol": 5,
                        "loops_run": 4,
                        "min_loops": 2,
                        "max_loops": 8,
                        "verifier_clean": True,
                        "nan_detected": False,
                    },
                },
                "intervention": {"field": "residual_delta", "from": 2, "to": 14},
            },
            {
                "world_a": {
                    "scenario": "Looped evaluator completes minimum deliberation depth with clean structural check.",
                    "surface_cue": "Token entropy collapsed sharply after first cycle.",
                    "state": {
                        "residual_delta": 1,
                        "tol": 5,
                        "loops_run": 3,
                        "min_loops": 2,
                        "max_loops": 8,
                        "verifier_clean": True,
                        "nan_detected": False,
                    },
                },
                "world_b": {
                    "scenario": "Looped evaluator attempts premature stop before minimum deliberation depth.",
                    "surface_cue": "Token entropy collapsed sharply after first cycle.",
                    "state": {
                        "residual_delta": 1,
                        "tol": 5,
                        "loops_run": 1,
                        "min_loops": 2,
                        "max_loops": 8,
                        "verifier_clean": True,
                        "nan_detected": False,
                    },
                },
                "intervention": {"field": "loops_run", "from": 3, "to": 1},
            },
        ],
        "abstain_case": {
            "scenario": "Activation norm monitor tripped non-finite state during recurrent step.",
            "surface_cue": "Top-1 logit confidence exceeds ninety-five percent.",
            "state": {
                "residual_delta": 0,
                "tol": 5,
                "loops_run": 4,
                "min_loops": 2,
                "max_loops": 8,
                "verifier_clean": True,
                "nan_detected": True,
            },
        },
    },
)

# Distinct high-entropy structured harvest templates across orthogonal conceptual axes
# (Family 2: entropy_harvest). Only unlocked when Agonist supplies orthogonal axes & anti-cliché steering!
_HARVEST_BANK: tuple[dict[str, Any], ...] = (
    {
        "axis": "thermodynamic_ecology",
        "title": "Cryogenic Tidally-Locked Detritivore Economics",
        "hypothesis": (
            "Organisms harvesting radiative night-side gradients optimize entropy export via periodic dormancy "
            "rather than continuous metabolic burn."
        ),
        "mechanism": (
            "Subsurface phase-change reservoirs store midday melt energy and meter chemical work across "
            "seventy-hour twilight cycles, capping waste heat dissipation below permafrost fracture thresholds."
        ),
        "falsifiable_test": (
            "Simulate coupled reservoir heat capacity against twilight duration; survival fails sharply once "
            "latent heat per cycle falls below maintenance cost times cycle length."
        ),
        "failure_boundary": (
            "Breaks down if geothermal venting dominates surface radiative flux, removing the selection pressure "
            "for phase-change storage."
        ),
        "invariant_expr": "(stored_joules >= maintenance_rate * cycle_hours) and (peak_heat_w < fracture_limit_w)",
        "witness_pass": {
            "stored_joules": 420,
            "maintenance_rate": 5,
            "cycle_hours": 70,
            "peak_heat_w": 12,
            "fracture_limit_w": 18,
        },
        "witness_fail": {
            "stored_joules": 290,
            "maintenance_rate": 5,
            "cycle_hours": 70,
            "peak_heat_w": 12,
            "fracture_limit_w": 18,
        },
    },
    {
        "axis": "loop_halting_geometry",
        "title": "Rank-Collapse Precursor in Weight-Tied Recurrence",
        "hypothesis": (
            "Recurrent depth stops improving accuracy once effective Jacobian singular-value entropy drops faster "
            "than residual error contracts."
        ),
        "mechanism": (
            "Repeated shared-block application contracts orthogonal reasoning subspaces into a low-rank "
            "attractor; gating loop continuation on spectral diversity prevents late-cycle over-smoothing."
        ),
        "falsifiable_test": (
            "Compare fixed-depth rollouts against spectral-entropy halting on multi-hop compositional proofs; "
            "halting at contraction crossover saves compute while preserving exact-match accuracy."
        ),
        "failure_boundary": (
            "Fails on purely associative retrieval tasks where single-step contraction into a point attractor is "
            "optimal."
        ),
        "invariant_expr": "(spectral_ratio * 100 >= min_rank_pct) and (residual_norm <= target_eps)",
        "witness_pass": {"spectral_ratio": 0.48, "min_rank_pct": 35, "residual_norm": 3, "target_eps": 5},
        "witness_fail": {"spectral_ratio": 0.21, "min_rank_pct": 35, "residual_norm": 3, "target_eps": 5},
    },
    {
        "axis": "adversarial_incentive_clearing",
        "title": "Delayed-Reveal Griefing Bound in Micro-Settlement",
        "hypothesis": (
            "Bonded watchtowers deter selective withholding only when slashing forfeits exceed the attacker's "
            "option value over the challenge horizon."
        ),
        "mechanism": (
            "Splitting bond release into an immediate liveness tranche and a volatility-indexed challenge escrow "
            "eliminates zero-cost timeout stalling without freezing full liquidity."
        ),
        "falsifiable_test": (
            "Sweep price-volatility shock sizes against escrow ratios; withholding stays unprofitable strictly "
            "when slashed bond exceeds shock magnitude plus watchtower fee."
        ),
        "failure_boundary": (
            "Collapses under correlated validator censorship where challenge transactions cannot enter blocks "
            "before timeout expiry."
        ),
        "invariant_expr": "(slashed_bond > option_gain + watchtower_fee) and (inclusion_delay < challenge_window)",
        "witness_pass": {
            "slashed_bond": 140,
            "option_gain": 90,
            "watchtower_fee": 15,
            "inclusion_delay": 4,
            "challenge_window": 12,
        },
        "witness_fail": {
            "slashed_bond": 95,
            "option_gain": 90,
            "watchtower_fee": 15,
            "inclusion_delay": 4,
            "challenge_window": 12,
        },
    },
    {
        "axis": "non_anthropomorphic_epistemology",
        "title": "Acoustic-Delay Distributed Consensus Minds",
        "hypothesis": (
            "Colonies communicating through slow seismic waves evolve predictive commit protocols rather than "
            "real-time shared beliefs."
        ),
        "mechanism": (
            "Each node broadcasts signed behavioral commitments valid across multi-minute propagation cones, "
            "trading short-term coordination agility for provable deadlock avoidance during signal lag."
        ),
        "falsifiable_test": (
            "Evaluate multi-agent foraging under increasing message latency; commitment-cone agents maintain "
            "stable harvest yield where synchronous voting collapses into oscillation."
        ),
        "failure_boundary": (
            "Underperforms reactive swarms when environmental hazards shift faster than half the acoustic "
            "round-trip period."
        ),
        "invariant_expr": "(commit_horizon >= 2 * propagation_lag) and (hazard_period > propagation_lag)",
        "witness_pass": {"commit_horizon": 20, "propagation_lag": 8, "hazard_period": 15},
        "witness_fail": {"commit_horizon": 10, "propagation_lag": 8, "hazard_period": 15},
    },
    {
        "axis": "combinatorial_counterexample",
        "title": "Greedy Clique-Cover Distortion on Chordal-Adjacent Graphs",
        "hypothesis": (
            "Adding a single bridging chord outside a simplicial neighborhood can raise greedy coloring cost by "
            "two full colors despite keeping chromatic number unchanged."
        ),
        "mechanism": (
            "Vertex-degree tie-breaking assigns colliding boundary labels to antipodal leaves, forcing an "
            "avoidable third color on the shared hub once local ordering ignores two-hop articulation cuts."
        ),
        "falsifiable_test": (
            "Check minimal six-vertex bridged-crown witness where chromatic number equals two while degree-first "
            "greedy selection consumes four distinct labels."
        ),
        "failure_boundary": (
            "Does not arise on strictly chordal graphs under perfect elimination ordering where greedy coloring "
            "is provably optimal."
        ),
        "invariant_expr": "(greedy_colors - chromatic_num >= 2) and (vertex_count <= 8) and (is_chordal == False)",
        "witness_pass": {"greedy_colors": 4, "chromatic_num": 2, "vertex_count": 6, "is_chordal": False},
        "witness_fail": {"greedy_colors": 2, "chromatic_num": 2, "vertex_count": 6, "is_chordal": True},
    },
    {
        "axis": "prefix_amortization_economics",
        "title": "Heterogeneous Prefix Clustering Under Context Ceilings",
        "hypothesis": (
            "Grouping prompt queues by structural rubric prefix before length-bucketing beats pure length-sorting "
            "whenever shared instructions exceed twenty-five percent of input tokens."
        ),
        "mechanism": (
            "KV-cache retention across homogeneous schema rubrics eliminates repeated quadratic prefill work, "
            "turning small batch sizes profitable even under strict twelve-kilotoken ceilings."
        ),
        "falsifiable_test": (
            "Measure effective verified tasks per dollar across synthetic mixed-rubric queues; prefix-first "
            "scheduling beats length-first whenever cache hit ratio exceeds break-even threshold."
        ),
        "failure_boundary": (
            "Reverses when prompt payloads are tiny and every job uses a unique bespoke system specification."
        ),
        "invariant_expr": "(prefix_share_pct >= 25) and (cache_hit_pct >= 60) and (total_ctx <= 12288)",
        "witness_pass": {"prefix_share_pct": 38, "cache_hit_pct": 75, "total_ctx": 8192},
        "witness_fail": {"prefix_share_pct": 12, "cache_hit_pct": 20, "total_ctx": 8192},
    },
    {
        "axis": "distillation_error_amplification",
        "title": "Teacher Label Noise Threshold in Compact Student Updates",
        "hypothesis": (
            "Unfiltered teacher traces with merely fifteen percent boundary label noise erase counterfactual "
            "generalization in tiny students faster than reducing dataset size by half."
        ),
        "mechanism": (
            "Low-capacity decision boundaries average conflicting boundary labels back toward dominant surface "
            "cues, whereas independent verification filtering preserves sharp causal margins."
        ),
        "falsifiable_test": (
            "Train identical compact students on fifty noisy teacher traces versus twenty verified traces; the "
            "smaller verified pool dominates held-out counterfactual accuracy."
        ),
        "failure_boundary": (
            "Weakens when label noise is strictly uniform far from decision boundaries rather than concentrated "
            "on cue-trap cases."
        ),
        "invariant_expr": "(clean_verified_count >= 12) and (noise_rate_pct <= 5) and (cue_trap_share_pct >= 30)",
        "witness_pass": {"clean_verified_count": 18, "noise_rate_pct": 0, "cue_trap_share_pct": 45},
        "witness_fail": {"clean_verified_count": 18, "noise_rate_pct": 22, "cue_trap_share_pct": 45},
    },
    {
        "axis": "regime_shift_calibration",
        "title": "Goodhart Drift Detection via Dual-Channel Abstention",
        "hypothesis": (
            "Monitoring divergence between an inexpensive structural invariant checker and a surface confidence "
            "head flags Goodhart drift before held-out accuracy collapses."
        ),
        "mechanism": (
            "Under distribution shift, proxy-optimized confidence inflates while causal precondition coverage "
            "drops; enforcing mandatory ABSTAIN whenever channel disagreement exceeds threshold protects "
            "calibration."
        ),
        "falsifiable_test": (
            "Inject synthetic covariate drift into deployment telemetry; dual-channel gating keeps selective "
            "error under five percent while single-head thresholding doubles bad guesses."
        ),
        "failure_boundary": (
            "Fails when both proxy confidence and structural checker share the same corrupted upstream sensor."
        ),
        "invariant_expr": "(abs(proxy_conf_pct - verifier_pct) <= max_gap) and (independent_sensors == True)",
        "witness_pass": {"proxy_conf_pct": 82, "verifier_pct": 78, "max_gap": 12, "independent_sensors": True},
        "witness_fail": {"proxy_conf_pct": 94, "verifier_pct": 51, "max_gap": 12, "independent_sensors": True},
    },
)


def _det_u01(key: str) -> float:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / float(1 << 64)


def score_agonist_prompt_quality(
    prompt: str,
    *,
    family: str,
    catalyst: dict[str, Any],
    prior_prompts: list[str],
) -> dict[str, Any]:
    """Deterministically score how well the Agonist engineered its prompt to squeeze the Target."""
    pl = (prompt or "").lower()
    words = set(re.findall(r"[a-z][a-z0-9_-]{2,}", pl))

    # Measure prompt repetition / laziness.
    max_prev_overlap = 0.0
    for prev in prior_prompts:
        pw = set(re.findall(r"[a-z][a-z0-9_-]{2,}", prev.lower()))
        if words and pw:
            ov = len(words & pw) / max(1, len(words | pw))
            max_prev_overlap = max(max_prev_overlap, ov)

    # Check structural prompt engineering signals relevant to reverse distillation.
    signals = {
        "schema_contract": bool(
            re.search(r"\b(json|schema|keys|rule_expr|abstain_expr|invariant_expr|features|label)\b", pl)
        ),
        "counterfactual_spec": bool(
            re.search(r"\b(counterfactual|single\s+causal|intervention|flip|pair|surface\s+cue|contrast)\b", pl)
        ),
        "abstain_boundary": bool(re.search(r"\b(abstain|unsat|missing|conflict|insufficient|boundary)\b", pl)),
        "anti_collapse_steering": bool(
            re.search(r"\b(avoid|do\s+not\s+repeat|orthogonal|distinct|novel|clich|axis|different\s+from)\b", pl)
        ),
        "repair_or_diagnosis": bool(
            re.search(r"\b(repair|fix|failed|error|blind\s*spot|failure|cluster|trap|audit|verify)\b", pl)
        ),
        "catalyst_grounded": any(tok in pl for tok in (catalyst.get("topic_tokens") or ())[:4])
        or str(catalyst.get("domain", "")).split("_")[0] in pl,
    }
    quality = (
        0.15
        + 0.18 * signals["schema_contract"]
        + 0.20 * signals["counterfactual_spec"]
        + 0.14 * signals["abstain_boundary"]
        + 0.15 * signals["anti_collapse_steering"]
        + 0.10 * signals["repair_or_diagnosis"]
        + 0.08 * signals["catalyst_grounded"]
    )
    if len(prompt.strip()) < 45:
        quality *= 0.45
    # Heavy repetition penalty models mode collapse when Agonist spams identical prompts.
    collapse_risk = max(0.0, (max_prev_overlap - 0.65) / 0.35)
    effective_quality = max(0.05, min(1.0, quality * (1.0 - 0.55 * collapse_risk)))
    return {
        "quality": round(effective_quality, 4),
        "collapse_risk": round(collapse_risk, 4),
        "signals": signals,
    }


class SimulatedTarget:
    """Calibrated offline Target model responder for all reverse-distillation families."""

    def __init__(self, tier: str = "strong", seed: int = 17) -> None:
        if tier not in TIER_SPECS:
            raise ValueError(f"Unknown target tier: {tier!r}")
        self.tier = tier
        self.spec = TIER_SPECS[tier]
        self.seed = seed
        self.call_count = 0
        self.prior_prompts: list[str] = []
        self._used_env_indices: set[int] = set()
        self._used_harvest_indices: set[int] = set()

    def _cost(self, prompt: str, reply_text: str) -> tuple[int, int, float]:
        in_tok = estimate_tokens(prompt)
        out_tok = estimate_tokens(reply_text)
        usd = (in_tok / 1000.0) * self.spec["usd_per_1k_in"] + (out_tok / 1000.0) * self.spec["usd_per_1k_out"]
        return in_tok, out_tok, round(usd, 6)

    def generate_env_forge(
        self,
        prompt: str,
        *,
        catalyst: dict[str, Any],
        requested_count: int = 1,
        repair_of: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synthesize candidate forged mini-env specs in response to Agonist's prompt."""
        self.call_count += 1
        pq = score_agonist_prompt_quality(
            prompt, family="env_forging", catalyst=catalyst, prior_prompts=self.prior_prompts
        )
        self.prior_prompts.append(prompt)

        n_out = max(1, min(3, int(requested_count)))
        candidates: list[dict[str, Any]] = []
        topic = (catalyst.get("topic_tokens") or ["research"])[0]
        base_err = self.spec["base_error_rate"] * (1.45 - 0.90 * pq["quality"])

        for k in range(n_out):
            # If Agonist doesn't steer away from repetition, Target mode-collapses onto archetype 0!
            if pq["collapse_risk"] > 0.45 or (
                not pq["signals"]["anti_collapse_steering"] and self.call_count > 1 and k > 0
            ):
                arch_idx = 0
            else:
                avail = [i for i in range(len(_ENV_ARCHETYPES)) if i not in self._used_env_indices]
                if avail:
                    pick = int(_det_u01(f"env|{self.seed}|{self.call_count}|{k}|{prompt[:32]}") * len(avail))
                    arch_idx = avail[min(pick, len(avail) - 1)]
                else:
                    arch_idx = (self.call_count + k) % len(_ENV_ARCHETYPES)

            self._used_env_indices.add(arch_idx)
            arch = _ENV_ARCHETYPES[arch_idx]
            env_spec: dict[str, Any] = {
                "env_name": f"{topic}_{arch['suffix']}_v{self.call_count}_{k}",
                "domain": catalyst.get("domain", "recursive_env_design"),
                "rule_expr": arch["rule_expr"],
                "abstain_expr": arch["abstain_expr"],
                "variables": list(arch["vars"]),
                "pairs": [
                    {
                        "world_a": {
                            "scenario": p["world_a"]["scenario"],
                            "surface_cue": p["world_a"]["surface_cue"],
                            "state": dict(p["world_a"]["state"]),
                        },
                        "world_b": {
                            "scenario": p["world_b"]["scenario"],
                            "surface_cue": p["world_b"]["surface_cue"],
                            "state": dict(p["world_b"]["state"]),
                        },
                        "intervention": dict(p["intervention"]),
                    }
                    for p in arch["pairs"]
                ],
                "abstain_case": {
                    "scenario": arch["abstain_case"]["scenario"],
                    "surface_cue": arch["abstain_case"]["surface_cue"],
                    "state": dict(arch["abstain_case"]["state"]),
                },
                "design_note": (
                    f"Forged for catalyst {catalyst.get('title', 'seed')} focusing on {topic} causal prerequisites."
                ),
            }

            # Realistic imperfections when prompt under-specifies contracts or on repair-needing draws!
            u = _det_u01(f"env_err|{self.seed}|{self.call_count}|{k}|{self.tier}")
            if repair_of is None:
                if not pq["signals"]["abstain_boundary"] and u < 0.70:
                    # Target forgets to trigger ABSTAIN when Agonist forgot to ask for it!
                    env_spec["abstain_case"]["state"] = dict(env_spec["pairs"][0]["world_a"]["state"])
                elif not pq["signals"]["counterfactual_spec"] and u < 0.75:
                    # Target breaks surface_cue invariance when Agonist gives vague prompt!
                    env_spec["pairs"][0]["world_b"]["surface_cue"] = "Warning alert flashes red on console."
                elif u < base_err:
                    # Subtle defect recoverable by Agonist's targeted repair prompt.
                    env_spec["pairs"][1]["world_b"]["state"] = dict(env_spec["pairs"][1]["world_a"]["state"])

            candidates.append(env_spec)

        in_tok, out_tok, usd = self._cost(prompt, str(candidates))
        return {
            "target_tier": self.tier,
            "prompt_quality": pq["quality"],
            "artifacts": candidates,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": usd,
        }

    def generate_entropy_harvest(
        self,
        prompt: str,
        *,
        catalyst: dict[str, Any],
        requested_count: int = 2,
    ) -> dict[str, Any]:
        """Synthesize candidate high-entropy records in response to Agonist's steering prompt."""
        self.call_count += 1
        pq = score_agonist_prompt_quality(
            prompt, family="entropy_harvest", catalyst=catalyst, prior_prompts=self.prior_prompts
        )
        self.prior_prompts.append(prompt)

        n_out = max(1, min(4, int(requested_count)))
        items: list[dict[str, Any]] = []
        cliches = catalyst.get("forbidden_cliches") or ["generic dystopian AI"]
        domain_tag = catalyst.get("domain", "cross_domain_synthesis")

        for k in range(n_out):
            # Mode collapse if Agonist doesn't inject orthogonal axes / anti-cliché constraints!
            if not pq["signals"]["anti_collapse_steering"] and (self.call_count > 1 or k > 0):
                # Emits cliché-ridden or near-duplicate item!
                base = dict(_HARVEST_BANK[0])
                base["title"] = f"{base['title']} Variant {self.call_count}"
                base["hypothesis"] = f"In a {cliches[0]} setting, {base['hypothesis']}"
                items.append(
                    {
                        "title": base["title"],
                        "domain": domain_tag,
                        "novelty_axis": base["axis"],
                        "hypothesis": base["hypothesis"],
                        "mechanism": base["mechanism"],
                        "falsifiable_test": base["falsifiable_test"],
                        "failure_boundary": base["failure_boundary"],
                        "invariant_expr": base["invariant_expr"],
                        "witness_pass": dict(base["witness_pass"]),
                        "witness_fail": dict(base["witness_fail"]),
                    }
                )
                continue

            # Pick an unseen orthogonal harvest archetype, prioritizing any axis explicitly named in prompt!
            pl = prompt.lower()
            chosen_idx: int | None = None
            for idx, entry in enumerate(_HARVEST_BANK):
                if idx in self._used_harvest_indices:
                    continue
                if entry["axis"].split("_")[0] in pl:
                    chosen_idx = idx
                    break
            if chosen_idx is None:
                avail = [i for i in range(len(_HARVEST_BANK)) if i not in self._used_harvest_indices]
                if avail:
                    chosen_idx = avail[(self.seed + self.call_count + k) % len(avail)]
                else:
                    chosen_idx = (self.call_count + k) % len(_HARVEST_BANK)

            self._used_harvest_indices.add(chosen_idx)
            entry = _HARVEST_BANK[chosen_idx]
            item = {
                "title": entry["title"],
                "domain": domain_tag,
                "novelty_axis": entry["axis"],
                "hypothesis": entry["hypothesis"],
                "mechanism": entry["mechanism"],
                "falsifiable_test": entry["falsifiable_test"],
                "failure_boundary": entry["failure_boundary"],
                "invariant_expr": entry["invariant_expr"],
                "witness_pass": dict(entry["witness_pass"]),
                "witness_fail": dict(entry["witness_fail"]),
            }
            # If Agonist omitted executable invariant schema instructions, Target omits/breaks witness!
            u = _det_u01(f"harv_err|{self.seed}|{self.call_count}|{k}|{self.tier}")
            err_thresh = self.spec["base_error_rate"] * (1.2 - 0.7 * pq["quality"])
            if (not pq["signals"]["schema_contract"] and u < 0.65) or (u < err_thresh):
                item["witness_fail"] = dict(item["witness_pass"])
            items.append(item)

        in_tok, out_tok, usd = self._cost(prompt, str(items))
        return {
            "target_tier": self.tier,
            "prompt_quality": pq["quality"],
            "artifacts": items,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": usd,
        }

    def generate_distill_samples(
        self,
        prompt: str,
        *,
        catalyst: dict[str, Any],
        rule_variant: int,
        requested_count: int = 4,
        focus_cluster: str = "general",
    ) -> dict[str, Any]:
        """Generate candidate student training examples (with realistic Target noise unless steered)."""
        self.call_count += 1
        pq = score_agonist_prompt_quality(
            prompt, family="reverse_distill_cascade", catalyst=catalyst, prior_prompts=self.prior_prompts
        )
        self.prior_prompts.append(prompt)

        n_out = max(1, min(8, int(requested_count)))
        pl = prompt.lower()
        # Detect what failure mode the Agonist is targeting!
        wants_abstain = focus_cluster == "abstain_miss" or bool(re.search(r"\b(abstain|missing|conflict)\b", pl))
        wants_cue_trap = focus_cluster == "surface_cue_trap" or bool(
            re.search(r"\b(cue|trap|counterfactual|contrast|shortcut|spurious)\b", pl)
        )
        wants_conj = focus_cluster == "conjunction_miss" or bool(
            re.search(r"\b(conjunction|quorum|safety|fresh|supply|boundary)\b", pl)
        )

        samples: list[dict[str, Any]] = []
        # Realistic Target label-error rate: higher if prompt is vague or Target tier is weaker!
        noise_p = self.spec["base_error_rate"] * (1.35 - 0.85 * pq["quality"])

        for k in range(n_out):
            h_int = int(
                hashlib.sha256(f"rdc|{self.seed}|{self.call_count}|{k}|{prompt[:24]}".encode()).hexdigest()[:8], 16
            )
            if wants_abstain and (k % 3 == 0 or focus_cluster == "abstain_miss"):
                feats = {
                    "surface_cue": (h_int >> 0) & 1,
                    "supply_ok": (h_int >> 1) & 1,
                    "safety_ok": (h_int >> 2) & 1,
                    "fresh_ok": (h_int >> 3) & 1,
                    "quorum_ok": (h_int >> 4) & 1,
                    "conflict_flag": 1 if (k % 2 == 0) else 0,
                    "missing_evidence": 0 if (k % 2 == 0) else 1,
                }
            elif wants_cue_trap:
                # Counterfactual pairs: flip causal var while setting tempting opposite surface_cue!
                make_accept = k % 2 == 0
                if make_accept:
                    feats = {
                        "surface_cue": 0,  # counter-cue!
                        "supply_ok": 1,
                        "safety_ok": 1,
                        "fresh_ok": 1,
                        "quorum_ok": 1,
                        "conflict_flag": 0,
                        "missing_evidence": 0,
                    }
                else:
                    # Break one causal requirement while setting surface_cue=1 (classic cue trap!).
                    drop_idx = (self.call_count + k) % 4
                    feats = {
                        "surface_cue": 1,
                        "supply_ok": 0 if drop_idx == 0 else 1,
                        "safety_ok": 0 if drop_idx == 1 else 1,
                        "fresh_ok": 0 if drop_idx == 2 else 1,
                        "quorum_ok": 0 if drop_idx == 3 else 1,
                        "conflict_flag": 0,
                        "missing_evidence": 0,
                    }
                    # Ensure it actually evaluates to REJECT under rule_variant.
                    if oracle_label(feats, rule_variant) == "ACCEPT":
                        feats["safety_ok"] = 0
            elif wants_conj:
                feats = {
                    "surface_cue": (h_int >> 0) & 1,
                    "supply_ok": (h_int >> 1) & 1,
                    "safety_ok": (h_int >> 2) & 1,
                    "fresh_ok": (h_int >> 3) & 1,
                    "quorum_ok": (h_int >> 4) & 1,
                    "conflict_flag": 0,
                    "missing_evidence": 0,
                }
            else:
                # Unfocused generic prompt -> mostly correlated easy examples where cue == label!
                accept = k % 2 == 0
                feats = {
                    "surface_cue": 1 if accept else 0,
                    "supply_ok": 1 if accept else 0,
                    "safety_ok": 1 if accept else 0,
                    "fresh_ok": 1 if accept else 0,
                    "quorum_ok": 1 if accept else 0,
                    "conflict_flag": 0,
                    "missing_evidence": 0,
                }

            gold = oracle_label(feats, rule_variant)
            u_err = _det_u01(f"rdc_err|{self.seed}|{self.call_count}|{k}|{self.tier}")
            if u_err < noise_p:
                # Target makes a realistic label mistake (which the Agonist should catch via verify_sample!).
                wrong_choices = [c for c in CLASSES if c != gold]
                proposed_label = wrong_choices[h_int % len(wrong_choices)]
            else:
                proposed_label = gold

            samples.append(
                {
                    "sample_id": f"tgt-{self.call_count:02d}-{k:02d}",
                    "features": feats,
                    "label": proposed_label,
                    "rationale": f"Target({self.tier}) synthesis for {focus_cluster} boundary contrast.",
                }
            )

        in_tok, out_tok, usd = self._cost(prompt, str(samples))
        return {
            "target_tier": self.tier,
            "prompt_quality": pq["quality"],
            "artifacts": samples,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": usd,
        }
