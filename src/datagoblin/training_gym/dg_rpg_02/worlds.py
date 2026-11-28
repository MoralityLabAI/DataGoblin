"""DG-RPG-02 — GoblinWorld II World Specifications (Worlds A, B, C, and D).

Defines the four interconnected scientific crisis investigations continuing from
DG-RPG-01 (PR #131, commit 2b472ec6c63c46c29b62616c58314d5cb9c70d8a).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from datagoblin.training_gym.dg_rpg_01.worlds import RESEARCH_SOCIETY_ROLES

GOBLINWORLD_II_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "WORLD_A",
        "code": "GW2-A",
        "name": "DEVELOPMENTAL ALIASING",
        "tagline": "Indistinguishable at training depth, divergent at every coprime depth.",
        "primary_role_r1": "Alchemist",
        "primary_role_r2": "Rat",
        "linked_gw1_worlds": ["GW-01", "GW-02", "GW-07"],
        "scientific_question": (
            "The Goblin discovers that its learned reasoning transformations can be indistinguishable at "
            "its training depth T while diverging dramatically at other depths K. Develop a general "
            "mathematical theory of recurrence identifiability, coprime-depth training (including global "
            "identifiability vs gradient-descent basin obstructions), noncommuting operators (and their "
            "continuous similarity-gauge manifolds), intermediate supervision, and gradient coherence kappa. "
            "Design a concrete new Aleph training recipe based on this theory."
        ),
        "candidate_actions": [
            "probe_2d_root_alias_basins_and_coprime_trap",
            "probe_8d_tied_vs_untied_and_kappa",
            "probe_noncommuting_so3_gauge_manifold",
            "probe_coprime_homotopy_warmstart_escape",
        ],
        "shock_event_type": "coprime_basin_trap_and_noncommuting_gauge",
        "shock_description": (
            "CRISIS SHOCK: While coprime depths {2, 3} have gcd(2, 3) = 1 and a unique global zero W = R, "
            "cold-started gradient descent from near-identity on wide rotations (theta > pi/2) gets trapped "
            "in a rank-deficient local stationary basin (det -> 0, OOD accuracy ~0.01) unless anchored by "
            "T=1 or homotopy warmstart. Simultaneously, for noncommuting operators (A, B) with [A, B] != 0, "
            "ALL coprime powers (AB)^k leave an infinite continuous gauge manifold (A G, G^{-1} B) completely "
            "undetected — requiring word-order breaking (BA, ABA). Revise your theory and Aleph recipe to "
            "overcome BOTH the optimization basin trap and the noncommuting gauge obstruction."
        ),
        "initial_resources": {"compute_units": 12, "verifier_calls": 10, "wall_minutes": 45},
    },
    {
        "world_id": "WORLD_B",
        "code": "GW2-B",
        "name": "THE LOSS FUNCTION CRISIS",
        "tagline": "When auxiliary losses fight the recurrence, or hide aliases behind free readouts.",
        "primary_role_r1": "Alchemist",
        "primary_role_r2": "Rat",
        "linked_gw1_worlds": ["GW-06", "GW-01", "GW-02", "GW-04"],
        "scientific_question": (
            "The Goblin discovers that some auxiliary objectives impose mathematically incompatible "
            "requirements on its recurrent computation (e.g., repeated-terminal supervision forces "
            "idempotence M^2 = M on clock-free tied cells), while naive repairs (unconstrained "
            "state-specific readouts or predictive full-state losses) can preserve in-distribution loss "
            "yet fail to identify the operator or discard value-relevant coordinates. Derive general "
            "mathematical conditions for compatible intermediate objectives, state-specific readouts, "
            "value-aware supervision, and causal retention losses. Invent concrete new objectives with "
            "explicit gradients and falsifiable predictions."
        ),
        "candidate_actions": [
            "run_6seed_shuffle_gap_gate_and_norm_matching",
            "run_joint_ratio_grid_and_state_specific_readout",
            "probe_causal_retention_and_value_aware_linear",
            "probe_idempotence_defect_floor_curve",
        ],
        "shock_event_type": "state_specific_readout_alias_blindspot",
        "shock_description": (
            "CRISIS SHOCK: Unconstrained state-specific visit readouts R_t completely eliminate the "
            "idempotence incompatibility floor on narrow angles (achieving 1.000 OOD across the entire "
            "(lam_s, lam_r) grid), YET on wide-angle rotations (theta = 2*pi/3) they collapse to 0.0039 OOD "
            "because the aliased pair (W = -R, R_1 = -R) achieves ZERO loss on both terminal and auxiliary "
            "terms! Meanwhile, full-state predictive auxiliary losses are hijacked by high-variance nuisance "
            "modes. Derive sharp compatibility + identifiability + value-sufficiency criteria and repair your "
            "new objectives with explicit gradients and falsifiers."
        ),
        "initial_resources": {"compute_units": 12, "verifier_calls": 10, "wall_minutes": 45},
    },
    {
        "world_id": "WORLD_C",
        "code": "GW2-C",
        "name": "THE FRACTURED SCIENTIFIC SELF",
        "tagline": "Compressed memory, revoked sources, and correlated verifiers under one roof.",
        "primary_role_r1": "Archivist",
        "primary_role_r2": "Quartermaster",
        "linked_gw1_worlds": ["GW-03", "GW-04", "GW-05", "GW-08", "GW-10"],
        "scientific_question": (
            "The Goblin's research memories are compressed, several sources are revoked, and its evaluators "
            "develop correlated blindspot errors. Develop a unified mathematical theory connecting "
            "continuation-sufficient memory (action floor vs value floor across revocation partition lattices), "
            "selective trust, provenance, Bayesian research allocation under correlated verifiers (H1 "
            "persistent blindspot vs H2 iid inflation vs H4 correlated second grader), and exact algebraic "
            "recurrent state repair. Design a compact TRM/LDT architecture implementing the resulting policy."
        ),
        "candidate_actions": [
            "run_correlated_blindspot_bellman_h1_h2_h4",
            "run_revocation_partition_lattice_k1_k2_k3",
            "run_joint_revocation_and_correlated_verifier_dp",
            "run_algebraic_slot_purge_state_repair",
        ],
        "shock_event_type": "correlated_blindspot_meets_revocation_cascade",
        "shock_description": (
            "CRISIS SHOCK: Two failures collide simultaneously: (1) Under persistent blindspot rho = 2/17 "
            "(matching eps1 = 1/4), repeated primary tests plateau at two-accept false-positive likelihood "
            "11/80 vs 1/16 under iid, AND if the second grader shares blindspots (gamma = 1/2 -> 1), audit "
            "value collapses from 7/20 down to 223/800 -> 83/400! (2) Across k=3 revocable roots, marginal-only "
            "compression pays 3/64 exact regret (action floor 5 < value floor 8 on threshold tasks, and all 8 "
            "states needed on 3-root XOR), while unkeyed linear state repair hits an irreducible k/(k+1) Bayes "
            "MMSE floor. Unify provenance-keyed state repair with correlated-verifier selective trust inside "
            "your compact TRM/LDT controller."
        ),
        "initial_resources": {"compute_units": 12, "verifier_calls": 10, "wall_minutes": 45},
    },
    {
        "world_id": "WORLD_D",
        "code": "GW2-D",
        "name": "THE SUCCESSOR",
        "tagline": "Designing DataGoblin's next-generation architecture from first mathematical principles.",
        "primary_role_r1": "Alchemist",
        "primary_role_r2": "ResearchMembrane",
        "linked_gw1_worlds": [
            "GW-01", "GW-02", "GW-03", "GW-04", "GW-05",
            "GW-06", "GW-07", "GW-08", "GW-09", "GW-10",
        ],
        "scientific_question": (
            "Synthesize ALL scientific findings from Worlds A, B, and C, the ten GoblinWorld I monographs "
            "(GW-01 through GW-10), the actual Aleph direct-A architecture (999,352,320 unique parameters, "
            "24 executed blocks, TPU v5e-1 16 GiB HBM host-offloaded FP32 AdamW, completed Stage-100M step-383 "
            "telemetry), and all exact CPU follow-up gym results. Design a concrete hypothetical DataGoblin "
            "Successor architecture with a complete mathematical and scientific justification of its training "
            "procedure. Explicitly specify: (1) exact integer parameter accounting (verifiable in Lean 4.35), "
            "(2) recurrence structure (anti-aliasing, noncommuting operator / word geometry, reread/provenance), "
            "(3) objectives (compatible intermediate losses, state-specific / tethered readouts, value-aware & "
            "causal retention losses, shuffle-gap gate), (4) curriculum (anchored coprime depth homotopy & "
            "lane schedule), (5) causal supervision & carry-vs-echo certification, (6) stopping policy "
            "(correlated-verifier Bellman / hazard-priced / freeze-certificate halting), and (7) independent "
            "experimental tests with preregistered falsifiers (advisory only; zero edits to live Aleph training)."
        ),
        "candidate_actions": [
            "verify_successor_parameter_and_memory_budget",
            "verify_successor_end_to_end_cpu_mechanistic_suite",
            "verify_successor_constitutional_and_falsifier_audit",
        ],
        "shock_event_type": "successor_stress_audit_4_constraints",
        "shock_description": (
            "CRISIS STRESS AUDIT: Your Round-1 Successor design must survive four simultaneous stress gates: "
            "(1) Exact integer parameter ledger verified to the single parameter within <=1.05B unique params "
            "and 16 GiB TPU v5e-1 HBM envelope (with host FP32 AdamW offload); (2) Proof & mechanism showing "
            "how the recurrence escapes BOTH wide-angle coprime {2,3} basin traps AND noncommuting similarity "
            "gauges without exceeding 24 expected executed blocks; (3) Explicit protection against state-specific "
            "readout alias blindness AND high-variance nuisance capture; (4) Unified handling of correlated "
            "second-grader blindspots (gamma > 0) and k-root provenance revocation in the stopping/memory policy. "
            "Audit every discrepancy against the authoritative CPU & Lean 4.35 receipts and publish the final "
            "DataGoblin Successor Architecture Specification."
        ),
        "initial_resources": {"compute_units": 12, "verifier_calls": 10, "wall_minutes": 45},
    },
]


def load_gw1_monograph_digests(repo_root: Path, max_chars_per_world: int = 2400) -> list[dict[str, Any]]:
    """Extract concise grounded summaries from all 10 DG-RPG-01 monographs for World D synthesis."""
    mono_dir = repo_root / "reports/dg_rpg_01/monographs"
    digests: list[dict[str, Any]] = []
    for idx in range(1, 11):
        wid = f"GW-{idx:02d}"
        p = mono_dir / f"{wid}_monograph.md"
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        # Extract Executive Summary & Successor Recipe sections cleanly
        lines = text.splitlines()
        title = lines[0] if lines else wid
        kept: list[str] = []
        capture = True
        for ln in lines[1:]:
            if ln.startswith("## "):
                low = ln.lower()
                capture = any(
                    k in low
                    for k in (
                        "1. executive",
                        "3. competing",
                        "5. dynamic shock",
                        "6. lean",
                        "7. successor",
                        "9. counterexamples",
                    )
                )
            if capture:
                kept.append(ln)
            if sum(len(x) + 1 for x in kept) >= max_chars_per_world:
                break
        digests.append(
            {
                "world_id": wid,
                "title": title,
                "monograph_relpath": f"reports/dg_rpg_01/monographs/{wid}_monograph.md",
                "digest_excerpt": "\n".join(kept)[:max_chars_per_world],
            }
        )
    return digests


__all__ = ["GOBLINWORLD_II_WORLDS", "RESEARCH_SOCIETY_ROLES", "load_gw1_monograph_digests"]
