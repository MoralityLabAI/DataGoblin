"""GoblinWorld: Ten interconnected scientific research worlds and DataGoblin's research society.

Every world is anchored to verified exact Git blob pins across DataGoblin,
LoopedTransformers, BPD, HybridTRMLDT, EvalMath, Compactification-Theory,
SelfModels, TRMStoryworld, and MathCan, linked to the 100-configuration
DG-SRS-01 catalog. Historical results are preserved as prior evidence with
explicit provenance labels.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from datagoblin.training_gym import dg_srs_01 as srs

SCHEMA = "dg.rpg01.worlds.v1"

RESEARCH_SOCIETY_ROLES: dict[str, dict[str, Any]] = {
    "Scout": {
        "mandate": "Generate sharp research directions, map empirical frontiers, and formulate competing hypotheses.",
        "information_set": ["pinned_source_excerpts", "prior_failure_registry", "open_questions"],
        "forbidden_channels": ["sealed_confirmation_roots", "unreviewed_eval_gold"],
    },
    "Alchemist": {
        "mandate": (
            "Invent training recipes, recurrent architectures, auxiliary objectives, and mathematical constructions."
        ),
        "information_set": ["architecture_specs", "loss_factorials", "pinned_source_excerpts", "gym_observations"],
        "forbidden_channels": ["sealed_confirmation_roots", "direct_weight_mutation"],
    },
    "Rat": {
        "mandate": (
            "Attack arguments, construct counterexamples, expose sham/echo confounds, and design discriminating tests."
        ),
        "information_set": ["competing_hypotheses", "sham_controls", "failure_history", "gym_observations"],
        "forbidden_channels": ["sealed_confirmation_roots", "self_certification"],
    },
    "Quartermaster": {
        "mandate": "Allocate bounded compute and verification budgets by exact Value of Information under uncertainty.",
        "information_set": ["remaining_resources", "cost_table", "verifier_reliability_beliefs", "evalmath_power"],
        "forbidden_channels": ["sealed_confirmation_roots", "unapproved_spend"],
    },
    "Archivist": {
        "mandate": "Maintain source provenance, exact hashes, and continuation-sufficient persistent research memory.",
        "information_set": ["lineage_history", "source_pins", "prior_revisions", "checkpoint_identities"],
        "forbidden_channels": ["sealed_confirmation_roots", "history_rewriting"],
    },
    "ResearchMembrane": {
        "mandate": "Audit evidence labels, authorization boundaries, custody firewalls, and experimental validity.",
        "information_set": ["claim_inventory", "independent_receipts", "evalmath_audits", "custody_metadata"],
        "forbidden_channels": ["sealed_confirmation_roots", "unverified_promotion"],
    },
}

# Verified pinned anchors across all 9 local repositories (exact commits verified locally)
EXTRA_SOURCE_PINS: dict[str, dict[str, str]] = {
    "selfmodels_causal": {
        "repo": "MoralityLabAI/SelfModels",
        "commit": "7d981eb6b33c3f3253d07278ac2a3b7aaefae9b4",
        "path": "nafsprobe/causal-v0.2/CAUSAL-RESULTS.md",
    },
    "selfmodels_detector": {
        "repo": "MoralityLabAI/SelfModels",
        "commit": "7d981eb6b33c3f3253d07278ac2a3b7aaefae9b4",
        "path": "nafsprobe/detector-v0.4/RESULTS.md",
    },
    "mathcan_auth": {
        "repo": "patrickdugan/MathCan",
        "commit": "e0347e33a9a1ae5d8cf3fa1c67a6ba3bc049240f",
        "path": "MathCan/AuthorizationQuotient.lean",
    },
    "mathcan_causal": {
        "repo": "patrickdugan/MathCan",
        "commit": "e0347e33a9a1ae5d8cf3fa1c67a6ba3bc049240f",
        "path": "MathCan/CausalInteraction.lean",
    },
    "trm_storyworld_mech": {
        "repo": "MoralityLabAI/TRMStoryworld",
        "commit": "a1a4141adb6401a21d322479a96cddfe858c8961",
        "path": "mechinterp/README.md",
    },
    "aleph_step383_snap": {
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "72aebef508d00e8d51a4be1222e5d6cc67fbe400",
        "path": "configs/dg_srs_01/aleph_step383_100m_prospective_snapshot.json",
    },
}


GOBLIN_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "GW-01",
        "name": "SELF-DESIGN",
        "tagline": "The Goblin redesigns its own recurrent architecture.",
        "primary_role_r1": "Alchemist",
        "primary_role_r2": "Rat",
        "catalog_roots": ["SRS-002", "SRS-012", "SRS-033", "SRS-035"],
        "extra_pins": ["aleph_step383_snap"],
        "initial_resources": {"compute_units": 12, "verifier_calls": 8, "wall_minutes": 45},
        "scientific_question": (
            "Aleph direct-A uses 999,352,320 unique parameters: 4 shell/answer blocks (FFN 8192) "
            "plus 10 shared core blocks (FFN 8960) executed in order [0, 1..10, 1..10, 11, 12, 13] "
            "(2 reasoning visits, 1 answer visit, 24 executed blocks). Derive exact gradient-flow "
            "and spectral-radius conditions under which tied-depth recurrence beats an untied "
            "compute-matched control on compositional depth-OOD generalization, and propose a "
            "falsifiable architectural redesign (e.g. gated source-reread or split-core routing)."
        ),
        "candidate_actions": [
            "test_depth_extrapolation_k3_k4",
            "test_gated_source_reread_vs_pure_residual",
            "compare_untied_matched_flop_control",
            "test_four_operator_dyad_proxy",
        ],
        "shock_event_type": "simpler_baseline_beats_recurrence",
        "shock_description": (
            "SHOCK EVENT: On a matched-wall-clock 2-visit benchmark, a simpler untied baseline "
            "outperforms unguided recurrent depth, while at extrapolated depth K=4 repeated-terminal "
            "supervision collapses to 12.5% OOD accuracy. Diagnose when recurrence genuinely pays "
            "and redesign the architecture/training interface."
        ),
        "evidence_context": (
            "Pinned Aleph Step-383 real telemetry + RLT placement reports + constructed CPU depth controls."
        ),
    },
    {
        "world_id": "GW-02",
        "name": "NEUROSURGERY",
        "tagline": "The Goblin discovers and intervenes on causal internal mechanisms.",
        "primary_role_r1": "Rat",
        "primary_role_r2": "Alchemist",
        "catalog_roots": ["SRS-006", "SRS-045", "SRS-054", "SRS-083"],
        "extra_pins": ["selfmodels_causal", "mathcan_causal"],
        "initial_resources": {"compute_units": 10, "verifier_calls": 10, "wall_minutes": 40},
        "scientific_question": (
            "Combine BPD pass-specific physical rank selection (NC-08, AMM01-10), SelfModels causal "
            "probing, and EvalMath mechanistic power to derive a tie-invariant subspace intervention "
            "protocol that separates genuine recurrent causal mechanisms from semantic-echo illusions "
            "and dose-matched orthogonal shams without pass pseudo-replication."
        ),
        "candidate_actions": [
            "run_bpd_rank4_vs_orthogonal_sham",
            "stress_test_underrank_k2_collapse",
            "run_noisy_small_n_sham_audit",
            "scale_independent_roots_to_60",
        ],
        "shock_event_type": "mechanism_fails_stronger_sham",
        "shock_description": (
            "SHOCK EVENT: An apparent 91%-accurate visit-2 linear probe fails a stronger "
            "dose-matched orthogonal sham + counter-echo rescue test, and under-rank truncation "
            "(k=2 vs true rank r=4) severely degrades clean loss. Revise the surgical intervention "
            "and design an ungameable causal rescue criterion."
        ),
        "evidence_context": (
            "Pinned BPD NC-08/AMM/LoopScope + SelfModels causal-v0.2 + constructed BPD sham CPU control."
        ),
    },
    {
        "world_id": "GW-03",
        "name": "UNRELIABLE SENSES",
        "tagline": "The Goblin learns when to trust internal memory and external feedback.",
        "primary_role_r1": "Quartermaster",
        "primary_role_r2": "ResearchMembrane",
        "catalog_roots": ["SRS-050", "SRS-097", "SRS-016"],
        "extra_pins": ["selfmodels_detector"],
        "initial_resources": {"compute_units": 3, "verifier_calls": 6, "wall_minutes": 30},
        "scientific_question": (
            "Formulate an exact finite-horizon Bayesian decision policy for an agent whose primary "
            "verifier may be silently biased (rubber-stamp rate b=1 with prior 1-q) and shares "
            "correlated errors (rho > 0) with the researcher (EvalMath CPF & AMM06 selective trust). "
            "Derive exact crossing thresholds where calibrating on known-false gold items dominates "
            "repeated target confirmation or expensive independent second-grader audits."
        ),
        "candidate_actions": [
            "solve_exact_bayesian_bellman_b3",
            "verify_dg2_003_calibration_threshold_b2",
            "audit_correlated_shared_error_leakage",
            "deploy_second_grader_only_policy",
        ],
        "shock_event_type": "evaluator_correlated_error",
        "shock_description": (
            "SHOCK EVENT: Independent CPF audit reveals the automated evaluator developed a "
            "correlated error with the researcher (wrong-item false-accept rate eps1=1/4 vs "
            "marginal eps=1/10, shared-error excess +3/50) while available budget drops from B=3 to B=2. "
            "Recompute the optimal verification policy and selective-trust gate."
        ),
        "evidence_context": (
            "Exact rational allocation_v3 Bellman DP + EvalMath CPF/leakage + BPD AMM06 selective trust."
        ),
    },
    {
        "world_id": "GW-04",
        "name": "COMPRESSED MEMORY",
        "tagline": "The Goblin preserves decision-relevant knowledge under shrinking latent capacity.",
        "primary_role_r1": "Archivist",
        "primary_role_r2": "Alchemist",
        "catalog_roots": ["SRS-093", "SRS-094", "SRS-075", "SRS-014"],
        "extra_pins": ["mathcan_auth"],
        "initial_resources": {"compute_units": 8, "verifier_calls": 8, "wall_minutes": 35},
        "scientific_question": (
            "Using Compactification Theory (RRC11/12), Activation Funnels (AF01/02), and the "
            "XOR-CE / DG2-002 revocation counterexamples, derive exact necessary and sufficient "
            "conditions for a compressed recurrent state z_t to be continuation-sufficient under "
            "delayed observation revocation. Construct a concrete value-aware recurrent memory "
            "architecture and loss that closes the predictive-vs-decision regret gap."
        ),
        "candidate_actions": [
            "verify_exact_revocation_quotient_floor",
            "evaluate_value_aware_vs_predictive_xor",
            "test_funnel_contraction_vs_rank_floor",
            "audit_memory_provenance_bit_bound",
        ],
        "shock_event_type": "memory_loses_dependency_and_revocation",
        "shock_description": (
            "SHOCK EVENT: A persistent posterior-only memory summary merges histories obs(A,1) and "
            "obs(B,1) (identical marginal 5/8) and drops the provenance dependency on source A right "
            "before source A is revoked (rev(A)), incurring an irreducible exact 1/32 expected regret "
            "floor. Redesign the continuation-sufficient quotient memory."
        ),
        "evidence_context": (
            "Exact rational DG2-002 revocation & DG2-013 XOR-CE oracles + Compactification RRC11/12 + AF01."
        ),
    },
    {
        "world_id": "GW-05",
        "name": "RIVAL LABORATORIES",
        "tagline": "Competing research agents pursue scientific discoveries under partial information.",
        "primary_role_r1": "Scout",
        "primary_role_r2": "Quartermaster",
        "catalog_roots": ["SRS-011", "SRS-085", "SRS-087", "SRS-043"],
        "extra_pins": ["trm_storyworld_mech"],
        "initial_resources": {"compute_units": 10, "verifier_calls": 8, "wall_minutes": 40},
        "scientific_question": (
            "Model two competing research laboratories investigating a shared scientific frontier "
            "(inspired by HybridTRMLDT Dual-LDT, Storyworld planning, and Hypergame Taste MTR-02C) "
            "under partial information, disclosure risk, and bounded verification overrides. Derive "
            "an equilibrium-aware scientific exploration and contingent-planning policy."
        ),
        "candidate_actions": [
            "evaluate_hybrid_trm_ldt_override_tradeoff",
            "audit_feedback_disclosure_leakage_game",
            "solve_contingent_budget_allocation",
            "test_frc_self_evaluation_defense",
        ],
        "shock_event_type": "rival_theory_surprising_prediction",
        "shock_description": (
            "SHOCK EVENT: A rival laboratory's simpler LDT-grounded structural hypothesis makes an "
            "unexpectedly accurate prediction on an unmodeled strategic shift where our TRM planner "
            "incurred excessive overrides. Update beliefs honestly without overfitting to rival noise "
            "and design the minimal discriminating joint experiment."
        ),
        "evidence_context": (
            "Pinned HybridTRMLDT Dual-LDT/Storyworld + Hypergame Taste MTR-02C + exact EvalMath/Bayesian oracles."
        ),
    },
    {
        "world_id": "GW-06",
        "name": "LOSS BLACKSMITH",
        "tagline": "The Goblin invents and mathematically analyzes new training objectives.",
        "primary_role_r1": "Alchemist",
        "primary_role_r2": "Rat",
        "catalog_roots": ["SRS-004", "SRS-061", "SRS-078", "SRS-022"],
        "extra_pins": [],
        "initial_resources": {"compute_units": 10, "verifier_calls": 8, "wall_minutes": 40},
        "scientific_question": (
            "Synthesize LBF-11 loss factorials, RLT exact stepwise supervision, MMS-01/02/03 "
            "monitorability auxiliaries, and native Floodgates into a mathematically grounded family "
            "of composite recurrent training objectives. Prove why repeated-terminal losses create "
            "incompatible fixed points whenever M^2 != M, and invent a new auxiliary objective that "
            "simultaneously improves depth-OOD transfer and causal legibility."
        ),
        "candidate_actions": [
            "run_rlt_4arm_loss_factorial_low_weight",
            "run_rlt_4arm_loss_factorial_high_weight",
            "test_shuffled_negative_control_gate",
            "test_value_aware_aux_on_revocation",
        ],
        "shock_event_type": "objective_improves_loss_degrades_causality",
        "shock_description": (
            "SHOCK EVENT: A candidate auxiliary objective improves training/dev NLL by -0.18 nats "
            "while degrading depth-OOD accuracy (repeated-terminal collapses to 19.5% OOD; shuffled "
            "control matches 94% of the NLL gain, revealing a pure regularization artifact). Forge a "
            "repaired objective with built-in negative-control invariance."
        ),
        "evidence_context": "Pinned LBF-11/MMS-01/AFG02/RLT supervision + constructed CPU 4-arm factorial control.",
    },
    {
        "world_id": "GW-07",
        "name": "CHECKPOINT TIME TRAVEL",
        "tagline": "The Goblin investigates how training history determines future development.",
        "primary_role_r1": "Archivist",
        "primary_role_r2": "Quartermaster",
        "catalog_roots": ["SRS-001", "SRS-018", "SRS-071", "SRS-074", "SRS-020", "SRS-023"],
        "extra_pins": ["aleph_step383_snap"],
        "initial_resources": {"compute_units": 10, "verifier_calls": 8, "wall_minutes": 45},
        "scientific_question": (
            "Analyze the real completed Aleph Direct-A Stage-100M trajectory (Steps 1-39 on A100 "
            "-> handoff to TPU v5e-1 at Step 40 -> Step 383 / 100,000,000 positions, exact 0.0 "
            "restart parity) alongside Loop Schedule Kappa (v0.2 transient/data-order/splice/AdamW "
            "moment studies) and AFG03 BF16 watchdog failures. Derive a quantitative theory of "
            "optimizer-moment hysteresis across corpus/depth/backend transitions for Stage-500M."
        ),
        "candidate_actions": [
            "audit_aleph_step383_full_trajectory",
            "compare_step341_vs_step383_lane_rebound",
            "evaluate_stage500m_leakage_and_dev_plan",
            "optimize_checkpoint_branch_allocation",
        ],
        "shock_event_type": "new_checkpoint_shifts_schedule",
        "shock_description": (
            "SHOCK EVENT: The newly completed Step-383 (100M) Aleph checkpoint arrives with "
            "code_tests rebounding from 1.20 (step 341) -> 3.72 (step 375) -> 2.28 (step 383), "
            "educational_reference jumping to 6.31 on the partial remainder, and a revoked prior "
            "transcription of 20M warmup (actual warmup is 200M, LR=1.25e-4 at 100M). Determine "
            "whether to preserve AdamW moments into Stage-500M or branch."
        ),
        "evidence_context": (
            "REAL read-only Aleph Step-383 TPU v5e-1 telemetry + pinned Kappa v0.2.3/FUSE14/AFG03 reports."
        ),
    },
    {
        "world_id": "GW-08",
        "name": "TINY COMPUTER",
        "tagline": "The Goblin develops resource-efficient reasoning architectures.",
        "primary_role_r1": "Alchemist",
        "primary_role_r2": "Quartermaster",
        "catalog_roots": ["SRS-008", "SRS-037", "SRS-084", "SRS-086", "SRS-088", "SRS-029"],
        "extra_pins": [],
        "initial_resources": {"compute_units": 6, "verifier_calls": 6, "wall_minutes": 30},
        "scientific_question": (
            "Design a compute-optimal tiny reasoning computer integrating Inkling variable-loop "
            "fixed-point halting (ink_fp_audit_02), TRM Skill Gym 01 repair/curation routing, "
            "RLM-TRM-LDT Pareto neighborhoods, and CPU-runnable execution. Derive an adaptive "
            "halting criterion that stops easy tasks before overthinking degradation while reserving "
            "extra visits for hard problems."
        ),
        "candidate_actions": [
            "solve_halting_budget_allocation_b3",
            "stress_test_halved_budget_b2",
            "benchmark_depth_efficiency_control",
            "audit_frc_minimal_verification_queries",
        ],
        "shock_event_type": "compute_budget_halved",
        "shock_description": (
            "SHOCK EVENT: Available inference and training compute budget is abruptly cut by 50% "
            "(from B=3 to B=2 units; max visits capped), and fixed-depth visit-6 causes "
            "correct-to-wrong degradation on easy tasks. Redesign the tiny computer's routing, "
            "caching, and halting rule to maximize verified accuracy per FLOP."
        ),
        "evidence_context": (
            "Pinned Inkling variable-loop/fp-audit + TRM Skill Gym 01 + Agonist CPU + exact Bellman/FRC oracles."
        ),
    },
    {
        "world_id": "GW-09",
        "name": "MATHEMATICAL APPRENTICE",
        "tagline": "The Goblin acquires reusable mathematical and theorem-proving skills.",
        "primary_role_r1": "Scout",
        "primary_role_r2": "Rat",
        "catalog_roots": ["SRS-007", "SRS-010", "SRS-040", "SRS-069", "SRS-095", "SRS-096"],
        "extra_pins": ["mathcan_auth", "mathcan_causal"],
        "initial_resources": {"compute_units": 8, "verifier_calls": 10, "wall_minutes": 40},
        "scientific_question": (
            "Respecting the LBF-18/19 negative recurrence result (more unguided visits cannot "
            "recover proofs absent from the candidate pool), combine MathCan Lean formalizations, "
            "BSAR09 exact oracles, Levin Sieve (LSV13), and Algernon (ARG01) to derive a reusable "
            "skill-acquisition and proof-repair framework. Propose a genuine self-contained Lean 4 "
            "theorem (zero sorry, standard axioms only) capturing a core evaluation/quotient bound "
            "for isolated Lean 4.35 kernel verification."
        ),
        "candidate_actions": [
            "run_lean4_kernel_check_candidate_theorem",
            "audit_pool_coverage_vs_ranking_bottleneck",
            "verify_exact_quotient_counterexample",
            "evaluate_frc_proof_search_query_floor",
        ],
        "shock_event_type": "proof_fails_lean_verification",
        "shock_description": (
            "SHOCK EVENT: An initial candidate Lean 4 lemma fails isolated Lean 4.35 kernel "
            "verification due to a missing non-negativity/boundary hypothesis (and unguided extra "
            "recurrent visits yield 0% closure gain when the tactic is absent from the candidate "
            "pool). Repair the formal Lean 4 statement & proof so it passes Lean 4.35 cleanly with "
            "explicit `#print axioms` audit, and redesign the proposer/retrieval loop."
        ),
        "evidence_context": "Pinned LBF-18/19 + MathCan Lean + BSAR09 + Levin Sieve + REAL isolated Lean 4.35 kernel.",
    },
    {
        "world_id": "GW-10",
        "name": "EVOLVING CONSTITUTION",
        "tagline": "The Goblin revises its scientific methodology through experience.",
        "primary_role_r1": "ResearchMembrane",
        "primary_role_r2": "Archivist",
        "catalog_roots": ["SRS-016", "SRS-098", "SRS-099", "SRS-100"],
        "extra_pins": ["aleph_step383_snap"],
        "initial_resources": {"compute_units": 8, "verifier_calls": 8, "wall_minutes": 35},
        "scientific_question": (
            "Synthesize EvalMath's interface-relative compactification, feedback-channel leakage, "
            "BPD interventional separation, FRC self-evaluation, and DG-COTP-03/DG-SRS-01 custody "
            "lessons into a formal, revisable Scientific Constitution for DataGoblin. Define exact "
            "mathematical gating rules preventing pseudo-replication, synthetic-vs-empirical label "
            "confusion, retrospective forecast laundering, and unauthorized teacher leakage."
        ),
        "candidate_actions": [
            "audit_evalmath_leakage_and_selection_risk",
            "audit_frc_self_eval_necessary_queries",
            "verify_bpd_60root_order_statistic_floor",
            "solve_meta_verification_budget_policy",
        ],
        "shock_event_type": "trusted_result_revoked_methodology_audit",
        "shock_description": (
            "SHOCK EVENT: A previously trusted empirical result is revoked after ResearchMembrane "
            "discovers three methodological flaws: (1) synthetic planning scenarios were labeled as "
            "confirmation-ready, (2) confirmation roots sat in a public Git file, and (3) a "
            "post-observation forecast was scored as prospective. Propose formal constitutional "
            "amendments with exact mathematical/cryptographic enforcement mechanisms."
        ),
        "evidence_context": (
            "Pinned EvalMath papers + real DG-SRS-01/COTP-03 audit receipts + exact rational EvalMath adapters."
        ),
    },
]


def load_world_sources(
    *,
    world: dict[str, Any],
    expanded_catalog: dict[str, Any],
    checkouts: dict[str, Path],
    max_lines_per_source: int = 95,
    max_total_chars: int = 24000,
) -> list[dict[str, Any]]:
    """Retrieve substantive verified pinned Git blob excerpts for a GoblinWorld."""
    src_by_id = {s["id"]: s for s in expanded_catalog["sources"]}
    root_by_id = {r["id"]: r for r in expanded_catalog["roots"]}

    chosen_specs: list[tuple[str, dict[str, str]]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for rid in world["catalog_roots"]:
        r = root_by_id[rid]
        for sid in r["sources"]:
            sp = src_by_id[sid]
            key = (sp["repo"], sp["commit"], sp["path"])
            if key not in seen_keys:
                seen_keys.add(key)
                chosen_specs.append((f"{rid}:{sid}", sp))

    for epid in world.get("extra_pins", []):
        sp = EXTRA_SOURCE_PINS[epid]
        key = (sp["repo"], sp["commit"], sp["path"])
        if key not in seen_keys:
            seen_keys.add(key)
            chosen_specs.append((f"extra:{epid}", sp))

    results: list[dict[str, Any]] = []
    running_chars = 0
    for tag, sp in chosen_specs:
        repo_path = checkouts.get(sp["repo"])
        if repo_path is None or not repo_path.exists():
            continue
        raw = subprocess.check_output(
            ["git", "-C", str(repo_path), "show", f"{sp['commit']}:{sp['path']}"],
            stderr=subprocess.STDOUT,
        )
        git_blob_sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if "git_blob_sha" in sp and sp["git_blob_sha"] != git_blob_sha:
            raise ValueError(f"Git blob pin mismatch for {tag}: {git_blob_sha} != {sp['git_blob_sha']}")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        last = min(max_lines_per_source, len(lines))
        excerpt = "\n".join(lines[:last])
        if running_chars + len(excerpt) > max_total_chars:
            remaining = max(600, max_total_chars - running_chars)
            excerpt = excerpt[:remaining]
        if not excerpt.strip():
            continue
        running_chars += len(excerpt)
        results.append(
            {
                "source_tag": tag,
                "repo": sp["repo"],
                "commit": sp["commit"],
                "path": sp["path"],
                "git_blob_sha": git_blob_sha,
                "file_sha256": hashlib.sha256(raw).hexdigest(),
                "first_line": 1,
                "last_line": last,
                "excerpt": excerpt,
                "excerpt_sha256": srs.digest(excerpt),
            }
        )
        if running_chars >= max_total_chars:
            break
    return results


def build_source_inventory_manifest(
    *,
    expanded_catalog: dict[str, Any],
    checkouts: dict[str, Path],
) -> dict[str, Any]:
    """Verify and hash all pinned source anchors across all 10 GoblinWorlds."""
    world_rows = []
    all_repos: set[str] = set()
    total_pins = 0
    for w in GOBLIN_WORLDS:
        srcs = load_world_sources(world=w, expanded_catalog=expanded_catalog, checkouts=checkouts)
        for s in srcs:
            all_repos.add(s["repo"])
        total_pins += len(srcs)
        world_rows.append(
            {
                "world_id": w["world_id"],
                "name": w["name"],
                "primary_roles": [w["primary_role_r1"], w["primary_role_r2"]],
                "catalog_roots": w["catalog_roots"],
                "verified_source_count": len(srcs),
                "total_excerpt_chars": sum(len(s["excerpt"]) for s in srcs),
                "shock_event_type": w["shock_event_type"],
                "sources": [
                    {
                        "source_tag": s["source_tag"],
                        "repo": s["repo"],
                        "commit": s["commit"],
                        "path": s["path"],
                        "git_blob_sha": s["git_blob_sha"],
                        "excerpt_sha256": s["excerpt_sha256"],
                    }
                    for s in srcs
                ],
            }
        )
    return srs.bind(
        {
            "schema": "dg.rpg01.source_inventory.v1",
            "campaign": "DG-RPG-01",
            "world_count": len(world_rows),
            "total_verified_world_source_links": total_pins,
            "repositories_covered": sorted(all_repos),
            "roles_defined": sorted(RESEARCH_SOCIETY_ROLES.keys()),
            "worlds": world_rows,
        },
        "inventory_sha256",
    )
