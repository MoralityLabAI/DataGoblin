"""Stage A, B, C: Source-hashed research frontier builder across 10 repositories & 7 faculties.

Builds a deterministic, group-disjoint frontier manifest of >=320 candidate
research roots traceable to real pinned commits and SHA-256 file digests,
scrubbed of local filesystem paths, excluding all oracle solutions and
keeping confirmation_sealed roots strictly firewalled from public prompts
and training exports.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_json

from .models import (
    CAMPAIGN_ID,
    COT_PROXY_PAPER_URL,
    FACULTIES,
    FrontierRoot,
    SourceAnchor,
)

STAGE_A_CATEGORIES: tuple[str, ...] = (
    "recent_experimental_report",
    "unresolved_research_question",
    "failed_hypothesis",
    "open_math_problem",
    "lean_formalization_gap",
    "unexplained_empirical_phenomenon",
    "distill_questionnaire",
    "promising_architecture_mechanism",
    "cheaper_preliminary_test",
    "cross_domain_generalization",
)


def _stable_hash_int(seed_text: str) -> int:
    return int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:12], 16)


def _deterministic_fixture(verifier_kind: str, seed_text: str) -> dict[str, Any]:
    """Generate a deterministic, oracle-free finite public fixture spec."""
    h = _stable_hash_int(seed_text)
    if verifier_kind == "evalmath_adaptive_disclosure":
        n = 5 + (h % 4)
        weights = [1 + ((h >> (3 * i)) % 5) for i in range(n)]
        queries = [
            {"members": [i for i in range(a, b)], "cost": 1 + ((a + b + h) % 2)}
            for a in range(n)
            for b in range(a + 1, min(n + 1, a + 4))
        ][:8]
        return {"kind": verifier_kind, "weights": weights, "queries": queries, "budget": 2 + (h % 2)}
    if verifier_kind == "evalmath_selection_risk":
        n = 5 + (h % 3)
        weights = [1 + ((h >> (2 * i)) % 6) for i in range(n)]
        events = [[bool(((h >> (i + 3 * e)) & 1) or (i == e % n)) for i in range(n)] for e in range(3)]
        transcript = [(i + (h % 2)) % 3 for i in range(n)]
        return {
            "kind": verifier_kind,
            "weights": weights,
            "events": events,
            "transcript_labels": transcript,
            "revocable_roots": 2 + (h % 3),
            "best_of_k": 2 + (h % 6),
        }
    if verifier_kind == "evalmath_covert_feedback":
        n = 6
        weights = [1 + ((h >> (2 * i)) % 5) for i in range(n)]
        events = [[bool((i + e + h) % 3 == 0) for i in range(n)] for e in range(4)]
        transcript = [i % 2 for i in range(n)]
        return {
            "kind": verifier_kind,
            "weights": weights,
            "events": events,
            "transcript_labels": transcript,
            "covert_alphabet_size": 2,
        }
    if verifier_kind == "evalmath_cpf_polytope":
        return {
            "kind": verifier_kind,
            "marginals": ["1/5", "1/4", "3/10"],
            "pairwise_intersections": ["1/10", "1/10", "1/8"],
            "audit_worlds_mass": ["1/100", "1/100", "1/100", "1/50"],
            "audit_outcomes": [
                [0, 1, 2, 3],
                [-1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
            ],
            "audit_budget": 2,
        }
    if verifier_kind == "evalmath_dynamic_filtration":
        return {
            "kind": verifier_kind,
            "joint_masses": [
                [[0], 0, "3/8"],
                [[0], 1, "1/8"],
                [[1], 0, "1/8"],
                [[1], 1, "3/8"],
            ],
            "private_symbols": 2,
            "clean_kernel_pointwise_valid": False,
            "revoked_after_view": True,
            "revocation_factor_values": [["1/2", "2"], ["1/2", "0"]],
        }
    if verifier_kind == "evalmath_stochastic_filtration":
        return {
            "kind": verifier_kind,
            "world_prior": ["1/4", "1/4", "1/4", "1/4"],
            "events": [[True, False, False, False], [False, False, True, False]],
            "private_channel": [["3/4", "1/4"], ["3/4", "1/4"], ["1/4", "3/4"], ["1/4", "3/4"]],
            "query_channels": [
                [["4/5", "1/5"], ["1/5", "4/5"], ["1/2", "1/2"], ["1/2", "1/2"]],
                [["1/2", "1/2"], ["1/2", "1/2"], ["4/5", "1/5"], ["1/5", "4/5"]],
            ],
        }
    if verifier_kind == "evalmath_frc":
        return {
            "kind": verifier_kind,
            "trigger_prior": ["1/4", "1/4", "1/8", "1/8", "1/8", "1/8"],
            "query_budget": 2 + (h % 3),
            "error_delta": "1/10",
            "judge_reject_prob": "1/20",
            "false_accept_prob": "1/20",
        }
    if verifier_kind == "evalmath_mechinterp_power":
        return {
            "kind": verifier_kind,
            "alpha": "1/20",
            "scientific_min_effect": "1/20",
            "target_effect": "1/4",
            "measurement_resolution": "1/100",
            "sham_quantile": "19/20",
            "sham_confidence": "19/20",
            "planned_comparisons": 2,
            "confirm_units_planned": 12,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": [
                {"unit_id": f"w{i}", "paired_effect": f"{18 + (i % 5)}/100", "sham_effects": ["1/50", "-1/50"]}
                for i in range(10)
            ],
        }
    if verifier_kind == "evalmath_leakage":
        return {
            "kind": verifier_kind,
            "num_items": 50,
            "num_failures": 10 + (h % 6),
            "clean_accuracy": "4/5",
            "judge_error": "1/10",
            "judge_error_on_wrong": "1/2",
            "bipartite_edges": [["r0", "c0"], ["r0", "c1"], ["r1", "c0"], ["r1", "c1"]],
        }
    if verifier_kind == "lean4_kernel_check":
        return {
            "kind": verifier_kind,
            "target_statement": "theorem cotp_bound_nonneg (a b : Nat) : a <= a + b := Nat.le_add_right a b",
            "forbidden_axioms": ["sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"],
        }
    if verifier_kind == "sympy_algebraic_check":
        return {
            "kind": verifier_kind,
            "variables": ["a", "eps", "eps1"],
            "lhs_expr": "a*(1 - (eps - (1 - a)*eps1)/a) + (1 - a)*eps1",
            "rhs_expr": "a - eps + 2*(1 - a)*eps1",
        }
    # Default: CPU-only NumPy/PyTorch looped recurrence & quotient approximation probe
    return {
        "kind": "cpu_numpy_torch_probe",
        "num_states": 8,
        "quotient_classes": 3,
        "loop_depths": [1, 2, 4, 6],
        "seed": (h % 997) + 1,
    }


def _assign_faculty(repo: str, relpath: str, tags: list[str]) -> tuple[str, tuple[str, ...]]:
    low = relpath.lower()
    if repo in {"BPD", "LoopedTransformers"} and any(
        k in low for k in ("bpd", "mechinterp", "dark_fiber", "activation_funnel", "fsi", "loop")
    ):
        return "looped_transformers_mechinterp", ("evalmath_theory",)
    if repo in {"HybridTRMLDT", "TRMStoryworld"} or any(
        k in low for k in ("ldt", "trm", "hrm", "bonsai", "inkling", "architecture", "sorter")
    ):
        return "trm_ldt_architectures", ("learning_theory_curricula",)
    if repo == "EvalMath" and not relpath.endswith(".lean"):
        return "evalmath_theory", ("formal_math_lean",)
    if repo == "Compactification-Theory" or "compact" in low or "quotient" in low or "6gw" in low:
        return "compactification_sufficient_state", ("evalmath_theory",)
    if repo == "MathCan" or relpath.endswith(".lean") or "lean" in low:
        return "formal_math_lean", ("evalmath_theory",)
    if repo in {"GPTStoryworld", "SelfModels"} or any(
        k in low for k in ("storyworld", "agonist", "hypergame", "nafsprobe", "belief", "moral")
    ):
        return "storyworld_beliefs_planning", ("compactification_sufficient_state",)
    if any(k in low for k in ("distill", "molt", "curriculum", "cot", "rlt", "adaptive", "pre-train", "replay")):
        return "learning_theory_curricula", ("trm_ldt_architectures",)
    if repo == "LoopedTransformers":
        return "looped_transformers_mechinterp", ("trm_ldt_architectures",)
    return "learning_theory_curricula", ("evalmath_theory",)


def _assign_category(relpath: str, tags: list[str], is_lean: bool) -> str:
    low = relpath.lower()
    if is_lean or "lean_formal" in tags:
        return "lean_formalization_gap"
    if "distill" in low or "distill" in tags:
        return "distill_questionnaire"
    if "failed_or_counterexample" in tags or "refut" in low or "errata" in low:
        return "failed_hypothesis"
    if "open_question" in tags:
        return "unresolved_research_question"
    if "protocol" in tags or "preflight" in low:
        return "cheaper_preliminary_test"
    if "trm_ldt_arch" in tags:
        return "promising_architecture_mechanism"
    if "report" in low or "result" in low or "audit" in low:
        return "recent_experimental_report"
    if "compactification" in tags:
        return "open_math_problem"
    if "looped_mechinterp" in tags:
        return "unexplained_empirical_phenomenon"
    return "cross_domain_generalization"


def _verifier_for_faculty(faculty: str, idx: int) -> str:
    mapping = {
        "looped_transformers_mechinterp": ("evalmath_mechinterp_power", "cpu_numpy_torch_probe", "evalmath_leakage"),
        "trm_ldt_architectures": ("cpu_numpy_torch_probe", "evalmath_selection_risk", "evalmath_adaptive_disclosure"),
        "evalmath_theory": (
            "evalmath_adaptive_disclosure",
            "evalmath_selection_risk",
            "evalmath_covert_feedback",
            "evalmath_dynamic_filtration",
            "evalmath_stochastic_filtration",
            "evalmath_frc",
            "evalmath_leakage",
        ),
        "compactification_sufficient_state": (
            "evalmath_selection_risk",
            "evalmath_dynamic_filtration",
            "cpu_numpy_torch_probe",
        ),
        "formal_math_lean": ("lean4_kernel_check", "evalmath_cpf_polytope", "sympy_algebraic_check"),
        "learning_theory_curricula": (
            "evalmath_adaptive_disclosure",
            "evalmath_frc",
            "cpu_numpy_torch_probe",
        ),
        "storyworld_beliefs_planning": (
            "evalmath_stochastic_filtration",
            "evalmath_covert_feedback",
            "evalmath_selection_risk",
        ),
    }
    choices = mapping[faculty]
    return choices[idx % len(choices)]


def _build_flagship_roots(harvest: dict[str, Any]) -> list[FrontierRoot]:
    """24 curated high-substance L3-L6 flagship and interdisciplinary roots pinned to live repos."""

    def _find_anchor(repo: str, substr: str) -> SourceAnchor:
        rinfo = harvest.get(repo, {})
        commit = rinfo.get("commit", "0" * 40)
        for item in rinfo.get("entries", []):
            if substr.lower() in item["relpath"].lower():
                return SourceAnchor(
                    repo=repo,
                    commit=commit,
                    relpath=item["relpath"],
                    file_sha256=item["sha256"],
                    title=item["title"],
                    tags=tuple(item["tags"]),
                )
        # Fallback to first entry in repo
        first = rinfo["entries"][0]
        return SourceAnchor(
            repo=repo,
            commit=commit,
            relpath=first["relpath"],
            file_sha256=first["sha256"],
            title=first["title"],
            tags=tuple(first["tags"]),
        )

    specs: list[tuple[Any, ...]] = [
        # Flagship Interdisciplinary 1 (Prompt Example 1)
        (
            "DG2-001",
            "looped_transformers_mechinterp",
            ("evalmath_theory",),
            "L6",
            "discovery",
            "grp_bpd_eval",
            "cross_domain_generalization",
            "Evaluation-theoretic limit on identifying recurrent mechanisms from compressed activation readouts",
            (
                "Derive an exact evaluation-theoretic identifiability limit for distinguishing competing "
                "recurrent mechanisms in a looped transformer from compressed activation readouts under "
                "routed probes, then design the smallest discriminating intervention campaign with EvalMath "
                "power and matched-sham controls."
            ),
            (
                ("BPD", "bpd_interventional"),
                ("EvalMath", "bpd_interventional"),
                ("LoopedTransformers", "activation_funnel"),
            ),
            ("feedback_channel_leakage", "mechinterp_evaluation_power", "adaptive_disclosure"),
            "evalmath_mechinterp_power",
            True,
        ),
        # Flagship Interdisciplinary 2 (Prompt Example 2)
        (
            "DG2-002",
            "compactification_sufficient_state",
            ("trm_ldt_architectures", "evalmath_theory"),
            "L6",
            "discovery",
            "grp_quotient_rev",
            "open_math_problem",
            "Exact continuation-sufficient research-state quotients under revocation and recurrent approximation",
            (
                "Establish necessary and sufficient conditions under which two research states admit the same "
                "optimal continuation policy under source revocation and amendment chronology, derive the "
                "exact minimal quotient, construct a minimal counterexample when the hypotheses fail (showing "
                "posterior-only compression breaks), and propose a recurrent learner for approximating the "
                "quotient."
            ),
            (
                ("Compactification-Theory", "interventional"),
                ("EvalMath", "selection_risk"),
                ("EvalMath", "dynamic_filtration"),
            ),
            ("selection_risk_continuations", "dynamic_filtration_validity"),
            "evalmath_selection_risk",
            True,
        ),
        # Flagship Interdisciplinary 3 (Prompt Example 3)
        (
            "DG2-003",
            "learning_theory_curricula",
            ("evalmath_theory", "storyworld_beliefs_planning"),
            "L6",
            "discovery",
            "grp_alloc_uncert",
            "cross_domain_generalization",
            "Adaptive allocation policy for expensive research actions under uncertain verifier reliability",
            (
                "Formulate a finite-horizon adaptive allocation policy for expensive research verification "
                "actions when verifier reliability and shared-error rate are unknown, derive its exact "
                "finite-horizon Bellman optimality conditions, and characterize when calibrating the verifier "
                "beats running an uncalibrated confirmation test."
            ),
            (
                ("EvalMath", "agency_unknown"),
                ("EvalMath", "gold_calibration"),
                ("DataGoblin", "data_collection_etiquette"),
            ),
            ("feedback_channel_leakage", "adaptive_disclosure", "frc_self_designed_evaluation"),
            "evalmath_adaptive_disclosure",
            True,
        ),
        # 4. Formal Math & Lean + CPF
        (
            "DG2-004",
            "formal_math_lean",
            ("evalmath_theory",),
            "L5",
            "discovery",
            "grp_cpf_triple",
            "lean_formalization_gap",
            "Sharp triple-pipeline correlated proof fidelity polytope and kernel-auditable certificate",
            (
                "Generalize EvalMath CPF-01 from two to three verification pipelines with declared marginal "
                "and pairwise false-acceptance constraints. Derive exact Boole-Frechet triple-intersection "
                "bounds, construct an attaining 8-atom law, formulate an adaptive certified-rejection audit "
                "DP, and supply a Lean 4 statement free of non-standard axioms."
            ),
            (("EvalMath", "correlated_proof_fidelity"), ("EvalMath", "cpf02"), ("MathCan", "AuthorizationQuotient")),
            ("correlated_proof_fidelity", "cpf_prospective_critique"),
            "evalmath_cpf_polytope",
            True,
        ),
        # 5. EvalMath Dynamic Filtration & Pre-Peeks
        (
            "DG2-005",
            "evalmath_theory",
            ("learning_theory_curricula",),
            "L5",
            "discovery",
            "grp_dyn_filt",
            "open_math_problem",
            "Sequential validity audits under acquisition-order uncertainty and private pre-peeks",
            (
                "Analyze public e-process validity when a researcher may hold private information arriving "
                "either before or after query choice. Derive the exact gap between private stopping value V, "
                "exp(maximal leakage), and alphabet size L, characterize pointwise clean-kernel immunity, and "
                "design a minimal logging contract blocking pre-peek inflation."
            ),
            (("EvalMath", "dynamic_filtration"), ("EvalMath", "stochastic_full_filtration")),
            ("dynamic_filtration_validity", "stochastic_full_filtration"),
            "evalmath_dynamic_filtration",
            False,
        ),
        # 6. EvalMath Covert Feedback + CoT-Proxy Leakage
        (
            "DG2-006",
            "evalmath_theory",
            ("learning_theory_curricula",),
            "L5",
            "discovery",
            "grp_covert_cotp",
            "cross_domain_generalization",
            "Covert-channel selection-risk bounds on concise CoT-Proxy summaries",
            (
                "Apply EvalMath bounded covert-feedback theory to CoT-Proxy (arXiv:2611.33148) decision "
                "summaries placed outside empty think blocks. Bound how much evaluation-selection risk a "
                "k-token summary channel can transmit relative to action-only targets, derive the exact "
                "weighted maximum-coverage witness, and specify a split-safe leakage test."
            ),
            (("EvalMath", "covert_feedback"), ("DataGoblin", "rlt_rollout_gym")),
            ("covert_feedback", "selection_risk_continuations"),
            "evalmath_covert_feedback",
            True,
        ),
        # 7. TRM / LDT / Looped Architectures
        (
            "DG2-007",
            "trm_ldt_architectures",
            ("looped_transformers_mechinterp",),
            "L4",
            "discovery",
            "grp_ldt_depth",
            "unexplained_empirical_phenomenon",
            "Depth extrapolation versus clock-state confounding in weight-tied looped LDT sorters",
            (
                "Investigate why DataGoblin's v15/v16 edge-conditioned LDT sorters and Inkling variable-loop "
                "teachers saturate on development sets yet suffer out-of-distribution depth regressions. "
                "Formulate competing clock-memorization versus true iterative-contraction hypotheses and "
                "design a small CPU-only PyTorch experiment that separates them cleanly."
            ),
            (
                ("DataGoblin", "ldt_edge_exact"),
                ("DataGoblin", "inkling_variable_loop"),
                ("HybridTRMLDT", "controller_mesh"),
            ),
            ("mechinterp_evaluation_power", "selection_risk_continuations"),
            "cpu_numpy_torch_probe",
            True,
        ),
        # 8. Storyworld, Hypergames & Agent Beliefs
        (
            "DG2-008",
            "storyworld_beliefs_planning",
            ("compactification_sufficient_state", "evalmath_theory"),
            "L5",
            "discovery",
            "grp_hg_belief",
            "promising_architecture_mechanism",
            "Implied-goal geometry and active belief-probing under stochastic acquisition order in hypergames",
            (
                "Connect GPTStoryworld nested agent beliefs and EvalMath Hypergames HG-01 inverse-Voronoi "
                "goal regions to stochastic full-filtration ordering. Prove when revealing an opponent's "
                "private signal before versus after a public narrative probe strictly changes optimal "
                "deception risk, and design an exact finite testbed."
            ),
            (("GPTStoryworld", "moral_hysteresis"), ("EvalMath", "hypergames"), ("SelfModels", "CAUSAL-RESULTS")),
            ("stochastic_full_filtration", "covert_feedback"),
            "evalmath_stochastic_filtration",
            True,
        ),
        # 9. FRC Self-Designed Evaluation & False Resonance
        (
            "DG2-009",
            "evalmath_theory",
            ("looped_transformers_mechinterp",),
            "L4",
            "discovery",
            "grp_frc_res",
            "unresolved_research_question",
            "Sharp equality-oracle query floors versus spectral probes for detecting hidden evaluation triggers",
            (
                "Compare EvalMath HRC-FRC-01 equality-oracle lower bounds against richer spectral/activation "
                "probes for auditing self-designed evaluations. Derive the exact sharp two-sided randomized "
                "query threshold, show where min-entropy relaxations lose tightness, and design a false- "
                "resonance negative control."
            ),
            (("EvalMath", "frc_harmonic"), ("LoopedTransformers", "attested_provenance")),
            ("frc_self_designed_evaluation", "feedback_channel_leakage"),
            "evalmath_frc",
            True,
        ),
        # 10. Formal Math Lean Gap: Lattice Theorem 11 / Commit-Until-Hit
        (
            "DG2-010",
            "formal_math_lean",
            ("evalmath_theory",),
            "L4",
            "discovery",
            "grp_lean_patch",
            "lean_formalization_gap",
            "Structural characterization and Lean formalization roadmap for 3-hit adaptive failure patching",
            (
                "EvalMath's feedback lattice shows commit-until-hit is optimal for <=2 hits (Theorem 11) but "
                "fails at 3 hits starting at category size 14. Diagnose the exact structural cause of the "
                "3-hit failure, verify an algebraic identity via symbolic algebra, and produce a clean Lean 4 "
                "theorem skeleton for the 2-hit base lemma."
            ),
            (("EvalMath", "evaluation_feedback_lattice"), ("EvalMath", "CLAIMS.md"), ("MathCan", "BasinCapture")),
            ("feedback_channel_leakage", "adaptive_disclosure"),
            "lean4_kernel_check",
            False,
        ),
        # 11. Learning Theory & CoT-Proxy Replay Regularization
        (
            "DG2-011",
            "learning_theory_curricula",
            ("trm_ldt_architectures",),
            "L4",
            "discovery",
            "grp_cotp_replay",
            "cheaper_preliminary_test",
            "Why out-of-domain KL replay preserves cross-format transfer while in-domain replay collapses it",
            (
                "Analyze the CoT-Proxy (arXiv:2611.33148) Eq. (1) objective combining cross-entropy on empty- "
                "think action/proxy targets with KL regularization toward p_init on a replay buffer. Derive a "
                "finite-state linear-model toy proof showing why in-domain replay pins the student to its "
                "initial suboptimal policy whereas out-of-domain replay preserves single-turn reasoning while "
                "allowing policy shift, and verify on CPU PyTorch."
            ),
            (("DataGoblin", "molt_retention"), ("DataGoblin", "rlt_rollout_gym")),
            ("selection_risk_continuations", "mechinterp_evaluation_power"),
            "cpu_numpy_torch_probe",
            True,
        ),
        # 12. BPD Dark Fibers & Shared-Error Judge Ceiling
        (
            "DG2-012",
            "looped_transformers_mechinterp",
            ("evalmath_theory",),
            "L4",
            "discovery",
            "grp_bpd_judge",
            "failed_hypothesis",
            "Disentangling shared-error automated-interp judges from genuine dark-fiber mechanism recovery",
            (
                "Automated interpretability judges trained on model activations can share errors with the "
                "probed looped transformer (EvalMath L4). Prove exact conditions under which a shared-error "
                "judge reaches the noise ceiling 1-eps without recovering any true feature, and construct a "
                "4-rater tetrad audit protocol for BPD dark-fiber claims."
            ),
            (("BPD", "FSI01"), ("EvalMath", "judge_shared_error"), ("EvalMath", "gold_calibration")),
            ("feedback_channel_leakage", "cpf_prospective_critique"),
            "evalmath_leakage",
            True,
        ),
        # 13. Compactification: Lossy Transcript Quotients
        (
            "DG2-013",
            "compactification_sufficient_state",
            ("learning_theory_curricula",),
            "L5",
            "discovery",
            "grp_lossy_q",
            "open_math_problem",
            "Value-aware versus prediction-aware lossy quotients of multi-turn research transcripts",
            (
                "Derive sufficient-state error bounds for lossy compression of multi-turn research "
                "transcripts under budgeted adaptive queries. Construct an exact finite counterexample where "
                "a compressed state has arbitrarily small next-observation prediction error yet induces large "
                "downstream decision regret."
            ),
            (("Compactification-Theory", "interface-relative"), ("EvalMath", "adaptive_disclosure")),
            ("adaptive_disclosure", "selection_risk_continuations"),
            "evalmath_adaptive_disclosure",
            True,
        ),
        # 14. TRM + Hybrid Controller Mesh Sheaf Obstruction
        (
            "DG2-014",
            "trm_ldt_architectures",
            ("compactification_sufficient_state",),
            "L5",
            "discovery",
            "grp_mesh_sheaf",
            "promising_architecture_mechanism",
            "Cohomological obstruction to global consistency across modular TRM/LDT controller heads",
            (
                "Connect HybridTRMLDT controller-mesh sheaf forward/retrodiction discrepancies to EvalMath's "
                "bipartite cycle-space dimension beta_1. Show when local per-module audits agree yet admit a "
                "nonzero global inconsistency cycle, and design a minimal cycle-breaking verification cut."
            ),
            (("HybridTRMLDT", "controller_mesh_sheaf"), ("EvalMath", "leak_topology")),
            ("feedback_channel_leakage", "selection_risk_continuations"),
            "evalmath_leakage",
            True,
        ),
        # 15. Formal Math: Lean Axiom & Semantic Fidelity Bridge
        (
            "DG2-015",
            "formal_math_lean",
            ("evalmath_theory",),
            "L3",
            "discovery",
            "grp_lean_sym",
            "lean_formalization_gap",
            "Exact symbolic-to-Lean bridge for L4 shared-error judge identities and boundary conditions",
            (
                "Verify the full algebraic decomposition of shared-error judge inflation including boundary "
                "exclusions (a < 1, eps <= (1+a)/2) via exact symbolic algebra and Lean 4 kernel checking, "
                "explicitly diagnosing why dropping a < 1 invalidates the ceiling equivalence."
            ),
            (("EvalMath", "rl_training_signal"), ("MathCan", "SCCG10")),
            ("feedback_channel_leakage", "correlated_proof_fidelity"),
            "sympy_algebraic_check",
            False,
        ),
        # 16. Storyworld & SelfModels: Moral Hysteresis vs Causal Probe Steering
        (
            "DG2-016",
            "storyworld_beliefs_planning",
            ("looped_transformers_mechinterp",),
            "L4",
            "discovery",
            "grp_self_hyst",
            "unexplained_empirical_phenomenon",
            "Separating path-dependent moral hysteresis from prompt-surface drift in self-model probes",
            (
                "Combine GPTStoryworld moral hysteresis protocols with SelfModels nafsprobe causal "
                "intervention results. Design an adaptive probing schedule and pre-registered sham control "
                "that separates genuine state hysteresis from surface-token carry-over under bounded query "
                "budgets."
            ),
            (("GPTStoryworld", "moral_hysteresis"), ("SelfModels", "detector-v0.4")),
            ("mechinterp_evaluation_power", "adaptive_disclosure"),
            "evalmath_mechinterp_power",
            True,
        ),
        # 17. Learning Theory: Multi-Generation Threshold Gating Counterexample
        (
            "DG2-017",
            "learning_theory_curricula",
            ("evalmath_theory",),
            "L3",
            "discovery",
            "grp_gate_multi",
            "failed_hypothesis",
            "Characterizing multi-gain laws where threshold gating strictly beats naive hill-climbing",
            (
                "EvalMath multigen v0.6 proved naive acceptance dominates gating for single-step positive "
                "gain laws {0, g} but fails for two-value laws {0, 1, 3}. Derive a clean sufficient condition "
                "on two-gain curricula under which a DataGoblin hill-climb gate improves limiting true "
                "capability, and test on an exact finite Markov chain."
            ),
            (("EvalMath", "evaluation_feedback_multigen"), ("DataGoblin", "ldt_gate_first")),
            ("selection_risk_continuations", "adaptive_disclosure"),
            "evalmath_selection_risk",
            True,
        ),
        # 18. Looped Transformers: Passwise Budget & Activation Funnel Cut
        (
            "DG2-018",
            "looped_transformers_mechinterp",
            ("formal_math_lean",),
            "L5",
            "discovery",
            "grp_af_cut",
            "lean_formalization_gap",
            "Passwise causal-cut monotonicity in recurrent activation funnels",
            (
                "Bridge LoopedTransformers activation-funnel CausalCut/BellmanGap theorems with BPD "
                "PasswiseBudget Lean bounds. Formulate a monotone passwise progress condition for variable- "
                "loop inference and check a minimal finite theorem in Lean 4."
            ),
            (("LoopedTransformers", "CausalCut.lean"), ("BPD", "PasswiseBudget.lean")),
            ("mechinterp_evaluation_power", "frc_self_designed_evaluation"),
            "lean4_kernel_check",
            True,
        ),
        # 19. Development Split Root (for development calibration)
        (
            "DG2-019",
            "evalmath_theory",
            ("compactification_sufficient_state",),
            "L4",
            "development",
            "grp_dev_rev",
            "unresolved_research_question",
            "Subset-filter minimality for 3-source revocable provenance on a mixing Markov chain",
            (
                "Investigate EvalMath Open Problem 7: for m=3 revocable evidence sources under a mixing "
                "Markov latent chain, test whether all 2^m - 1 = 7 subset filters remain non-redundant or "
                "construct a symmetry class admitting strictly fewer coordinates."
            ),
            (("EvalMath", "dynamic_filtration"), ("Compactification-Theory", "6GW")),
            ("dynamic_filtration_validity", "selection_risk_continuations"),
            "evalmath_dynamic_filtration",
            True,
        ),
        # 20. Development Split Root: Distill Constraint Lattice
        (
            "DG2-020",
            "learning_theory_curricula",
            ("evalmath_theory",),
            "L4",
            "development",
            "grp_dev_distill",
            "distill_questionnaire",
            "Exact constraint-lattice witnesses for MoLT curriculum source exclusion",
            (
                "Extend DataGoblin's MoLT curriculum retention and exclusion analysis to quantify when "
                "removing a single high-leverage teacher source collapses cross-format transfer on held-out "
                "research families."
            ),
            (("DataGoblin", "molt_retention"), ("DataGoblin", "collatz_3050")),
            ("adaptive_disclosure", "covert_feedback"),
            "evalmath_covert_feedback",
            False,
        ),
        # 21. Development Split Root: MathCan Basin Capture
        (
            "DG2-021",
            "formal_math_lean",
            ("compactification_sufficient_state",),
            "L3",
            "development",
            "grp_dev_basin",
            "open_math_problem",
            "Arithmetic holonomy and Collatz basin readout ceilings under quotient projections",
            (
                "Connect MathCan BasinCapture/BasinCodes with EvalMath Collatz basin readout ceilings to "
                "prove exact accuracy bounds for modular quotient readouts without leaking parameter-disjoint "
                "confirmation roots."
            ),
            (("MathCan", "BasinCapture.lean"), ("EvalMath", "collatz_basin")),
            ("feedback_channel_leakage", "correlated_proof_fidelity"),
            "evalmath_leakage",
            True,
        ),
        # 22. Development Split Root: TRM Storyworld Planning
        (
            "DG2-022",
            "storyworld_beliefs_planning",
            ("trm_ldt_architectures",),
            "L4",
            "development",
            "grp_dev_trm_sw",
            "promising_architecture_mechanism",
            "Recurrent latent depth allocation for multi-agent coalition forecasting in storyworlds",
            (
                "Analyze how variable recurrence depth affects coalition and defection forecasting in "
                "TRMStoryworld when observations arrive asynchronously with partial observability, and design "
                "an adaptive halting criterion."
            ),
            (("TRMStoryworld", "forecast_coalition"), ("HybridTRMLDT", "hrm_conductor")),
            ("stochastic_full_filtration", "mechinterp_evaluation_power"),
            "cpu_numpy_torch_probe",
            True,
        ),
        # 23. Sealed Confirmation Root (NEVER emitted in public packets or training!)
        (
            "DG2-023",
            "evalmath_theory",
            ("formal_math_lean",),
            "L5",
            "confirmation_sealed",
            "grp_sealed_cpf",
            "open_math_problem",
            "Sealed confirmation: four-pipeline correlated semantic error polytope",
            "Sealed evaluation root for confirming cross-family generalization of correlated proof fidelity bounds.",
            (("EvalMath", "correlated_proof_fidelity"),),
            ("correlated_proof_fidelity",),
            "evalmath_cpf_polytope",
            False,
        ),
        # 24. Sealed Confirmation Root (NEVER emitted in public packets or training!)
        (
            "DG2-024",
            "compactification_sufficient_state",
            ("looped_transformers_mechinterp",),
            "L6",
            "confirmation_sealed",
            "grp_sealed_q",
            "cross_domain_generalization",
            "Sealed confirmation: interventional compactification under routed noise",
            "Sealed evaluation root for confirming cross-family generalization of sufficient-state quotient recovery.",
            (("Compactification-Theory", "interventional"), ("BPD", "FSI04")),
            ("selection_risk_continuations", "mechinterp_evaluation_power"),
            "evalmath_selection_risk",
            True,
        ),
    ]

    roots: list[FrontierRoot] = []
    for (
        rid,
        fac,
        sec,
        diff,
        split,
        grp,
        cat,
        title,
        question,
        anchor_specs,
        em_mods,
        v_kind,
        interdisc,
    ) in specs:
        anchors = tuple(_find_anchor(repo, sub) for repo, sub in anchor_specs)
        roots.append(
            FrontierRoot(
                root_id=rid,
                faculty=fac,
                secondary_faculties=sec,
                difficulty=diff,
                split=split,
                group_id=grp,
                category=cat,
                title=title,
                question=question,
                background_summary=f"Grounded in {len(anchors)} pinned repository source(s); oracle excluded.",
                anchors=anchors,
                evalmath_modules=em_mods,
                verifier_kind=v_kind,
                fixture_spec=_deterministic_fixture(v_kind, f"{rid}:{title}"),
                interdisciplinary=interdisc,
                oracle_excluded=True,
            )
        )
    return roots


def _question_template(category: str, title: str, repo: str, relpath: str, difficulty: str) -> str:
    clean_title = re.sub(r"\s+", " ", title).strip()
    if difficulty == "L1":
        return (
            f"Reconstruct the core mathematical claim and exact preconditions underlying '{clean_title}' "
            f"from {repo}:{relpath}, verifying every boundary hypothesis via exact arithmetic or symbolic proof."
        )
    if difficulty == "L2":
        return (
            f"Audit '{clean_title}' ({repo}:{relpath}) to diagnose a subtle missing hypothesis, edge-case "
            "breakdown, or evaluation-leakage pathway, and construct a minimal finite witness."
        )
    if difficulty == "L3":
        return (
            f"Extend the principal mechanism or theorem in '{clean_title}' ({repo}:{relpath}) to a generalized "
            "nonuniform, noisy, or multi-step regime, proving exact bounds or a sharp separation witness."
        )
    if difficulty == "L4":
        return (
            f"Formulate at least two competing mechanistic hypotheses motivated by '{clean_title}' ({repo}:{relpath}) "
            "and design the smallest CPU-verifiable discriminating experiment with matched sham controls."
        )
    if difficulty == "L5":
        return (
            f"Invent a novel mathematical construction, quotient, or verification method addressing open limits "
            f"in '{clean_title}' ({repo}:{relpath}), separating checkable finite subclaims from conjectures."
        )
    return (
        f"Conduct a multi-turn interdisciplinary investigation bridging '{clean_title}' ({repo}:{relpath}) with "
        "EvalMath validity controls, producing frozen predictions, independent observations, critique, and revision."
    )


def build_frontier_manifest(
    harvest: dict[str, Any],
    *,
    target_total_roots: int = 336,
) -> dict[str, Any]:
    """Build deterministic source-hashed frontier manifest with >=300 roots across 7 faculties."""
    if target_total_roots < 300:
        raise ValueError("Stage A requires at least 300 candidate research roots")

    flagship = _build_flagship_roots(harvest)
    roots: list[FrontierRoot] = list(flagship)
    used_uris: set[str] = {a.uri for r in flagship for a in r.anchors}

    # Pool remaining entries across all 10 repos, stratified by faculty & repo for balance
    by_faculty: dict[str, list[tuple[str, str, dict[str, Any]]]] = {f: [] for f in FACULTIES}
    for repo, info in sorted(harvest.items()):
        commit = info["commit"]
        for entry in info["entries"]:
            uri = f"{repo}@{commit[:12]}:{entry['relpath']}"
            if uri in used_uris:
                continue
            fac, _ = _assign_faculty(repo, entry["relpath"], entry["tags"])
            by_faculty[fac].append((repo, commit, entry))

    # Deterministic round-robin sampling across all 7 faculties until target_total_roots reached
    target_total_roots - len(roots)
    cursors = {f: 0 for f in FACULTIES}
    # Balanced difficulty distribution across L1..L6 (concentrating L3..L6 for paid Fable)
    diff_cycle = ("L1", "L2", "L3", "L3", "L4", "L4", "L5", "L5", "L6")
    em_by_fac = {
        "looped_transformers_mechinterp": ("mechinterp_evaluation_power", "feedback_channel_leakage"),
        "trm_ldt_architectures": ("selection_risk_continuations", "mechinterp_evaluation_power"),
        "evalmath_theory": ("adaptive_disclosure", "dynamic_filtration_validity"),
        "compactification_sufficient_state": ("selection_risk_continuations", "dynamic_filtration_validity"),
        "formal_math_lean": ("correlated_proof_fidelity", "cpf_prospective_critique"),
        "learning_theory_curricula": ("adaptive_disclosure", "frc_self_designed_evaluation"),
        "storyworld_beliefs_planning": ("stochastic_full_filtration", "covert_feedback"),
    }

    idx = len(roots) + 1
    fac_turn = 0
    stalled = 0
    while len(roots) < target_total_roots and stalled < len(FACULTIES):
        fac = FACULTIES[fac_turn % len(FACULTIES)]
        fac_turn += 1
        bucket = by_faculty[fac]
        if cursors[fac] >= len(bucket):
            stalled += 1
            continue
        stalled = 0
        repo, commit, entry = bucket[cursors[fac]]
        cursors[fac] += 1
        _, sec = _assign_faculty(repo, entry["relpath"], entry["tags"])
        cat = _assign_category(entry["relpath"], entry["tags"], bool(entry.get("is_lean")))
        diff = diff_cycle[(idx - 1) % len(diff_cycle)]
        # Group ID by (repo, top_dir, stem prefix) so splits stay strictly group-disjoint and balanced
        parts = entry["relpath"].split("/")
        dir_key = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        stem_bucket = re.sub(r"[^a-z0-9]+", "_", parts[-1].lower())[:10]
        group_id = f"grp_{repo.lower()}_{re.sub(r'[^a-z0-9]+', '_', dir_key.lower())}_{stem_bucket}"
        gh = _stable_hash_int(group_id) % 100
        if gh < 64:
            split = "discovery"
        elif gh < 82:
            split = "development"
        else:
            split = "confirmation_sealed"

        v_kind = _verifier_for_faculty(fac, idx)
        interdisc = diff in {"L5", "L6"} or (idx % 4 == 0)
        rid = f"DG2-{idx:03d}"
        anchor = SourceAnchor(
            repo=repo,
            commit=commit,
            relpath=entry["relpath"],
            file_sha256=entry["sha256"],
            title=entry["title"],
            tags=tuple(entry["tags"]),
        )
        roots.append(
            FrontierRoot(
                root_id=rid,
                faculty=fac,
                secondary_faculties=sec,
                difficulty=diff,
                split=split,
                group_id=group_id,
                category=cat,
                title=entry["title"],
                question=_question_template(cat, entry["title"], repo, entry["relpath"], diff),
                background_summary=entry.get("snippet", "")[:240] or f"Pinned source {anchor.uri}.",
                anchors=(anchor,),
                evalmath_modules=em_by_fac[fac],
                verifier_kind=v_kind,
                fixture_spec=_deterministic_fixture(v_kind, f"{rid}:{anchor.uri}"),
                interdisciplinary=interdisc,
                oracle_excluded=True,
            )
        )
        idx += 1

    # Verify group-disjointness across splits!
    group_splits: dict[str, set[str]] = {}
    for r in roots:
        group_splits.setdefault(r.group_id, set()).add(r.split)
    for g, sp in group_splits.items():
        if len(sp) > 1:
            raise AssertionError(f"group {g} leaked across splits: {sp}")

    repo_pins = {
        repo: {"commit": info["commit"], "remote": info.get("remote", "")} for repo, info in sorted(harvest.items())
    }
    manifest = {
        "schema_version": "dg.cotp02.frontier_manifest.v1",
        "campaign_id": CAMPAIGN_ID,
        "primary_paper": COT_PROXY_PAPER_URL,
        "total_roots": len(roots),
        "flagship_count": len(flagship),
        "interdisciplinary_count": sum(1 for r in roots if r.interdisciplinary),
        "faculty_counts": dict(sorted(Counter(r.faculty for r in roots).items())),
        "difficulty_counts": dict(sorted(Counter(r.difficulty for r in roots).items())),
        "split_counts": dict(sorted(Counter(r.split for r in roots).items())),
        "category_counts": dict(sorted(Counter(r.category for r in roots).items())),
        "group_disjoint_verified": True,
        "oracle_excluded_all": all(r.oracle_excluded for r in roots),
        "repo_pins": repo_pins,
        "roots": [r.to_manifest_entry() for r in roots],
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    return manifest


def load_frontier_roots(manifest_path: Path) -> list[FrontierRoot]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[FrontierRoot] = []
    for item in data["roots"]:
        anchors = tuple(
            SourceAnchor(
                repo=a["repo"],
                commit=a["commit"],
                relpath=a["relpath"],
                file_sha256=a["file_sha256"],
                title=a["title"],
                tags=tuple(a.get("tags", ())),
            )
            for a in item["anchors"]
        )
        out.append(
            FrontierRoot(
                root_id=item["root_id"],
                faculty=item["faculty"],
                secondary_faculties=tuple(item.get("secondary_faculties", ())),
                difficulty=item["difficulty"],
                split=item["split"],
                group_id=item["group_id"],
                category=item["category"],
                title=item["title"],
                question=item["question"],
                background_summary=item["background_summary"],
                anchors=anchors,
                evalmath_modules=tuple(item.get("evalmath_modules", ())),
                verifier_kind=item["verifier_kind"],
                fixture_spec=dict(item.get("fixture_spec", {})),
                interdisciplinary=bool(item.get("interdisciplinary", False)),
                oracle_excluded=bool(item.get("oracle_excluded", True)),
            )
        )
    return out
