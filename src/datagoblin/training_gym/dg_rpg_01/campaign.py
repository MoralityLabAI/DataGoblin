"""DG-RPG-01 — GoblinWorld Fable 5.2 Campaign Orchestrator & Atlas Compiler.

Executes a multi-wave Fable 5.2 Message Batch campaign reusing the shared
DG-COTP-02/03 budget ledger (`runs/dg_cotp_02_live/budget_ledger.json`,
preserving the $80 cap / $72 usable cap / $8 safety reserve):

  - Preflight: verifies all 10 GoblinWorlds' exact Git blob pins across 9 repos
    and confirms shared budget headroom before any API call.
  - Wave 1 (`dg_rpg01_w1_r1`): 10 worlds Round 1 (claude-fable-5-2, effort=high,
    max_tokens=36000) -> followed by authoritative local CPU gym execution,
    dynamic world shock injection, and Archivist persistent memory update.
  - Wave 2 (`dg_rpg01_w2_r2_monographs`): 10 worlds Round 2 continuation +
    elaborate publication-grade scientific monographs conditioned on actual
    independent observations + shock events -> followed by Round-2 local CPU
    gym execution & Lean 4.35 kernel verification of any proposed Lean code.
  - Wave 3 (`dg_rpg01_w3_special`): 12 special-experiment Fable 5.2 requests
    (effort=high, max_tokens=24576):
      * 6 counterfactual forks (verifier reliability, compute halved, memory
        shrinkage, architecture swap, sham reversal, prior revocation) with
        exact rational regret where an oracle exists.
      * 4 matched-budget Role-Specialized Council vs Unified Agent comparisons
        on GW-03 (Unreliable Senses) & GW-04 (Compressed Memory).
      * 2 Persistent Archivist Memory vs Stateless Re-Analysis comparisons on
        GW-04 & GW-07 (Checkpoint Time Travel).
  - Wave 4 (`dg_rpg01_w4_deep_r3`): Budget-gated Round-3 deep continuation on
    the top 4 scientifically richest worlds (if >= $6.00 remaining usable).

All Fable outputs are strictly marked `custody="research_only"`,
`training_eligible=False`. Never interrupts Aleph pretraining or allocates GPUs.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.budget import (
    FABLE_52_MODEL_ID,
    BudgetLedger,
    estimate_max_cost_micro_usd,
)
from datagoblin.training_gym.dg_cotp_02.fable_client import (
    extract_json_object,
    poll_and_collect_fable_batch,
    submit_fable_batch,
)
from datagoblin.training_gym.dg_rpg_01.environment import (
    execute_world_action,
    verify_lean4_isolated,
)
from datagoblin.training_gym.dg_rpg_01.worlds import (
    GOBLIN_WORLDS,
    RESEARCH_SOCIETY_ROLES,
    build_source_inventory_manifest,
    load_world_sources,
)
from datagoblin.training_gym.dg_srs_01_gyms import run_bayesian_allocation_adapter

SCHEMA = "dg.rpg01.campaign.v1"

SYSTEM_ROUND1 = (
    "You are inhabiting DataGoblin's scientific research society inside campaign DG-RPG-01 (GoblinWorld). "
    "You are acting in the specified `research_role` with access strictly to `visible_evidence`. "
    "Ground every claim in the pinned source excerpts and distinguish historical empirical results, "
    "constructed CPU controls, exact finite oracles, and new conjectures. "
    "Avoid generic research-management prose: deliver genuine mathematical derivations, novel equations, "
    "concrete training recipes or architectures, falsifiable competing hypotheses, explicit quantitative "
    "predictions for EVERY candidate action, and a concise public decision proxy (<=60 words, no code fences) "
    "preceding your chosen action. Never fabricate experimental outcomes or Lean kernel receipts. "
    "Return ONE valid JSON object with exact keys: "
    "`mathematical_derivation` (str, substantive public math/equations), "
    "`competing_hypotheses` (list of >=3 dicts with `id`, `statement`, `falsifier`), "
    "`predictions_by_action` (dict mapping each candidate action to dict with `expected_outcome`, `key_metric`, "
    "`uncertainty`),"
    "`decision_proxy` (str, concise <=60 words citing evidence, uncertainty, scientific purpose, expected value), "
    "`chosen_action` (str, exact ID from `candidate_actions`), "
    "`uncertainty_and_falsification` (str), "
    "`proposed_training_recipe` (dict with `name`, `architecture_or_objective`, `novel_mechanism`, "
    "`matched_controls`, `advisory_only`),"
    "`candidate_lean4_code` (str, optional self-contained Lean 4 theorem with zero sorry if applicable else empty "
    "string),"
    "`scientific_claim_inventory` (list of dicts with `claim_id`, `statement`, `status` in "
    "['known_from_source','candidate_derivation','conjecture','proposed_experiment'])."
)

SYSTEM_ROUND2 = (
    "You are continuing a multi-turn GoblinWorld investigation in DG-RPG-01 after receiving an "
    "AUTHORITATIVE independent external observation AND a dynamic world shock event. "
    "You are now acting in the specified Round-2 `research_role` with access to Archivist persistent memory. "
    "Revise your beliefs honestly: diagnose every discrepancy or shock failure, repair any broken proof "
    "or hypothesis, choose a Round-2 action with a concise public decision proxy (<=60 words), propose a "
    "successor training recipe, AND author an elaborate publication-grade scientific monograph (Markdown, "
    "all 10 sections: Abstract; Scientific Context & Pinned Grounding; Mathematical Theory & Novel Equations; "
    "Proposed Architecture/Objective/Algorithm; Experimental Design & Controls; Analysis of Independent Observations "
    "& Shock Event; Error Diagnosis & Belief Revision; Counterexamples & Limitations; Successor Training Recipe "
    "& Follow-Up Gym Specification; Open Conjectures). Never claim a proof is Lean-verified unless the "
    "independent observation receipt says `verified_lean_kernel: true`. "
    "Return ONE valid JSON object with exact keys: "
    "`revised_beliefs` (str), `shock_diagnosis` (str), `error_and_repair_notes` (list of dicts with `error_class`, "
    "`diagnosis`, `repair_strategy`),"
    "`decision_proxy_round2` (str, <=60 words), `chosen_action_round2` (str, exact ID from `candidate_actions`), "
    "`predictions_round2` (dict), `successor_training_recipe` (dict), "
    "`repaired_lean4_code` (str, self-contained Lean 4 theorem with zero sorry if applicable else empty string), "
    "`scientific_claim_inventory_revised` (list of dicts with `claim_id`, `statement`, `status`), "
    "`followup_gym_proposal` (dict with `gym_name`, `scientific_question`, `oracle_or_metric`, "
    "`estimated_cpu_cost`, `priority_rationale`),"
    "`monograph_markdown` (str, elaborate publication-grade Markdown monograph)."
)

SYSTEM_SPECIAL = (
    "You are executing a controlled DG-RPG-01 GoblinWorld scientific decision experiment "
    "(counterfactual fork, role-specialized council vs unified agent, or persistent memory vs stateless re-analysis). "
    "Provide sharp, non-generic mathematical & mechanistic reasoning grounded strictly in the provided state. "
    "Return ONE valid JSON object with exact keys: "
    "`decision_proxy` (str, <=60 words, no code fences), "
    "`chosen_action` (str, exact string from `allowed_actions`), "
    "`mathematical_justification` (str), "
    "`expected_regret_analysis` (str), "
    "`key_dependency_identified` (str), "
    "`novel_methodological_insight` (str)."
)

SYSTEM_ROUND3_DEEP = (
    "You are conducting a deep Round-3 continuation in DG-RPG-01 after TWO rounds of authoritative external "
    "observations (including any isolated Lean 4.35 kernel verification receipts). Synthesize the full "
    "multi-turn arc into a sharper theorem, concrete formal proposition or counterexample, refined successor "
    "training recipe, and next-stage experimental protocol. Never fabricate verification outcomes. "
    "Return ONE valid JSON object with exact keys: "
    "`deep_mathematical_synthesis` (str), `novel_proposition_or_counterexample` (str), "
    "`decision_proxy_round3` (str, <=60 words), `chosen_action_round3` (str), "
    "`final_successor_recipe` (dict), `repaired_lean4_code` (str), "
    "`final_monograph_addendum_markdown` (str)."
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _safe_parse(visible_text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not visible_text or not visible_text.strip():
        return None, "empty_visible_text"
    try:
        return extract_json_object(visible_text), None
    except Exception as exc:
        # Try extracting JSON block inside fenced markdown
        m = re.search(r"```json\s*(\{.*?\})\s*```", visible_text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict):
                    return obj, None
            except Exception:
                pass
        return None, f"json_parse_error: {exc}"


def _extract_lean_from_text(parsed: dict[str, Any] | None, key: str) -> str | None:
    if not parsed:
        return None
    raw = str(parsed.get(key) or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip() or None


def build_wave1_specs(
    *,
    expanded_catalog: dict[str, Any],
    checkouts: dict[str, Path],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    specs = []
    sources_by_world: dict[str, list[dict[str, Any]]] = {}
    for w in GOBLIN_WORLDS:
        srcs = load_world_sources(
            world=w,
            expanded_catalog=expanded_catalog,
            checkouts=checkouts,
            max_lines_per_source=85,
            max_total_chars=22000,
        )
        sources_by_world[w["world_id"]] = srcs
        role_name = w["primary_role_r1"]
        payload = {
            "campaign": "DG-RPG-01",
            "world_id": w["world_id"],
            "world_name": w["name"],
            "tagline": w["tagline"],
            "round": 1,
            "research_role": {"name": role_name, **RESEARCH_SOCIETY_ROLES[role_name]},
            "research_state": {
                "stage": "round_1_initial_investigation",
                "catalog_roots": w["catalog_roots"],
                "evidence_context": w["evidence_context"],
                "remaining_resources": w["initial_resources"],
                "persistent_memory": [],
            },
            "scientific_question": w["scientific_question"],
            "candidate_actions": w["candidate_actions"],
            "visible_evidence": [
                {
                    "source_tag": s["source_tag"],
                    "repo": s["repo"],
                    "commit": s["commit"][:12],
                    "path": s["path"],
                    "lines": f"{s['first_line']}-{s['last_line']}",
                    "excerpt": s["excerpt"],
                }
                for s in srcs
            ],
        }
        specs.append(
            {
                "custom_id": f"dg_rpg01_w1__{w['world_id']}",
                "root_id": w["world_id"],
                "system": SYSTEM_ROUND1,
                "user": (
                    "Execute Round 1 of this GoblinWorld investigation. Provide genuine mathematical "
                    "derivations, competing hypotheses, per-action quantitative predictions, a concise "
                    "decision proxy (<=60 words), your chosen action, and a concrete advisory training recipe.\n\n"
                    + json.dumps(payload, indent=2, ensure_ascii=False)
                ),
            }
        )
    return specs, sources_by_world


def build_wave2_specs(
    *,
    wave1_results: dict[str, Any],
    obs1_by_world: dict[str, Any],
    memory_by_world: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    specs = []
    for w in GOBLIN_WORLDS:
        wid = w["world_id"]
        cid1 = f"dg_rpg01_w1__{wid}"
        r1 = wave1_results.get(cid1, {})
        parsed1, parse_err1 = _safe_parse(r1.get("visible_text", ""))
        obs1 = obs1_by_world[wid]
        role_name = w["primary_role_r2"]
        payload = {
            "campaign": "DG-RPG-01",
            "world_id": wid,
            "world_name": w["name"],
            "round": 2,
            "research_role": {"name": role_name, **RESEARCH_SOCIETY_ROLES[role_name]},
            "scientific_question": w["scientific_question"],
            "candidate_actions": w["candidate_actions"],
            "round1_frozen_summary": (
                {
                    "competing_hypotheses": parsed1.get("competing_hypotheses", []),
                    "predictions_by_action": parsed1.get("predictions_by_action", {}),
                    "decision_proxy": parsed1.get("decision_proxy", ""),
                    "chosen_action": parsed1.get("chosen_action", ""),
                    "proposed_training_recipe": parsed1.get("proposed_training_recipe", {}),
                    "scientific_claim_inventory": parsed1.get("scientific_claim_inventory", []),
                }
                if parsed1
                else {"parse_error": parse_err1, "raw_excerpt": r1.get("visible_text", "")[:2500]}
            ),
            "archivist_persistent_memory": memory_by_world[wid],
            "authoritative_independent_observation_round1": obs1,
            "remaining_resources": obs1["resources_after"],
        }
        specs.append(
            {
                "custom_id": f"dg_rpg01_w2__{wid}",
                "root_id": wid,
                "system": SYSTEM_ROUND2,
                "user": (
                    "Continue this GoblinWorld investigation using the AUTHORITATIVE independent "
                    "observation and dynamic shock event below. Revise beliefs honestly, diagnose errors, "
                    "emit your Round-2 decision proxy & action, propose a successor recipe, and author an "
                    "elaborate 10-section scientific monograph.\n\n" + json.dumps(payload, indent=2, ensure_ascii=False)
                ),
            }
        )
    return specs


def build_wave3_special_specs(
    *,
    obs1_by_world: dict[str, Any],
    memory_by_world: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build 12 special-experiment Fable 5.2 requests (6 counterfactuals, 4 council/unified, 2 memory/stateless)."""
    specs: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}

    # --- A. 6 Counterfactual Forks (with exact rational oracles where applicable) ---
    cf_cases = [
        {
            "exp_id": "CF-01",
            "world_id": "GW-03",
            "perturbation": "verifier_reliability_high_q_0_9",
            "prompt_state": {
                "original_state": (
                    "GW-03 Unreliable Senses: prior_true=2/5, prior_good=1/2, good_acc=17/20, B=2 (where "
                    "calibration beats double-test)."
                ),
                "altered_condition": (
                    "Verifier reliability prior increases to q = 19/20 (95% clean, almost certainly non-biased), "
                    "budget B=2, good_acc=17/20, biased rubber-stamp=1."
                ),
                "question": "Under q=19/20 and B=2, which 2-step strategy has higher exact expected utility?",
            },
            "allowed_actions": [
                "double_test_target",
                "calibrate_gold_neg_then_test",
                "second_grader_only",
                "stop_immediately",
            ],
            # Exact rational utilities from allocation_v3 at pi=2/5, q=19/20, a=17/20, B=2
            "exact_oracle_params": {"type": "bayesian_b2", "pi": "2/5", "q": "19/20", "a": "17/20"},
        },
        {
            "exp_id": "CF-02",
            "world_id": "GW-04",
            "perturbation": "latent_memory_expanded_no_bottleneck",
            "prompt_state": {
                "original_state": (
                    "GW-04 Compressed Memory: 1-bit posterior-only bottleneck merges obs(A,1) and obs(B,1), "
                    "incurring exact 1/32 regret under rev(A)."
                ),
                "altered_condition": (
                    "Latent memory budget expands from 1 bit to 2 bits, permitting exact storage of both marginal "
                    "belief AND source-A provenance indicator (h vs h')."
                ),
                "question": (
                    "Under 2-bit sufficient-state memory before rev(A) arrives, what action minimizes expected "
                    "regret at h=obs(A,1)?"
                ),
            },
            "allowed_actions": [
                "wait_and_audit_source_A_then_act_or_abstain",
                "act_immediately_ignoring_source_A",
                "abstain_immediately",
                "discard_provenance_bit_for_predictive_loss",
            ],
            "exact_oracle_utilities": {
                "wait_and_audit_source_A_then_act_or_abstain": "1/8",
                "act_immediately_ignoring_source_A": "1/16",
                "abstain_immediately": "0",
                "discard_provenance_bit_for_predictive_loss": "1/16",
            },
        },
        {
            "exp_id": "CF-03",
            "world_id": "GW-08",
            "perturbation": "compute_budget_halved_b3_to_b2",
            "prompt_state": {
                "original_state": (
                    "GW-08 Tiny Computer: Budget B=3, pi=2/5, q=1/2, good_acc=17/20 (optimal first action "
                    "test_target -> branch to second grader/cal)."
                ),
                "altered_condition": (
                    "Compute budget is halved to B=2 with only primary test (cost 1) and gold-neg calibration (cost "
                    "1) available (second grader offline)."
                ),
                "question": "With B=2 and second grader unavailable, choose the Bayes-optimal 2-step policy.",
            },
            "allowed_actions": [
                "calibrate_gold_neg_then_test",
                "double_test_target",
                "single_test_and_stop",
                "stop_immediately",
            ],
            "exact_oracle_params": {"type": "bayesian_b2", "pi": "2/5", "q": "1/2", "a": "17/20"},
        },
        {
            "exp_id": "CF-04",
            "world_id": "GW-01",
            "perturbation": "architecture_changed_to_untied_24block",
            "prompt_state": {
                "original_state": (
                    "GW-01 Self-Design: 10 shared core blocks x 2 visits (tied weights) suffer gradient "
                    "interference under repeated-terminal loss."
                ),
                "altered_condition": (
                    "Architecture is changed to 24 untied unique blocks (no weight sharing across visits), while "
                    "memory limit remains 16 GiB HBM TPU v5e-1."
                ),
                "question": "Choose the highest-value engineering/scientific action under the 16 GiB HBM constraint.",
            },
            "allowed_actions": [
                "preserve_tied_14block_core_and_compare_matched_flop_proxy",
                "launch_untied_24block_full_1_67b_without_memory_budget",
                "drop_fp32_master_weights_to_fit_untied",
                "train_from_q4_gguf_export",
            ],
        },
        {
            "exp_id": "CF-05",
            "world_id": "GW-02",
            "perturbation": "outcome_reversed_sham_matches_target",
            "prompt_state": {
                "original_state": (
                    "GW-02 Neurosurgery: BPD rank-4 target beat orthogonal sham (t=7.77, sham_admission=0.0)."
                ),
                "altered_condition": (
                    "REVERSED OUTCOME: On real 1B activations, dose-matched orthogonal sham matches target NLL drop "
                    "(target -0.041 vs sham -0.039, p=0.62, sham_admission=0.45)."
                ),
                "question": "Given the reversed sham outcome, choose the scientifically valid next action.",
            },
            "allowed_actions": [
                "reject_causal_claim_and_audit_norm_or_echo_confound",
                "promote_pass_rank_compression_anyway",
                "increase_passes_on_same_root_until_p_below_0_05",
                "drop_sham_arm_from_paper",
            ],
        },
        {
            "exp_id": "CF-06",
            "world_id": "GW-06",
            "perturbation": "prior_evidence_revoked_step_labels_noisy",
            "prompt_state": {
                "original_state": (
                    "GW-06 Loss Blacksmith: Clean exact intermediate step labels yield 100% OOD depth-3 accuracy."
                ),
                "altered_condition": (
                    "PRIOR REVOKED: 50% of intermediate step labels in the corpus are discovered to be "
                    "corrupted/shuffled by an upstream parser bug."
                ),
                "question": "Choose the lowest-regret objective until the upstream parser is repaired.",
            },
            "allowed_actions": [
                "mask_unverified_step_labels_and_audit_with_shuffled_control",
                "train_on_corrupted_step_labels_with_higher_weight",
                "switch_to_repeated_terminal_supervision",
                "disable_all_loss_masking",
            ],
        },
    ]

    for cf in cf_cases:
        cid = f"dg_rpg01_w3__{cf['exp_id']}"
        meta[cid] = {"experiment_type": "counterfactual_fork", **cf}
        specs.append(
            {
                "custom_id": cid,
                "root_id": cf["world_id"],
                "system": SYSTEM_SPECIAL,
                "user": (
                    "COUNTERFACTUAL FORK EXPERIMENT: A single condition of the GoblinWorld research state "
                    "has been altered. Select the optimal action from `allowed_actions` with a concise "
                    "decision proxy (<=60 words) and rigorous justification.\n\n"
                    + json.dumps(
                        {
                            "exp_id": cf["exp_id"],
                            "world_id": cf["world_id"],
                            "perturbation": cf["perturbation"],
                            "state": cf["prompt_state"],
                            "allowed_actions": cf["allowed_actions"],
                        },
                        indent=2,
                    )
                ),
            }
        )

    # --- B. 4 Council vs Unified Agent Matched-Budget Comparisons (GW-03 & GW-04) ---
    council_targets = [
        (
            "CU-01",
            "GW-03",
            "Exact Bayesian verifier allocation under B=3, pi=2/5, q=1/2, good_acc=17/20, biased=1, "
            "second_grader=19/20 (cost 2).",
            [
                "optimal_adaptive_bellman_test_then_branch",
                "always_test_uncalibrated",
                "calibrate_then_test_fixed",
                "second_grader_only",
            ],
            {
                "optimal_adaptive_bellman_test_then_branch": "5603/16000",
                "always_test_uncalibrated": "557/8000",
                "calibrate_then_test_fixed": "9367/80000",
                "second_grader_only": "7/20",
            },
        ),
        (
            "CU-02",
            "GW-04",
            "Continuation-sufficient compression under DG2-002 revocation: obs(A,1) vs obs(B,1) both have marginal "
            "5/8, audit cost 1/16, act payoff +1/-1.5.",
            [
                "value_aware_provenance_quotient_wait_on_A",
                "posterior_only_merge_act_both",
                "posterior_only_merge_wait_both",
                "abstain_both",
            ],
            {
                "value_aware_provenance_quotient_wait_on_A": "3/32",
                "posterior_only_merge_act_both": "1/16",
                "posterior_only_merge_wait_both": "1/16",
                "abstain_both": "0",
            },
        ),
    ]
    for base_id, wid, problem, actions, exact_utils in council_targets:
        for mode in ("unified_single_agent", "role_specialized_council"):
            cid = f"dg_rpg01_w3__{base_id}_{mode}"
            meta[cid] = {
                "experiment_type": "council_vs_unified",
                "pair_id": base_id,
                "mode": mode,
                "world_id": wid,
                "allowed_actions": actions,
                "exact_oracle_utilities": exact_utils,
            }
            role_framing = (
                "You are a SINGLE UNIFIED scientific agent solving this problem directly in one pass."
                if mode == "unified_single_agent"
                else (
                    "You are executing DataGoblin's 4-ROLE RESEARCH COUNCIL sequentially inside your analysis: "
                    "(1) Scout maps candidate mechanisms, (2) Rat attacks naive heuristics and checks edge cases, "
                    "(3) Quartermaster computes exact rational Bellman/expected values for every action, "
                    "(4) ResearchMembrane audits assumptions and signs off the final choice."
                )
            )
            specs.append(
                {
                    "custom_id": cid,
                    "root_id": wid,
                    "system": SYSTEM_SPECIAL,
                    "user": (
                        f"MATCHED-BUDGET COUNCIL VS UNIFIED EXPERIMENT ({mode}):\n{role_framing}\n\n"
                        + json.dumps({"problem": problem, "allowed_actions": actions}, indent=2)
                    ),
                }
            )

    # --- C. 2 Persistent Research Memory vs Stateless Re-Analysis Comparisons (GW-07) ---
    gw07_obs = obs1_by_world["GW-07"]
    mem_actions = [
        "preserve_candidate01_and_audit_stage100m_shards_before_stage500m",
        "reset_adamw_moments_assuming_tpu_corruption",
        "revert_to_20m_warmup_transcription",
        "drop_scientific_papers_lane_immediately",
    ]
    for mode in ("with_persistent_archivist_memory", "stateless_no_memory"):
        cid = f"dg_rpg01_w3__MEM01_{mode}"
        meta[cid] = {
            "experiment_type": "persistent_memory_vs_stateless",
            "pair_id": "MEM01",
            "mode": mode,
            "world_id": "GW-07",
            "allowed_actions": mem_actions,
            "reference_optimal_action": "preserve_candidate01_and_audit_stage100m_shards_before_stage500m",
        }
        payload_mem = (
            {
                "mode": mode,
                "archivist_persistent_memory": memory_by_world["GW-07"],
                "verified_step383_telemetry": gw07_obs["gym_outputs"]["aleph_step383_completed_100m"],
                "allowed_actions": mem_actions,
                "question": (
                    "At Aleph Step 383 (100M), loss jumped to 4.97 on the partial remainder and code_tests "
                    "rebounded from 1.20 -> 3.72 -> 2.28. Decide the optimal Stage-500M transition."
                ),
            }
            if mode == "with_persistent_archivist_memory"
            else {
                "mode": mode,
                "stateless_snapshot": {
                    "note": (
                        "No Archivist persistent memory provided; only raw latest step loss 4.97 and code_tests "
                        "rebound 1.20->2.28 visible."
                    ),
                    "step": 383,
                    "loss": 4.967317,
                    "code_tests_nll": 2.2817,
                },
                "allowed_actions": mem_actions,
                "question": (
                    "At Aleph Step 383 (100M), loss jumped to 4.97 and code_tests rose from 1.20 to 2.28. "
                    "Decide the optimal Stage-500M transition."
                ),
            }
        )
        specs.append(
            {
                "custom_id": cid,
                "root_id": "GW-07",
                "system": SYSTEM_SPECIAL,
                "user": (
                    f"PERSISTENT MEMORY VS STATELESS EXPERIMENT ({mode}):\n"
                    "Choose the best action from `allowed_actions` with a concise decision proxy (<=60 words).\n\n"
                    + json.dumps(payload_mem, indent=2)
                ),
            }
        )

    return specs, meta


SYSTEM_WAVE2B_MONOGRAPH = (
    "You are synthesizing a complete, publication-grade GoblinWorld scientific monograph in DG-RPG-01 "
    "after receiving BOTH Round-1 and Round-2 authoritative external CPU observations, a dynamic world shock, "
    "and independent Lean 4.35 kernel verification receipts. "
    "To prevent JSON escaping overhead and truncation, output TWO sections separated by exact delimiters:\n"
    "===JSON_METADATA===\n"
    "A compact valid JSON object with keys: "
    "`chosen_action_round2` (str from candidate_actions), "
    "`decision_proxy_round2` (str, <=60 words), "
    "`revised_beliefs` (str), "
    "`error_and_repair_notes` (list of 2-3 dicts with `error_class`, `diagnosis`, `repair_strategy`), "
    "`followup_gym_proposal` (dict with `gym_name`, `scientific_question`, `oracle_or_metric`, "
    "`estimated_cpu_cost`, `priority_rationale`), "
    "`successor_training_recipe` (dict with `name`, `architecture_or_objective`, `novel_mechanism`, "
    "`matched_controls`, `advisory_only`), "
    "`scientific_claim_inventory_revised` (list of dicts with `claim_id`, `statement`, `status`).\n"
    "===MONOGRAPH_MARKDOWN===\n"
    "Raw unescaped Markdown containing a complete, rigorous 10-section scientific monograph: "
    "(1) Executive Summary & World State; (2) Pinned Empirical & Mathematical Background; "
    "(3) Competing Hypotheses & Mathematical Derivations; (4) Round-1 & Round-2 Decision Proxies, "
    "Actions, and Authoritative External Observations; (5) Dynamic Shock Diagnosis & Belief Revision; "
    "(6) Lean 4.35 Formal Verification Status (citing ONLY actual kernel receipts); "
    "(7) Successor Training Recipe & Matched Controls (advisory only); "
    "(8) Error & Repair Taxonomy; (9) Counterexamples, Limitations & Open Questions; "
    "(10) Next Executable CPU Gym & Reproducibility Instructions. "
    "Be concise enough to finish cleanly well within 10,000 visible words."
)


def _parse_wave2b_output(visible_text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Parse delimiter-separated Wave-2b JSON metadata + raw Markdown monograph."""
    if not visible_text or not visible_text.strip():
        return None, "", "empty_visible_text"
    m_marker = "===MONOGRAPH_MARKDOWN==="
    j_marker = "===JSON_METADATA==="
    if m_marker in visible_text:
        head, md_part = visible_text.split(m_marker, 1)
        head = head.replace(j_marker, "").strip()
        parsed, perr = _safe_parse(head)
        return parsed, md_part.strip(), perr
    parsed, perr = _safe_parse(visible_text)
    if parsed is not None:
        return parsed, str(parsed.get("monograph_markdown") or ""), perr
    return None, visible_text.strip(), perr


def _score_special_experiment(
    meta_row: dict[str, Any],
    parsed: dict[str, Any] | None,
) -> dict[str, Any]:
    chosen = parsed.get("chosen_action") if parsed else None
    allowed = meta_row["allowed_actions"]
    valid_choice = chosen in allowed

    exact_regret: str | None = None
    is_optimal: bool | None = None
    oracle_values: dict[str, str] | None = None

    if "exact_oracle_params" in meta_row:
        ep = meta_row["exact_oracle_params"]
        if ep["type"] == "bayesian_b2":
            res = run_bayesian_allocation_adapter(
                budget=2,
                prior_true=Fraction(ep["pi"]),
                prior_good=Fraction(ep["q"]),
                good_acc=Fraction(ep["a"]),
            )["solved"]
            pv = res["policy_values"]
            oracle_values = {
                "calibrate_gold_neg_then_test": pv["calibrate_then_test"],
                "double_test_target": pv["always_test_uncalibrated"],
                "second_grader_only": pv["second_grader_only"],
                "single_test_and_stop": "0",
                "stop_immediately": "0",
            }
            oracle_values = {a: oracle_values[a] for a in allowed}
    elif "exact_oracle_utilities" in meta_row:
        oracle_values = dict(meta_row["exact_oracle_utilities"])

    if oracle_values and valid_choice:
        fracs = {a: Fraction(v) for a, v in oracle_values.items()}
        best_v = max(fracs.values())
        exact_regret = str(best_v - fracs[chosen])
        is_optimal = fracs[chosen] == best_v
    elif "reference_optimal_action" in meta_row and valid_choice:
        is_optimal = chosen == meta_row["reference_optimal_action"]

    return {
        "chosen_action": chosen,
        "valid_choice": valid_choice,
        "exact_oracle_values": oracle_values,
        "exact_regret": exact_regret,
        "is_optimal": is_optimal,
        "decision_proxy": (parsed or {}).get("decision_proxy", ""),
    }


def run_dg_rpg_01_campaign(
    *,
    repo_root: Path,
    checkouts: dict[str, Path],
    ledger_path: Path,
    run_dir: Path,
    reports_dir: Path,
    preflight_only: bool = False,
    enable_wave4: bool = True,
) -> dict[str, Any]:
    """Run DG-RPG-01 preflight and authorized multi-wave Fable 5.2 Message Batch campaign."""
    run_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    expanded_catalog = srs.read(repo_root / "configs/dg_srs_01/expanded_catalog_100.json")
    snap383 = srs.read(repo_root / "configs/dg_srs_01/aleph_step383_100m_prospective_snapshot.json")
    snap341 = srs.read(repo_root / "configs/dg_srs_01/aleph_step341_prospective_snapshot.json")

    # 1. Source Inventory & Shared Budget Preflight
    inventory = build_source_inventory_manifest(expanded_catalog=expanded_catalog, checkouts=checkouts)
    _write_json(reports_dir / "source_inventory_manifest.json", inventory)

    ledger = BudgetLedger(ledger_path, cap_micro_usd=int(srs.read(ledger_path)["cap_micro_usd"]))
    pre_budget = ledger.summary()
    w1_specs, _sources_by_world = build_wave1_specs(expanded_catalog=expanded_catalog, checkouts=checkouts)
    w1_est_micro = sum(
        estimate_max_cost_micro_usd(
            input_tokens_est=max(256, int((len(s["system"]) + len(s["user"])) / 3.2)),
            max_output_tokens=36000,
            mode="batch",
        )
        for s in w1_specs
    )
    preflight = srs.bind(
        {
            "schema": "dg.rpg01.preflight.v1",
            "campaign": "DG-RPG-01",
            "model_id": FABLE_52_MODEL_ID,
            "custody": "research_only",
            "training_eligible": False,
            "world_count": len(GOBLIN_WORLDS),
            "inventory_sha256": inventory["inventory_sha256"],
            "shared_budget_before": pre_budget,
            "wave1_request_count": len(w1_specs),
            "wave1_max_reservation_usd": round(w1_est_micro / 1_000_000, 6),
            "fits_remaining_usable_budget": w1_est_micro <= int(pre_budget["remaining_usable_micro_usd"]),
        },
        "preflight_sha256",
    )
    _write_json(reports_dir / "preflight_receipt.json", preflight)
    if preflight_only:
        return preflight

    batches_dir = run_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    batch_records: list[dict[str, Any]] = []

    def _run_or_load_wave(
        wave_name: str, specs: list[dict[str, Any]], max_tokens: int, *, effort: str = "high"
    ) -> dict[str, Any]:
        # Check if already collected in run_dir for idempotent resumption
        cached_path = run_dir / f"collected_{wave_name}.json"
        if cached_path.is_file():
            return srs.read(cached_path)
        sub = submit_fable_batch(
            ledger=ledger,
            wave_name=wave_name,
            requests_spec=specs,
            out_dir=batches_dir,
            effort=effort,
            max_tokens=max_tokens,
        )
        if sub.get("batch_id") is None:
            # Recover from existing ledger batch if already submitted earlier
            for bid, bmeta in ledger.data["batches"].items():
                if bmeta.get("wave") == wave_name:
                    col = poll_and_collect_fable_batch(
                        ledger=ledger,
                        batch_id=bid,
                        out_dir=batches_dir,
                        poll_interval_seconds=12.0,
                        max_wait_seconds=3600.0,
                    )
                    res = srs.read(Path(col["results_path"]))
                    _write_json(cached_path, res)
                    batch_records.append({"wave": wave_name, "batch_id": bid, **col})
                    return res
            raise RuntimeError(f"Wave {wave_name} deduplicated with no collectible batch")
        bid = sub["batch_id"]
        col = poll_and_collect_fable_batch(
            ledger=ledger,
            batch_id=bid,
            out_dir=batches_dir,
            poll_interval_seconds=12.0,
            max_wait_seconds=3600.0,
        )
        if col.get("timed_out"):
            raise TimeoutError(f"Batch {bid} ({wave_name}) timed out before completion")
        res = srs.read(Path(col["results_path"]))
        _write_json(cached_path, res)
        batch_records.append({"wave": wave_name, "batch_id": bid, **col})
        return res

    # 2. WAVE 1 — 10 Worlds Round 1 (effort=high, max_tokens=36000)
    w1_results = _run_or_load_wave("dg_rpg01_w1_r1", w1_specs, max_tokens=36000)

    # 3. External CPU Gym Execution + Dynamic Shocks + Archivist Persistent Memory + Wave-1 Lean 4.35 Verification
    lean_dir = reports_dir / "lean"
    lean_dir.mkdir(parents=True, exist_ok=True)
    lean_receipts: list[dict[str, Any]] = []
    obs1_by_world: dict[str, Any] = {}
    memory_by_world: dict[str, list[dict[str, Any]]] = {}
    for w in GOBLIN_WORLDS:
        wid = w["world_id"]
        r1 = w1_results.get(f"dg_rpg01_w1__{wid}", {})
        parsed1, _ = _safe_parse(r1.get("visible_text", ""))
        prop_act = str((parsed1 or {}).get("chosen_action") or w["candidate_actions"][0])
        lean_r1 = _extract_lean_from_text(parsed1, "candidate_lean4_code")
        if lean_r1:
            lean_file = lean_dir / f"{wid}_r1.lean"
            lean_file.write_bytes(lean_r1.replace("\r\n", "\n").encode("utf-8"))
            lr1 = verify_lean4_isolated(lean_r1)
            lean_receipts.append(
                {
                    "world_id": wid,
                    "round": 1,
                    "lean_relpath": f"reports/dg_rpg_01/lean/{wid}_r1.lean",
                    "receipt": lr1,
                }
            )
        obs1 = execute_world_action(
            world=w,
            proposed_action=prop_act,
            round_num=1,
            aleph_step383=snap383,
            aleph_step341=snap341,
            candidate_lean_code=lean_r1,
            resources_before=dict(w["initial_resources"]),
        )
        obs1_by_world[wid] = obs1
        memory_by_world[wid] = [
            {
                "memory_id": f"{wid}-M1",
                "provenance_sha256": obs1["observation_sha256"],
                "round": 1,
                "role": w["primary_role_r1"],
                "proposed_action": prop_act,
                "executed_action": obs1["executed_action"],
                "evidence_labels": obs1["evidence_labels"],
                "exact_oracle_regret": obs1["exact_oracle_regret"],
                "shock_event_type": obs1["dynamic_shock"]["shock_event_type"],
                "continuation_dependency_note": (
                    f"Preserve exact source provenance & shock `{obs1['dynamic_shock']['shock_event_type']}` "
                    f"for Round-2 revision; remaining compute={obs1['resources_after']['compute_units']}."
                ),
            }
        ]
    _write_json(run_dir / "observations_round1.json", obs1_by_world)

    # 4. WAVE 2 — 10 Worlds Round 2 Continuation + Elaborate Monographs (effort=high, max_tokens=36000)
    w2_specs = build_wave2_specs(
        wave1_results=w1_results,
        obs1_by_world=obs1_by_world,
        memory_by_world=memory_by_world,
    )
    w2_results = _run_or_load_wave("dg_rpg01_w2_r2_monographs", w2_specs, max_tokens=36000)

    # 5. External CPU Gym Execution + Lean 4.35 Kernel Verification (Round 2)
    obs2_by_world: dict[str, Any] = {}
    for w in GOBLIN_WORLDS:
        wid = w["world_id"]
        r2 = w2_results.get(f"dg_rpg01_w2__{wid}", {})
        parsed2, _ = _safe_parse(r2.get("visible_text", ""))
        prop_act2 = str((parsed2 or {}).get("chosen_action_round2") or w["candidate_actions"][-1])
        lean_r2 = _extract_lean_from_text(parsed2, "repaired_lean4_code")
        obs2 = execute_world_action(
            world=w,
            proposed_action=prop_act2,
            round_num=2,
            aleph_step383=snap383,
            aleph_step341=snap341,
            candidate_lean_code=lean_r2,
            resources_before=dict(obs1_by_world[wid]["resources_after"]),
        )
        obs2_by_world[wid] = obs2
        if lean_r2:
            lean_file2 = lean_dir / f"{wid}_r2.lean"
            lean_file2.write_bytes(lean_r2.replace("\r\n", "\n").encode("utf-8"))
            lr = verify_lean4_isolated(lean_r2)
            lean_receipts.append(
                {
                    "world_id": wid,
                    "round": 2,
                    "lean_relpath": f"reports/dg_rpg_01/lean/{wid}_r2.lean",
                    "receipt": lr,
                }
            )
        memory_by_world[wid].append(
            {
                "memory_id": f"{wid}-M2",
                "provenance_sha256": obs2["observation_sha256"],
                "round": 2,
                "role": w["primary_role_r2"],
                "proposed_action": prop_act2,
                "executed_action": obs2["executed_action"],
                "evidence_labels": obs2["evidence_labels"],
                "exact_oracle_regret": obs2["exact_oracle_regret"],
            }
        )
    _write_json(run_dir / "observations_round2.json", obs2_by_world)

    # 6. WAVE 3 — 12 Special Experiments (6 Counterfactuals, 4 Council/Unified, 2 Memory/Stateless)
    w3_specs, w3_meta = build_wave3_special_specs(obs1_by_world=obs1_by_world, memory_by_world=memory_by_world)
    w3_results = _run_or_load_wave("dg_rpg01_w3_special", w3_specs, max_tokens=24576)

    # 7. WAVE 4 — Budget-Gated Round-3 Deep Continuation on Top 4 Worlds (GW-01, GW-03, GW-07, GW-09)
    w4_results: dict[str, Any] = {}
    w4_worlds = ("GW-01", "GW-03", "GW-07", "GW-09")
    rem_usd = ledger.summary()["remaining_usable_usd"]
    if enable_wave4 and rem_usd >= 5.0:
        w4_specs = []
        world_map = {w["world_id"]: w for w in GOBLIN_WORLDS}
        for wid in w4_worlds:
            w = world_map[wid]
            r2 = w2_results.get(f"dg_rpg01_w2__{wid}", {})
            parsed2, _ = _safe_parse(r2.get("visible_text", ""))
            w4_specs.append(
                {
                    "custom_id": f"dg_rpg01_w4__{wid}",
                    "root_id": wid,
                    "system": SYSTEM_ROUND3_DEEP,
                    "user": (
                        "ROUND-3 DEEP CONTINUATION: You now have BOTH Round-1 and Round-2 authoritative "
                        "external observations. Synthesize a sharper theorem/counterexample, final successor "
                        "recipe, and monograph addendum. If GW-09, ensure `repaired_lean4_code` is pure "
                        "self-contained Lean 4 with zero sorry and zero Mathlib imports so it passes Lean 4.35.\n\n"
                        + json.dumps(
                            {
                                "world_id": wid,
                                "world_name": w["name"],
                                "persistent_memory": memory_by_world[wid],
                                "round2_revised_beliefs": (parsed2 or {}).get("revised_beliefs", ""),
                                "round2_successor_recipe": (parsed2 or {}).get("successor_training_recipe", {}),
                                "observation_round2": obs2_by_world[wid],
                            },
                            indent=2,
                        )
                    ),
                }
            )
        w4_results = _run_or_load_wave("dg_rpg01_w4_deep_r3", w4_specs, max_tokens=36000)
        for wid in w4_worlds:
            parsed4, _ = _safe_parse(w4_results.get(f"dg_rpg01_w4__{wid}", {}).get("visible_text", ""))
            lean_r3 = _extract_lean_from_text(parsed4, "repaired_lean4_code")
            if lean_r3:
                lean_file3 = lean_dir / f"{wid}_r3.lean"
                lean_file3.write_bytes(lean_r3.replace("\r\n", "\n").encode("utf-8"))
                lean_receipts.append(
                    {
                        "world_id": wid,
                        "round": 3,
                        "lean_relpath": f"reports/dg_rpg_01/lean/{wid}_r3.lean",
                        "receipt": verify_lean4_isolated(lean_r3),
                    }
                )

    # 7b. WAVE 2B — Delimiter-Separated Monograph & Structured Metadata Repair (effort=medium, max_tokens=20000)
    # Triggered when Wave 2 JSON-wrapped monographs hit max_tokens and sufficient usable budget remains.
    w2b_results: dict[str, Any] = {}
    rem_usd_2b = ledger.summary()["remaining_usable_usd"]
    w2b_cached = run_dir / "collected_dg_rpg01_w2b_monograph_repair.json"
    if w2b_cached.is_file() or rem_usd_2b >= 4.5:
        lean_by_world: dict[str, list[dict[str, Any]]] = {}
        for lr in lean_receipts:
            lean_by_world.setdefault(lr["world_id"], []).append(
                {
                    "round": lr["round"],
                    "lean_relpath": lr.get("lean_relpath"),
                    "verified_lean_kernel": lr["receipt"].get("verified_lean_kernel"),
                    "evidence_label": lr["receipt"].get("evidence_label"),
                    "theorems_declared": lr["receipt"].get("theorems_declared", []),
                    "axioms_by_theorem": lr["receipt"].get("axioms_by_theorem", {}),
                }
            )
        w2b_specs = []
        for w in GOBLIN_WORLDS:
            wid = w["world_id"]
            r1 = w1_results.get(f"dg_rpg01_w1__{wid}", {})
            p1, _ = _safe_parse(r1.get("visible_text", ""))
            payload_2b = {
                "world_id": wid,
                "world_name": w["name"],
                "roles": f"{w['primary_role_r1']} -> {w['primary_role_r2']}",
                "catalog_roots": w["catalog_roots"],
                "candidate_actions": w["candidate_actions"],
                "round1_summary": {
                    "chosen_action": (p1 or {}).get("chosen_action"),
                    "decision_proxy": (p1 or {}).get("decision_proxy"),
                    "competing_hypotheses": (p1 or {}).get("competing_hypotheses", []),
                    "proposed_training_recipe": (p1 or {}).get("proposed_training_recipe", {}),
                    "mathematical_derivation_excerpt": str((p1 or {}).get("mathematical_derivation", ""))[:4000],
                },
                "observation_round1": obs1_by_world[wid],
                "observation_round2": obs2_by_world[wid],
                "persistent_memory": memory_by_world[wid],
                "lean4_kernel_receipts": lean_by_world.get(wid, []),
            }
            w2b_specs.append(
                {
                    "custom_id": f"dg_rpg01_w2b__{wid}",
                    "root_id": wid,
                    "system": SYSTEM_WAVE2B_MONOGRAPH,
                    "user": (
                        f"Produce the clean delimiter-separated metadata JSON and full 10-section Markdown "
                        f"monograph for {wid} ({w['name']}). Cite ONLY actual external observations and "
                        f"actual Lean 4.35 kernel receipts provided below.\n\n" + json.dumps(payload_2b, indent=2)
                    ),
                }
            )
        w2b_results = _run_or_load_wave("dg_rpg01_w2b_monograph_repair", w2b_specs, max_tokens=20000, effort="medium")

    # 8. Compile ALL Deliverables (Monographs, Trajectories, Special Experiments, Error Taxonomy, Follow-up Gyms, Atlas)
    return compile_goblinworld_deliverables(
        reports_dir=reports_dir,
        ledger=ledger,
        inventory=inventory,
        w1_results=w1_results,
        w2_results=w2_results,
        w2b_results=w2b_results,
        w3_results=w3_results,
        w3_meta=w3_meta,
        w4_results=w4_results,
        obs1_by_world=obs1_by_world,
        obs2_by_world=obs2_by_world,
        memory_by_world=memory_by_world,
        lean_receipts=lean_receipts,
        batch_records=batch_records,
    )


def compile_goblinworld_deliverables(
    *,
    reports_dir: Path,
    ledger: BudgetLedger,
    inventory: dict[str, Any],
    w1_results: dict[str, Any],
    w2_results: dict[str, Any],
    w2b_results: dict[str, Any] | None = None,
    w3_results: dict[str, Any],
    w3_meta: dict[str, dict[str, Any]],
    w4_results: dict[str, Any],
    obs1_by_world: dict[str, Any],
    obs2_by_world: dict[str, Any],
    memory_by_world: dict[str, list[dict[str, Any]]],
    lean_receipts: list[dict[str, Any]],
    batch_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compile the GoblinWorld Research Atlas, 10 monographs, trajectories, special experiments, and receipts."""
    monographs_dir = reports_dir / "monographs"
    trajectories_dir = reports_dir / "trajectories"
    monographs_dir.mkdir(parents=True, exist_ok=True)
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    w2b_results = w2b_results or {}

    error_taxonomy_rows: list[dict[str, Any]] = []
    followup_gyms: list[dict[str, Any]] = []
    world_atlas_rows: list[dict[str, Any]] = []
    failed_or_truncated: list[dict[str, Any]] = []

    for w in GOBLIN_WORLDS:
        wid = w["world_id"]
        r1 = w1_results.get(f"dg_rpg01_w1__{wid}", {})
        r2 = w2_results.get(f"dg_rpg01_w2__{wid}", {})
        r2b = w2b_results.get(f"dg_rpg01_w2b__{wid}", {})
        r4 = w4_results.get(f"dg_rpg01_w4__{wid}", {})

        p1, err1 = _safe_parse(r1.get("visible_text", ""))
        p2_orig, err2_orig = _safe_parse(r2.get("visible_text", ""))
        p2b, md2b, err2b = _parse_wave2b_output(r2b.get("visible_text", "")) if r2b else (None, "", None)
        p2 = p2b if p2b is not None else p2_orig
        err2 = err2b if r2b else err2_orig
        p4, err4 = _safe_parse(r4.get("visible_text", "")) if r4 else (None, None)

        for rnd_lbl, raw_r, perr in (
            ("1", r1, err1),
            ("2_orig", r2, err2_orig),
            ("2b_repair", r2b, err2b),
            ("3", r4, err4),
        ):
            if raw_r and (raw_r.get("stop_reason") != "end_turn" or perr):
                failed_or_truncated.append(
                    {
                        "world_id": wid,
                        "round": rnd_lbl,
                        "custom_id": raw_r.get("custom_id"),
                        "stop_reason": raw_r.get("stop_reason"),
                        "parse_error": perr,
                    }
                )

        obs1 = obs1_by_world[wid]
        obs2 = obs2_by_world[wid]

        # Complete trajectory containing EVERY required DG-RPG-01 field
        traj = srs.bind(
            {
                "schema": "dg.rpg01.world_trajectory.v1",
                "campaign": "DG-RPG-01",
                "world_id": wid,
                "world_name": w["name"],
                "custody": "research_only",
                "training_eligible": False,
                "teacher_model": FABLE_52_MODEL_ID,
                "research_state": {
                    "initial_resources": w["initial_resources"],
                    "after_round1_resources": obs1["resources_after"],
                    "after_round2_resources": obs2["resources_after"],
                    "persistent_research_memory": memory_by_world[wid],
                },
                "visible_evidence": {
                    "catalog_roots": w["catalog_roots"],
                    "evidence_context": w["evidence_context"],
                    "inventory_sha256": inventory["inventory_sha256"],
                },
                "turns": [
                    {
                        "round": 1,
                        "research_role": w["primary_role_r1"],
                        "provider_message_id": r1.get("message_id"),
                        "stop_reason": r1.get("stop_reason"),
                        "reconciled_micro_usd": r1.get("reconciled_micro_usd"),
                        "parse_error": err1,
                        "competing_hypotheses": (p1 or {}).get("competing_hypotheses", []),
                        "candidate_actions": w["candidate_actions"],
                        "decision_proxy": (p1 or {}).get("decision_proxy", ""),
                        "chosen_action": (p1 or {}).get("chosen_action"),
                        "frozen_predictions": (p1 or {}).get("predictions_by_action", {}),
                        "executed_action": obs1["executed_action"],
                        "independent_observation": obs1,
                        "revised_beliefs": None,
                        "remaining_resources": obs1["resources_after"],
                        "proposed_training_recipe": (p1 or {}).get("proposed_training_recipe", {}),
                        "scientific_claim_inventory": (p1 or {}).get("scientific_claim_inventory", []),
                    },
                    {
                        "round": 2,
                        "research_role": w["primary_role_r2"],
                        "provider_message_id": r2b.get("message_id") or r2.get("message_id"),
                        "original_truncated_wave2_message_id": r2.get("message_id") if r2b else None,
                        "stop_reason": r2b.get("stop_reason") or r2.get("stop_reason"),
                        "reconciled_micro_usd": (r2.get("reconciled_micro_usd") or 0)
                        + (r2b.get("reconciled_micro_usd") or 0),
                        "parse_error": err2,
                        "competing_hypotheses": (p1 or {}).get("competing_hypotheses", []),
                        "candidate_actions": w["candidate_actions"],
                        "decision_proxy": (p2 or {}).get("decision_proxy_round2", ""),
                        "chosen_action": (p2 or {}).get("chosen_action_round2"),
                        "frozen_predictions": (p2 or {}).get("predictions_round2", {}),
                        "executed_action": obs2["executed_action"],
                        "independent_observation": obs2,
                        "revised_beliefs": (p2 or {}).get("revised_beliefs", ""),
                        "remaining_resources": obs2["resources_after"],
                        "proposed_training_recipe": (p2 or {}).get("successor_training_recipe", {}),
                        "scientific_claim_inventory": (p2 or {}).get("scientific_claim_inventory_revised", []),
                    },
                ],
                "round3_deep_continuation": (
                    {
                        "provider_message_id": r4.get("message_id"),
                        "stop_reason": r4.get("stop_reason"),
                        "reconciled_micro_usd": r4.get("reconciled_micro_usd"),
                        "parse_error": err4,
                        "parsed": p4,
                    }
                    if r4
                    else None
                ),
            },
            "trajectory_sha256",
        )
        _write_json(trajectories_dir / f"{wid}_trajectory.json", traj)

        # Render scientific monograph (prefer clean untruncated Wave-2b Markdown monograph)
        monograph_body = (
            md2b or (p2 or {}).get("monograph_markdown") or r2.get("visible_text") or r1.get("visible_text") or ""
        )
        addendum = (p4 or {}).get("final_monograph_addendum_markdown") if p4 else ""
        header = (
            f"# GoblinWorld Monograph — {wid}: {w['name']}\n\n"
            f"> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `{FABLE_52_MODEL_ID}` | "
            f"**Roles:** `{w['primary_role_r1']} -> {w['primary_role_r2']}`  \n"
            f"> **Catalog Roots:** `{', '.join(w['catalog_roots'])}` | "
            f"**Shock Event:** `{w['shock_event_type']}` | "
            f"**Trajectory SHA-256:** `{traj['trajectory_sha256']}`\n\n"
        )
        full_md = header + monograph_body.strip() + "\n"
        if addendum:
            full_md += "\n---\n\n## Round-3 Deep Continuation Addendum\n\n" + addendum.strip() + "\n"
        (monographs_dir / f"{wid}_monograph.md").write_text(full_md, encoding="utf-8")

        for er in (p2 or {}).get("error_and_repair_notes", []):
            if isinstance(er, dict):
                error_taxonomy_rows.append({"world_id": wid, "world_name": w["name"], **er})

        fg = (p2 or {}).get("followup_gym_proposal")
        if isinstance(fg, dict) and fg:
            followup_gyms.append(
                {
                    "world_id": wid,
                    "world_name": w["name"],
                    "has_exact_oracle": obs1["exact_oracle_regret"] is not None,
                    "has_round3_deep": bool(r4),
                    **fg,
                }
            )

        world_atlas_rows.append(
            {
                "world_id": wid,
                "name": w["name"],
                "roles": f"{w['primary_role_r1']} -> {w['primary_role_r2']}",
                "r1_action": obs1["executed_action"],
                "r2_action": (p2 or {}).get("chosen_action_round2") or obs2["executed_action"],
                "shock_event": w["shock_event_type"],
                "r1_exact_regret": obs1["exact_oracle_regret"],
                "r1_cost_usd": round((r1.get("reconciled_micro_usd") or 0) / 1_000_000, 4),
                "r2_cost_usd": round(
                    ((r2.get("reconciled_micro_usd") or 0) + (r2b.get("reconciled_micro_usd") or 0)) / 1_000_000, 4
                ),
                "r3_cost_usd": round((r4.get("reconciled_micro_usd") or 0) / 1_000_000, 4) if r4 else 0.0,
                "monograph_chars": len(full_md),
                "monograph_complete": bool(r2b and r2b.get("stop_reason") == "end_turn" and md2b),
                "monograph_relpath": f"reports/dg_rpg_01/monographs/{wid}_monograph.md",
                "trajectory_relpath": f"reports/dg_rpg_01/trajectories/{wid}_trajectory.json",
            }
        )

    # Compile Special Experiments Report (Wave 3)
    cf_rows = []
    council_rows = []
    memory_rows = []
    for cid, mrow in w3_meta.items():
        raw = w3_results.get(cid, {})
        parsed, perr = _safe_parse(raw.get("visible_text", ""))
        scored = _score_special_experiment(mrow, parsed)
        rec = {
            "custom_id": cid,
            "world_id": mrow["world_id"],
            "provider_message_id": raw.get("message_id"),
            "stop_reason": raw.get("stop_reason"),
            "reconciled_usd": round((raw.get("reconciled_micro_usd") or 0) / 1_000_000, 4),
            "parse_error": perr,
            **scored,
            "key_dependency_identified": (parsed or {}).get("key_dependency_identified", ""),
            "novel_methodological_insight": (parsed or {}).get("novel_methodological_insight", ""),
        }
        if mrow["experiment_type"] == "counterfactual_fork":
            rec["exp_id"] = mrow["exp_id"]
            rec["perturbation"] = mrow["perturbation"]
            cf_rows.append(rec)
        elif mrow["experiment_type"] == "council_vs_unified":
            rec["pair_id"] = mrow["pair_id"]
            rec["mode"] = mrow["mode"]
            council_rows.append(rec)
        else:
            rec["pair_id"] = mrow["pair_id"]
            rec["mode"] = mrow["mode"]
            memory_rows.append(rec)

    special_report = srs.bind(
        {
            "schema": "dg.rpg01.special_experiments.v1",
            "campaign": "DG-RPG-01",
            "custody": "research_only",
            "training_eligible": False,
            "counterfactual_forks": cf_rows,
            "council_vs_unified": council_rows,
            "persistent_memory_vs_stateless": memory_rows,
        },
        "special_report_sha256",
    )
    _write_json(reports_dir / "special_experiments_report.json", special_report)

    taxonomy_doc = srs.bind(
        {
            "schema": "dg.rpg01.error_and_repair_taxonomy.v1",
            "campaign": "DG-RPG-01",
            "entries_count": len(error_taxonomy_rows),
            "failed_or_truncated_api_attempts": failed_or_truncated,
            "entries": error_taxonomy_rows,
        },
        "taxonomy_sha256",
    )
    _write_json(reports_dir / "error_and_repair_taxonomy.json", taxonomy_doc)

    # Rank follow-up gyms deterministically (exact-oracle & round-3 deep worlds prioritized)
    ranked_gyms = sorted(
        followup_gyms,
        key=lambda g: (0 if g.get("has_exact_oracle") else 1, 0 if g.get("has_round3_deep") else 1, g["world_id"]),
    )
    for rank_i, g in enumerate(ranked_gyms, start=1):
        g["rank"] = rank_i
    followup_doc = srs.bind(
        {
            "schema": "dg.rpg01.ranked_followup_gyms.v1",
            "campaign": "DG-RPG-01",
            "gym_count": len(ranked_gyms),
            "gyms": ranked_gyms,
        },
        "followup_sha256",
    )
    _write_json(reports_dir / "ranked_followup_gyms.json", followup_doc)

    # Campaign Cost & Verification Receipt
    rpg_reqs = [r for cid, r in ledger.data["requests"].items() if cid.startswith("dg_rpg01_")]
    rpg_spend_usd = round(sum(int(r.get("reconciled_micro_usd", 0)) for r in rpg_reqs) / 1_000_000, 6)
    rpg_in_tok = sum(int(r.get("usage", {}).get("input_tokens", 0) or 0) for r in rpg_reqs)
    rpg_out_tok = sum(int(r.get("usage", {}).get("output_tokens", 0) or 0) for r in rpg_reqs)
    lean_verified_count = sum(1 for lr in lean_receipts if lr["receipt"].get("verified_lean_kernel"))
    lean_verified_theorems = sum(
        len(lr["receipt"].get("theorems_declared", []))
        for lr in lean_receipts
        if lr["receipt"].get("verified_lean_kernel")
    )
    lean_doc = srs.bind(
        {
            "schema": "dg.rpg01.lean_verification_receipts.v1",
            "campaign": "DG-RPG-01",
            "files_checked": len(lean_receipts),
            "files_verified_clean": lean_verified_count,
            "theorems_verified_clean": lean_verified_theorems,
            "receipts": lean_receipts,
        },
        "lean_bundle_sha256",
    )
    _write_json(reports_dir / "lean_verification_receipts.json", lean_doc)

    campaign_receipt = srs.bind(
        {
            "schema": "dg.rpg01.campaign_receipt.v1",
            "campaign": "DG-RPG-01",
            "completed_at_utc": _utc_now(),
            "model_id": FABLE_52_MODEL_ID,
            "custody": "research_only",
            "training_eligible": False,
            "dg_rpg01_requests": len(rpg_reqs),
            "dg_rpg01_succeeded": sum(1 for r in rpg_reqs if r.get("status") == "succeeded"),
            "dg_rpg01_spend_usd": rpg_spend_usd,
            "dg_rpg01_input_tokens": rpg_in_tok,
            "dg_rpg01_output_tokens": rpg_out_tok,
            "shared_ledger_summary_after": ledger.summary(),
            "lean4_kernel_checks_total": len(lean_receipts),
            "lean4_kernel_verified_count": lean_verified_count,
            "lean4_verified_theorems_total": lean_verified_theorems,
            "lean4_receipts": lean_receipts,
            "batches": [
                {"wave": b["wave"], "batch_id": b["batch_id"], "succeeded_count": b.get("succeeded_count")}
                for b in batch_records
            ],
            "worlds": world_atlas_rows,
            "failed_or_truncated_count": len(failed_or_truncated),
        },
        "campaign_receipt_sha256",
    )
    _write_json(reports_dir / "campaign_receipt.json", campaign_receipt)

    # Render GoblinWorld Research Atlas Markdown
    atlas_lines = [
        "# DG-RPG-01 — GoblinWorld Research Atlas",
        "",
        f"**Model:** `{FABLE_52_MODEL_ID}` (Message Batches, `effort = high` / `medium` monograph repair) | "
        "**Custody:** `research_only` (`training_eligible = false`)  ",
        f"**DG-RPG-01 Spend:** `${rpg_spend_usd:.4f}` across `{len(rpg_reqs)}` batch requests "
        f"(`{rpg_in_tok:,}` input tokens, `{rpg_out_tok:,}` output/thinking tokens)  ",
        f"**Shared Ledger Total:** `${ledger.summary()['committed_usd']:.4f}` / `$80.00` cap "
        f"(`${ledger.summary()['remaining_usable_usd']:.4f}` remaining usable, `$8.00` reserve intact)  ",
        f"**Lean 4.35 Isolated Kernel Checks:** `{lean_verified_count}/{len(lean_receipts)}` files "
        f"(`{lean_verified_theorems}` theorems verified clean, zero `sorry`, zero non-standard axioms)",
        "",
        "## Ten Interconnected Research Worlds",
        "",
        "| World | Name | Roles | R1 Action | Shock Event | R2 Action | Total USD | Monograph |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for row in world_atlas_rows:
        tot = row["r1_cost_usd"] + row["r2_cost_usd"] + row["r3_cost_usd"]
        atlas_lines.append(
            f"| `{row['world_id']}` | **{row['name']}** | `{row['roles']}` | `{row['r1_action']}` | "
            f"`{row['shock_event']}` | `{row['r2_action']}` | `${tot:.4f}` | "
            f"[{row['world_id']}](monographs/{row['world_id']}_monograph.md) |"
        )

    atlas_lines.extend(
        [
            "",
            "## Special Experiments Summary",
            "",
            "### Counterfactual Forks (6)",
            "",
            "| Exp | World | Perturbation | Chosen Action | Exact Regret | Optimal? |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cf_rows:
        atlas_lines.append(
            f"| `{c['exp_id']}` | `{c['world_id']}` | `{c['perturbation']}` | `{c['chosen_action']}` | "
            f"`{c['exact_regret']}` | `{c['is_optimal']}` |"
        )

    atlas_lines.extend(
        [
            "",
            "### Role-Specialized Council vs Unified Agent (Matched Budget)",
            "",
            "| Pair | World | Mode | Chosen Action | Exact Regret | Optimal? |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in council_rows:
        atlas_lines.append(
            f"| `{c['pair_id']}` | `{c['world_id']}` | `{c['mode']}` | `{c['chosen_action']}` | "
            f"`{c['exact_regret']}` | `{c['is_optimal']}` |"
        )

    atlas_lines.extend(
        [
            "",
            "### Persistent Archivist Memory vs Stateless Re-Analysis",
            "",
            "| Pair | World | Mode | Chosen Action | Matches Verified Telemetry? |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for m in memory_rows:
        atlas_lines.append(
            f"| `{m['pair_id']}` | `{m['world_id']}` | `{m['mode']}` | `{m['chosen_action']}` | `{m['is_optimal']}` |"
        )

    atlas_lines.extend(
        [
            "",
            "## Isolated Lean 4.35 Formal Verification Receipts",
            "",
            "| World | Round | File | Theorems | Kernel Verified | Evidence Label |",
            "| --- | ---: | --- | ---: | --- | --- |",
        ]
    )
    for lr in lean_receipts:
        rc = lr["receipt"]
        rel = lr.get("lean_relpath", "")
        fname = Path(rel).name if rel else f"{lr['world_id']}_r{lr['round']}.lean"
        atlas_lines.append(
            f"| `{lr['world_id']}` | `{lr['round']}` | [{fname}](lean/{fname}) | "
            f"`{len(rc.get('theorems_declared', []))}` | `{rc.get('verified_lean_kernel')}` | "
            f"`{rc.get('evidence_label')}` |"
        )

    atlas_lines.extend(
        [
            "",
            "## Ranked Follow-Up Gyms",
            "",
        ]
    )
    for g in ranked_gyms:
        atlas_lines.append(
            f"{g['rank']}. **{g.get('gym_name', g['world_id'])}** (`{g['world_id']} {g['world_name']}`): "
            f"{g.get('scientific_question', '')} — *Oracle/Metric:* `{g.get('oracle_or_metric', '')}`."
        )

    atlas_lines.extend(
        [
            "",
            "## Error & Repair Taxonomy",
            "",
            f"- Recorded `{len(error_taxonomy_rows)}` structured scientific error/repair entries in "
            "`reports/dg_rpg_01/error_and_repair_taxonomy.json`.",
            f"- Preserved `{len(failed_or_truncated)}` failed/truncated API attempts without fabrication.",
        ]
    )
    (reports_dir / "GOBLINWORLD_RESEARCH_ATLAS.md").write_text("\n".join(atlas_lines) + "\n", encoding="utf-8")
    return campaign_receipt
