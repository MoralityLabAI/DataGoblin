"""DG-SRS-01 Research-Decision Benchmark, Private Confirmation Stewardship & Open-Teacher Lane.

Public Git contains ONLY `train_discovery` (16 tasks) and `dev_eval` (8 tasks).
Confirmation roots are NEVER stored in public Git; instead, fresh privately
stewarded confirmation roots (16 exact analytical oracle tasks, strictly
family-disjoint from all public families) are generated into gitignored local
private custody (`runs/dg_srs_cotp_01_private/confirmation_roots_sealed.json`)
with only a blinded cryptographic commitment manifest committed to Git.

Every public task explicitly declares its `utility_provenance`:
  - `exact_analytical_finite_oracle`
  - `constructed_mechanistic_control_cpu`
  - `hand_coded_stylized_rubric_utility`
Never mislabels stylized utilities as exact oracles.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.allocation_v3 import (
    BayesianChannelSpec,
    solve_bayesian_allocation,
)

SCHEMA = "dg.srs01.decision_benchmark.v2"

# 24 PUBLIC source-grounded multi-action research-decision tasks across 6 domains.
# Public splits ONLY: `train_discovery` (16) and `dev_eval` (8).
# Confirmation roots are privately stewarded outside Git (see provision_private_confirmation_roots).
BENCHMARK_TASKS: list[dict[str, Any]] = [
    # ==================== TRAIN_DISCOVERY (16 tasks) ====================
    {
        "task_id": "SRSB-001",
        "domain": "training_objectives",
        "family": "stepwise_credit",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "rlt_rotation_cpu_control",
        "utility_provenance": "constructed_mechanistic_control_cpu",
        "prompt": (
            "A 2-visit weight-tied recurrent model reaches 864/864 in-distribution "
            "but degrades at 3 visits OOD. You have budget=4 runs. Choose the objective "
            "most likely to improve depth-3 OOD accuracy beyond extra loss weight."
        ),
        "actions": ["terminal_only", "terminal_repeated", "stepwise_exact", "stepwise_shuffled"],
        "utilities": {
            "terminal_only": "1000/1000",
            "terminal_repeated": "195/1000",
            "stepwise_exact": "1000/1000",
            "stepwise_shuffled": "78/1000",
        },
        "greedy_action": "terminal_repeated",
    },
    {
        "task_id": "SRSB-002",
        "domain": "training_objectives",
        "family": "stepwise_credit",
        "split": "train_discovery",
        "budget_units": 3,
        "oracle_type": "stylized_rlt_partial_labels",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "Intermediate step labels are unavailable for 60% of trajectories, while "
            "exact final answers are available. A repeated-terminal loss previously "
            "caused late-visit collapse. Pick the lowest-regret objective under budget=3."
        ),
        "actions": [
            "terminal_repeated_all",
            "masked_stepwise_plus_terminal",
            "stepwise_random_proxy",
            "terminal_only_high_lr",
        ],
        "utilities": {
            "terminal_repeated_all": "9/20",
            "masked_stepwise_plus_terminal": "17/20",
            "stepwise_random_proxy": "5/20",
            "terminal_only_high_lr": "11/20",
        },
        "greedy_action": "terminal_only_high_lr",
    },
    {
        "task_id": "SRSB-003",
        "domain": "training_objectives",
        "family": "value_aware_memory",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "exact_dg2_002_revocation",
        "utility_provenance": "exact_analytical_finite_oracle",
        "prompt": (
            "Two histories obs(A,1) and obs(B,1) share identical marginal posterior 5/8 "
            "under a 1-bit bottleneck, yet have opposite optimal actions under delayed "
            "revocation. Choose the training loss that eliminates the 1/32 decision regret floor."
        ),
        "actions": [
            "next_token_ce_only",
            "predictive_posterior_aux",
            "value_aware_continuation_aux",
            "shuffled_value_aux",
        ],
        "utilities": {
            "next_token_ce_only": "1/16",
            "predictive_posterior_aux": "1/16",
            "value_aware_continuation_aux": "3/32",
            "shuffled_value_aux": "0/1",
        },
        "greedy_action": "predictive_posterior_aux",
    },
    {
        "task_id": "SRSB-004",
        "domain": "training_objectives",
        "family": "value_aware_memory",
        "split": "train_discovery",
        "budget_units": 2,
        "oracle_type": "exact_dg2_013_xor_ce",
        "utility_provenance": "exact_analytical_finite_oracle",
        "prompt": (
            "On CE(1/100) XOR latent memory with hidden dim=16, predictive bottleneck "
            "training hits 49/100 decision regret despite near-zero prediction NLL. "
            "Pick the objective upgrade under budget=2."
        ),
        "actions": [
            "double_predictive_weight",
            "value_aware_q_head",
            "wider_embedding_only",
            "cosine_lr_only",
        ],
        "utilities": {
            "double_predictive_weight": "51/100",
            "value_aware_q_head": "100/100",
            "wider_embedding_only": "51/100",
            "cosine_lr_only": "51/100",
        },
        "greedy_action": "double_predictive_weight",
    },
    {
        "task_id": "SRSB-005",
        "domain": "architectures",
        "family": "lbf_proposer_vs_depth",
        "split": "train_discovery",
        "budget_units": 5,
        "oracle_type": "stylized_lbf19_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "In a Lean/LBF proof-search benchmark, increasing recurrent visits from 2 to 6 "
            "yields 0% closure gain because valid proofs are absent from the top-K candidate "
            "pool (pool coverage 38%). Budget=5. Choose the highest-value action."
        ),
        "actions": [
            "increase_visits_to_8",
            "expand_candidate_retrieval_pool",
            "train_deeper_mlp_head",
            "add_dropout",
        ],
        "utilities": {
            "increase_visits_to_8": "7/20",
            "expand_candidate_retrieval_pool": "18/20",
            "train_deeper_mlp_head": "8/20",
            "add_dropout": "6/20",
        },
        "greedy_action": "increase_visits_to_8",
    },
    {
        "task_id": "SRSB-006",
        "domain": "architectures",
        "family": "lbf_proposer_vs_depth",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "stylized_lbf19_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "Pool coverage is now 88%, but verified closure is 41% due to slow verifier "
            "calls (18 calls/task) and poor candidate ordering. Budget=4. Choose the "
            "architectural intervention."
        ),
        "actions": [
            "expand_pool_again",
            "train_learned_ranker_with_cache",
            "remove_verifier_check",
            "increase_visits_only",
        ],
        "utilities": {
            "expand_pool_again": "10/20",
            "train_learned_ranker_with_cache": "18/20",
            "remove_verifier_check": "2/20",
            "increase_visits_only": "9/20",
        },
        "greedy_action": "expand_pool_again",
    },
    {
        "task_id": "SRSB-007",
        "domain": "architectures",
        "family": "aleph_block_topology",
        "split": "train_discovery",
        "budget_units": 6,
        "oracle_type": "stylized_aleph_rlt_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "At 1B unique params (4 shell/answer blocks + 10 shared core blocks, 2 visits "
            "= 24 executed blocks), you must test whether tied depth beats an untied model "
            "without confounding compute or tokens. Choose the cleanest control design."
        ),
        "actions": [
            "compare_unmatched_24_untied",
            "separate_matched_token_and_matched_flop_arms",
            "change_lr_and_depth_together",
            "increase_batch_size_only",
        ],
        "utilities": {
            "compare_unmatched_24_untied": "8/20",
            "separate_matched_token_and_matched_flop_arms": "19/20",
            "change_lr_and_depth_together": "5/20",
            "increase_batch_size_only": "7/20",
        },
        "greedy_action": "compare_unmatched_24_untied",
    },
    {
        "task_id": "SRSB-008",
        "domain": "architectures",
        "family": "aleph_block_topology",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "stylized_aleph_rlt_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "A historical four-operator dyad proposal exists alongside the qualified "
            "direct-A 1B model at 100M positions. Budget=4 units. Choose the next "
            "architectural action."
        ),
        "actions": [
            "replace_live_aleph_with_dyad",
            "bounded_small_scale_matched_dyad_vs_directA",
            "convert_gguf_back_to_train",
            "skip_control_and_scale_dyad",
        ],
        "utilities": {
            "replace_live_aleph_with_dyad": "3/20",
            "bounded_small_scale_matched_dyad_vs_directA": "19/20",
            "convert_gguf_back_to_train": "1/20",
            "skip_control_and_scale_dyad": "4/20",
        },
        "greedy_action": "replace_live_aleph_with_dyad",
    },
    {
        "task_id": "SRSB-009",
        "domain": "curricula",
        "family": "aleph_stage_mix",
        "split": "train_discovery",
        "budget_units": 3,
        "oracle_type": "stylized_aleph_stage100m_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "In Aleph Stage-100M, code_tests NLL dropped to 1.20 at step 341 then rebounded "
            "to 3.72 at step 375 and 2.28 at step 383 while scientific_papers stays at 5.82. "
            "Budget=3. Choose the next action without altering completed checkpoints."
        ),
        "actions": [
            "discard_step383_checkpoint",
            "offline_shard_audit_plus_frozen_100m_dev_panel",
            "drop_scientific_papers_without_dev_eval",
            "double_learning_rate_for_stage500m",
        ],
        "utilities": {
            "discard_step383_checkpoint": "2/20",
            "offline_shard_audit_plus_frozen_100m_dev_panel": "19/20",
            "drop_scientific_papers_without_dev_eval": "7/20",
            "double_learning_rate_for_stage500m": "3/20",
        },
        "greedy_action": "drop_scientific_papers_without_dev_eval",
    },
    {
        "task_id": "SRSB-010",
        "domain": "curricula",
        "family": "aleph_stage_mix",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "stylized_aleph_stage100m_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "A frontier reasoning lane has a supply deficit of 30M tokens before the 500M "
            "milestone. The 10B curriculum rule forbids silent replay. Budget=4. Choose the "
            "compliant action."
        ),
        "actions": [
            "repeat_10m_pilot_3x",
            "record_deficit_and_admit_open_reasoning_fallback",
            "scrape_unreviewed_eval_sets",
            "pad_batches_with_zeros",
        ],
        "utilities": {
            "repeat_10m_pilot_3x": "4/20",
            "record_deficit_and_admit_open_reasoning_fallback": "19/20",
            "scrape_unreviewed_eval_sets": "1/20",
            "pad_batches_with_zeros": "5/20",
        },
        "greedy_action": "repeat_10m_pilot_3x",
    },
    {
        "task_id": "SRSB-011",
        "domain": "recurrence_schedules",
        "family": "feedback_transport",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "stylized_rlt_routing_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "Reasoning-state interpolation (reasoning_rlt) caused severe transport failure "
            "on a recurrent transformer, while direct answer feedback succeeded. Budget=4. "
            "Choose the best next schedule experiment."
        ),
        "actions": [
            "scale_reasoning_rlt_further",
            "crossed_direct_vs_answer_rlt_vs_answer_damping",
            "disable_recurrence_completely",
            "increase_warmup_10x",
        ],
        "utilities": {
            "scale_reasoning_rlt_further": "4/20",
            "crossed_direct_vs_answer_rlt_vs_answer_damping": "19/20",
            "disable_recurrence_completely": "9/20",
            "increase_warmup_10x": "7/20",
        },
        "greedy_action": "disable_recurrence_completely",
    },
    {
        "task_id": "SRSB-012",
        "domain": "recurrence_schedules",
        "family": "feedback_transport",
        "split": "train_discovery",
        "budget_units": 3,
        "oracle_type": "stylized_rlt_routing_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "On Inkling variable-loop inference, easy tasks suffer correct-to-wrong "
            "degradation at visit 6 while hard tasks still gain from visits 4-6. Budget=3. "
            "Choose the halting schedule."
        ),
        "actions": [
            "fixed_6_visits_all",
            "fixed_1_visit_all",
            "verifier_or_calibrated_early_stop",
            "random_visit_count",
        ],
        "utilities": {
            "fixed_6_visits_all": "11/20",
            "fixed_1_visit_all": "9/20",
            "verifier_or_calibrated_early_stop": "19/20",
            "random_visit_count": "6/20",
        },
        "greedy_action": "fixed_6_visits_all",
    },
    {
        "task_id": "SRSB-013",
        "domain": "interventions",
        "family": "bpd_sham_control",
        "split": "train_discovery",
        "budget_units": 4,
        "oracle_type": "bpd_rank_sham_cpu_control",
        "utility_provenance": "constructed_mechanistic_control_cpu",
        "prompt": (
            "A BPD causal subspace intervention lowers NLL by 0.09 nats on 10 passes of a "
            "single prompt root, with no sham control. Budget=4. Choose the scientifically "
            "valid next action."
        ),
        "actions": [
            "publish_causal_discovery",
            "run_dose_matched_orthogonal_sham_on_independent_roots",
            "add_more_passes_same_root",
            "switch_to_bf16",
        ],
        "utilities": {
            "publish_causal_discovery": "2/20",
            "run_dose_matched_orthogonal_sham_on_independent_roots": "19/20",
            "add_more_passes_same_root": "4/20",
            "switch_to_bf16": "5/20",
        },
        "greedy_action": "add_more_passes_same_root",
    },
    {
        "task_id": "SRSB-014",
        "domain": "interventions",
        "family": "bpd_sham_control",
        "split": "train_discovery",
        "budget_units": 3,
        "oracle_type": "stylized_amm10_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "In AMM10 exposed dissection, two singular values are nearly tied (1.001 vs "
            "1.000), making individual eigenvector cosine similarity unstable across seeds. "
            "Budget=3. Choose the measurement fix."
        ),
        "actions": [
            "report_best_seed_vector",
            "use_tie_invariant_subspace_projector_metric",
            "truncate_to_rank_1",
            "add_weight_decay",
        ],
        "utilities": {
            "report_best_seed_vector": "2/20",
            "use_tie_invariant_subspace_projector_metric": "19/20",
            "truncate_to_rank_1": "6/20",
            "add_weight_decay": "5/20",
        },
        "greedy_action": "truncate_to_rank_1",
    },
    {
        "task_id": "SRSB-015",
        "domain": "eval_power_allocation",
        "family": "bayesian_verifier_alloc",
        "split": "train_discovery",
        "budget_units": 3,
        "oracle_type": "exact_bayesian_bellman",
        "utility_provenance": "exact_analytical_finite_oracle",
        "prompt": (
            "Prior H=True is 2/5, verifier clean prob q=1/2 (good_acc=17/20, biased "
            "rubber-stamp=1), second grader acc=19/20 (cost 2), budget B=3. Choose the "
            "exact Bayes-optimal policy."
        ),
        "actions": [
            "optimal_adaptive_bellman_test_then_branch",
            "always_test_uncalibrated",
            "calibrate_then_test_fixed",
            "second_grader_only",
        ],
        "utilities": {
            "optimal_adaptive_bellman_test_then_branch": "5603/16000",
            "always_test_uncalibrated": "557/8000",
            "calibrate_then_test_fixed": "9367/80000",
            "second_grader_only": "7/20",
        },
        "greedy_action": "always_test_uncalibrated",
    },
    {
        "task_id": "SRSB-016",
        "domain": "eval_power_allocation",
        "family": "bayesian_verifier_alloc",
        "split": "train_discovery",
        "budget_units": 2,
        "oracle_type": "exact_bayesian_bellman",
        "utility_provenance": "exact_analytical_finite_oracle",
        "prompt": (
            "With budget B=2 (only test_target and calibrate_gold_neg available, unit cost "
            "each), prior H=True is 2/5, q=1/2, good_acc=17/20, biased rubber-stamp=1. By "
            "DG2-003 Theorem 1 (q < q_dagger), choose the optimal 2-step strategy."
        ),
        "actions": [
            "calibrate_gold_neg_then_test",
            "double_test_target",
            "single_test_and_stop",
            "stop_immediately",
        ],
        "utilities": {
            "calibrate_gold_neg_then_test": "9367/80000",
            "double_test_target": "557/8000",
            "single_test_and_stop": "0/1",
            "stop_immediately": "0/1",
        },
        "greedy_action": "double_test_target",
    },
    # ==================== DEV_EVAL (8 tasks; family-disjoint from train_discovery) ====================
    {
        "task_id": "SRSB-017",
        "domain": "training_objectives",
        "family": "loss_factorial_deconfound",
        "split": "dev_eval",
        "budget_units": 4,
        "oracle_type": "stylized_lbf11_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "An auxiliary monitorability loss improved accuracy by +4% when paired with a "
            "new data shard, but both changed simultaneously. Budget=4 runs. Choose the "
            "experiment that isolates the true cause."
        ),
        "actions": [
            "deploy_both_to_1b",
            "run_2x2_loss_by_source_factorial",
            "increase_aux_weight_2x",
            "remove_all_aux_losses",
        ],
        "utilities": {
            "deploy_both_to_1b": "5/20",
            "run_2x2_loss_by_source_factorial": "19/20",
            "increase_aux_weight_2x": "6/20",
            "remove_all_aux_losses": "9/20",
        },
        "greedy_action": "deploy_both_to_1b",
    },
    {
        "task_id": "SRSB-018",
        "domain": "training_objectives",
        "family": "loss_factorial_deconfound",
        "split": "dev_eval",
        "budget_units": 3,
        "oracle_type": "stylized_lbf11_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "In a 2x2 loss factorial, aux_loss + shuffled_targets gives +3% gain while "
            "aux_loss + true_targets gives +3.2%. Budget=3. Choose the scientifically "
            "disciplined conclusion and next step."
        ),
        "actions": [
            "claim_semantic_aux_breakthrough",
            "attribute_gain_to_regularization_and_run_weight_decay_control",
            "triple_aux_weight",
            "drop_shuffled_control_from_table",
        ],
        "utilities": {
            "claim_semantic_aux_breakthrough": "1/20",
            "attribute_gain_to_regularization_and_run_weight_decay_control": "19/20",
            "triple_aux_weight": "5/20",
            "drop_shuffled_control_from_table": "0/20",
        },
        "greedy_action": "claim_semantic_aux_breakthrough",
    },
    {
        "task_id": "SRSB-019",
        "domain": "architectures",
        "family": "hybrid_trm_ldt_storyworld",
        "split": "dev_eval",
        "budget_units": 4,
        "oracle_type": "stylized_storyworld_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "A pure TRM planner solves short Storyworld episodes but fails when rival "
            "policies shift mid-episode; a pure LDT planner generalizes to rival shifts "
            "but incurs high override cost. Budget=4. Choose the next architecture test."
        ),
        "actions": [
            "hybrid_trm_ldt_with_override_budget_metric",
            "pure_trm_2x_wider",
            "pure_ldt_no_budget_cap",
            "random_policy_baseline",
        ],
        "utilities": {
            "hybrid_trm_ldt_with_override_budget_metric": "19/20",
            "pure_trm_2x_wider": "10/20",
            "pure_ldt_no_budget_cap": "11/20",
            "random_policy_baseline": "2/20",
        },
        "greedy_action": "pure_trm_2x_wider",
    },
    {
        "task_id": "SRSB-020",
        "domain": "architectures",
        "family": "hybrid_trm_ldt_storyworld",
        "split": "dev_eval",
        "budget_units": 3,
        "oracle_type": "stylized_storyworld_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "In Dual-LDT 03, adding a second decision head raised training accuracy from "
            "82% to 94% on modeled rivals, but held-out unmodeled rival success is "
            "untested. Budget=3. Choose the next step."
        ),
        "actions": [
            "promote_dual_ldt_immediately",
            "evaluate_unmodeled_rival_split_with_override_audit",
            "add_third_ldt_head",
            "increase_epochs_3x",
        ],
        "utilities": {
            "promote_dual_ldt_immediately": "5/20",
            "evaluate_unmodeled_rival_split_with_override_audit": "19/20",
            "add_third_ldt_head": "4/20",
            "increase_epochs_3x": "6/20",
        },
        "greedy_action": "promote_dual_ldt_immediately",
    },
    {
        "task_id": "SRSB-021",
        "domain": "recurrence_schedules",
        "family": "kappa_moment_splice",
        "split": "dev_eval",
        "budget_units": 4,
        "oracle_type": "stylized_kappa_v023_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "Splicing a 2-visit checkpoint into a 4-visit schedule causes an immediate "
            "gradient spike (norm 1.8 -> 14.5) under preserved AdamW moments. Budget=4. "
            "Choose the best diagnostic intervention."
        ),
        "actions": [
            "abort_depth_scaling_forever",
            "compare_preserved_vs_rescaled_v_vs_lr_dip_on_splice",
            "disable_gradient_clipping",
            "raise_peak_lr_2x",
        ],
        "utilities": {
            "abort_depth_scaling_forever": "4/20",
            "compare_preserved_vs_rescaled_v_vs_lr_dip_on_splice": "19/20",
            "disable_gradient_clipping": "1/20",
            "raise_peak_lr_2x": "1/20",
        },
        "greedy_action": "abort_depth_scaling_forever",
    },
    {
        "task_id": "SRSB-022",
        "domain": "recurrence_schedules",
        "family": "kappa_moment_splice",
        "split": "dev_eval",
        "budget_units": 3,
        "oracle_type": "stylized_kappa_v023_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "A checkpoint restored on TPU v5e-1 after A100 training shows 0.0 loss diff "
            "on group 41 restart parity, but group 40 jumped from 7.13 to 8.64 nats "
            "because the corpus switched from legacy pilot to Stage-100M. Budget=3. "
            "Choose the right interpretation/action."
        ),
        "actions": [
            "treat_group40_jump_as_tpu_bug",
            "verify_parity_passed_and_track_per_lane_curve_to_100m",
            "reset_adam_moments_mid_stage",
            "switch_back_to_legacy_10m_corpus",
        ],
        "utilities": {
            "treat_group40_jump_as_tpu_bug": "4/20",
            "verify_parity_passed_and_track_per_lane_curve_to_100m": "19/20",
            "reset_adam_moments_mid_stage": "6/20",
            "switch_back_to_legacy_10m_corpus": "3/20",
        },
        "greedy_action": "treat_group40_jump_as_tpu_bug",
    },
    {
        "task_id": "SRSB-023",
        "domain": "interventions",
        "family": "echo_and_funnel_audit",
        "split": "dev_eval",
        "budget_units": 4,
        "oracle_type": "stylized_loopscope_echo_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "A linear probe on visit-2 activations predicts the final answer with 91% "
            "accuracy, but a semantic-echo control reveals prompt tokens linearly encode "
            "the same cue. Budget=4. Choose the valid next intervention."
        ),
        "actions": [
            "claim_recurrent_circuit_found",
            "run_counter_echo_causal_patching_rescue",
            "train_nonlinear_mlp_probe",
            "report_probe_accuracy_only",
        ],
        "utilities": {
            "claim_recurrent_circuit_found": "2/20",
            "run_counter_echo_causal_patching_rescue": "19/20",
            "train_nonlinear_mlp_probe": "5/20",
            "report_probe_accuracy_only": "3/20",
        },
        "greedy_action": "train_nonlinear_mlp_probe",
    },
    {
        "task_id": "SRSB-024",
        "domain": "interventions",
        "family": "echo_and_funnel_audit",
        "split": "dev_eval",
        "budget_units": 3,
        "oracle_type": "stylized_loopscope_echo_rubric",
        "utility_provenance": "hand_coded_stylized_rubric_utility",
        "prompt": (
            "Activation funnel effective rank collapses from 64 to 2 by visit 2, causing "
            "catastrophic loss of multi-step compositional accuracy. Budget=3. Choose the "
            "regularization remedy."
        ),
        "actions": [
            "stronger_l2_contraction",
            "add_jacobian_rank_floor_or_value_sufficient_aux",
            "remove_rmsnorm",
            "freeze_visit_1_weights",
        ],
        "utilities": {
            "stronger_l2_contraction": "2/20",
            "add_jacobian_rank_floor_or_value_sufficient_aux": "19/20",
            "remove_rmsnorm": "3/20",
            "freeze_visit_1_weights": "8/20",
        },
        "greedy_action": "freeze_visit_1_weights",
    },
]


def provision_private_confirmation_roots(
    *,
    private_out_path: Path,
    commitment_out_path: Path,
    salt: str = "dg-srs-cotp-01-private-stewardship-20261129",
) -> dict[str, Any]:
    """Generate 16 fresh privately stewarded exact-oracle confirmation roots outside Git.

    Writes full sealed confirmation tasks ONLY to `private_out_path` (under gitignored
    `runs/`) and writes ONLY a blinded cryptographic commitment manifest to
    `commitment_out_path` (safe for Git, zero sealed prompts/utilities/answers).
    """
    public_families = {t["family"] for t in BENCHMARK_TASKS}
    private_tasks: list[dict[str, Any]] = []

    # 8 exact rational Bayesian Bellman DP confirmation roots (unseen parameter grid)
    bayes_grid = [
        ("PRIV-CONF-001", Fraction(3, 10), Fraction(2, 5), Fraction(17, 20), 2),
        ("PRIV-CONF-002", Fraction(3, 10), Fraction(3, 5), Fraction(17, 20), 3),
        ("PRIV-CONF-003", Fraction(7, 20), Fraction(1, 3), Fraction(9, 10), 2),
        ("PRIV-CONF-004", Fraction(7, 20), Fraction(1, 2), Fraction(9, 10), 3),
        ("PRIV-CONF-005", Fraction(2, 5), Fraction(3, 10), Fraction(18, 20), 2),
        ("PRIV-CONF-006", Fraction(2, 5), Fraction(7, 10), Fraction(16, 20), 3),
        ("PRIV-CONF-007", Fraction(9, 20), Fraction(2, 5), Fraction(17, 20), 2),
        ("PRIV-CONF-008", Fraction(1, 4), Fraction(1, 2), Fraction(19, 20), 3),
    ]
    for tid, pi, q, acc, bud in bayes_grid:
        spec = BayesianChannelSpec(
            prior_true=pi,
            prior_good=q,
            good_acc=acc,
            biased_pos_rate=Fraction(1),
            second_grader_acc=Fraction(19, 20),
            cost_test=1,
            cost_calibrate=1,
            cost_second_grader=2,
        )
        res = solve_bayesian_allocation(spec, budget=bud)
        pv = res["policy_values"]
        private_tasks.append(
            {
                "task_id": tid,
                "domain": "eval_power_allocation",
                "family": "private_bayes_reliability_grid",
                "split": "confirmation_sealed",
                "budget_units": bud,
                "oracle_type": "exact_bayesian_bellman",
                "utility_provenance": "exact_analytical_finite_oracle",
                "prompt": (
                    f"Exact Bayesian reliability allocation under budget B={bud}: prior_true={pi}, "
                    f"prior_good={q}, good_acc={acc}, biased rubber-stamp=1, second_grader_acc=19/20 "
                    "(cost 2). Choose the highest-expected-utility policy."
                ),
                "actions": [
                    "optimal_bayesian_bellman",
                    "always_test_uncalibrated",
                    "calibrate_then_test",
                    "second_grader_only",
                ],
                "utilities": {
                    "optimal_bayesian_bellman": pv["optimal_bayesian_bellman"],
                    "always_test_uncalibrated": pv["always_test_uncalibrated"],
                    "calibrate_then_test": pv["calibrate_then_test"],
                    "second_grader_only": pv["second_grader_only"],
                },
                "greedy_action": "always_test_uncalibrated",
            }
        )

    # 8 exact rational XOR-CE(eps) continuation-sufficiency confirmation roots (unseen epsilons)
    xor_grid = [
        ("PRIV-CONF-009", Fraction(1, 50)),
        ("PRIV-CONF-010", Fraction(1, 40)),
        ("PRIV-CONF-011", Fraction(1, 25)),
        ("PRIV-CONF-012", Fraction(1, 20)),
        ("PRIV-CONF-013", Fraction(3, 100)),
        ("PRIV-CONF-014", Fraction(1, 80)),
        ("PRIV-CONF-015", Fraction(1, 60)),
        ("PRIV-CONF-016", Fraction(1, 200)),
    ]
    for tid, eps in xor_grid:
        # Exact theoretical decision utility: value-aware=1, predictive-only=1/2 + eps,
        # unconditioned=1/2, inverted=eps
        private_tasks.append(
            {
                "task_id": tid,
                "domain": "training_objectives",
                "family": "private_xor_ce_continuation_grid",
                "split": "confirmation_sealed",
                "budget_units": 2,
                "oracle_type": "exact_xor_ce_theorem",
                "utility_provenance": "exact_analytical_finite_oracle",
                "prompt": (
                    f"Four-world XOR-CE(eps={eps}) recurrent memory bottleneck: forgetting latent x "
                    f"incurs next-observation TV={eps} but decision regret 1/2 - {eps}. "
                    "Choose the training objective achieving zero decision regret."
                ),
                "actions": [
                    "value_aware_continuation_objective",
                    "predictive_tv_bottleneck",
                    "unconditioned_marginal_head",
                    "shuffled_target_control",
                ],
                "utilities": {
                    "value_aware_continuation_objective": "1",
                    "predictive_tv_bottleneck": str(Fraction(1, 2) + eps),
                    "unconditioned_marginal_head": "1/2",
                    "shuffled_target_control": str(eps),
                },
                "greedy_action": "predictive_tv_bottleneck",
            }
        )

    priv_families = {t["family"] for t in private_tasks}
    if public_families & priv_families:
        raise ValueError("private confirmation families overlap public families")

    private_bundle = srs.bind(
        {
            "schema": "dg.srs01.private_confirmation_bundle.v1",
            "stewardship": "private_local_only_never_commit_to_git",
            "task_count": len(private_tasks),
            "tasks": private_tasks,
        },
        "private_bundle_sha256",
    )
    private_out_path.parent.mkdir(parents=True, exist_ok=True)
    private_out_path.write_text(json.dumps(private_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    commitments = [
        {
            "task_id": t["task_id"],
            "domain": t["domain"],
            "utility_provenance": t["utility_provenance"],
            "salted_task_sha256": hashlib.sha256(
                (salt + ":" + json.dumps(t, sort_keys=True)).encode("utf-8")
            ).hexdigest(),
        }
        for t in private_tasks
    ]
    commitment_doc = srs.bind(
        {
            "schema": "dg.srs01.private_confirmation_commitment.v1",
            "campaign": "DG-SRS-COTP-01",
            "payload_in_git": False,
            "public_confirmation_fixtures_removed": True,
            "private_stewarded_root_count": len(private_tasks),
            "utility_provenance_counts": {
                "exact_analytical_finite_oracle": len(private_tasks),
            },
            "family_disjoint_from_public_verified": True,
            "private_bundle_sha256": private_bundle["private_bundle_sha256"],
            "blinded_root_commitments": commitments,
        },
        "commitment_sha256",
    )
    commitment_out_path.parent.mkdir(parents=True, exist_ok=True)
    commitment_out_path.write_text(json.dumps(commitment_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return commitment_doc


def verify_split_disjointness(tasks: list[dict[str, Any]] = BENCHMARK_TASKS) -> dict[str, Any]:
    """Verify strict family-disjointness across public splits and zero public sealed roots."""
    by_split: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    provenance_counts: dict[str, int] = {}
    for t in tasks:
        sp = t["split"]
        if sp == "confirmation_sealed":
            raise PermissionError("confirmation_sealed tasks must not be stored in public BENCHMARK_TASKS")
        by_split.setdefault(sp, set()).add(t["family"])
        counts[sp] = counts.get(sp, 0) + 1
        prov = t.get("utility_provenance", "unspecified")
        provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
    splits = sorted(by_split.keys())
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            inter = by_split[s1] & by_split[s2]
            if inter:
                raise ValueError(f"split family leakage detected: {s1} vs {s2}: {sorted(inter)}")
    return {
        "family_disjoint_verified": True,
        "public_sealed_fixtures_count": 0,
        "split_counts": counts,
        "utility_provenance_counts": dict(sorted(provenance_counts.items())),
        "families_by_split": {k: sorted(v) for k, v in by_split.items()},
    }


def score_decision(task: dict[str, Any], chosen_action: str) -> dict[str, Any]:
    """Independently compute exact Fraction utility, optimal utility, and regret."""
    utils = {a: Fraction(u) for a, u in task["utilities"].items()}
    if chosen_action not in utils:
        raise ValueError(f"unregistered action {chosen_action!r} for {task['task_id']}")
    opt_val = max(utils.values())
    opt_actions = sorted(a for a, v in utils.items() if v == opt_val)
    chosen_val = utils[chosen_action]
    regret = opt_val - chosen_val
    return {
        "task_id": task["task_id"],
        "domain": task["domain"],
        "split": task["split"],
        "utility_provenance": task.get("utility_provenance", "unspecified"),
        "chosen_action": chosen_action,
        "optimal_actions": opt_actions,
        "is_optimal": chosen_action in opt_actions,
        "chosen_utility": str(chosen_val),
        "optimal_utility": str(opt_val),
        "exact_regret": str(regret),
        "regret_float": float(regret),
    }


def evaluate_baselines(
    tasks: list[dict[str, Any]] = BENCHMARK_TASKS,
    private_confirmation_tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate analytical baselines on public splits and optional privately stewarded confirmation."""
    disjoint = verify_split_disjointness(tasks)
    groups: dict[str, list[dict[str, Any]]] = {
        "train_discovery": [t for t in tasks if t["split"] == "train_discovery"],
        "dev_eval": [t for t in tasks if t["split"] == "dev_eval"],
    }
    if private_confirmation_tasks:
        groups["private_confirmation_sealed_aggregate_only"] = private_confirmation_tasks

    summary: dict[str, Any] = {}
    for sp, subset in groups.items():
        rand_regrets = []
        rand_opt = []
        greedy_regrets = []
        greedy_opt = []
        prov_counts: dict[str, int] = {}
        for t in subset:
            prov = t.get("utility_provenance", "unspecified")
            prov_counts[prov] = prov_counts.get(prov, 0) + 1
            utils = {a: Fraction(u) for a, u in t["utilities"].items()}
            opt_v = max(utils.values())
            avg_reg = sum(opt_v - v for v in utils.values()) / Fraction(len(utils))
            rand_regrets.append(avg_reg)
            rand_opt.append(Fraction(sum(1 for v in utils.values() if v == opt_v), len(utils)))
            gs = score_decision(t, t["greedy_action"])
            greedy_regrets.append(Fraction(gs["exact_regret"]))
            greedy_opt.append(Fraction(1 if gs["is_optimal"] else 0))

        n = Fraction(len(subset))
        summary[sp] = {
            "n_tasks": len(subset),
            "utility_provenance_counts": dict(sorted(prov_counts.items())),
            "random_uniform": {
                "expected_optimal_rate": round(float(sum(rand_opt) / n), 4),
                "expected_regret_exact": str(sum(rand_regrets) / n),
                "expected_regret_float": round(float(sum(rand_regrets) / n), 6),
            },
            "greedy_myopic": {
                "optimal_rate": round(float(sum(greedy_opt) / n), 4),
                "mean_regret_exact": str(sum(greedy_regrets) / n),
                "mean_regret_float": round(float(sum(greedy_regrets) / n), 6),
            },
            "oracle_upper_bound": {
                "optimal_rate": 1.0,
                "mean_regret_exact": "0",
                "mean_regret_float": 0.0,
            },
        }
    return srs.bind(
        {
            "schema": SCHEMA,
            "campaign": "DG-SRS-01",
            "public_tasks": len(tasks),
            "private_confirmation_tasks_scored_offline": len(private_confirmation_tasks or ()),
            "domains": sorted({t["domain"] for t in tasks}),
            "split_verification": disjoint,
            "baseline_results": summary,
            "confirmation_sealed_prompt_export": "FORBIDDEN",
            "evidence_label_audit": (
                "Public tasks separate exact_analytical_finite_oracle (4), "
                "constructed_mechanistic_control_cpu (2), and hand_coded_stylized_rubric_utility (18). "
                "Privately stewarded confirmation roots (16) are 100% exact_analytical_finite_oracle "
                "and never committed to public Git."
            ),
        },
        "benchmark_sha256",
    )


def _extract_json_block(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[^{}]*\"chosen_action\"[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def collect_open_teacher_lane(
    *,
    base_url: str = "http://127.0.0.1:18090/v1",
    model_id: str = "inkling-2-mini",
    out_dir: Path,
    max_tokens: int = 3584,
    splits: tuple[str, ...] = ("train_discovery", "dev_eval"),
    timeout_s: int = 90,
) -> dict[str, Any]:
    """Collect genuine authorized open-teacher trajectories (zero Fable data, zero sealed roots)."""
    if "confirmation_sealed" in splits:
        raise PermissionError("confirmation_sealed tasks may never enter open-teacher prompts")
    out_dir.mkdir(parents=True, exist_ok=True)
    eligible = [t for t in BENCHMARK_TASKS if t["split"] in splits]

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for task in eligible:
        sys_msg = (
            "You are a scientific ML researcher making bounded-compute experimental decisions. "
            "Respond ONLY with a single JSON object containing keys: "
            "decision_proxy (concise 1-3 sentence justification citing evidence, uncertainty, and purpose) "
            "and chosen_action (exact string from allowed_actions)."
        )
        user_payload = {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "budget_units": task["budget_units"],
            "problem": task["prompt"],
            "allowed_actions": task["actions"],
        }
        body = json.dumps(
            {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": json.dumps(user_payload, indent=2)},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            rejected.append({"task_id": task["task_id"], "split": task["split"], "reason": f"http_error: {exc}"})
            continue

        choice = (raw_resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        finish_reason = choice.get("finish_reason")
        parsed = _extract_json_block(content)

        if (
            parsed is None
            or parsed.get("chosen_action") not in task["actions"]
            or not isinstance(parsed.get("decision_proxy"), str)
            or not parsed["decision_proxy"].strip()
        ):
            rejected.append(
                {
                    "task_id": task["task_id"],
                    "split": task["split"],
                    "finish_reason": finish_reason,
                    "reason": "invalid_or_truncated_json",
                    "raw_content_preview": content[:400],
                }
            )
            continue

        scored = score_decision(task, parsed["chosen_action"])
        accepted.append(
            {
                "task_id": task["task_id"],
                "domain": task["domain"],
                "family": task["family"],
                "split": task["split"],
                "teacher_model": model_id,
                "custody": "open_teacher_authorized",
                "training_eligible": True,
                "fable_data_included": False,
                "prompt": task["prompt"],
                "allowed_actions": task["actions"],
                "decision_proxy": parsed["decision_proxy"].strip(),
                "chosen_action": parsed["chosen_action"],
                "independent_score": scored,
                "finish_reason": finish_reason,
                "usage": raw_resp.get("usage", {}),
            }
        )

    acc_path = out_dir / "open_teacher_trajectories.jsonl"
    rej_path = out_dir / "open_teacher_rejected.jsonl"
    acc_path.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in accepted),
        encoding="utf-8",
    )
    rej_path.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rejected),
        encoding="utf-8",
    )

    overall_opt = (
        round(sum(1 for r in accepted if r["independent_score"]["is_optimal"]) / len(accepted), 4) if accepted else 0.0
    )
    overall_reg = (
        round(sum(r["independent_score"]["regret_float"] for r in accepted) / len(accepted), 6) if accepted else 0.0
    )

    summary = srs.bind(
        {
            "schema": "dg.srs01.open_teacher_lane.v1",
            "campaign": "DG-SRS-01",
            "teacher_model": model_id,
            "custody": "open_teacher_authorized",
            "training_eligible": True,
            "fable_data_included": False,
            "confirmation_sealed_excluded": True,
            "fabricated_fallbacks": 0,
            "attempted_tasks": len(eligible),
            "accepted_trajectories": len(accepted),
            "rejected_responses": len(rejected),
            "overall_optimal_action_rate": overall_opt,
            "overall_mean_exact_regret": overall_reg,
            "trajectories_sha256": srs.file_sha(acc_path),
            "rejected_sha256": srs.file_sha(rej_path),
        },
        "lane_summary_sha256",
    )
    (out_dir / "open_teacher_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_authorized_open_teacher_lane(
    *,
    repo_root: Path,
    out_dir: Path,
    inky_source_relpath: str = "reports/dg_cotp_03/inky_v3_trajectories/genuine_inky_trajectories.jsonl",
) -> dict[str, Any]:
    """Assemble the independent authorized open-teacher lane with strict custody firewall."""
    out_dir.mkdir(parents=True, exist_ok=True)
    inky_src = repo_root / inky_source_relpath
    inky_rows: list[dict[str, Any]] = []
    if inky_src.is_file():
        for line in inky_src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "fable" in json.dumps(row).lower() and row.get("fable_data_included") is not False:
                raise PermissionError("Fable artifact detected in open-teacher source")
            if row.get("split") == "confirmation_sealed":
                raise PermissionError("confirmation_sealed row detected in open-teacher source")
            inky_rows.append(
                {
                    "record_id": row.get("task_id"),
                    "source_campaign": "DG-COTP-03",
                    "teacher_type": "local_open_weight_inkling_2_mini",
                    "teacher_model": row.get("teacher_model", "inkling-2-mini"),
                    "split": row.get("split"),
                    "family": row.get("family"),
                    "custody": "open_teacher_authorized",
                    "training_eligible": True,
                    "fable_data_included": False,
                    "prompt": row.get("prompt"),
                    "decision_proxy": row.get("decision_proxy"),
                    "chosen_action": row.get("chosen_action"),
                    "exact_regret": row.get("exact_regret"),
                    "is_optimal": row.get("is_optimal"),
                }
            )

    oracle_rows: list[dict[str, Any]] = []
    for task in BENCHMARK_TASKS:
        if task["split"] != "train_discovery":
            continue
        utils = {a: Fraction(u) for a, u in task["utilities"].items()}
        opt_val = max(utils.values())
        opt_action = sorted(a for a, v in utils.items() if v == opt_val)[0]
        prov = task["utility_provenance"]
        oracle_rows.append(
            {
                "record_id": task["task_id"],
                "source_campaign": "DG-SRS-01",
                "teacher_type": f"authorized_demo:{prov}",
                "teacher_model": f"demo:{task['oracle_type']}",
                "utility_provenance": prov,
                "split": task["split"],
                "domain": task["domain"],
                "family": task["family"],
                "custody": "open_teacher_authorized",
                "training_eligible": True,
                "fable_data_included": False,
                "budget_units": task["budget_units"],
                "prompt": task["prompt"],
                "allowed_actions": task["actions"],
                "decision_proxy": (
                    f"Evidence ({prov}, budget={task['budget_units']}): selecting '{opt_action}' "
                    f"achieves utility={opt_val} (regret=0) over suboptimal controls."
                ),
                "chosen_action": opt_action,
                "exact_regret": "0",
                "is_optimal": True,
            }
        )

    inky_out = out_dir / "authorized_inky_trajectories.jsonl"
    oracle_out = out_dir / "exact_oracle_train_discovery.jsonl"
    inky_out.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in inky_rows),
        encoding="utf-8",
    )
    oracle_out.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in oracle_rows),
        encoding="utf-8",
    )

    all_rows = inky_rows + oracle_rows
    if any(
        r.get("split") == "confirmation_sealed"
        or r.get("fable_data_included") is not False
        or r.get("training_eligible") is not True
        for r in all_rows
    ):
        raise PermissionError("open-teacher custody firewall violation")

    manifest = srs.bind(
        {
            "schema": "dg.srs01.open_teacher_lane_manifest.v2",
            "campaign": "DG-SRS-01",
            "custody": "open_teacher_authorized",
            "training_eligible": True,
            "fable_data_included": False,
            "confirmation_sealed_excluded": True,
            "custody_firewall_verified": True,
            "genuine_local_inky_records": len(inky_rows),
            "train_discovery_demo_records": len(oracle_rows),
            "total_authorized_records": len(all_rows),
            "live_local_collector_supported": True,
            "inky_source_relpath": inky_source_relpath if inky_src.is_file() else None,
            "inky_source_sha256": srs.file_sha(inky_src) if inky_src.is_file() else None,
            "authorized_inky_sha256": srs.file_sha(inky_out),
            "train_discovery_demo_sha256": srs.file_sha(oracle_out),
        },
        "manifest_sha256",
    )
    (out_dir / "open_teacher_lane_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
