"""DG-SRS-01 source-grounded 100-configuration catalog builder.

Inventories real training recipes, experimental registrations and results across
DataGoblin, LoopedTransformers, BPD, HybridTRMLDT, EvalMath and
Compactification-Theory. Preserves the 16 seed roots (SRS-001..SRS-016) and
expands to 100 distinct source-grounded configurations deduplicated by exact
configuration hash. Never fabricates recipes or modifies pinned source repos.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from datagoblin.training_gym import dg_srs_01 as srs

SCHEMA = "dg.srs01.expanded_catalog.v1"

# 84 additional distinct source-grounded configurations (SRS-017..SRS-100),
# each anchored to a real committed file in one of the six local repositories.
# Format: (root_id, faculty, family_tag, title, repo, commit, path,
#          evidence_status, historical_failure, question, actions, metrics)
EXPANSION_SPECS: list[dict[str, Any]] = [
    # --- Pretraining, Aleph, FUSE, Floodgates, GRH-C (16 cases: SRS-017..SRS-032) ---
    {
        "id": "SRS-017",
        "faculty": "pretraining",
        "family": "aleph_pretraining",
        "title": "Aleph candidate01 frozen 1B production recipe",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "b078ab75274a2f95449b1daf99b80529049663e7",
        "path": "training/aleph_next/candidate01/RECIPE.json",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate how the frozen 10-block shared core (FFN 8960) plus 4 shell/answer blocks (FFN 8192) "
            "scales across the 200M-position linear warmup and 10B target."
        ),
        "actions": ["preserve_candidate01", "widen_shell_ffn", "adjust_weight_decay", "hold_for_100m_eval"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "grad_norm", "unit": "l2_norm"}],
    },
    {
        "id": "SRS-018",
        "faculty": "pretraining",
        "family": "aleph_pretraining",
        "title": "Aleph Stage-100M TPU v5e-1 continuation contract",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "cce1e070fad5b1e83e1e6bd01a6cc1a98e533087",
        "path": "training/aleph_next/continuation10b/stage_100m.json",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Diagnose the corpus-handoff loss jump at group 40 (7.13 to 8.64 nats/token) and lane NLL "
            "divergence through step 341 on TPU v5e-1 with host CPU FP32 optimizer offload."
        ),
        "actions": ["complete_stage_100m", "rebalance_code_lane", "audit_edu_drift", "pause_for_dev_panel"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "positions_per_second", "unit": "positions/s"}],
    },
    {
        "id": "SRS-019",
        "faculty": "pretraining",
        "family": "aleph_pretraining",
        "title": "Aleph 20B/30B historical scaling curriculum",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/data/aleph_20b_30b_mix.json",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Compare the superseded 20B/30B mixture ratios against the active 10B curriculum for late-stage "
            "reasoning and formal Lean allocation."
        ),
        "actions": ["keep_10b_mix", "adopt_20b_ratios", "frontload_lean", "hold_for_500m_signal"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "verified_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-020",
        "faculty": "pretraining",
        "family": "fuse",
        "title": "FUSE14 Aleph native pretraining gate",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "1c7ca84f9f21aaa073281fe72d4d1f24b8cb1560",
        "path": "pre-trains/fuse14-aleph/NATIVE_GATE_REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Determine whether FUSE14 native runner gating preserves numerical parity and throughput relative "
            "to the qualified direct-A continuation runner."
        ),
        "actions": ["adopt_fuse14_gate", "retain_xla_runner", "run_parity_replay", "hold"],
        "metrics": [
            {"id": "restart_parity", "unit": "fraction"},
            {"id": "positions_per_second", "unit": "positions/s"},
        ],
    },
    {
        "id": "SRS-021",
        "faculty": "pretraining",
        "family": "fuse",
        "title": "FUSE14 Aleph campaign configuration",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "1c7ca84f9f21aaa073281fe72d4d1f24b8cb1560",
        "path": "pre-trains/fuse14-aleph/campaign.json",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Assess FUSE14 campaign checkpointing intervals, batch packing, and watchdog thresholds under "
            "bounded accelerator budgets."
        ),
        "actions": ["use_fuse14_campaign", "tighten_checkpoint_interval", "reduce_microbatch", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "wall_seconds", "unit": "seconds"}],
    },
    {
        "id": "SRS-022",
        "faculty": "pretraining",
        "family": "floodgates",
        "title": "Aleph native Floodgates protocol (AFG02)",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "96f91833aaf9d76ca566d232dc00a2a2c8469d17",
        "path": "training/aleph_native_floodgates/AFG02_PROTOCOL.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Test whether native Floodgates gradient/update gating accelerates early representation formation "
            "without destabilizing tied recurrent blocks."
        ),
        "actions": ["enable_afg02", "direct_baseline", "anneal_gate_strength", "hold_for_ablation"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "grad_norm", "unit": "l2_norm"}],
    },
    {
        "id": "SRS-023",
        "faculty": "pretraining",
        "family": "floodgates",
        "title": "AFG03 RTX-5080 BF16 vs FP32 native Floodgates audit",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "96f91833aaf9d76ca566d232dc00a2a2c8469d17",
        "path": "training/aleph_native_floodgates/receipts/afg03_5080_20261128/REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Analyze why AFG03 required a second FP32 lease after BF16 watchdog anomalies and identify "
            "precision invariants needed before scaling Floodgates."
        ),
        "actions": ["enforce_fp32_master", "disable_bf16_gate", "add_norm_clip", "revert_to_direct_A"],
        "metrics": [{"id": "restart_parity", "unit": "fraction"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-024",
        "faculty": "pretraining",
        "family": "floodgates",
        "title": "Aleph native Floodgates AFG04-AFG05 schedule",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "96f91833aaf9d76ca566d232dc00a2a2c8469d17",
        "path": "training/aleph_native_floodgates/AFG05_PROTOCOL.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Compare AFG05 staged floodgate opening schedules against static recurrent gating under matched "
            "nonpadding token budgets."
        ),
        "actions": ["staged_afg05", "static_gate", "direct_A", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-025",
        "faculty": "pretraining",
        "family": "floodgates",
        "title": "Aleph native Floodgates AFG08 checkpoint suite",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "96f91833aaf9d76ca566d232dc00a2a2c8469d17",
        "path": "training/aleph_native_floodgates/AFG08_PROTOCOL.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Evaluate AFG08 multi-checkpoint floodgate transitions and determine whether late opening avoids "
            "early rank collapse."
        ),
        "actions": ["afg08_late_open", "afg08_early_open", "direct_A_control", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "effective_rank", "unit": "rank"}],
    },
    {
        "id": "SRS-026",
        "faculty": "pretraining",
        "family": "floodgates",
        "title": "Floodgates paper theoretical mechanism",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "papers/floodgates/README.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Formalize the Floodgates phase transition in recurrent transformers and derive falsifiable "
            "spectral predictions distinguishing true phase transition from LR artifacts."
        ),
        "actions": ["test_spectral_signature", "matched_lr_control", "vary_loop_depth", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-027",
        "faculty": "curriculum",
        "family": "aleph_pretraining",
        "title": "GRH-C structured reasoning curriculum",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "f9d8b5b8d5167a8d7a7349fc907d01ed9cf15b30",
        "path": "training/data/grh_c/README.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether adding the GRH-C curriculum at the 100M-500M boundary improves verified reasoning "
            "accuracy without degrading general language NLL."
        ),
        "actions": ["admit_grh_c", "preserve_stage_mix", "downweight_grh_c", "hold_for_dedup_audit"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-028",
        "faculty": "curriculum",
        "family": "aleph_pretraining",
        "title": "Collatz algorithmic curriculum for recurrent depth",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/data/collatz_curriculum.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Evaluate whether Collatz trajectory curricula induce genuine iterative state tracking rather "
            "than shallow modular lookup tables."
        ),
        "actions": ["collatz_stepwise", "collatz_terminal", "parity_length_ood", "exclude_collatz"],
        "metrics": [{"id": "depth_ood_accuracy", "unit": "fraction"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-029",
        "faculty": "systems",
        "family": "aleph_pretraining",
        "title": "Agonist threaded CPU engine for Aleph fixtures",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "8660b67f24ede467a852a5573ea0d2d62e1ba7da",
        "path": "Agonist/cpu_runner/README.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Verify bit-exact CPU fixture parity and throughput scaling of the threaded Agonist engine for "
            "offline pre-launch qualification."
        ),
        "actions": ["use_threaded_cpu", "single_thread_ref", "validate_fp32_parity", "hold"],
        "metrics": [
            {"id": "restart_parity", "unit": "fraction"},
            {"id": "positions_per_second", "unit": "positions/s"},
        ],
    },
    {
        "id": "SRS-030",
        "faculty": "pretraining",
        "family": "aleph_next",
        "title": "Aleph-Next ANCHOR14 architecture anchor results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "731b5a09fc765fe8d0c48b425257e363ef85d55c",
        "path": "training/aleph_next/ANCHOR14_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Reconcile ANCHOR14 small-scale proxy winners against 1B direct-A transfer risks under matched "
            "parameter and executed-FLOP budgets."
        ),
        "actions": ["promote_anchor14", "keep_direct_A", "run_scale_check", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "heldout_task_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-031",
        "faculty": "pretraining",
        "family": "aleph_next",
        "title": "Aleph-Next ARCH tournament and CONFIRM14 results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "731b5a09fc765fe8d0c48b425257e363ef85d55c",
        "path": "training/aleph_next/CONFIRM14_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Audit CONFIRM14 replication stability across independent seeds and check whether architectural "
            "rankings invert when decoder depth changes."
        ),
        "actions": ["accept_confirm14", "retest_decoder_depth", "matched_flop_control", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "verified_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-032",
        "faculty": "pretraining",
        "family": "aleph_next",
        "title": "Aleph-Next continual and nonlinear scaling results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "731b5a09fc765fe8d0c48b425257e363ef85d55c",
        "path": "training/aleph_next/SCALE_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether nonlinear recurrent readout gains persist across scale or saturate once width exceeds 1024."
        ),
        "actions": ["keep_linear_readout", "enable_nonlinear_readout", "scale_width_ablation", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    # --- RLT: Placement, Supervision, BSAR, Hypergame Taste, Inky Variable Loop (12 cases: SRS-033..SRS-044) ---
    {
        "id": "SRS-033",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "Aleph RLT placement research report",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "731b5a09fc765fe8d0c48b425257e363ef85d55c",
        "path": "training/aleph_rlt_placement/ALEPH_RESEARCH_REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Compare early, middle, and late recurrent loop placement in the Aleph block stack under matched "
            "executed blocks and memory footprint."
        ),
        "actions": ["middle_shared_core", "early_loop", "late_loop", "split_two_cores"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-034",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "Aleph RLT placement receipt and readout results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "731b5a09fc765fe8d0c48b425257e363ef85d55c",
        "path": "training/aleph_rlt_placement/RECEIPT_READOUT_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate whether exit readout heads on intermediate visits interfere with final answer-visit optimization."
        ),
        "actions": ["final_readout_only", "shared_exit_head", "detached_exit_probe", "weighted_exit_loss"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-035",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "Aleph RLT source-reread ablation results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "731b5a09fc765fe8d0c48b425257e363ef85d55c",
        "path": "training/aleph_rlt_placement/SOURCE_REREAD_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Determine whether injecting original token embeddings at every recurrent visit prevents "
            "representation drift compared to pure residual recurrence."
        ),
        "actions": ["pure_residual_recurrence", "source_reread_inject", "gated_source_reread", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "correct_to_wrong_rate", "unit": "fraction"}],
    },
    {
        "id": "SRS-036",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "Pretrained TRM exit ingestion into RLT gym",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "docs/rlt_pretrained_trm_exit_ingest.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Verify whether ingesting pretrained TRM intermediate exits preserves calibration when "
            "transferred to held-out task families."
        ),
        "actions": ["ingest_all_exits", "ingest_verified_exits", "recalibrate_head", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "false_acceptance", "unit": "fraction"}],
    },
    {
        "id": "SRS-037",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "Inkling variable-loop local inference and routing report",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "docs/inkling_variable_loop_local_report.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Explain why variable loop counts on Inkling-2-Mini improve hard tasks while degrading easy tasks "
            "via overthinking, and design a budget-aware stop rule."
        ),
        "actions": ["fixed_loop_count", "confidence_stop", "verifier_stop", "difficulty_router"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "visits_per_task", "unit": "visits/task"}],
    },
    {
        "id": "SRS-038",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "RLT Gym BSAR02 bounded-state reasoning recipe",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/rlt_gym/bsar02/README.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Measure whether BSAR02 bounded-state supervision yields transferable iterative algorithms under "
            "fixed recurrent width."
        ),
        "actions": ["bsar02_stepwise", "bsar02_terminal", "increase_width", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-039",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "RLT Gym BSAR05 compositional rollout recipe",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/rlt_gym/bsar05/README.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Contrast BSAR05 rollout supervision against teacher-forced trajectories for mitigating "
            "compounding recurrent error."
        ),
        "actions": ["rollout_supervision", "teacher_forcing", "scheduled_sampling", "hold"],
        "metrics": [
            {"id": "verified_accuracy", "unit": "fraction"},
            {"id": "correct_to_wrong_rate", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-040",
        "faculty": "training_dynamics",
        "family": "rlt",
        "title": "RLT Gym BSAR09 MathCan exact oracle gym",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/rlt_gym/bsar09/README.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Use the exact MathCan oracle in BSAR09 to separate proof-state representation bottlenecks from "
            "search-policy errors."
        ),
        "actions": ["train_value_head", "train_policy_only", "oracle_relabeled_rollouts", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "decision_regret", "unit": "utility"}],
    },
    {
        "id": "SRS-041",
        "faculty": "loss_design",
        "family": "rlt",
        "title": "Hypergame Taste MTR-02A mathematical taste ranking",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/rlt_gym/hypergame_taste/MTR_02A_REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate whether MTR-02A pairwise taste ranking learns invariant research utility rather than "
            "surface length/format heuristics."
        ),
        "actions": ["mtr02a_pairwise", "length_debiased_ranker", "exact_oracle_utility", "hold"],
        "metrics": [{"id": "decision_regret", "unit": "utility"}, {"id": "verified_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-042",
        "faculty": "loss_design",
        "family": "rlt",
        "title": "Hypergame Taste MTR-02B affine audit and invariance",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/rlt_gym/hypergame_taste/MTR_02B_REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether MTR-02B affine-invariant reward normalization prevents scale exploitation in "
            "multi-objective research planning."
        ),
        "actions": ["affine_normalized_taste", "raw_weighted_sum", "rank_only_loss", "hold"],
        "metrics": [{"id": "decision_regret", "unit": "utility"}, {"id": "heldout_success", "unit": "fraction"}],
    },
    {
        "id": "SRS-043",
        "faculty": "loss_design",
        "family": "rlt",
        "title": "Hypergame Taste MTR-02C contingent decision policy",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/rlt_gym/hypergame_taste/MTR_02C_REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Compare contingent multi-step research policies (MTR-02C) against non-contingent open-loop plans "
            "under verifier uncertainty."
        ),
        "actions": ["contingent_policy", "open_loop_plan", "myopic_voi", "hold"],
        "metrics": [
            {"id": "decision_regret", "unit": "utility"},
            {"id": "verifier_calls_per_task", "unit": "calls/task"},
        ],
    },
    {
        "id": "SRS-044",
        "faculty": "curriculum",
        "family": "rlt",
        "title": "MeTTa looped research benchmark ablation protocol",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "metta_research_bench/looped/ablation_protocol.json",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Determine whether symbolic MeTTa rewriting tasks benefit from additional recurrent visits versus "
            "larger vocabulary/retrieval context."
        ),
        "actions": ["increase_visits", "expand_context_retrieval", "hybrid_symbolic_loop", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "visits_per_task", "unit": "visits/task"}],
    },
    # --- BPD: AMM01-AMM10, FSI02, Edge Reconstruction, EFD01, Hadamard, Depth Steering (16 cases: SRS-045..SRS-060) ---
    {
        "id": "SRS-045",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM01 agent memory confirmation lock",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm01_agent_memory/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether BPD-extracted memory components support causal intervention on agent memory slots "
            "with zero sham false-admission."
        ),
        "actions": ["bpd_memory_edit", "pca_basis_edit", "dose_matched_sham", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "sham_admission", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-046",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM02 cross-model memory sham amendment",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm02_cross_model_memory/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Diagnose why cross-model memory transfer failed under stricter dose-matched sham controls in "
            "AMM02 and specify alignment invariants."
        ),
        "actions": ["procrustes_align", "subspace_projection", "train_shared_adapter", "reject_transfer"],
        "metrics": [{"id": "sham_advantage", "unit": "nats/token"}, {"id": "sham_admission", "unit": "fraction"}],
    },
    {
        "id": "SRS-047",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM03 geometry of recurrent memory slots",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm03_geometry_memory/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Characterize orthogonality and subspace interference between recurrent memory slots in AMM03 and "
            "design an orthogonality regularizer."
        ),
        "actions": ["orthogonal_slot_reg", "unregularized_baseline", "rank_bottleneck", "hold"],
        "metrics": [{"id": "effective_rank", "unit": "rank"}, {"id": "heldout_task_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-048",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM04 noisy calibration under perturbation",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm04_noisy_calibration/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Determine how observation noise degrades BPD component calibration and how many sham replicates "
            "restore 90% detection power."
        ),
        "actions": ["increase_sham_replicates", "denoise_activations", "shrinkage_estimator", "hold"],
        "metrics": [{"id": "sham_admission", "unit": "fraction"}, {"id": "independent_roots", "unit": "roots"}],
    },
    {
        "id": "SRS-049",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM05 case routing and pre-source amendment",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm05_case_routing/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate whether pre-source routing components separate task families cleanly without leaking "
            "target labels into routing weights."
        ),
        "actions": ["pre_source_router", "post_source_router", "uniform_routing", "hold"],
        "metrics": [{"id": "heldout_task_accuracy", "unit": "fraction"}, {"id": "sham_admission", "unit": "fraction"}],
    },
    {
        "id": "SRS-050",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM06 selective trust under conflicting cues",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm06_selective_trust/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Investigate selective trust gating when internal memory conflicts with noisy external feedback in AMM06."
        ),
        "actions": ["selective_trust_gate", "always_trust_feedback", "ignore_feedback", "bayesian_gate"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "decision_regret", "unit": "utility"}],
    },
    {
        "id": "SRS-051",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM07 replicated feedback numeric repair",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm07_replicated_feedback/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Analyze the AMM07 pre-numeric-repair failure mode and establish precision bounds for stable "
            "replicated feedback training."
        ),
        "actions": ["fp32_feedback_accum", "bf16_replicated", "gradient_checkpoint_fix", "hold"],
        "metrics": [{"id": "restart_parity", "unit": "fraction"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-052",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM08 rank-3 causal memory bottleneck",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm08_rank3_causal_memory/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether a rank-3 causal subspace captures full task-relevant memory without loss of OOD "
            "compositional generalization."
        ),
        "actions": ["rank3_bottleneck", "rank8_bottleneck", "full_rank", "matched_sham_rank3"],
        "metrics": [
            {"id": "kept_minus_clean_nll", "unit": "nats/token"},
            {"id": "depth_ood_accuracy", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-053",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM09r two-slot memory reproducibility suite",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm09r_two_slot_memory/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Diagnose numeric replay limitations in AMM09/09r two-slot memory and isolate deterministic seed "
            "variance from slot-swap symmetry."
        ),
        "actions": ["symmetry_broken_init", "standard_init", "deterministic_replay", "hold"],
        "metrics": [{"id": "restart_parity", "unit": "fraction"}, {"id": "heldout_task_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-054",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD AMM10 exposed dissection and numeric tie fix",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/amm10_exposed_dissection/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Quantify how singular-value tie breaking distorted pre-fix AMM10 dissection receipts and verify "
            "tie-invariant subspace metrics."
        ),
        "actions": ["subspace_projector_metric", "vector_cosine_metric", "perturbed_svd", "hold"],
        "metrics": [{"id": "sham_advantage", "unit": "nats/token"}, {"id": "restart_parity", "unit": "fraction"}],
    },
    {
        "id": "SRS-055",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD FSI02 finite-state interventional world",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/FSI02_REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Verify whether BPD recovers exact minimal finite-state transition quotients on FSI02 CPU worlds "
            "better than linear probes."
        ),
        "actions": ["bpd_decomposition", "linear_probe_basis", "sae_dictionary", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "sham_admission", "unit": "fraction"}],
    },
    {
        "id": "SRS-056",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD depth steering gym DT03 review",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/depth_steering_gym/DT03_REVIEW.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Assess why native DT02a steering vectors were excluded in DT03 and design depth-invariant "
            "steering interventions."
        ),
        "actions": ["pass_indexed_steering", "global_steering", "jacobian_transport_steering", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "sham_admission", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-057",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD edge reconstruction ER08-ER12 results",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/edge_reconstruction/ER11_ER12_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Determine the sample complexity required for BPD edge reconstruction to distinguish direct vs "
            "mediated recurrent pathways."
        ),
        "actions": ["direct_edge_patch", "mediated_path_patch", "full_jacobian_trace", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "independent_roots", "unit": "roots"},
        ],
    },
    {
        "id": "SRS-058",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD EFD01 LoopScope10B/10C native transfer",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/efd01/LOOPSCOPE10C_GLOBAL_NATIVE_TRANSFER_20261118.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Compare local pass-specific vs global native transfer in EFD01/LoopScope10C and identify where "
            "transport breaks down."
        ),
        "actions": ["global_native_transfer", "pass_local_transfer", "jacobian_corrected", "hold"],
        "metrics": [
            {"id": "kept_minus_clean_nll", "unit": "nats/token"},
            {"id": "sham_advantage", "unit": "nats/token"},
        ],
    },
    {
        "id": "SRS-059",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD EFD01 LoopScope12 full-Jacobian native analysis",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/efd01/LOOPSCOPE12_FULL_J_NATIVE_20261118.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether full-Jacobian BPD components predict multi-step intervention effects significantly "
            "better than first-order linear approximations."
        ),
        "actions": ["full_jacobian_bpd", "first_order_bpd", "matched_sham", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "wall_seconds", "unit": "seconds"},
        ],
    },
    {
        "id": "SRS-060",
        "faculty": "mechinterp",
        "family": "bpd",
        "title": "BPD Hadamard population budgeted edge patching",
        "repo": "MoralityLabAI/BPD",
        "commit": "da0ebecfd2cf2f620605f17e5e4d0baafb1edd3b",
        "path": "mechinterp/bpd/experiments/hadamard_population/REVISION_20261126.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate Hadamard population coding for testing many causal edges simultaneously under a fixed "
            "intervention budget."
        ),
        "actions": ["hadamard_group_test", "one_at_a_time_patch", "adaptive_bisection", "hold"],
        "metrics": [
            {"id": "verifier_calls_per_task", "unit": "calls/task"},
            {"id": "sham_admission", "unit": "fraction"},
        ],
    },
    # --- LBF & Loss Factorials & Loop Schedule Algebra (14 cases: SRS-061..SRS-074) ---
    {
        "id": "SRS-061",
        "faculty": "loss_design",
        "family": "loss_factorial",
        "title": "LBF-11 native loss factorial experimental results",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_11_NATIVE_LOSS_FACTORIAL_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Decompose main effects and interaction terms in the LBF-11 loss factorial across auxiliary, "
            "intermediate, and terminal objectives."
        ),
        "actions": ["terminal_ce_only", "factorial_best_combo", "stepwise_aux_only", "shuffled_aux_control"],
        "metrics": [{"id": "verified_closure", "unit": "fraction"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-062",
        "faculty": "loss_design",
        "family": "loss_factorial",
        "title": "NEC03S source factorial ablation results",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/NEC03S_SOURCE_FACTORIAL_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Isolate source-data vs objective interactions in NEC03S and test whether source composition "
            "dominates loss-weighting gains."
        ),
        "actions": ["optimize_source_mix", "optimize_loss_weights", "joint_factorial", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "heldout_task_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-063",
        "faculty": "architecture",
        "family": "lbf",
        "title": "LBF-04 native trained recurrent baseline",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_04_NATIVE_TRAINED_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Analyze why LBF-04 native trained models plateau below symbolic closure and separate "
            "representation capacity from search depth."
        ),
        "actions": ["increase_recurrent_depth", "add_symbolic_cache", "train_longer", "hold"],
        "metrics": [{"id": "verified_closure", "unit": "fraction"}, {"id": "wall_seconds", "unit": "seconds"}],
    },
    {
        "id": "SRS-064",
        "faculty": "architecture",
        "family": "lbf",
        "title": "LBF-05 native hybrid symbolic-neural results",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_05_NATIVE_HYBRID_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Quantify the net closure-per-second gain of hybrid neural-symbolic LBF-05 over pure neural and "
            "pure symbolic baselines."
        ),
        "actions": ["hybrid_lbf05", "pure_symbolic", "pure_neural", "adaptive_handoff"],
        "metrics": [
            {"id": "verified_closure", "unit": "fraction"},
            {"id": "verifier_calls_per_task", "unit": "calls/task"},
        ],
    },
    {
        "id": "SRS-065",
        "faculty": "mechinterp",
        "family": "lbf",
        "title": "LBF-07 native causal rule induction",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_07_NATIVE_RULE_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether LBF-07 causal rule supervision transfers to unseen rewrite rule lengths without "
            "overfitting surface tokens."
        ),
        "actions": ["causal_rule_sup", "surface_token_sup", "structural_equivariance", "hold"],
        "metrics": [{"id": "depth_ood_accuracy", "unit": "fraction"}, {"id": "verified_closure", "unit": "fraction"}],
    },
    {
        "id": "SRS-066",
        "faculty": "curriculum",
        "family": "lbf",
        "title": "LBF-08 native proof repair dynamics",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_08_NATIVE_REPAIR_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Measure whether targeted failure-directed repair trajectories (LBF-08) outperform uniform "
            "resampling under matched verifier call budgets."
        ),
        "actions": ["failure_directed_repair", "uniform_resample", "verifier_guided_beam", "hold"],
        "metrics": [
            {"id": "verified_closure", "unit": "fraction"},
            {"id": "verifier_calls_per_task", "unit": "calls/task"},
        ],
    },
    {
        "id": "SRS-067",
        "faculty": "architecture",
        "family": "lbf",
        "title": "LBF-10 structural transport across domains",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_10_NATIVE_STRUCTURAL_TRANSPORT_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate structural transport in LBF-10 and identify which architectural features prevent "
            "negative transfer between symbolic families."
        ),
        "actions": ["shared_transport_core", "domain_adapter_heads", "independent_models", "hold"],
        "metrics": [
            {"id": "heldout_task_accuracy", "unit": "fraction"},
            {"id": "verified_closure", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-068",
        "faculty": "architecture",
        "family": "lbf",
        "title": "LBF-13 budget-constrained fresco search",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_13_BUDGET_FRESCO_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Optimize compute allocation between candidate generation and verifier pruning in LBF-13 under "
            "strict wall-clock caps."
        ),
        "actions": ["broad_cheap_proposer", "deep_narrow_proposer", "adaptive_budget_split", "hold"],
        "metrics": [{"id": "verified_closure", "unit": "fraction"}, {"id": "wall_seconds", "unit": "seconds"}],
    },
    {
        "id": "SRS-069",
        "faculty": "architecture",
        "family": "lbf",
        "title": "LBF-17 and LBF-18 scaling and negative recurrence audit",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research/lite_braille_fresco/LBF_18_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Explain the LBF-18 negative recurrence finding where additional unguided visits failed to "
            "improve verified closure."
        ),
        "actions": ["cap_visits_and_expand_pool", "add_stepwise_loss", "symbolic_prior_control", "hold"],
        "metrics": [{"id": "verified_closure", "unit": "fraction"}, {"id": "visits_per_task", "unit": "visits/task"}],
    },
    {
        "id": "SRS-070",
        "faculty": "training_dynamics",
        "family": "loop_schedule",
        "title": "Loop schedule algebra gamma v0 checkpoint study",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/checkpoint_loop_schedule_algebra_gamma_v0.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Formalize algebraic laws governing loop-depth schedule transitions and test commutativity of "
            "curriculum vs depth-schedule changes."
        ),
        "actions": ["monotone_depth_ramp", "cyclic_depth_schedule", "fixed_depth_control", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-071",
        "faculty": "training_dynamics",
        "family": "loop_schedule",
        "title": "Loop schedule kappa transient dynamics (v0.2)",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/loop_schedule_kappa_transient_v0_2.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Quantify transient loss spikes when switching recurrent visit depth mid-training and test warmup "
            "damping of optimizer moments."
        ),
        "actions": ["keep_moments_on_switch", "reset_moments_on_switch", "cosine_lr_dip_on_switch", "fixed_depth"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "grad_norm", "unit": "l2_norm"}],
    },
    {
        "id": "SRS-072",
        "faculty": "training_dynamics",
        "family": "loop_schedule",
        "title": "Loop schedule kappa data-order sensitivity (v0.2.1)",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/loop_schedule_kappa_data_order_v0_2_1.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Separate data-order hysteresis from loop-depth transition effects in kappa v0.2.1 using paired "
            "data permutations."
        ),
        "actions": ["paired_data_order_control", "curriculum_easy_to_hard", "random_shuffle", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "restart_parity", "unit": "fraction"}],
    },
    {
        "id": "SRS-073",
        "faculty": "training_dynamics",
        "family": "loop_schedule",
        "title": "Loop schedule kappa splice intervention (v0.2.2)",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/loop_schedule_kappa_splice_v0_2_2.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether splicing checkpoints across different loop depths preserves convergent fixed-point "
            "representations."
        ),
        "actions": ["splice_with_warmup", "direct_splice", "train_from_scratch", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-074",
        "faculty": "training_dynamics",
        "family": "loop_schedule",
        "title": "Loop schedule kappa optimizer state-moment study (v0.2.3)",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/loop_schedule_kappa_state_moment_v0_2_3.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Determine whether AdamW second-moment mismatch explains post-handoff instability during "
            "recurrence or corpus transitions."
        ),
        "actions": ["preserve_adam_moments", "rescale_v_moment", "reset_m_keep_v", "full_reset"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}, {"id": "grad_norm", "unit": "l2_norm"}],
    },
    # --- Activation Funnels, LoopScope & MMS (10 cases: SRS-075..SRS-084) ---
    {
        "id": "SRS-075",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "Activation Funnel AF01 exact quotient compression",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/activation_funnel/results/20261114/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Measure whether activation funnels collapse task-irrelevant variation into exact continuation "
            "quotients across recurrent passes."
        ),
        "actions": ["funnel_bottleneck_reg", "unconstrained_recurrence", "matched_sham_proj", "hold"],
        "metrics": [{"id": "effective_rank", "unit": "rank"}, {"id": "depth_ood_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-076",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "Activation Funnel AF02 address-erasure study",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/activation_funnel_af02/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether AF02 address erasure preserves causal algorithmic content while removing positional "
            "shortcut memorization."
        ),
        "actions": ["address_erasure_aux", "standard_rope_only", "random_position_shift", "hold"],
        "metrics": [{"id": "depth_ood_accuracy", "unit": "fraction"}, {"id": "sham_admission", "unit": "fraction"}],
    },
    {
        "id": "SRS-077",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "Activation Funnel AF03 protocol for multi-pass contraction",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/activation_funnel_af03/README.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Design a contraction-rate diagnostic separating beneficial funnel convergence from premature "
            "state collapse."
        ),
        "actions": ["spectral_contraction_reg", "jacobian_floor_reg", "baseline_unreg", "hold"],
        "metrics": [{"id": "effective_rank", "unit": "rank"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-078",
        "faculty": "mechinterp",
        "family": "mms",
        "title": "MMS-01 monitorable mechanistic supervision protocol",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/recurrence_monitorability_v0/aux_gym_v2_20261126/MMS_01_PROTOCOL.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Test whether MMS-01 auxiliary monitorability losses increase causal legibility without "
            "triggering steganographic evasion."
        ),
        "actions": ["mms01_aux_loss", "task_only_baseline", "adversarial_probe_audit", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "verified_accuracy", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-079",
        "faculty": "mechinterp",
        "family": "mms",
        "title": "MMS-02 native BPD monitorability integration",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/recurrence_monitorability_v0/aux_gym_v2_20261126/MMS_02_NATIVE_BPD.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Combine native BPD basis decomposition with MMS-02 auxiliary objectives to prevent "
            "monitorability drift across training steps."
        ),
        "actions": ["mms02_native_bpd", "static_probe_aux", "task_only", "hold"],
        "metrics": [{"id": "sham_advantage", "unit": "nats/token"}, {"id": "dev_nll", "unit": "nats/token"}],
    },
    {
        "id": "SRS-080",
        "faculty": "mechinterp",
        "family": "mms",
        "title": "MMS-03 causal TRM monitorability gym",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/recurrence_monitorability_v0/aux_gym_v2_20261126/MMS_03_CAUSAL_TRM.md",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": "Evaluate causal TRM monitorability under MMS-03 when latent state capacity is constrained.",
        "actions": ["mms03_causal_trm", "unconstrained_trm", "shuffled_monitor_control", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "depth_ood_accuracy", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-081",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "LoopScope Lean Q6 recurrence monitorability report",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/recurrence_monitorability_v0/loopscope_lean_q6/q6_report.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Compare LoopScope Q6 monitorability on Lean proof states against semantic-echo baselines to rule "
            "out input-copying illusions."
        ),
        "actions": ["loopscope_causal_patch", "semantic_echo_control", "linear_probe_only", "hold"],
        "metrics": [{"id": "sham_admission", "unit": "fraction"}, {"id": "verified_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-082",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "LoopScope toy Q5 TCA and Q9 trajectory reports",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/recurrence_monitorability_v0/loopscope_toy_q9/q9_report.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Synthesize Q5-TCA through Q9 LoopScope diagnostics into a pretraining checkpoint monitorability score."
        ),
        "actions": ["tca_trajectory_monitor", "final_layer_probe", "entropy_only_monitor", "hold"],
        "metrics": [
            {"id": "paired_target_minus_sham_nll", "unit": "nats/token"},
            {"id": "effective_rank", "unit": "rank"},
        ],
    },
    {
        "id": "SRS-083",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "Semantic echo controls in recurrence monitorability",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "experiments/recurrence_monitorability_v0/semantic_echo_controls/report.md",
        "evidence_status": "measured_result",
        "historical_failure": True,
        "question": (
            "Audit false-positive probe readouts caused by semantic echoing of prompt tokens and design "
            "counter-echo ablations."
        ),
        "actions": ["counter_echo_ablation", "naive_linear_probe", "interventional_rescue", "hold"],
        "metrics": [{"id": "sham_admission", "unit": "fraction"}, {"id": "false_acceptance", "unit": "fraction"}],
    },
    {
        "id": "SRS-084",
        "faculty": "mechinterp",
        "family": "activation_funnel",
        "title": "Inkling fixed-point audit (ink_fp_audit_02) report",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "research_gym/ink_fp_audit_02/REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Determine whether Inkling recurrent iterations converge to stable fixed points or limit cycles "
            "and link convergence to correctness."
        ),
        "actions": ["fixed_point_stop", "fixed_depth_baseline", "damped_iteration", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "visits_per_task", "unit": "visits/task"}],
    },
    # --- TRM / LDT / Storyworld / SGRT HoloARC (8 cases: SRS-085..SRS-092) ---
    {
        "id": "SRS-085",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "HybridTRMLDT dual-LDT 01-03 ablation series",
        "repo": "MoralityLabAI/HybridTRMLDT",
        "commit": "8446ca17adfd9f7e4a600c6f398c7cb40962933e",
        "path": "experiments/dual_ldt_03/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Compare dual-LDT coupled decision reasoning against single-LDT and pure-TRM baselines on "
            "strategic generalization."
        ),
        "actions": ["dual_ldt", "single_ldt", "trm_only", "hybrid_trm_ldt"],
        "metrics": [{"id": "heldout_success", "unit": "fraction"}, {"id": "decision_regret", "unit": "utility"}],
    },
    {
        "id": "SRS-086",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "HybridTRMLDT TRM Skill Gym 01 repair and curation report",
        "repo": "MoralityLabAI/HybridTRMLDT",
        "commit": "8446ca17adfd9f7e4a600c6f398c7cb40962933e",
        "path": "experiments/trm_skill_gym_01/REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Analyze why engineered Inky vs TRM-RLT arms diverge across repair and curation skills in trm_skill_gym_01."
        ),
        "actions": ["trm_rlt_arm", "inky_engineered_arm", "hybrid_router", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "wall_seconds", "unit": "seconds"}],
    },
    {
        "id": "SRS-087",
        "faculty": "long_horizon",
        "family": "trm_ldt",
        "title": "Storyworld architecture benchmark across TRM and LDT",
        "repo": "MoralityLabAI/HybridTRMLDT",
        "commit": "8446ca17adfd9f7e4a600c6f398c7cb40962933e",
        "path": "reports/storyworld_architecture_bench.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Evaluate long-horizon belief tracking and counterfactual consistency across Storyworld "
            "architectures under matched token budgets."
        ),
        "actions": ["hybrid_trm_ldt", "trm_baseline", "ldt_baseline", "latent_belief_aux"],
        "metrics": [
            {"id": "heldout_success", "unit": "fraction"},
            {"id": "overrides_per_episode", "unit": "overrides/episode"},
        ],
    },
    {
        "id": "SRS-088",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "RLM-TRM-LDT hybrid neighborhood v1.1 screening",
        "repo": "MoralityLabAI/LoopedTransformers",
        "commit": "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
        "path": "reports/rlm_trm_ldt_hybrid_neighborhood_v1_1.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Identify Pareto-optimal hybrid neighborhood couplings between RLM, TRM, and LDT modules under "
            "bounded compute."
        ),
        "actions": ["pareto_hybrid_v1_1", "pure_rlm", "pure_trm", "hold"],
        "metrics": [
            {"id": "verified_accuracy", "unit": "fraction"},
            {"id": "executed_blocks_per_token", "unit": "blocks/token"},
        ],
    },
    {
        "id": "SRS-089",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "DataGoblin game-adapter architecture tournament v2",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "configs/preregistrations/game_adapter_architecture_tournament_v2.yaml",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Evaluate preregistered game-adapter architecture tournament arms under deterministic development "
            "replay without leakage."
        ),
        "actions": ["adapter_tournament_winner", "flat_mlp_adapter", "recurrent_adapter", "hold"],
        "metrics": [{"id": "heldout_success", "unit": "fraction"}, {"id": "decision_regret", "unit": "utility"}],
    },
    {
        "id": "SRS-090",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "DataGoblin LDT v13-v16 edge-exact and receipt-sorter reviews",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "configs/preregistrations/ldt_adapter_receipt_sorter_v16_review.yaml",
        "evidence_status": "registered_protocol",
        "historical_failure": False,
        "question": (
            "Synthesize lessons across LDT v13 status composition, v14 gate replication, v15 edge correction, "
            "and v16 receipt sorting."
        ),
        "actions": ["ldt_v16_receipt_sorter", "ldt_v15_edge_exact", "ldt_v14_gate_first", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "false_acceptance", "unit": "fraction"}],
    },
    {
        "id": "SRS-091",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "SGRT HoloARC-01 holographic recurrent transfer results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/sgrt_holoarc_01/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether SGRT HoloARC-01 structural symmetry representations improve compositional transfer "
            "on held-out ARC-like grids."
        ),
        "actions": ["sgrt_holoarc_01", "standard_transformer", "equivariant_aug_only", "hold"],
        "metrics": [
            {"id": "heldout_task_accuracy", "unit": "fraction"},
            {"id": "depth_ood_accuracy", "unit": "fraction"},
        ],
    },
    {
        "id": "SRS-092",
        "faculty": "architecture",
        "family": "trm_ldt",
        "title": "SGRT HoloARC-03 scaled recurrent transfer results",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "86d7c7ee377cb9f235806bd58bd8efd22aae4d7b",
        "path": "training/sgrt_holoarc_03/RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Compare SGRT HoloARC-03 against HoloARC-01 to determine whether added depth or richer state "
            "readouts drove the observed delta."
        ),
        "actions": ["holoarc_03_full", "holoarc_01_depth_matched", "readout_only_upgrade", "hold"],
        "metrics": [
            {"id": "heldout_task_accuracy", "unit": "fraction"},
            {"id": "executed_blocks_per_token", "unit": "blocks/token"},
        ],
    },
    # --- Compactification-Theory & EvalMath (8 cases: SRS-093..SRS-100) ---
    {
        "id": "SRS-093",
        "faculty": "compactification",
        "family": "compactification",
        "title": "RRC compactification sufficient-state theory (RRC11)",
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "28d8186d2393f0f80d0d4302e86b0bb82ef61190",
        "path": "research/rrc_compactification/README_RRC11.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Derive exact continuation-sufficient quotient conditions in RRC11 and test value-aware vs "
            "predictive compression on recurrent states."
        ),
        "actions": ["value_aware_quotient", "predictive_bottleneck", "full_history_baseline", "hold"],
        "metrics": [{"id": "decision_regret", "unit": "utility"}, {"id": "effective_rank", "unit": "rank"}],
    },
    {
        "id": "SRS-094",
        "faculty": "compactification",
        "family": "compactification",
        "title": "RRC12 quotient stability under observation revocation",
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "28d8186d2393f0f80d0d4302e86b0bb82ef61190",
        "path": "research/rrc_compactification/README_RRC12.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Quantify when posterior-only state summaries fail under delayed observation revocation and "
            "design a minimal sufficient-state memory head."
        ),
        "actions": ["sufficient_state_head", "posterior_only_head", "explicit_replay_buffer", "hold"],
        "metrics": [{"id": "decision_regret", "unit": "utility"}, {"id": "heldout_task_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-095",
        "faculty": "compactification",
        "family": "compactification",
        "title": "Levin Sieve v1 pretrained TRM (LSV13) results",
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "28d8186d2393f0f80d0d4302e86b0bb82ef61190",
        "path": "research/levin_sieve_v1/pretrained_trm/LSV13_RESULTS.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Test whether Levin-complexity program search prioritization improves pretrained TRM sample "
            "efficiency on algorithmic benchmarks."
        ),
        "actions": ["levin_sieve_prior", "uniform_sampling", "length_only_prior", "hold"],
        "metrics": [{"id": "verified_accuracy", "unit": "fraction"}, {"id": "wall_seconds", "unit": "seconds"}],
    },
    {
        "id": "SRS-096",
        "faculty": "compactification",
        "family": "compactification",
        "title": "Algernon algebraic reasoning gym (ARG01) report",
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "28d8186d2393f0f80d0d4302e86b0bb82ef61190",
        "path": "research/algernon/algebraic_reasoning_gym/REPORT.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Use Algernon's algebraic invariant gym to distinguish genuine algebraic compactification from "
            "memorized symbol rewrites."
        ),
        "actions": ["invariant_preserving_loss", "standard_ce_loss", "group_equivariant_head", "hold"],
        "metrics": [{"id": "depth_ood_accuracy", "unit": "fraction"}, {"id": "verified_accuracy", "unit": "fraction"}],
    },
    {
        "id": "SRS-097",
        "faculty": "evaluation",
        "family": "evalmath",
        "title": "EvalMath correlated proof fidelity (CPF) prospective critique",
        "repo": "MoralityLabAI/EvalMath",
        "commit": "7c9214f128f81e02a4193d3129100fcac4cf80cf",
        "path": "paper/cpf_research_report.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Bound false-certification risk when teacher and verifier share correlated errors, and optimize "
            "calibration vs second-grader allocation."
        ),
        "actions": ["calibrate_gold_neg", "second_grader_audit", "single_verifier_only", "hold"],
        "metrics": [{"id": "false_acceptance", "unit": "fraction"}, {"id": "decision_regret", "unit": "utility"}],
    },
    {
        "id": "SRS-098",
        "faculty": "evaluation",
        "family": "evalmath",
        "title": "EvalMath BPD interventional separation theory",
        "repo": "MoralityLabAI/EvalMath",
        "commit": "7c9214f128f81e02a4193d3129100fcac4cf80cf",
        "path": "paper/bpd_interventional_separation.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Derive finite-sample separation bounds between true BPD causal bases and random orthogonal shams "
            "under bounded intervention noise."
        ),
        "actions": ["paired_bpd_sham_design", "unpaired_ablation", "increase_independent_roots", "hold"],
        "metrics": [{"id": "independent_roots", "unit": "roots"}, {"id": "sham_admission", "unit": "fraction"}],
    },
    {
        "id": "SRS-099",
        "faculty": "evaluation",
        "family": "evalmath",
        "title": "EvalMath interface-relative compactification",
        "repo": "MoralityLabAI/EvalMath",
        "commit": "7c9214f128f81e02a4193d3129100fcac4cf80cf",
        "path": "paper/interface_relative_compactification.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Connect interface-relative compactification bounds to evaluation-channel leakage and adaptive "
            "disclosure limits in iterative training gyms."
        ),
        "actions": ["strict_dev_sealed_firewall", "adaptive_disclosure_budget", "unbounded_feedback", "hold"],
        "metrics": [{"id": "false_acceptance", "unit": "fraction"}, {"id": "decision_regret", "unit": "utility"}],
    },
    {
        "id": "SRS-100",
        "faculty": "evaluation",
        "family": "evalmath",
        "title": "EvalMath FRC harmonic self-evaluation and Lean targets",
        "repo": "MoralityLabAI/EvalMath",
        "commit": "7c9214f128f81e02a4193d3129100fcac4cf80cf",
        "path": "paper/frc_harmonic_self_evaluation.md",
        "evidence_status": "measured_result",
        "historical_failure": False,
        "question": (
            "Assess when self-designed harmonic evaluation protocols remain valid without external oracles "
            "and formalize failure conditions in Lean."
        ),
        "actions": ["frc_with_external_anchor", "pure_self_eval", "lean_kernel_audit", "hold"],
        "metrics": [{"id": "false_acceptance", "unit": "fraction"}, {"id": "verified_accuracy", "unit": "fraction"}],
    },
]


def _git_blob(repo_path: Path, commit: str, rel_path: str) -> tuple[str, str, int]:
    raw = subprocess.check_output(
        ["git", "-C", str(repo_path), "show", f"{commit}:{rel_path}"],
        stderr=subprocess.STDOUT,
    )
    git_blob_sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    file_sha256 = hashlib.sha256(raw).hexdigest()
    return git_blob_sha, file_sha256, len(raw)


def build_expanded_catalog(
    seed_catalog_path: Path,
    checkouts: dict[str, Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expand the 16-case seed catalog to 100 distinct source-grounded configs."""
    seed = srs.read(seed_catalog_path)
    sources: list[dict[str, Any]] = []
    source_by_id: dict[str, dict[str, Any]] = {}
    for src in seed["sources"]:
        repo_path = checkouts[src["repo"]]
        blob_sha, file_sha256, nbytes = _git_blob(repo_path, src["commit"], src["path"])
        if blob_sha != src["git_blob_sha"]:
            raise ValueError(f"seed source blob mismatch for {src['id']}: {blob_sha} != {src['git_blob_sha']}")
        enriched = {**src, "file_sha256": file_sha256, "bytes": nbytes}
        sources.append(enriched)
        source_by_id[src["id"]] = enriched

    roots: list[dict[str, Any]] = []
    seen_config_hashes: set[str] = set()
    repo_counts: dict[str, int] = {}
    faculty_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    failure_count = 0

    for r in seed["roots"]:
        cfg_identity = {
            "title": r["title"],
            "faculty": r["faculty"],
            "sources": sorted(r["sources"]),
            "actions": r["actions"],
        }
        cfg_hash = srs.digest(cfg_identity)
        if cfg_hash in seen_config_hashes:
            raise ValueError(f"duplicate seed config hash for {r['id']}")
        seen_config_hashes.add(cfg_hash)
        enriched_root = {
            **r,
            "family": r["faculty"],
            "evidence_status": "proposed_scientific_review",
            "historical_failure": r["id"] in {"SRS-003", "SRS-007"},
            "config_sha256": cfg_hash,
        }
        roots.append(enriched_root)
        faculty_counts[r["faculty"]] = faculty_counts.get(r["faculty"], 0) + 1
        family_counts[enriched_root["family"]] = family_counts.get(enriched_root["family"], 0) + 1
        status_counts[enriched_root["evidence_status"]] = status_counts.get(enriched_root["evidence_status"], 0) + 1
        if enriched_root["historical_failure"]:
            failure_count += 1
        for sid in r["sources"]:
            repo_name = source_by_id[sid]["repo"]
            repo_counts[repo_name] = repo_counts.get(repo_name, 0) + 1

    # Add the 84 expanded entries (SRS-017..SRS-100)
    for spec in EXPANSION_SPECS:
        repo_path = checkouts[spec["repo"]]
        blob_sha, file_sha256, nbytes = _git_blob(repo_path, spec["commit"], spec["path"])
        src_id = f"src_{spec['id'].lower().replace('-', '_')}"
        src_row = {
            "id": src_id,
            "repo": spec["repo"],
            "commit": spec["commit"],
            "path": spec["path"],
            "git_blob_sha": blob_sha,
            "file_sha256": file_sha256,
            "bytes": nbytes,
        }
        sources.append(src_row)
        source_by_id[src_id] = src_row

        # Link to EvalMath power anchor where appropriate as secondary context
        root_sources = [src_id]
        if spec["faculty"] in {"mechinterp", "evaluation"} and "power" in source_by_id:
            root_sources.append("power")

        cfg_identity = {
            "repo": spec["repo"],
            "commit": spec["commit"],
            "path": spec["path"],
            "git_blob_sha": blob_sha,
            "actions": spec["actions"],
        }
        cfg_hash = srs.digest(cfg_identity)
        if cfg_hash in seen_config_hashes:
            raise ValueError(f"duplicate config hash detected for {spec['id']} ({spec['path']})")
        seen_config_hashes.add(cfg_hash)

        root_row = {
            "id": spec["id"],
            "faculty": spec["faculty"],
            "family": spec["family"],
            "title": spec["title"],
            "sources": root_sources,
            "question": spec["question"],
            "actions": spec["actions"],
            "metrics": spec["metrics"],
            "status": spec["evidence_status"],
            "evidence_status": spec["evidence_status"],
            "historical_failure": bool(spec["historical_failure"]),
            "split": "discovery",
            "config_sha256": cfg_hash,
            "prior_evidence": (
                "pinned source artifact with measured results; future continuations require independent receipt"
                if spec["evidence_status"] == "measured_result"
                else "pinned registered protocol/config; execution requires independent receipt"
            ),
        }
        roots.append(root_row)
        faculty_counts[spec["faculty"]] = faculty_counts.get(spec["faculty"], 0) + 1
        family_counts[spec["family"]] = family_counts.get(spec["family"], 0) + 1
        status_counts[spec["evidence_status"]] = status_counts.get(spec["evidence_status"], 0) + 1
        repo_counts[spec["repo"]] = repo_counts.get(spec["repo"], 0) + 1
        if spec["historical_failure"]:
            failure_count += 1

    catalog = srs.bind(
        {
            "schema": SCHEMA,
            "campaign": "DG-SRS-01",
            "seed_count": len(seed["roots"]),
            "expanded_count": len(roots),
            "unique_config_hashes": len(seen_config_hashes),
            "unique_source_pins": len(sources),
            "scope": (
                "100 distinct source-grounded training configurations and experimental "
                "registrations across six repositories. Measured vs registered status is "
                "preserved explicitly; no recipes fabricated."
            ),
            "sources": sources,
            "roots": roots,
        },
        "catalog_sha256",
    )

    inventory_manifest = srs.bind(
        {
            "schema": "dg.srs01.recipe_inventory_manifest.v1",
            "campaign": "DG-SRS-01",
            "catalog_sha256": catalog["catalog_sha256"],
            "total_configurations": len(roots),
            "unique_config_hashes": len(seen_config_hashes),
            "unique_pinned_git_blobs": len({s["git_blob_sha"] for s in sources}),
            "repositories_covered": sorted(repo_counts.keys()),
            "counts_by_repository_mentions": dict(sorted(repo_counts.items())),
            "counts_by_faculty": dict(sorted(faculty_counts.items())),
            "counts_by_family": dict(sorted(family_counts.items())),
            "counts_by_evidence_status": dict(sorted(status_counts.items())),
            "historical_failure_cases_retained": failure_count,
            "deduplication_verified": len(seen_config_hashes) == len(roots),
        },
        "manifest_sha256",
    )
    return catalog, inventory_manifest
