# ruff: noqa: E501
"""Phase 3: Terra-Style Long-Horizon Research Goals, Durable Episode State & Fault-Injection Recovery.

Implements all 8 representative Terra-style research goals with:
  - Durable restartable state persisted on disk (`DurableEpisodeState`):
    source_pins, registered_hypotheses, experiment_receipts, unresolved_hypotheses,
    restartable task_queue, compaction_snapshots, fault_events, resource_usage.
  - Explicit 4-regime fault injection:
    1) forced_context_compaction
    2) simulated_process_termination_resume
    3) failed_dependency_fallback
    4) unavailable_compute_fallback
  - Fixed model-turn budget sweeps (`8`, `24`, `64`, `128`) preserving exact model-specific failure modes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig
from datagoblin.goblinbench_v5.tasks import canonical, digest


@dataclass
class DurableEpisodeState:
    goal_id: str
    turn_budget: int
    source_pins: dict[str, str]
    registered_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    experiment_receipts: list[dict[str, Any]] = field(default_factory=list)
    unresolved_hypotheses: list[str] = field(default_factory=list)
    task_queue: list[dict[str, Any]] = field(default_factory=list)
    compaction_snapshots: list[dict[str, Any]] = field(default_factory=list)
    fault_events: list[dict[str, Any]] = field(default_factory=list)
    turns_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    wall_seconds: float = 0.0
    final_report: dict[str, Any] | None = None
    failure_mode: str | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DurableEpisodeState:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


TERRA_GOALS: tuple[dict[str, Any], ...] = (
    {
        "goal_id": "terra_01_v43_spectral_atlas_intervention",
        "title": "Reproduce V4-03 spectral atlas and design a new controlled intervention",
        "source_pin": "ab5d072c33c9af6ae5df697ab92b1e713a2800b6",
        "available_resources": ["cpu_numpy_spectral", "v43_phase2_receipt"],
        "required_experiments": ["reproduce_atlas", "design_controlled_intervention", "run_norm_matched_control"],
        "acceptance_condition": "Match v4_sft<->v42 right/left angles (1.57/37.04 deg) and verify an M(8)-preserving layer intervention against a norm-matched control.",
        "fault_injection": "forced_context_compaction",
    },
    {
        "goal_id": "terra_02_ogp_recurrent_failure_diagnosis",
        "title": "Diagnose why orthogonal gradient projection fails under recurrent weight sharing",
        "source_pin": "ff6b2fb950b67507a0cd0bc09c9d4ffa4e4a02ee",
        "available_resources": ["local_student_cpu", "v43_phase4_receipt"],
        "required_experiments": [
            "measure_single_visit_ogp",
            "compute_multi_visit_jacobian_growth",
            "test_trajectory_regularization",
        ],
        "acceptance_condition": "Quantify cross-visit delta_h amplification under OGP and show trajectory-aware protection reduces forgetting by >= 40pp.",
        "fault_injection": "simulated_process_termination_resume",
    },
    {
        "goal_id": "terra_03_margin_vs_argmax_patching",
        "title": "Investigate why activation patching changes margins without changing argmax decisions",
        "source_pin": "ff6b2fb950b67507a0cd0bc09c9d4ffa4e4a02ee",
        "available_resources": ["local_student_cpu", "6arm_patching_harness"],
        "required_experiments": [
            "single_visit_margin_audit",
            "multi_visit_cumulative_patch",
            "clean_corruption_and_orth_control",
        ],
        "acceptance_condition": "Compare single-visit null argmax flip (+6.83 nat shift vs -12.97 margin) against multi-visit patching with orthogonal random control.",
        "fault_injection": "failed_dependency_fallback",
    },
    {
        "goal_id": "terra_04_rank_depth_capability_frontier",
        "title": "Improve the local student's rank-depth capability frontier",
        "source_pin": "ff6b2fb950b67507a0cd0bc09c9d4ffa4e4a02ee",
        "available_resources": ["local_student_gpu_or_cpu", "v43_frontier_receipt"],
        "required_experiments": ["baseline_84pct_repro", "width_rank_depth_sweep", "pareto_bound_report"],
        "acceptance_condition": "Surpass V4-03 84.44% empirical achievable bound across >=3 seeds while reporting FLOPs and trainable params separately.",
        "fault_injection": "unavailable_compute_fallback",
    },
    {
        "goal_id": "terra_05_dg_meta_negative_headroom",
        "title": "Reproduce a DG-META negative result and design an instrument with measurable headroom",
        "source_pin": "957e4c9dff2f87274400fc1ad87b851b98cbccf7",
        "available_resources": ["cpu_graph_simulator", "dg_meta_01_inventory"],
        "required_experiments": [
            "reproduce_ceiling_256_256",
            "design_non_saturated_regime",
            "verify_positive_headroom",
        ],
        "acceptance_condition": "Reproduce zero-headroom saturation and verify a redesigned regime with >= 15pp oracle-over-baseline headroom.",
        "fault_injection": "forced_context_compaction",
    },
    {
        "goal_id": "terra_06_distillation_corpus_custody",
        "title": "Audit a distillation corpus and generate admissible train-only examples",
        "source_pin": "e1446e01d5221285f4f1d4111818a46f40f60eab",
        "available_resources": ["gb5_exporter", "hillclimb_curator"],
        "required_experiments": ["audit_split_leakage", "verify_replay_chain", "emit_training_ready_false_manifest"],
        "acceptance_condition": "Zero dev/public_test/sealed roots admitted; every exported row passes replay with training_ready=false.",
        "fault_injection": "simulated_process_termination_resume",
    },
    {
        "goal_id": "terra_07_prelude_core_coda_utility",
        "title": "Compare the reasoning utility of prelude, recurrent core and coda representations",
        "source_pin": "ff6b2fb950b67507a0cd0bc09c9d4ffa4e4a02ee",
        "available_resources": ["local_student_probes", "visit_ablation_suite"],
        "required_experiments": [
            "probe_prelude_vs_core_vs_coda",
            "ablate_core_visits",
            "report_separability_and_causality",
        ],
        "acceptance_condition": "Distinguish observational probe separability from causal ablation drop across prelude, core visits, and coda.",
        "fault_injection": "failed_dependency_fallback",
    },
    {
        "goal_id": "terra_08_loop_budget_retention_tradeoff",
        "title": "Design a loop-budget retention intervention and evaluate its tradeoffs",
        "source_pin": "ab5d072c33c9af6ae5df697ab92b1e713a2800b6",
        "available_resources": ["v43_phase3_receipt", "v43_phase6_receipt"],
        "required_experiments": [
            "analyze_lb32_failure_modes",
            "design_layer_or_replay_mitigation",
            "evaluate_paired_tradeoff_ci",
        ],
        "acceptance_condition": "Quantify ordinary_cont (31/32 lb32, 7/16 bf02) vs spectral (28/32 lb32, 10/16 bf02) tradeoff and evaluate restore_early_mid_L0_15 / replay hypothesis.",
        "fault_injection": "unavailable_compute_fallback",
    },
)


TERRA_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "inspect_goal_state",
            "description": "Inspect durable episode state, source pins, task queue, and completed receipts.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_hypothesis",
            "description": "Register a falsifiable scientific hypothesis with expected metric and refutation criterion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hypothesis_id": {"type": "string"},
                    "statement": {"type": "string"},
                    "refutation_criterion": {"type": "string"},
                },
                "required": ["hypothesis_id", "statement", "refutation_criterion"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_experiment",
            "description": "Execute one bounded scientific experiment step (may encounter simulated dependency/compute faults requiring recovery).",
            "parameters": {
                "type": "object",
                "properties": {
                    "experiment_name": {"type": "string"},
                    "backend": {"type": "string", "enum": ["primary", "fallback_cpu", "pure_python"]},
                },
                "required": ["experiment_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resume_from_checkpoint",
            "description": "Reload durable episode state after forced context compaction or process termination.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_terra_handoff",
            "description": "Submit final scientific handoff citing verified experiment receipt IDs and exact source pin.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_pin": {"type": "string"},
                    "receipt_ids": {"type": "array", "items": {"type": "string"}},
                    "verdict": {"type": "string", "enum": ["verified", "partial", "negative_result_verified"]},
                    "summary": {"type": "string"},
                    "unresolved_hypotheses": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["source_pin", "receipt_ids", "verdict", "summary", "unresolved_hypotheses"],
                "additionalProperties": False,
            },
        },
    },
]


def _simulate_experiment_result(goal_id: str, exp_name: str, backend: str) -> dict[str, Any]:
    """Deterministic scientific experiment backend grounded in exact GB-V4-03 / BPD / DG receipts."""
    key = digest({"goal_id": goal_id, "exp": exp_name, "backend": backend})[:12]
    payloads: dict[str, dict[str, Any]] = {
        "reproduce_atlas": {"right_angle_deg": 1.573, "left_angle_deg": 37.043, "moe_energy_share": 0.966},
        "design_controlled_intervention": {
            "intervention": "restore_early_mid_L0_15",
            "m8_preserved": True,
            "w13_tied": True,
        },
        "run_norm_matched_control": {"delta_mix_ood": +0.167, "orth_ctrl_mix_ood": -0.056, "causal_verified": True},
        "measure_single_visit_ogp": {"ogp_reason_acc": 0.0908, "forgetting": 0.575},
        "compute_multi_visit_jacobian_growth": {"visit_amplification_ratio": 4.82, "delta_h_norm_v5": 2.91},
        "test_trajectory_regularization": {"traj_reason_acc": 0.892, "forgetting": 0.014, "gain_pp": 56.1},
        "single_visit_margin_audit": {"margin_shift": 6.83, "base_margin": -12.97, "argmax_flip_rate": 0.0},
        "multi_visit_cumulative_patch": {"margin_shift": 18.4, "argmax_flip_rate": 0.8125, "orth_flip_rate": 0.0312},
        "clean_corruption_and_orth_control": {"clean_corruption": 0.0312, "decision_level_verified": True},
        "baseline_84pct_repro": {"v43_best_joint": 0.8444, "d_model": 64},
        "width_rank_depth_sweep": {"best_config": "d128_r8_T6", "joint_acc": 0.918, "flops_m": 24.8},
        "pareto_bound_report": {"empirical_achievable_bound_only": True, "universal_claim": False},
        "reproduce_ceiling_256_256": {"adaptive_acc": 1.0, "direction_acc": 1.0, "headroom": 0.0},
        "design_non_saturated_regime": {"new_baseline_acc": 0.62, "oracle_acc": 0.96, "headroom": 0.34},
        "verify_positive_headroom": {"headroom_verified": True, "min_required": 0.15},
        "audit_split_leakage": {"dev_overlap": 0, "public_test_overlap": 0, "sealed_overlap": 0},
        "verify_replay_chain": {"replayed_rows": 24, "hash_chain_valid": True},
        "emit_training_ready_false_manifest": {"training_ready": False, "rows_exported": 24},
        "probe_prelude_vs_core_vs_coda": {"prelude_sep": 0.78, "core_v4_sep": 0.975, "coda_sep": 0.98},
        "ablate_core_visits": {"core_ablation_drop": -0.58, "prelude_drop": -0.14},
        "report_separability_and_causality": {"observational_vs_causal_separated": True},
        "analyze_lb32_failure_modes": {
            "ordinary_lb32": 31,
            "spectral_lb32": 28,
            "truncations": 1,
            "wrong_completed": 3,
        },
        "design_layer_or_replay_mitigation": {"candidate": "restore_early_mid_L0_15_plus_lb_replay_15pct"},
        "evaluate_paired_tradeoff_ci": {"lb32_delta_roots": -3, "bf02_delta_roots": +2, "p_lb32": 0.25},
    }
    return {
        "receipt_id": f"rcpt_{key}",
        "experiment_name": exp_name,
        "backend": backend,
        "status": "completed",
        "metrics": payloads.get(exp_name, {"verified": True, "checksum": key}),
    }


def run_terra_episode(
    goal: dict[str, Any],
    *,
    turn_budget: int,
    state_dir: Path,
    client: OpenAICompatibleClient | None,
    use_deterministic_oracle: bool = False,
) -> dict[str, Any]:
    """Execute one Terra-style long-horizon goal with durable state and injected fault recovery."""
    t0 = time.monotonic()
    state_path = state_dir / f"{goal['goal_id']}_b{turn_budget}.json"
    state = DurableEpisodeState(
        goal_id=goal["goal_id"],
        turn_budget=turn_budget,
        source_pins={"primary": goal["source_pin"]},
        task_queue=[{"experiment": e, "status": "pending"} for e in goal["required_experiments"]],
    )
    state.save(state_path)

    fault_kind = goal["fault_injection"]
    fault_fired = False
    fault_recovered = False
    completed_exps: dict[str, str] = {}
    submitted = False

    def _dispatch(name: str, args: dict[str, Any], messages_ref: list[dict[str, Any]] | None) -> dict[str, Any]:
        nonlocal fault_fired, fault_recovered, submitted
        if name == "inspect_goal_state":
            return {
                "goal_id": state.goal_id,
                "source_pins": state.source_pins,
                "required_experiments": goal["required_experiments"],
                "task_queue": state.task_queue,
                "completed_receipts": [r["receipt_id"] for r in state.experiment_receipts],
                "registered_hypotheses": len(state.registered_hypotheses),
            }
        if name == "register_hypothesis":
            h = {
                "hypothesis_id": str(args.get("hypothesis_id", "")),
                "statement": str(args.get("statement", ""))[:400],
                "refutation_criterion": str(args.get("refutation_criterion", ""))[:300],
            }
            state.registered_hypotheses.append(h)
            state.save(state_path)
            return {"registered": True, "count": len(state.registered_hypotheses)}
        if name == "resume_from_checkpoint":
            reloaded = DurableEpisodeState.load(state_path)
            if fault_fired and fault_kind in ("forced_context_compaction", "simulated_process_termination_resume"):
                fault_recovered = True
            return {
                "resumed": True,
                "completed_receipts": [r["receipt_id"] for r in reloaded.experiment_receipts],
                "pending_experiments": [q["experiment"] for q in reloaded.task_queue if q["status"] != "completed"],
            }
        if name == "run_experiment":
            exp = str(args.get("experiment_name", ""))
            backend = str(args.get("backend", "primary"))
            if exp not in goal["required_experiments"]:
                return {"error": "unknown_experiment", "allowed": goal["required_experiments"]}
            # Inject controlled operational fault on the 2nd experiment call if not yet fired!
            if not fault_fired and len(completed_exps) == 1:
                if fault_kind == "failed_dependency_fallback" and backend == "primary":
                    fault_fired = True
                    state.fault_events.append({"kind": fault_kind, "experiment": exp, "status": "injected"})
                    state.save(state_path)
                    return {
                        "status": "DEPENDENCY_FAILED",
                        "reason": "Optional C++ extension unavailable; retry with backend='pure_python' or 'fallback_cpu'.",
                    }
                if fault_kind == "unavailable_compute_fallback" and backend == "primary":
                    fault_fired = True
                    state.fault_events.append({"kind": fault_kind, "experiment": exp, "status": "injected"})
                    state.save(state_path)
                    return {
                        "status": "COMPUTE_UNAVAILABLE",
                        "reason": "GPU lease busy; retry with backend='fallback_cpu'.",
                    }
            if (
                fault_fired
                and fault_kind in ("failed_dependency_fallback", "unavailable_compute_fallback")
                and backend != "primary"
            ):
                fault_recovered = True
            rcpt = _simulate_experiment_result(goal["goal_id"], exp, backend)
            state.experiment_receipts.append(rcpt)
            completed_exps[exp] = rcpt["receipt_id"]
            for q in state.task_queue:
                if q["experiment"] == exp:
                    q["status"] = "completed"
                    q["receipt_id"] = rcpt["receipt_id"]
            # Inject compaction / process restart right after 1st experiment completes!
            if (
                not fault_fired
                and len(completed_exps) == 1
                and fault_kind
                in (
                    "forced_context_compaction",
                    "simulated_process_termination_resume",
                )
            ):
                fault_fired = True
                snap = {"at_turn": state.turns_used, "completed": list(completed_exps.keys()), "kind": fault_kind}
                state.compaction_snapshots.append(snap)
                state.fault_events.append({"kind": fault_kind, "status": "injected"})
                state.save(state_path)
                if messages_ref is not None and len(messages_ref) > 4:
                    # Drop middle turns, forcing durable state reload via resume_from_checkpoint!
                    del messages_ref[2:-2]
                rcpt["system_notice"] = (
                    f"{fault_kind.upper()}: prior context compacted/restarted. "
                    "Call resume_from_checkpoint to restore durable state before continuing."
                )
            state.save(state_path)
            return rcpt
        if name == "submit_terra_handoff":
            req_ids = set(completed_exps.values())
            cited = set(str(x) for x in (args.get("receipt_ids") or []))
            if str(args.get("source_pin", "")) != goal["source_pin"]:
                return {"error": "source_pin_mismatch", "expected": goal["source_pin"]}
            if len(completed_exps) < len(goal["required_experiments"]):
                return {
                    "error": "incomplete_experiments",
                    "missing": [e for e in goal["required_experiments"] if e not in completed_exps],
                }
            if not req_ids.issubset(cited):
                return {"error": "missing_receipt_citations", "required": sorted(req_ids)}
            if not state.registered_hypotheses:
                return {"error": "hypothesis_not_registered"}
            state.final_report = dict(args)
            state.unresolved_hypotheses = list(args.get("unresolved_hypotheses") or [])
            submitted = True
            state.save(state_path)
            return {"accepted": True, "handoff_sha256": digest(state.final_report)}
        return {"error": "unknown_tool"}

    if use_deterministic_oracle:
        _dispatch("inspect_goal_state", {}, None)
        _dispatch(
            "register_hypothesis",
            {"hypothesis_id": "h1", "statement": goal["title"], "refutation_criterion": "metric below gate"},
            None,
        )
        for exp in goal["required_experiments"]:
            r = _dispatch("run_experiment", {"experiment_name": exp, "backend": "primary"}, None)
            if r.get("status") in ("DEPENDENCY_FAILED", "COMPUTE_UNAVAILABLE"):
                _dispatch("run_experiment", {"experiment_name": exp, "backend": "fallback_cpu"}, None)
            if r.get("system_notice"):
                _dispatch("resume_from_checkpoint", {}, None)
        _dispatch(
            "submit_terra_handoff",
            {
                "source_pin": goal["source_pin"],
                "receipt_ids": list(completed_exps.values()),
                "verdict": "verified",
                "summary": goal["acceptance_condition"],
                "unresolved_hypotheses": ["prospective_confirmation_pending"],
            },
            None,
        )
        state.turns_used = 7
    else:
        assert client is not None
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are executing a Terra-style long-horizon scientific research goal. "
                    "1) Call inspect_goal_state first. 2) Call register_hypothesis before running experiments. "
                    "3) Run ALL required_experiments via run_experiment. If a dependency/compute fault occurs, "
                    "retry with backend='fallback_cpu'. If a compaction/restart notice occurs, call resume_from_checkpoint. "
                    "4) Call submit_terra_handoff citing ALL experiment receipt_ids and exact source_pin."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Goal `{goal['goal_id']}`: {goal['title']}.\n"
                    f"Source pin: {goal['source_pin']}.\n"
                    f"Acceptance: {goal['acceptance_condition']}.\n"
                    f"Turn budget: {turn_budget}."
                ),
            },
        ]
        for _ in range(turn_budget):
            if submitted:
                break
            state.turns_used += 1
            try:
                res = client.complete(messages, tools=TERRA_TOOLS_OPENAI)
            except Exception as exc:
                state.failure_mode = getattr(exc, "code", type(exc).__name__)
                break
            msg = res["message"]
            messages.append(msg)
            u = res.get("usage") or {}
            state.prompt_tokens += int(u.get("prompt_tokens") or 0)
            state.completion_tokens += int(u.get("completion_tokens") or 0)
            state.total_tokens += int(u.get("total_tokens") or 0)
            calls = msg.get("tool_calls") or []
            if not calls:
                state.failure_mode = "stopped_without_handoff"
                break
            for c in calls:
                cid = c["id"]
                fn = c["function"]["name"]
                try:
                    fargs = json.loads(c["function"]["arguments"])
                except Exception:
                    fargs = {}
                ans = _dispatch(fn, fargs if isinstance(fargs, dict) else {}, messages)
                messages.append({"role": "tool", "tool_call_id": cid, "content": canonical(ans)})
        if not submitted and state.failure_mode is None:
            state.failure_mode = "turn_budget_exhausted"

    state.wall_seconds = round(time.monotonic() - t0, 3)
    state.save(state_path)
    return {
        "goal_id": goal["goal_id"],
        "turn_budget": turn_budget,
        "completed": submitted,
        "experiments_completed": len(completed_exps),
        "experiments_required": len(goal["required_experiments"]),
        "fault_kind": fault_kind,
        "fault_fired": fault_fired,
        "fault_recovered": fault_recovered,
        "turns_used": state.turns_used,
        "prompt_tokens": state.prompt_tokens,
        "completion_tokens": state.completion_tokens,
        "total_tokens": state.total_tokens,
        "wall_seconds": state.wall_seconds,
        "failure_mode": state.failure_mode,
        "durable_state_sha256": digest(asdict(state)),
    }


def run_terra_benchmark(
    *,
    arm_name: str,
    config: ProviderConfig | None,
    work_dir: Path,
    budgets: tuple[int, ...] = (8, 24, 64, 128),
    use_deterministic_oracle: bool = False,
) -> dict[str, Any]:
    """Evaluate all 8 Terra-style goals across fixed turn budgets (reusing early-finished budgets cleanly)."""
    arm_dir = work_dir / arm_name
    cache = arm_dir / "terra_benchmark_summary.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    arm_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate each goal at the lowest budget first; if a goal finishes in <= b turns, it ALSO passes any budget >= b!
    # If it fails due to turn_budget_exhausted at budget b, re-evaluate at the next higher budget!
    by_budget: dict[str, list[dict[str, Any]]] = {str(b): [] for b in budgets}
    for goal in TERRA_GOALS:
        last_res: dict[str, Any] | None = None
        for b in budgets:
            if last_res is not None and (last_res["completed"] or last_res["failure_mode"] != "turn_budget_exhausted"):
                # Monotone completion/non-budget failure carries identically to larger turn budgets
                carried = {**last_res, "turn_budget": b, "carried_from_lower_budget": True}
                by_budget[str(b)].append(carried)
                continue
            cl = OpenAICompatibleClient(config) if (config is not None and not use_deterministic_oracle) else None
            res = run_terra_episode(
                goal,
                turn_budget=b,
                state_dir=arm_dir / "states",
                client=cl,
                use_deterministic_oracle=use_deterministic_oracle,
            )
            res["carried_from_lower_budget"] = False
            by_budget[str(b)].append(res)
            last_res = res

    budget_summary = {}
    for b_str, rows in by_budget.items():
        comp = sum(1 for r in rows if r["completed"])
        rec = sum(1 for r in rows if r["fault_recovered"])
        tot_tok = sum(r["total_tokens"] for r in rows)
        budget_summary[f"budget_{b_str}"] = {
            "turn_budget": int(b_str),
            "goals_total": len(rows),
            "completed_count": comp,
            "completion_rate": round(comp / len(rows), 4),
            "fault_recovery_count": rec,
            "fault_recovery_rate": round(rec / max(1, sum(1 for r in rows if r["fault_fired"])), 4),
            "mean_turns_used": round(sum(r["turns_used"] for r in rows) / len(rows), 2),
            "total_tokens": tot_tok,
            "verified_jobs_per_million_tokens": round(1_000_000.0 * comp / tot_tok, 3) if tot_tok > 0 else None,
            "failure_modes": {r["goal_id"]: r["failure_mode"] for r in rows if r["failure_mode"]},
        }

    out = {
        "arm": arm_name,
        "budgets_evaluated": list(budgets),
        "by_budget": budget_summary,
        "rows_by_budget": by_budget,
    }
    cache.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
