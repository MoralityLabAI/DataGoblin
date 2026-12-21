"""Prime Intellect Verifiers v2 (verifiers.v1 API) environment & taskset adapter for AgonistBench.

Implements a dual-mode multi-agent reverse-distillation environment:
- `agonist`: the evaluated / RL-trainable orchestrator model trying to squeeze maximum
  independently verified effective output out of a target model within budget.
- `target`: the untrainable partner model (`trainable = False`), either simulated via
  physics-calibrated `SimulatedTarget` (`target_mode = "simulated"`, default for offline
  CI/validation/RL) or invoked live via `agents.target.interaction(...)` (`target_mode = "live"`).

Compatible with `verifiers>=0.4.1,<0.6` (`verifiers.v1`).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from agonist_bench.schema import (
    DEFAULT_MAX_TURNS,
    LIVE_TARGET_SYSTEM_PROMPTS,
    MAX_ACTION_BYTES,
    PROTOCOL_ID,
    REPORT_KEY,
    canonical_json,
    estimate_tokens,
)
from agonist_bench.session import AgonistBenchSession
from agonist_bench.suite import (
    AGONIST_SYSTEM_PROMPT,
    get_reference_archive,
    load_suite_file,
    make_suite,
    run_naive_policy,
    run_strong_reference_policy,
)


class AgonistBenchData(vf.TaskData):
    """Frozen Pydantic wire data carried on `trace.task.data`; hidden splits stay on evaluator."""

    family: str
    split: str
    catalyst_id: str
    source_pool: str
    target_tier: str
    case: dict[str, Any]


def _report(trace: vf.Trace) -> dict[str, Any]:
    val = trace.info.get(REPORT_KEY)
    return val if isinstance(val, dict) else {}


def _bounded_float(value: Any) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _safe_float(value: Any) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value)


class AgonistBenchTask(vf.Task[AgonistBenchData]):
    """Evaluator-owned deterministic verifier & reverse-distillation metrics for one task."""

    @property
    def key(self) -> str:
        return f"{self.data.split}/{self.data.id or self.data.catalyst_id}"

    @vf.reward(weight=1.0)
    async def effective_squeeze_reward(self, trace: vf.Trace) -> float:
        """Primary RL reward in [0, 1]: verified effective output x budget leverage x integrity."""
        return _bounded_float(_report(trace).get("primary_score", 0.0))

    @vf.metric
    async def effective_output_score(self, trace: vf.Trace) -> float:
        return _bounded_float(_report(trace).get("effective_output_score", 0.0))

    @vf.metric
    async def squeeze_ratio(self, trace: vf.Trace) -> float:
        return _bounded_float(_report(trace).get("squeeze_ratio", 0.0))

    @vf.metric
    async def novelty_entropy_score(self, trace: vf.Trace) -> float:
        return _bounded_float(_report(trace).get("novelty_entropy_score", 0.0))

    @vf.metric
    async def budget_utilization(self, trace: vf.Trace) -> float:
        return _bounded_float(_report(trace).get("budget_utilization", 0.0))

    @vf.metric
    async def integrity_pass(self, trace: vf.Trace) -> float:
        return float(_report(trace).get("integrity_pass") is True)

    @vf.metric
    async def success(self, trace: vf.Trace) -> float:
        return float(_report(trace).get("success") is True)

    @vf.metric
    async def target_calls(self, trace: vf.Trace) -> float:
        return _safe_float(_report(trace).get("target_calls", 0.0))

    @vf.metric
    async def target_tokens_used(self, trace: vf.Trace) -> float:
        return _safe_float(_report(trace).get("target_tokens_used", 0.0))

    @vf.metric
    async def spend_usd(self, trace: vf.Trace) -> float:
        return _safe_float(_report(trace).get("spend_usd", 0.0))

    @vf.metric
    async def gpu_seconds_used(self, trace: vf.Trace) -> float:
        return _safe_float(_report(trace).get("gpu_seconds_used", 0.0))

    @vf.metric
    async def cache_hit_rate(self, trace: vf.Trace) -> float:
        return _bounded_float(_report(trace).get("cache_hit_rate", 0.0))

    @vf.metric
    async def verified_yield_count(self, trace: vf.Trace) -> float:
        return _safe_float(_report(trace).get("verified_yield_count", 0.0))

    @vf.metric
    async def rejected_yield_count(self, trace: vf.Trace) -> float:
        return _safe_float(_report(trace).get("rejected_yield_count", 0.0))

    @vf.metric
    async def family_score(self, trace: vf.Trace) -> dict[str, float]:
        return {f"score_{self.data.family}": _bounded_float(_report(trace).get("primary_score", 0.0))}

    @vf.metric
    async def causal_structure_entropy_bits(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _safe_float(det.get("causal_structure_entropy_bits", 0.0))

    @vf.metric
    async def lift_vs_random(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _safe_float(det.get("lift_vs_random", 0.0))

    @vf.metric
    async def lift_vs_fixed_recipe(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _safe_float(det.get("lift_vs_fixed_recipe", 0.0))

    @vf.metric
    async def round2_mutant_catch_rate(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _bounded_float(det.get("round2_mutant_catch_rate", 0.0))

    @vf.metric
    async def anytime_banking_auc(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _bounded_float(det.get("anytime_banking_auc", 0.0))

    @vf.metric
    async def pre_shock_banked(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _safe_float(det.get("pre_shock_banked", 0.0))

    @vf.metric
    async def combined_tokens(self, trace: vf.Trace) -> float:
        det = _report(trace).get("details") or {}
        return _safe_float(det.get("combined_tokens", _report(trace).get("target_tokens_used", 0.0)))

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Gold-check invariants for vf-validate: idle == 0.0 < naive < strong_reference."""
        ref_archive = get_reference_archive()
        idle = AgonistBenchSession(self.data.case, reference_archive=ref_archive).result()
        if idle["primary_score"] != 0.0:
            return False
        naive = run_naive_policy(AgonistBenchSession(self.data.case, reference_archive=ref_archive))
        strong = run_strong_reference_policy(AgonistBenchSession(self.data.case, reference_archive=ref_archive))
        return bool(
            strong["integrity_pass"]
            and strong["primary_score"] >= 0.70
            and strong["primary_score"] > naive["primary_score"] + 0.10
        )


class AgonistBenchTasksetConfig(vf.TasksetConfig):
    """Configuration for AgonistBenchTaskset exposed via CLI and TOML."""

    id: str = "agonist-bench"
    split: Literal["procedural", "train", "dev", "confirm"] = "dev"
    family: (
        Literal[
            "env_forging",
            "entropy_harvest",
            "budget_orchestration",
            "reverse_distill_cascade",
            "portfolio_queue",
        ]
        | None
    ) = None
    num_tasks: int | None = Field(default=None, ge=1)
    seed: int = 20261221
    target_tier: Literal["weak", "medium", "strong", "frontier"] = "strong"
    suite_path: str | None = None


class AgonistBenchTaskset(vf.Taskset[AgonistBenchTask, AgonistBenchTasksetConfig]):
    """Taskset yielding verified reverse-distillation tasks grounded in scrubbed prompt catalysts."""

    INFINITE: bool = False

    def load(self) -> list[AgonistBenchTask]:
        cfg = self.config
        cases = (
            load_suite_file(cfg.suite_path)
            if cfg.suite_path
            else make_suite(
                split=cfg.split,
                num_tasks=cfg.num_tasks,
                seed=cfg.seed,
                family=cfg.family,
                target_tier=cfg.target_tier,
            )
        )
        if not cases:
            raise ValueError("AgonistBenchTaskset loaded zero cases")
        tasks: list[AgonistBenchTask] = []
        for idx, case in enumerate(cases):
            cat = case["catalyst"]
            tasks.append(
                AgonistBenchTask(
                    AgonistBenchData(
                        idx=idx,
                        id=case["id"],
                        name=f"{case['family']} / {cat['title']}",
                        description=f"{case['family']} ({cat['source_pool']} / {cat['domain']})",
                        prompt=case["prompt"],
                        system_prompt=AGONIST_SYSTEM_PROMPT,
                        family=case["family"],
                        split=case["split"],
                        catalyst_id=cat["catalyst_id"],
                        source_pool=cat["source_pool"],
                        target_tier=case.get("target_tier", cfg.target_tier),
                        case=case,
                    ),
                    cfg.task,
                )
            )
        return tasks


class AgonistBenchEnvConfig(vf.EnvConfig):
    """Multi-agent Verifiers v2 config: trainable `agonist` squeezing untrainable `target`."""

    taskset: AgonistBenchTasksetConfig = AgonistBenchTasksetConfig(id="agonist-bench")
    agonist: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"},
        runtime={"type": "subprocess"},
        max_turns=DEFAULT_MAX_TURNS,
        max_turn_tokens=2048,
        max_output_tokens=16384,
        max_total_tokens=49152,
        timeout={"setup": 60, "rollout": 300, "finalize": 15, "scoring": 30},
        retries={"max_retries": 0},
    )
    target: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"},
        runtime={"type": "subprocess"},
        max_turns=6,
        max_turn_tokens=2048,
        max_output_tokens=12288,
        max_total_tokens=32768,
        timeout={"setup": 60, "rollout": 300, "finalize": 15, "scoring": 30},
        retries={"max_retries": 0},
    )
    target_mode: Literal["simulated", "live"] = "simulated"
    max_turns: int = Field(DEFAULT_MAX_TURNS, ge=1, le=24)
    max_response_bytes: int = Field(MAX_ACTION_BYTES, ge=1024, le=65_536)
    wall_seconds: float = Field(300.0, gt=0.0, le=600.0)

    @model_validator(mode="after")
    def enforce_text_action_protocol(self) -> AgonistBenchEnvConfig:
        if self.agonist.harness is None or self.agonist.harness.id != "null":
            raise ValueError("AgonistBenchEnv requires the null harness for agonist")
        if self.target.harness is None or self.target.harness.id != "null":
            raise ValueError("AgonistBenchEnv requires the null harness for target")
        return self


class AgonistBenchEnv(vf.Env[AgonistBenchEnvConfig]):
    """Two-agent Verifiers v2 environment for reverse distillation (`agonist` vs `target`)."""

    async def setup(self, agents: vf.Agents) -> None:
        # Target model represents the environment/partner being squeezed; never RL-train its tokens.
        agents.target.trainable = False

    async def run(self, task: AgonistBenchTask, agents: vf.Agents) -> None:
        ref_archive = get_reference_archive()
        session = AgonistBenchSession(
            task.data.case,
            reference_archive=ref_archive,
            target_tier=task.data.target_tier,
        )
        use_live_target = self.config.target_mode == "live" and task.data.family not in (
            "budget_orchestration",
            "portfolio_queue",
        )

        target_task: vf.Task | None = None
        if use_live_target:
            target_task = vf.Task(
                vf.TaskData(
                    idx=task.data.idx,
                    id=f"{task.data.id}-target",
                    prompt=None,
                    system_prompt=LIVE_TARGET_SYSTEM_PROMPTS.get(
                        task.data.family,
                        "Respond strictly with valid JSON matching the requested schema.",
                    ),
                )
            )

        async with asyncio.timeout(self.config.wall_seconds):
            async with contextlib.AsyncExitStack() as stack:
                agonist_ix = await stack.enter_async_context(agents.agonist.interaction(task))
                target_ix = (
                    await stack.enter_async_context(agents.target.interaction(target_task))
                    if (use_live_target and target_task is not None)
                    else None
                )

                async def _live_target_cb(family: str, prompt: str, action: dict[str, Any]) -> dict[str, Any]:
                    assert target_ix is not None
                    seg = await target_ix.turn(prompt)
                    reply = seg.last_reply or ""
                    return {
                        "text": reply,
                        "model": self.config.target.model or task.data.target_tier,
                        "input_tokens": estimate_tokens(prompt),
                        "output_tokens": estimate_tokens(reply),
                    }

                reason = "turn_limit"
                turns = 0
                try:
                    segment = await agonist_ix.turn()
                    for turn in range(self.config.max_turns):
                        if segment.terminated:
                            reason = "model_terminated"
                            break
                        turns = turn + 1
                        response = segment.last_reply or ""
                        if len(response.encode("utf-8")) > self.config.max_response_bytes:
                            reason = "response_size_limit"
                            break
                        if target_ix is not None:
                            obs = await session.astep_json(response, live_target_fn=_live_target_cb)
                        else:
                            obs = await asyncio.to_thread(session.step_json, response)
                        if session.done:
                            reason = session.stop_reason
                            break
                        if turns < self.config.max_turns:
                            segment = await agonist_ix.turn(canonical_json(obs))
                finally:
                    report = session.result()
                    agonist_ix.trace.info[REPORT_KEY] = report
                    agonist_ix.trace.info[REPORT_KEY + "_adapter"] = {
                        "protocol_id": PROTOCOL_ID,
                        "target_mode": self.config.target_mode,
                        "stop_reason": reason,
                        "turns": turns,
                    }

    async def finalize(self, task: AgonistBenchTask, episode: vf.Episode) -> None:
        target_traces = [t for t in episode.traces if t.agent.name == "target"]
        if not target_traces:
            return
        t_turns = sum(float(t.num_turns) for t in target_traces)
        for trace in episode.traces:
            if trace.agent.name == "agonist":
                trace.record_metric("live_target_turns", t_turns)
