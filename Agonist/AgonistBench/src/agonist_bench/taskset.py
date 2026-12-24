"""Adapter for the Prime Verifiers Taskset API, distinct from benchmark version v2."""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

import verifiers.v1 as vf

from .core import Root, make_roots, mission, score
from .tool_server import AgonistState, WorkerConfig, WorkerToolset
from .worker import Meter


class AgonistData(vf.TaskData):
    root: dict[str, Any]


class AgonistTaskConfig(vf.TaskConfig):
    tools: WorkerConfig = WorkerConfig()
    allow_worker: bool = True


class AgonistTask(vf.Task[AgonistData, AgonistState, AgonistTaskConfig]):
    @classmethod
    def toolsets(cls, config: AgonistTaskConfig) -> list[vf.Toolset]:
        return [WorkerToolset(config.tools)] if config.allow_worker else []

    @vf.metric
    async def accounting(self, trace: vf.Trace) -> dict[str, float]:
        return {k: float(getattr(trace.state, k)) for k in vars(Meter())}

    @vf.reward
    async def artifact_quality(self, trace: vf.Trace) -> float:
        if trace.state.errors:
            raise RuntimeError("worker infrastructure failed; do not rank this rollout")
        root = Root(**self.data.root)
        result = score(root, trace.last_reply or "")
        usages = [call.usage for call in trace.calls]
        outer_tokens = (
            sum(u.prompt_tokens + u.completion_tokens for u in usages)
            if usages and all(u is not None for u in usages)
            else None
        )
        worker_tokens = trace.state.reported_tokens if trace.state.reported_calls == trace.state.calls else None
        totals = outer_tokens + worker_tokens if outer_tokens is not None and worker_tokens is not None else None
        trace.info["agonist"] = {
            **asdict(result),
            "root": root.id,
            "project": root.project,
            "family": root.family,
            "fraction": result.fraction,
            "fixture": self.config.allow_worker and self.config.tools.mode == "fixture",
            "controller_tokens": outer_tokens,
            "worker_tokens": worker_tokens,
            "total_tokens": totals,
            "worker_rpc_ms": trace.state.wall_ms,
        }
        return result.fraction


class AgonistConfig(vf.TasksetConfig):
    split: str = "dev"
    episodes_per_project: int = 3
    task: AgonistTaskConfig = AgonistTaskConfig()


class AgonistTaskset(vf.Taskset[AgonistTask, AgonistConfig]):
    def load(self) -> list[AgonistTask]:
        seed = os.environ.get("AGONIST_CONFIRM_SEED", "") if self.config.split == "confirm" else "public-smoke"
        instruction = '\nEnd with only {"stop":true,"artifact":{...}}. Return the artifact, not commentary.'
        return [
            AgonistTask(
                AgonistData(id=root.id, prompt=mission(root) + instruction, root=asdict(root)),
                self.config.task,
            )
            for root in make_roots(self.config.split, self.config.episodes_per_project, seed)
        ]
