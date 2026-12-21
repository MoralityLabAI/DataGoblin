"""Per-rollout worker process for Prime Verifiers."""

from __future__ import annotations

from typing import Any

import verifiers.v1 as vf

from .core import Root
from .worker import Limits, Meter, ask


class AgonistState(vf.State):
    calls: int = 0
    reserved_tokens: int = 0
    reported_tokens: int = 0
    reported_calls: int = 0
    wall_ms: int = 0
    errors: int = 0


class WorkerConfig(vf.ToolsetConfig):
    mode: str = "fixture"
    fixed_ticket: bool = False
    max_calls: int = 3
    max_reserved_tokens: int = 6144
    context_tokens: int = 2048
    output_tokens: int = 512
    timeout_s: int = 20


class WorkerToolset(vf.Toolset[WorkerConfig, AgonistState]):
    TOOL_PREFIX = "worker"

    async def setup_task(self, task: vf.TaskData) -> None:
        self.root = Root(**task.root)
        # Authoritative per-server counters prevent concurrent requests from double-admitting budget.
        self.meter = Meter()

    @vf.tool
    def ask_worker(self, instruction: str) -> dict[str, Any]:
        """Ask the pinned inference-only worker for an artifact or a specific correction."""
        cfg = self.config
        limits = Limits(cfg.max_calls, cfg.max_reserved_tokens, cfg.context_tokens, cfg.output_tokens, cfg.timeout_s)
        query = "Return the requested artifact as JSON." if cfg.fixed_ticket else instruction
        try:
            return ask(self.root, query, self.meter, limits, cfg.mode)
        finally:
            for k, v in vars(self.meter).items():
                setattr(self.state, k, v)



if __name__ == "__main__":
    WorkerToolset.run()
