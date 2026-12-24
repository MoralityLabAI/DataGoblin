"""A bounded, non-executing worker bridge. Default mode is fixture-only."""

from __future__ import annotations

import http.client
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

from .core import Root, _gold_schedule, mission


@dataclass(frozen=True)
class Limits:
    calls: int = 3
    tokens: int = 6144
    context_tokens: int = 2048
    output_tokens: int = 512
    timeout_s: int = 20

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in vars(self).values()):
            raise ValueError("limits must be positive integers")
        if self.context_tokens < self.output_tokens:
            raise ValueError("context reservation must include maximum completion")


@dataclass
class Meter:
    calls: int = 0
    reserved_tokens: int = 0
    reported_tokens: int = 0
    reported_calls: int = 0
    wall_ms: int = 0
    errors: int = 0

    def fits(self, limits: Limits) -> bool:
        return self.calls < limits.calls and self.reserved_tokens + limits.context_tokens <= limits.tokens

    def reserve(self, limits: Limits) -> None:
        if not self.fits(limits):
            raise ValueError("rollout budget exhausted")
        self.calls += 1
        self.reserved_tokens += limits.context_tokens


def reserve_run(path: str, run_id: str, reserve: int, call_cap: int, token_cap: int) -> bool:
    """Reserve under a SQLite write lock; no refund on timeout or missing provider usage."""
    with sqlite3.connect(path, timeout=10, isolation_level="IMMEDIATE") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS caps (run TEXT PRIMARY KEY, calls INT, tokens INT, "
            "call_cap INT, token_cap INT)"
        )
        db.execute("INSERT OR IGNORE INTO caps VALUES (?, 0, 0, ?, ?)", (run_id, call_cap, token_cap))
        cur = db.execute(
            "UPDATE caps SET calls = calls + 1, tokens = tokens + ? WHERE run = ? "
            "AND call_cap = ? AND token_cap = ? AND calls < call_cap AND tokens + ? <= token_cap",
            (reserve, run_id, call_cap, token_cap, reserve),
        )
        return cur.rowcount == 1


def fixture_artifact(root: Root) -> dict[str, Any]:
    """Positive-control fixture, not a model baseline or a worker leaderboard."""
    data = root.public
    if root.family == "evidence":
        rec = max((r for r in data["records"] if r["project"] == data["project"]), key=lambda r: r["turn"])
        return {k: rec[k] for k in ("id", "turn", "units")}
    if root.family == "world_pair":
        after = {"available": data["required"], "approved": True, "fresh": True}
        axis = data["changed_axis"]
        return {"before": {**after, axis: data["required"] - 1 if axis == "available" else False}, "after": after}
    if root.family == "novel_graphs":
        return {
            "graphs": [
                [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]],
                [[0, 1], [0, 2], [0, 3], [3, 4], [4, 5]],
                [[0, 1], [0, 2], [0, 3], [3, 4], [3, 5]],
                [[0, 1], [1, 2], [2, 3], [3, 0], [0, 4], [1, 5]],
            ]
        }
    return {"jobs": list(_gold_schedule(data))}


def _local_completion(
    root: Root, instruction: str, model: str, port: int, limits: Limits
) -> tuple[str, int]:
    # The operator must configure this inference-only server's total context,
    # no hidden tools, no retries, and deadline; never rely on client timeout alone.
    req = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Produce one JSON artifact for a synthetic benchmark. No tools."},
            {"role": "user", "content": f"{mission(root)}\nController request:\n{instruction}"},
        ],
        "max_tokens": limits.output_tokens,
        "temperature": 0,
        "stream": False,
    }
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=limits.timeout_s)
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(req), {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError("worker returned a non-success status")
        raw = response.read(65_537)
        if len(raw) > 65_536:
            raise ValueError("worker response exceeds transport bound")
        data = json.loads(raw)
        used = data["usage"]["total_tokens"]
        generated = data["usage"]["completion_tokens"]
        if (
            type(used) is not int or type(generated) is not int
            or not 0 <= generated <= limits.output_tokens or not generated <= used <= limits.context_tokens
        ):
            raise ValueError("worker token receipt is missing or exceeds reservation")
        reply = data["choices"][0]["message"]["content"]
        if not isinstance(reply, str) or len(reply.encode()) > 8192:
            raise ValueError("worker artifact is oversized")
        return reply, used
    finally:
        client.close()


def ask(root: Root, instruction: str, meter: Meter, limits: Limits, mode: str = "fixture") -> dict[str, Any]:
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction.encode()) > 2048:
        return {"status": "invalid_request"}
    if mode not in {"fixture", "local"}:
        raise ValueError("unknown worker mode")
    if not meter.fits(limits):
        return {"status": "budget_exhausted"}
    if mode == "local":
        if os.environ.get("AGONIST_LOCAL_WORKER") != "approved":
            raise RuntimeError("local worker needs explicit operator opt-in")
        port = int(os.environ["AGONIST_WORKER_PORT"])
        model = os.environ["AGONIST_WORKER_MODEL"]
        run_id = os.environ["AGONIST_RUN_ID"]
        ledger_path = os.environ["AGONIST_LEDGER"]
        calls = int(os.environ["AGONIST_RUN_CALLS"])
        tokens = int(os.environ["AGONIST_RUN_RESERVED_TOKENS"])
        if not 1 <= port <= 65535 or not model or not run_id or not ledger_path or min(calls, tokens) < 1:
            raise ValueError("invalid operator worker configuration")
        if not reserve_run(ledger_path, run_id, limits.context_tokens, calls, tokens):
            return {"status": "run_budget_exhausted"}
    meter.reserve(limits)
    start = time.monotonic()
    try:
        if mode == "fixture":
            return {"status": "fixture", "artifact": fixture_artifact(root)}
        reply, used = _local_completion(root, instruction, model, port, limits)
        meter.reported_calls += 1
        meter.reported_tokens += used
        return {"status": "ok", "artifact_text": reply}
    except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException):
        meter.errors += 1
        return {"status": "worker_infra_error"}
    finally:
        meter.wall_ms += round((time.monotonic() - start) * 1000)
