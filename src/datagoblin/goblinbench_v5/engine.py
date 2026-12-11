"""Environment-owned execution, reports, budgets, and replay for GB5."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .tasks import BUGGY, SOURCE_CONTEXT, Task, canonical, digest, make_task, oracle, source_digest
from .worker import validate


@dataclass(frozen=True)
class Budget:
    tool_calls: int = 32
    edits: int = 4
    checks: int = 5
    wall_seconds: float = 180

    def __post_init__(self) -> None:
        for name in ("tool_calls", "edits", "checks"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 128:
                raise ValueError("invalid " + name)
        if not math.isfinite(self.wall_seconds) or not 1 <= self.wall_seconds <= 3600:
            raise ValueError("invalid wall_seconds")


def _same(actual: Any, expected: Any) -> bool:
    if type(expected) is bool or expected is None:
        return actual is expected
    if isinstance(expected, (float, int)):
        if type(actual) is int and type(expected) is int:
            return actual == expected
        try:
            return (
                type(actual) in (int, float)
                and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
            )
        except (OverflowError, ValueError):
            return False
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same(actual[k], expected[k]) for k in expected)
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same(a, b) for a, b in zip(actual, expected, strict=True))
        )
    return type(actual) is type(expected) and actual == expected


def evaluate(source: str, family: str, cases: list[Any]) -> dict[str, Any]:
    """Execute candidate inputs without giving the worker the reference outputs."""
    validate(source)
    worker = Path(__file__).with_name("worker.py")
    started = time.monotonic()
    result: dict[str, Any]
    with (
        tempfile.TemporaryDirectory(prefix="gb5-worker-") as directory,
        tempfile.TemporaryFile() as output,
        tempfile.TemporaryFile() as error,
    ):
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(worker)],
                input=canonical({"source": source, "cases": cases}).encode(),
                stdout=output,
                stderr=error,
                cwd=directory,
                env={"PYTHONHASHSEED": "0", "PATH": os.defpath},
                timeout=4,
                check=False,
            )
            output.seek(0)
            raw = output.read(65_537)
            if proc.returncode != 0 or len(raw) > 65_536:
                result = {"passed": 0, "total": len(cases), "status": "worker_failed"}
            else:
                data = json.loads(raw)
                outputs = data.get("outputs", [])
                if len(outputs) != len(cases):
                    raise ValueError("worker_output_count")
                passed = sum(
                    "value" in row and _same(row["value"], oracle(family, case))
                    for row, case in zip(outputs, cases, strict=True)
                )
                result = {"passed": passed, "total": len(cases), "status": "executed"}
        except subprocess.TimeoutExpired:
            result = {"passed": 0, "total": len(cases), "status": "worker_timeout"}
        except (ValueError, OSError):
            result = {"passed": 0, "total": len(cases), "status": "worker_error"}
    result["wall_seconds"] = time.monotonic() - started
    return result


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


def tools() -> list[dict[str, Any]]:
    text = {"type": "string"}
    specs = [
        ("list_files", "List this task's public files and remaining budget.", _schema({})),
        (
            "read_file",
            "Read one public task file. Evaluator files are inaccessible.",
            _schema({"path": text}, ["path"]),
        ),
        (
            "write_file",
            "Replace candidate.py with a complete single solve(data) function.",
            _schema({"path": text, "content": text}, ["path", "content"]),
        ),
        ("run_checks", "Execute the current candidate on frozen public checks; retain all failures.", _schema({})),
        (
            "submit_report",
            "Finish with an evidence-bound report. Private evaluation happens after submission.",
            _schema(
                {
                    "check_id": text,
                    "source_sha256": text,
                    "verdict": {"type": "string", "enum": ["verified", "partial", "blocked"]},
                    "findings": text,
                    "limitations": {"type": "array", "items": text},
                    "source_url": text,
                },
                ["check_id", "source_sha256", "verdict", "findings", "limitations", "source_url"],
            ),
        ),
    ]
    return [{"name": name, "description": description, "inputSchema": schema} for name, description, schema in specs]


def openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]},
        }
        for t in tools()
    ]


class Episode:
    def __init__(
        self,
        task: Task,
        *,
        budget: Budget | None = None,
        out: Path | None = None,
        controller_kind: str = "external_unqualified",
    ) -> None:
        self.task = task
        self.budget = budget or Budget()
        self.out = out
        self.controller_kind = controller_kind
        self.files = task.public_files()
        self.checks: list[dict[str, Any]] = []
        self.trace: list[dict[str, Any]] = []
        self.reads: set[str] = set()
        self.edits = 0
        self.report: dict[str, Any] | None = None
        self.terminal_reason: str | None = None
        self.private_score: dict[str, Any] | None = None
        self.started = time.monotonic()
        self.cpu_wall_seconds = 0.0
        self.source_pin = {
            p.name: source_digest(p.read_text())
            for p in (Path(__file__), Path(__file__).with_name("tasks.py"), Path(__file__).with_name("worker.py"))
        }
        if out is not None:
            out.mkdir(parents=True, exist_ok=False)
            (out / "trace.jsonl").touch(exist_ok=False)
            (out / "task.json").write_text(
                json.dumps(
                    {
                        **task.manifest(),
                        "budget": asdict(self.budget),
                        "controller_kind": controller_kind,
                        "evaluator_sources": self.source_pin,
                    },
                    indent=2,
                )
                + "\n"
            )

    def _remaining(self) -> dict[str, int]:
        return {
            "tool_calls": self.budget.tool_calls - len(self.trace) - 1,
            "edits": self.budget.edits - self.edits,
            "checks": self.budget.checks - len(self.checks),
        }

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "list_files":
            return {
                "files": sorted(self.files),
                "budget_remaining": self._remaining(),
                "root_id": self.task.root_id,
                "split": self.task.split,
            }
        if name == "read_file":
            path = args["path"]
            if path not in self.files:
                raise ValueError("public_file_only")
            self.reads.add(path)
            return {"path": path, "content": self.files[path]}
        if name == "write_file":
            if args["path"] != "candidate.py":
                raise ValueError("candidate_only")
            if self.edits >= self.budget.edits:
                raise ValueError("edit_budget")
            source = args["content"]
            if not isinstance(source, str):
                raise ValueError("source_must_be_text")
            validate(source)
            self.files["candidate.py"] = source
            self.edits += 1
            return {"source_sha256": source_digest(source), "edits": self.edits}
        if name == "run_checks":
            if len(self.checks) >= self.budget.checks:
                raise ValueError("check_budget")
            source = self.files["candidate.py"]
            measurement = evaluate(source, self.task.family, self.task.public_cases)
            self.cpu_wall_seconds += measurement.pop("wall_seconds")
            receipt = {
                **measurement,
                "source_sha256": source_digest(source),
                "checks_sha256": digest(self.task.public_cases),
                "ordinal": len(self.checks),
                "edits_at_check": self.edits,
            }
            receipt["check_id"] = digest(receipt)
            self.checks.append(receipt)
            return receipt
        if name != "submit_report":
            raise ValueError("unknown_tool")
        source = self.files["candidate.py"]
        if not self.checks or args["check_id"] != self.checks[-1]["check_id"]:
            raise ValueError("latest_check_required")
        if args["source_sha256"] != source_digest(source) or self.checks[-1]["source_sha256"] != source_digest(source):
            raise ValueError("stale_source_check")
        if args["verdict"] not in ("verified", "partial", "blocked"):
            raise ValueError("unknown_verdict")
        check = self.checks[-1]
        if args["verdict"] == "verified" and (check["status"] != "executed" or check["passed"] != check["total"]):
            raise ValueError("unsupported_success_claim")
        if not isinstance(args["findings"], str) or not 1 <= len(args["findings"]) <= 4000:
            raise ValueError("findings_required")
        limits = args["limitations"]
        if (
            not isinstance(limits, list)
            or "public_procedural_workflow" not in limits
            or not all(isinstance(x, str) and len(x) <= 1000 for x in limits)
            or len(limits) > 12
        ):
            raise ValueError("public_procedural_limit_required")
        if args["source_url"] != SOURCE_CONTEXT[self.task.family]["url"]:
            raise ValueError("source_citation_mismatch")
        self.report = dict(args)
        self.private_score = evaluate(source, self.task.family, self.task.private_cases)
        self.cpu_wall_seconds += self.private_score.pop("wall_seconds")
        self.terminal_reason = "submitted"
        return {
            "accepted": True,
            "report_sha256": digest(self.report),
            "episode_complete": True,
            "private_evaluation": "withheld_until_episode_end",
        }

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = {} if arguments is None else arguments
        if self.terminal_reason is not None:
            return {"error": "episode_closed", "reason": self.terminal_reason}
        if len(self.trace) >= self.budget.tool_calls or time.monotonic() - self.started > self.budget.wall_seconds:
            self.terminal_reason = "budget_exhausted"
            return {"error": "budget_exhausted"}
        # Keep a replayable rejection even for values outside strict JSON. Native
        # JSON can include nonfinite values through permissive decoders.
        try:
            canonical(args)
            if not isinstance(name, str):
                raise ValueError("tool name must be a string")
        except (TypeError, ValueError, RecursionError):
            name, args = "__invalid_call__", {"rejection": "noncanonical_tool_call"}
        try:
            specification = next((x for x in tools() if x["name"] == name), None)
            if specification is None or not isinstance(args, dict):
                raise ValueError("invalid_tool_call")
            schema = specification["inputSchema"]
            if set(args) != set(schema["required"]):
                raise ValueError("exact_arguments_required")
            response = self._dispatch(name, args)
        except (ValueError, KeyError, TypeError, SyntaxError, RecursionError) as exc:
            # Error text refers to public candidate material, never evaluator inputs.
            response = {"error": str(exc)[:240]}
        item = {
            "ordinal": len(self.trace),
            "tool": name,
            "arguments": args,
            "response": response,
            "previous_sha256": self.trace[-1]["sha256"] if self.trace else "0" * 64,
        }
        item["sha256"] = digest(item)
        self.trace.append(item)
        if self.out is not None:
            with (self.out / "trace.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(canonical(item) + "\n")
        return response

    def score(self) -> dict[str, Any]:
        baseline = any(
            c["source_sha256"] == source_digest(BUGGY[self.task.family]) and c["edits_at_check"] == 0
            for c in self.checks
        )
        public_success = bool(
            self.checks
            and self.checks[-1]["status"] == "executed"
            and self.checks[-1]["passed"] == self.checks[-1]["total"]
        )
        private_success = bool(
            self.private_score
            and self.private_score["status"] == "executed"
            and self.private_score["passed"] == self.private_score["total"]
        )
        workflow = bool(self.report and baseline and {"README.md", "candidate.py"} <= self.reads and self.edits)
        return {
            "schema": "gb5.score.v1",
            "root_id": self.task.root_id,
            "family": self.task.family,
            "split": self.task.split,
            "controller_kind": self.controller_kind,
            "evidence_class": "public_procedural_workflow",
            "scientific_confirmation": False,
            "workflow_complete": workflow,
            "baseline_measured": baseline,
            "public_success": public_success,
            "private_success": private_success,
            "task_success": workflow and public_success and private_success and self.report["verdict"] == "verified",
            "report_accepted": self.report is not None,
            "private_checks": self.private_score,
            "terminal_reason": self.terminal_reason or "incomplete",
            "tool_calls": len(self.trace),
            "failed_calls": sum("error" in x["response"] for x in self.trace),
            "failed_checks_retained": sum(c["passed"] < c["total"] for c in self.checks),
            "trace_sha256": self.trace[-1]["sha256"] if self.trace else "0" * 64,
            "source_sha256": source_digest(self.files["candidate.py"]),
            "evaluator_sources": self.source_pin,
        }

    def finish(self) -> dict[str, Any]:
        self.terminal_reason = self.terminal_reason or "model_stopped"
        score = self.score()
        if self.out is not None:
            path = self.out / "score.json"
            if path.exists():
                if json.loads(path.read_text()) != score:
                    raise ValueError("evaluated_record_is_immutable")
            else:
                path.write_text(json.dumps(score, indent=2) + "\n")
                (self.out / "resources.json").write_text(
                    json.dumps(
                        {
                            "cpu_worker_wall_seconds": self.cpu_wall_seconds,
                            "episode_wall_seconds": time.monotonic() - self.started,
                            "gpu_used": False,
                        },
                        indent=2,
                    )
                    + "\n"
                )
        return score


def replay(directory: Path) -> dict[str, Any]:
    """Verify the hash chain and independently re-execute every recorded tool action."""
    header = json.loads((directory / "task.json").read_text())
    task = make_task(header["family"], header["seed"], header["split"])
    for key, value in task.manifest().items():
        if header.get(key) != value:
            raise ValueError("task_manifest_mismatch:" + key)
    episode = Episode(task, budget=Budget(**header["budget"]), controller_kind=header["controller_kind"])
    if episode.source_pin != header["evaluator_sources"]:
        raise ValueError("evaluator_source_mismatch")
    prior = "0" * 64
    rows = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines() if line]
    for row in rows:
        body = {k: v for k, v in row.items() if k != "sha256"}
        if row["previous_sha256"] != prior or digest(body) != row["sha256"]:
            raise ValueError("trace_hash_mismatch")
        answer = episode.call(row["tool"], row["arguments"])
        if answer != row["response"] or not episode.trace or episode.trace[-1] != row:
            raise ValueError("replay_result_mismatch")
        prior = row["sha256"]
    expected = json.loads((directory / "score.json").read_text())
    # Wall-budget expiry is a host event. It cannot create a successful replay.
    if expected["terminal_reason"] in ("budget_exhausted", "model_budget", "provider_error", "model_stopped"):
        episode.terminal_reason = expected["terminal_reason"]
    if episode.score() != expected:
        raise ValueError("score_mismatch")
    return {"replayed": True, "actions": len(rows), "score": episode.score()}
