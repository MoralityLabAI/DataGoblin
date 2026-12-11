"""Native API execution, MCP stdio and checked candidate-trace export for GB5."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from .engine import Budget, Episode, openai_tools, replay, tools
from .providers import OpenAICompatibleClient, ProviderError, message_digest
from .tasks import FAMILIES, canonical, digest, make_task

SYSTEM_PROMPT = (
    "Complete the research workflow through the provided tools. Read README.md and candidate.py, "
    "then measure the unchanged buggy baseline with run_checks before your first edit. Read the source "
    "context and public cases as needed. Repair the single solve function using the permitted Python subset, "
    "measure the edited version, and submit a truthful receipt-bound report. Cite source_context.json's source "
    "URL and include public_procedural_workflow in limitations. Preserve failed attempts. "
    "The environment owns every measured result and exposes no private evaluation before submission. "
    "Your final act is submit_report; a text claim alone does not finish the workflow."
)
INITIAL_PROMPT = "List the public files and complete this research task within the available budget."


def write_json(path: Path, value: Any) -> None:
    """Create a new artifact and refuse an accidental replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _arguments(raw: str) -> Any:
    try:
        value = json.loads(raw)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return value
    except (ValueError, UnicodeError, RecursionError):
        # The environment records this invalid call and charges its tool budget.
        return {"invalid_json_arguments": raw}


def _tool_call(raw: Any) -> tuple[str, str, str]:
    if not isinstance(raw, dict) or raw.get("type") != "function":
        raise ProviderError("invalid_tool_call_envelope")
    function = raw.get("function")
    if not isinstance(function, dict):
        raise ProviderError("invalid_tool_call_envelope")
    values = raw.get("id"), function.get("name"), function.get("arguments")
    if not all(isinstance(value, str) and value for value in values):
        raise ProviderError("invalid_tool_call_envelope")
    return values


def _usage(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    complete = bool(receipts) and all(
        r.get("status") == "response" and not r.get("usage_missing", True) for r in receipts)
    totals = {key: sum(r["usage"][key] for r in receipts) if complete else None
              for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return {**totals, "usage_complete": complete, "cost_usd": None,
            "cost_status": "provider_billing_not_available",
            "reserved_output_tokens": sum(r.get("reserved_output_tokens", 0) for r in receipts)}


def run_api(episode: Episode, client: OpenAICompatibleClient, *, max_turns: int = 24) -> dict[str, Any]:
    if type(max_turns) is not int or not 1 <= max_turns <= 128:
        raise ValueError("max_turns must be 1..128")
    if episode.controller_kind != "native_api":
        raise ValueError("native_api controller kind required")
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                     {"role": "user", "content": INITIAL_PROMPT}]
    client.deadline = episode.started + episode.budget.wall_seconds
    start_receipts = len(client.receipts)
    attempted_turns = 0
    truncations = 0
    error_code = None
    for _ in range(max_turns):
        if episode.terminal_reason is not None:
            break
        if time.monotonic() >= client.deadline:
            episode.terminal_reason = "budget_exhausted"
            break
        attempted_turns += 1
        try:
            turn = client.complete(messages, tools=openai_tools())
            message = turn["message"]
            messages.append(message)
            if turn.get("finish_reason") == "length":
                truncations += 1
            calls = message.get("tool_calls") or []
            if not calls:
                episode.terminal_reason = "model_stopped"
                break
            ids = set()
            decoded = []
            for call in calls:
                call_id, name, raw = _tool_call(call)
                if call_id in ids:
                    raise ProviderError("duplicate_tool_call_id")
                ids.add(call_id)
                decoded.append((call_id, name, _arguments(raw)))
            for call_id, name, arguments in decoded:
                result = episode.call(name, arguments)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": canonical(result)})
        except ProviderError as exc:
            error_code = exc.code
            if episode.terminal_reason is None:
                episode.terminal_reason = "provider_error"
            break
    if episode.terminal_reason is None:
        episode.terminal_reason = "model_budget"
    score = episode.finish()
    receipts = client.receipts[start_receipts:]
    usage = _usage(receipts)
    total_tokens = usage["total_tokens"]
    result = {"schema": "gb5.api_run.v1", "score": score, "provider": client.config.public_identity(),
              "model_turns_attempted": attempted_turns, "max_turns": max_turns,
              "truncated_turns": truncations, "provider_error": error_code, "usage": usage,
              "success_per_1000_tokens": (1000 * int(score["task_success"]) / total_tokens
                                          if total_tokens is not None and total_tokens > 0 else None),
              "wall_overrun": time.monotonic() - episode.started > episode.budget.wall_seconds,
              "messages_sha256": digest(messages), "provider_receipts_sha256": digest(receipts)}
    if episode.out is not None:
        write_json(episode.out / "messages.json", messages)
        write_json(episode.out / "provider_receipts.json", receipts)
        write_json(episode.out / "run.json", result)
    return result


def serve_stream(episode: Episode, source: TextIO, sink: TextIO) -> dict[str, Any]:
    """Serve newline-delimited MCP JSON-RPC. Only environment tools are exposed."""
    while episode.terminal_reason is None:
        if time.monotonic() - episode.started >= episode.budget.wall_seconds:
            episode.terminal_reason = "budget_exhausted"
            break
        line = source.readline(1_048_577)
        if not line:
            break
        request_id = None
        try:
            if len(line) > 1_048_576:
                raise ValueError("frame_too_large")
            request = json.loads(line)
            json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                raise ValueError("invalid_jsonrpc")
            request_id = request.get("id")
            if "id" not in request:
                continue
            method = request.get("method")
            params = request.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("invalid_params")
            if method == "initialize":
                supported = {"2024-11-05", "2025-03-26", "2025-06-18"}
                version = params.get("protocolVersion")
                result = {"protocolVersion": version if version in supported else "2025-06-18",
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "goblinbench-v5", "version": "1.0.0"},
                          "instructions": SYSTEM_PROMPT}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": tools()}
            elif method == "tools/call":
                answer = episode.call(params.get("name"), params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": canonical(answer)}],
                          "structuredContent": answer, "isError": "error" in answer}
            else:
                response = {"jsonrpc": "2.0", "id": request_id,
                            "error": {"code": -32601, "message": "method_not_found"}}
                sink.write(canonical(response) + "\n")
                sink.flush()
                continue
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            response = {"jsonrpc": "2.0", "id": request_id,
                        "error": {"code": -32600, "message": "invalid_request"}}
        sink.write(canonical(response) + "\n")
        sink.flush()
    if episode.terminal_reason is None:
        episode.terminal_reason = "model_stopped"
    return episode.finish()


def serve(episode: Episode) -> dict[str, Any]:
    return serve_stream(episode, sys.stdin, sys.stdout)


def stage(out: Path, *, split: str, roots_per_family: int = 2, seed0: int = 0) -> dict[str, Any]:
    if type(roots_per_family) is not int or not 1 <= roots_per_family <= 64:
        raise ValueError("roots_per_family must be 1..64")
    out.mkdir(parents=True, exist_ok=False)
    manifests = []
    for family in FAMILIES:
        seed = seed0
        for _ in range(roots_per_family):
            task = make_task(family, seed, split)
            seed = task.seed + 1
            root_dir = out / task.root_id
            root_dir.mkdir()
            manifest = task.manifest()
            write_json(root_dir / "task.json", manifest)
            for name, content in task.public_files().items():
                (root_dir / name).write_text(content, encoding="utf-8")
            manifests.append(manifest)
    result = {"schema": "gb5.public_pack.v1", "split": split, "roots": manifests,
              "root_count": len(manifests), "roots_sha256": digest(manifests),
              "scientific_confirmation": False, "private_inputs_included": False}
    write_json(out / "manifest.json", result)
    return result


def _suite_tasks(suite: Path):
    manifest = json.loads((suite / "manifest.json").read_text())
    rows = manifest["roots"]
    if (manifest.get("schema") != "gb5.public_pack.v1" or manifest["root_count"] != len(rows)
            or digest(rows) != manifest["roots_sha256"] or len({r["root_id"] for r in rows}) != len(rows)):
        raise ValueError("suite_manifest_mismatch")
    tasks = []
    for row in rows:
        task = make_task(row["family"], row["seed"], row["split"])
        if row["split"] != manifest["split"] or task.manifest() != row:
            raise ValueError("suite_task_mismatch")
        saved = json.loads((suite / task.root_id / "task.json").read_text())
        if saved != row:
            raise ValueError("suite_task_file_mismatch")
        for name, content in task.public_files().items():
            if (suite / task.root_id / name).read_text() != content:
                raise ValueError("suite_public_file_mismatch")
        tasks.append(task)
    return manifest, tasks


def run_suite(suite: Path, out: Path, client: OpenAICompatibleClient, *,
              max_turns: int = 24, budget: Budget | None = None) -> dict[str, Any]:
    """Use one client budget across a frozen pack, retaining every planned root."""
    manifest, tasks = _suite_tasks(suite)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    start_receipts = len(client.receipts)
    for task in tasks:
        reason = None
        if client.requests >= client.config.max_requests:
            reason = "request_budget"
        if client.reserved_output_tokens + client.config.max_output_tokens > client.config.max_total_output_tokens:
            reason = "total_output_budget"
        if reason:
            records.append({"root_id": task.root_id, "attempted": False, "status": "blocked",
                            "reason": reason, "task_success": False})
            continue
        episode = Episode(task, out=out / task.root_id, budget=budget, controller_kind="native_api")
        result = run_api(episode, client, max_turns=max_turns)
        records.append({"root_id": task.root_id, "attempted": True,
                        "status": result["score"]["terminal_reason"],
                        "task_success": result["score"]["task_success"], "run_directory": task.root_id})
    successful = sum(r["task_success"] for r in records)
    result = {"schema": "gb5.suite_run.v1", "suite_roots_sha256": manifest["roots_sha256"],
              "expected_root_ids": [t.root_id for t in tasks], "split": manifest["split"],
              "total_roots": len(tasks), "attempted_roots": sum(r["attempted"] for r in records),
              "blocked_unattempted_roots": sum(not r["attempted"] for r in records),
              "successful_roots": successful, "success_rate_all_roots": successful / len(tasks) if tasks else None,
              "records": records, "provider": client.config.public_identity(),
              "usage": _usage(client.receipts[start_receipts:]), "scientific_confirmation": False}
    write_json(out / "summary.json", result)
    return result


def _check_messages(messages: Any, trace: list[dict[str, Any]]) -> None:
    if not isinstance(messages, list) or messages[:2] != [
            {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": INITIAL_PROMPT}]:
        raise ValueError("message_prefix_mismatch")
    action_index = 0
    position = 2
    while position < len(messages):
        assistant = messages[position]
        if not isinstance(assistant, dict) or assistant.get("role", "assistant") != "assistant":
            raise ValueError("expected_assistant_turn")
        position += 1
        for call in assistant.get("tool_calls") or []:
            call_id, name, raw = _tool_call(call)
            args = _arguments(raw)
            if position >= len(messages):
                raise ValueError("tool_result_missing")
            result = messages[position]
            if result.get("role") != "tool" or result.get("tool_call_id") != call_id:
                raise ValueError("tool_result_identity_mismatch")
            answer = json.loads(result["content"])
            if action_index < len(trace):
                row = trace[action_index]
                if name != row["tool"] or (args or {}) != row["arguments"] or answer != row["response"]:
                    raise ValueError("message_trace_mismatch")
                action_index += 1
            elif answer != {"error": "episode_closed", "reason": "submitted"}:
                raise ValueError("unrecorded_tool_result")
            position += 1
    if action_index != len(trace):
        raise ValueError("message_trace_length_mismatch")


def export_candidates(directories: list[Path], out: Path) -> dict[str, Any]:
    """Replay successful train episodes and export candidates awaiting contamination review."""
    if not directories:
        raise ValueError("at_least_one_episode_required")
    rows = []
    roots = set()
    for directory in directories:
        checked = replay(directory)
        score = checked["score"]
        if score["split"] != "train" or score["controller_kind"] != "native_api" or not score["task_success"]:
            raise ValueError("export_requires_successful_native_api_train_episode")
        if score["root_id"] in roots:
            raise ValueError("duplicate_training_root")
        roots.add(score["root_id"])
        run = json.loads((directory / "run.json").read_text())
        messages = json.loads((directory / "messages.json").read_text())
        receipts = json.loads((directory / "provider_receipts.json").read_text())
        if (run["score"] != score or digest(messages) != run["messages_sha256"]
                or digest(receipts) != run["provider_receipts_sha256"]):
            raise ValueError("run_artifact_digest_mismatch")
        if not receipts or any(r.get("identity") != run["provider"] for r in receipts):
            raise ValueError("provider_identity_mismatch")
        assistant_turns = messages[2:]
        assistant_turns = [m for m in assistant_turns if m.get("role", "assistant") == "assistant"]
        if (len(assistant_turns) != len(receipts) or any(
                r.get("status") != "response" or r.get("message_sha256") != message_digest(m)
                for r, m in zip(receipts, assistant_turns, strict=True))):
            raise ValueError("provider_message_mismatch")
        trace = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines() if line]
        _check_messages(messages, trace)
        rows.append({"schema": "gb5.sft_candidate.v1", "root_id": score["root_id"], "split": "train",
                     "family": score["family"], "messages": messages, "source_model": run["provider"],
                     "training_ready": False, "review_required": "contamination_and_provider_identity",
                     "trace_sha256": score["trace_sha256"], "messages_sha256": digest(messages),
                     "provider_receipts_sha256": digest(receipts), "evaluator_sources": score["evaluator_sources"],
                     "verification": "local_replay_passed", "provider_identity": "operator_declared"})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
    return {"schema": "gb5.export.v1", "rows": len(rows), "training_ready": False,
            "root_ids": sorted(roots), "content_sha256": digest(rows)}
