"""Phases 0 & 1: Exact Adapter Restoration, Qualification, Matched 32-Root Tournaments, Goose & Structured-Text Bridge.

Strict safety & audit guarantees:
- Restricts Tinker checkpoint cleanup strictly to exact run-owned checkpoint paths created in this process.
- Preserves exact sampler URI identity, SHA-256 hashes, 33-token restoration anchors, and root-clustered CIs.
- Compares Native API (`native_api`), Goose CLI (`goose_mcp`), Compact Structured-Text Bridge
  (`structured_text_bridge`), and Deterministic Workflow Baseline (`scripted_fixture`) on frozen task packs.
- Includes every planned root (including blocked/unattempted roots) in denominators.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.tinker_runner import MODEL, load_tinker_key
from datagoblin.goblinbench_v4.hf_restore import fetch_and_verify_hf_adapter, sha256_file
from datagoblin.goblinbench_v4_03.causal_interventions import upload_local_adapter_via_tinker
from datagoblin.goblinbench_v4_03.phase0_audit import (
    _bootstrap_ci,
    _compute_raw_anchor_logprobs,
    _exact_two_sided_sign_p,
    _vector_diff_stats,
)
from datagoblin.goblinbench_v5.engine import Budget, Episode, replay
from datagoblin.goblinbench_v5.fixtures import run_fixture
from datagoblin.goblinbench_v5.providers import (
    OpenAICompatibleClient,
    ProviderConfig,
    goose_custom_provider,
    probe_native_tools,
)
from datagoblin.goblinbench_v5.runner import SYSTEM_PROMPT, _suite_tasks, _usage, run_api, stage, write_json
from datagoblin.goblinbench_v5.tasks import FAMILIES, canonical, digest

from . import INKY_BASE_MODEL, PINNED_ADAPTERS, SCHEMA_VERSION, TINKER_OAI_BASE_URL

ACTION_TAG_RE = re.compile(r"<research_action>(.*?)</research_action>", re.DOTALL)

STRUCTURED_BRIDGE_SYSTEM = (
    SYSTEM_PROMPT + "\n\nTOOL INTERFACE (COMPACT STRUCTURED-TEXT BRIDGE — NO NATIVE FUNCTION CALLS):\n"
    "Emit exactly ONE tool call per turn wrapped in <research_action>{JSON}</research_action> with keys "
    '{"tool": "<name>", "arguments": { ... }}.\n'
    "Available tools:\n"
    '  1. list_files: {"tool":"list_files","arguments":{}}\n'
    '  2. read_file: {"tool":"read_file","arguments":{"path":"README.md"}}\n'
    '  3. write_file: {"tool":"write_file","arguments":{"path":"candidate.py","content":"def solve(data):\\n ..."}}\n'
    '  4. run_checks: {"tool":"run_checks","arguments":{}}\n'
    '  5. submit_report: {"tool":"submit_report","arguments":{"check_id":"...","source_sha256":"...",'
    '"verdict":"verified|partial|blocked","findings":"...","limitations":["public_procedural_workflow"],'
    '"source_url":"..."}}\n'
    "Always read README.md, candidate.py, and source_context.json, run run_checks BEFORE your first edit, "
    "edit candidate.py, re-run run_checks, and finish with submit_report."
)


def _extract_structured_action(text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse one compact <research_action>{...}</research_action> payload."""
    m = ACTION_TAG_RE.search(text or "")
    raw = m.group(1).strip() if m else None
    if raw is None:
        # Fallback: single fenced JSON object containing "tool"
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.DOTALL)
        raw = fenced.group(1).strip() if fenced else None
    if raw is None:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
        return None
    args = obj.get("arguments", {})
    if not isinstance(args, dict):
        return None
    return obj["tool"], args


def run_structured_text_bridge_episode(
    episode: Episode,
    client: OpenAICompatibleClient,
    *,
    max_turns: int = 24,
) -> dict[str, Any]:
    """Separately labeled structured-text bridge executing the exact same GB5 Episode without native tools."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": STRUCTURED_BRIDGE_SYSTEM},
        {"role": "user", "content": "List the public files and complete this research task within budget."},
    ]
    client.deadline = episode.started + episode.budget.wall_seconds
    start_receipts = len(client.receipts)
    attempted_turns = 0
    truncations = 0
    parse_failures = 0
    error_code = None

    for _ in range(max_turns):
        if episode.terminal_reason is not None:
            break
        if time.monotonic() >= client.deadline:
            episode.terminal_reason = "budget_exhausted"
            break
        attempted_turns += 1
        try:
            turn = client.complete(messages, tools=None)
        except Exception as exc:
            error_code = getattr(exc, "code", type(exc).__name__)
            episode.terminal_reason = "provider_error"
            break
        msg = turn["message"]
        messages.append(msg)
        if turn.get("finish_reason") == "length":
            truncations += 1
        parsed = _extract_structured_action(msg.get("content") or "")
        if parsed is None:
            parse_failures += 1
            if parse_failures >= 3:
                episode.terminal_reason = "model_stopped"
                break
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Invalid format. Emit exactly one <research_action>"
                        '{"tool":"...","arguments":{...}}</research_action> JSON block.'
                    ),
                }
            )
            continue
        name, args = parsed
        res = episode.call(name, args)
        messages.append({"role": "user", "content": f"TOOL_RESULT ({name}): {canonical(res)}"})

    if episode.terminal_reason is None:
        episode.terminal_reason = "model_budget"
    score = episode.finish()
    receipts = client.receipts[start_receipts:]
    usage = _usage(receipts)
    total_tokens = usage["total_tokens"]
    result = {
        "schema": "gb5.structured_bridge_run.v1",
        "interface": "structured_text_bridge",
        "score": score,
        "provider": client.config.public_identity(),
        "model_turns_attempted": attempted_turns,
        "max_turns": max_turns,
        "truncated_turns": truncations,
        "bridge_parse_failures": parse_failures,
        "provider_error": error_code,
        "usage": usage,
        "success_per_1000_tokens": (
            1000 * int(score["task_success"]) / total_tokens if total_tokens is not None and total_tokens > 0 else None
        ),
        "messages_sha256": digest(messages),
        "provider_receipts_sha256": digest(receipts),
    }
    if episode.out is not None:
        write_json(episode.out / "messages.json", messages)
        write_json(episode.out / "provider_receipts.json", receipts)
        write_json(episode.out / "run.json", result)
    return result


def parse_goose_stream_jsonl(stream_text: str) -> dict[str, Any]:
    """Parse Goose CLI --output-format stream-json events cleanly for receipts and replay."""
    events = []
    tool_names_seen: set[str] = set()
    providers_seen: set[str] = set()
    models_seen: set[str] = set()
    complete_event: dict[str, Any] | None = None
    errors: list[str] = []
    assistant_turns = 0
    thinking_blocks = 0
    tool_requests = 0

    for raw in stream_text.splitlines():
        raw = raw.strip()
        if not raw or not raw.startswith("{"):
            continue
        try:
            ev = json.loads(raw)
        except Exception:
            continue
        events.append(ev)
        etype = ev.get("type")
        if etype == "complete":
            complete_event = ev
        elif etype == "error":
            errors.append(str(ev.get("error", ev))[:200])
        elif etype == "message":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                assistant_turns += 1
            meta = msg.get("metadata") or {}
            inf = meta.get("inference") or {}
            if inf.get("provider"):
                providers_seen.add(str(inf["provider"]))
            if inf.get("requestedModel"):
                models_seen.add(str(inf["requestedModel"]))
            for item in msg.get("content") or []:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "thinking":
                    thinking_blocks += 1
                elif item.get("type") == "toolRequest":
                    tool_requests += 1
                    val = (item.get("toolCall") or {}).get("value") or {}
                    if val.get("name"):
                        tool_names_seen.add(str(val["name"]))

    usage = {
        "prompt_tokens": complete_event.get("input_tokens") if complete_event else None,
        "completion_tokens": complete_event.get("output_tokens") if complete_event else None,
        "total_tokens": complete_event.get("total_tokens") if complete_event else None,
        "cache_read_input_tokens": complete_event.get("cache_read_input_tokens") if complete_event else None,
        "cost_usd": complete_event.get("cost_usd") if complete_event else None,
    }
    return {
        "event_count": len(events),
        "complete_seen": complete_event is not None,
        "assistant_turns": assistant_turns,
        "thinking_blocks": thinking_blocks,
        "tool_requests": tool_requests,
        "exposed_tools_invoked": sorted(tool_names_seen),
        "providers_seen": sorted(providers_seen),
        "models_seen": sorted(models_seen),
        "errors": errors,
        "usage": usage,
        "stream_sha256": digest(stream_text),
    }


def run_goose_episode(
    *,
    provider_name: str,
    model_id: str,
    recipe_path: Path,
    family: str,
    seed: int,
    split: str,
    episode_dir: Path,
    stream_out: Path,
    src_pythonpath: Path,
    max_turns: int = 24,
    wall_seconds: int = 240,
) -> dict[str, Any]:
    """Execute one fresh isolated Goose 1.53.0 session against the parameterized GB5 MCP recipe."""
    if episode_dir.exists():
        shutil.rmtree(episode_dir)
    episode_dir.parent.mkdir(parents=True, exist_ok=True)
    stream_out.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["GOOSE_MAX_TOKENS"] = "4096"
    env["GOOSE_DISABLE_SESSION_NAMING"] = "true"
    env["PYTHONPATH"] = str(src_pythonpath)

    cmd = [
        "goose",
        "run",
        "--provider",
        provider_name,
        "--model",
        model_id,
        "--recipe",
        recipe_path.as_posix(),
        "--params",
        f"family={family}",
        "--params",
        f"seed={seed}",
        "--params",
        f"split={split}",
        "--params",
        f"episode_dir={episode_dir.as_posix()}",
        "--max-turns",
        str(max_turns),
        "--max-tool-repetitions",
        "3",
        "--output-format",
        "stream-json",
    ]
    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=wall_seconds)
        stdout = proc.stdout
        stderr = proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        rc = 124
    wall = round(time.monotonic() - t0, 3)
    stream_out.write_text(stdout, encoding="utf-8")

    parsed = parse_goose_stream_jsonl(stdout)
    score_path = episode_dir / "score.json"
    score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else None
    replay_ok = False
    if score is not None:
        try:
            replay_ok = bool(replay(episode_dir).get("replayed"))
        except Exception:
            replay_ok = False
    return {
        "family": family,
        "seed": seed,
        "split": split,
        "root_id": score["root_id"] if score else None,
        "goose_returncode": rc,
        "timed_out": timed_out,
        "wall_seconds": wall,
        "replay_verified": replay_ok,
        "task_success": bool(score and score.get("task_success")),
        "workflow_complete": bool(score and score.get("workflow_complete")),
        "public_success": bool(score and score.get("public_success")),
        "private_success": bool(score and score.get("private_success")),
        "tool_calls": score.get("tool_calls", 0) if score else 0,
        "failed_calls": score.get("failed_calls", 0) if score else 0,
        "failed_checks_retained": score.get("failed_checks_retained", 0) if score else 0,
        "terminal_reason": score.get("terminal_reason") if score else ("timeout" if timed_out else "no_score"),
        "goose_stream": parsed,
        "stderr_head": stderr[:240] if stderr else "",
    }


def _summarize_episode_rows(rows: list[dict[str, Any]], *, arm: str, interface: str, split: str) -> dict[str, Any]:
    """Summarize planned roots including unattempted/blocked roots, failure taxonomy, and throughput."""
    n = len(rows)
    attempted = sum(1 for r in rows if r.get("attempted", True))
    blocked = n - attempted
    succ = sum(1 for r in rows if r.get("task_success"))
    wf = sum(1 for r in rows if r.get("workflow_complete"))
    pub = sum(1 for r in rows if r.get("public_success"))
    priv = sum(1 for r in rows if r.get("private_success"))
    tot_calls = sum(int(r.get("tool_calls", 0)) for r in rows)
    failed_calls = sum(int(r.get("failed_calls", 0)) for r in rows)
    unsup = sum(int(r.get("unsupported_success_claims", 0)) for r in rows)
    recov_checks = sum(1 for r in rows if r.get("task_success") and int(r.get("failed_checks_retained", 0)) >= 1)
    trunc = sum(int(r.get("truncated_turns", 0)) for r in rows)
    wall_total = sum(float(r.get("wall_seconds", 0.0)) for r in rows)

    in_toks = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens") is not None]
    out_toks = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
    tot_toks = [r["total_tokens"] for r in rows if r.get("total_tokens") is not None]
    usage_complete = len(tot_toks) == attempted and attempted > 0
    sum_in = sum(in_toks) if usage_complete else None
    sum_out = sum(out_toks) if usage_complete else None
    sum_tot = sum(tot_toks) if usage_complete else None
    jobs_per_m = round(1_000_000.0 * succ / sum_tot, 3) if sum_tot and sum_tot > 0 else None

    by_family: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        sub = [r for r in rows if r.get("family") == fam]
        if not sub:
            continue
        by_family[fam] = {
            "n": len(sub),
            "attempted": sum(1 for r in sub if r.get("attempted", True)),
            "task_success": sum(1 for r in sub if r.get("task_success")),
            "success_rate": round(sum(1 for r in sub if r.get("task_success")) / len(sub), 4),
            "public_success": sum(1 for r in sub if r.get("public_success")),
            "private_success": sum(1 for r in sub if r.get("private_success")),
            "failed_calls": sum(int(r.get("failed_calls", 0)) for r in sub),
            "truncated_turns": sum(int(r.get("truncated_turns", 0)) for r in sub),
        }

    return {
        "arm": arm,
        "interface": interface,
        "split": split,
        "planned_roots": n,
        "attempted_roots": attempted,
        "blocked_unattempted_roots": blocked,
        "task_success_count": succ,
        "task_success_rate": round(succ / max(1, n), 4),
        "workflow_complete_count": wf,
        "public_success_count": pub,
        "private_success_count": priv,
        "recovery_after_failed_check_count": recov_checks,
        "tool_calls_total": tot_calls,
        "failed_calls_total": failed_calls,
        "tool_call_validity_rate": round((tot_calls - failed_calls) / max(1, tot_calls), 4),
        "unsupported_success_claims_rejected": unsup,
        "truncated_turns_total": trunc,
        "prompt_tokens_total": sum_in,
        "completion_tokens_total": sum_out,
        "total_tokens": sum_tot,
        "usage_complete": usage_complete,
        "wall_seconds_total": round(wall_total, 2),
        "mean_wall_seconds_per_root": round(wall_total / max(1, attempted), 2),
        "verified_jobs_per_million_tokens": jobs_per_m,
        "human_interventions": 0,
        "by_family": by_family,
    }


def _count_unsupported_claims(episode_dir: Path) -> int:
    tp = episode_dir / "trace.jsonl"
    if not tp.exists():
        return 0
    cnt = 0
    for ln in tp.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if (
            row.get("tool") == "submit_report"
            and (row.get("response") or {}).get("error") == "unsupported_success_claim"
        ):
            cnt += 1
    return cnt


def _safe_replay_verified(ep_dir: Path) -> bool:
    """Run independent replay with bounded retry on transient Windows temp-dir locks; never crashes a suite."""
    for attempt in range(3):
        try:
            return bool(replay(ep_dir).get("replayed"))
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
        except ValueError:
            return False
    return False


def run_parallel_native_suite(
    *,
    suite_dir: Path,
    out_dir: Path,
    config: ProviderConfig,
    arm_name: str,
    max_turns: int = 24,
    workers: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all planned roots in a frozen GB5 pack with per-root caching and strict suite-wide allowance."""
    manifest, tasks = _suite_tasks(suite_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_summary = out_dir / "arm_suite_summary.json"
    cache_rows = out_dir / "arm_suite_rows.json"
    if cache_summary.exists() and cache_rows.exists():
        return (
            json.loads(cache_summary.read_text(encoding="utf-8")),
            json.loads(cache_rows.read_text(encoding="utf-8")),
        )

    # Check if suite budget is intentionally tight (e.g. max_requests=24 budget-exhaustion test)
    # In tight-budget mode, execute sequentially with ONE shared OpenAICompatibleClient!
    if config.max_requests <= 64:
        client = OpenAICompatibleClient(config)
        rows = []
        for task in tasks:
            ep_out = out_dir / task.root_id
            if ep_out.exists():
                shutil.rmtree(ep_out)
            reason = None
            if client.requests >= config.max_requests:
                reason = "request_budget"
            if client.reserved_output_tokens + config.max_output_tokens > config.max_total_output_tokens:
                reason = "total_output_budget"
            if reason:
                rows.append(
                    {
                        "root_id": task.root_id,
                        "family": task.family,
                        "seed": task.seed,
                        "split": task.split,
                        "attempted": False,
                        "status": "blocked",
                        "reason": reason,
                        "task_success": False,
                        "workflow_complete": False,
                        "public_success": False,
                        "private_success": False,
                        "tool_calls": 0,
                        "failed_calls": 0,
                        "failed_checks_retained": 0,
                        "unsupported_success_claims": 0,
                        "truncated_turns": 0,
                        "wall_seconds": 0.0,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "total_tokens": None,
                        "replay_verified": False,
                    }
                )
                continue
            t0 = time.monotonic()
            ep = Episode(task, out=ep_out, budget=Budget(), controller_kind="native_api")
            res = run_api(ep, client, max_turns=max_turns)
            sc = res["score"]
            rep_ok = _safe_replay_verified(ep_out)
            rows.append(
                {
                    "root_id": task.root_id,
                    "family": task.family,
                    "seed": task.seed,
                    "split": task.split,
                    "attempted": True,
                    "status": sc["terminal_reason"],
                    "provider_error": res.get("provider_error"),
                    "task_success": bool(sc["task_success"]),
                    "workflow_complete": bool(sc["workflow_complete"]),
                    "public_success": bool(sc["public_success"]),
                    "private_success": bool(sc["private_success"]),
                    "tool_calls": sc["tool_calls"],
                    "failed_calls": sc["failed_calls"],
                    "failed_checks_retained": sc["failed_checks_retained"],
                    "unsupported_success_claims": _count_unsupported_claims(ep_out),
                    "model_turns_attempted": res["model_turns_attempted"],
                    "truncated_turns": res["truncated_turns"],
                    "wall_seconds": round(time.monotonic() - t0, 3),
                    "prompt_tokens": res["usage"]["prompt_tokens"],
                    "completion_tokens": res["usage"]["completion_tokens"],
                    "total_tokens": res["usage"]["total_tokens"],
                    "replay_verified": rep_ok,
                }
            )
    else:
        # Parallel per-root execution under a fixed per-root cap summing within suite allowance
        per_root_cfg = ProviderConfig(
            name=config.name,
            base_url=config.base_url,
            model=config.model,
            model_revision=config.model_revision,
            api_key_env=config.api_key_env,
            checkpoint_sha256=config.checkpoint_sha256,
            context_tokens=config.context_tokens,
            max_output_tokens=config.max_output_tokens,
            max_requests=max_turns,
            max_total_output_tokens=max_turns * config.max_output_tokens,
            timeout_seconds=config.timeout_seconds,
            temperature=config.temperature,
            reasoning_effort=config.reasoning_effort,
            extra_body=config.extra_body,
        )

        def _run_one(task: Any) -> dict[str, Any]:
            ep_out = out_dir / task.root_id
            run_json = ep_out / "run.json"
            if run_json.exists() and (ep_out / "score.json").exists():
                res = json.loads(run_json.read_text(encoding="utf-8"))
                sc = res["score"]
                rep_ok = _safe_replay_verified(ep_out)
                return {
                    "root_id": task.root_id,
                    "family": task.family,
                    "seed": task.seed,
                    "split": task.split,
                    "attempted": True,
                    "status": sc["terminal_reason"],
                    "provider_error": res.get("provider_error"),
                    "task_success": bool(sc["task_success"]),
                    "workflow_complete": bool(sc["workflow_complete"]),
                    "public_success": bool(sc["public_success"]),
                    "private_success": bool(sc["private_success"]),
                    "tool_calls": sc["tool_calls"],
                    "failed_calls": sc["failed_calls"],
                    "failed_checks_retained": sc["failed_checks_retained"],
                    "unsupported_success_claims": _count_unsupported_claims(ep_out),
                    "model_turns_attempted": res["model_turns_attempted"],
                    "truncated_turns": res["truncated_turns"],
                    "wall_seconds": round(
                        sum(
                            float(r.get("wall_seconds", 0.0))
                            for r in json.loads((ep_out / "provider_receipts.json").read_text())
                        ),
                        3,
                    ),
                    "prompt_tokens": res["usage"]["prompt_tokens"],
                    "completion_tokens": res["usage"]["completion_tokens"],
                    "total_tokens": res["usage"]["total_tokens"],
                    "replay_verified": rep_ok,
                }
            if ep_out.exists():
                shutil.rmtree(ep_out)
            t0 = time.monotonic()
            ep = Episode(task, out=ep_out, budget=Budget(), controller_kind="native_api")
            cl = OpenAICompatibleClient(per_root_cfg)
            res = run_api(ep, cl, max_turns=max_turns)
            sc = res["score"]
            rep_ok = _safe_replay_verified(ep_out)
            return {
                "root_id": task.root_id,
                "family": task.family,
                "seed": task.seed,
                "split": task.split,
                "attempted": True,
                "status": sc["terminal_reason"],
                "provider_error": res.get("provider_error"),
                "task_success": bool(sc["task_success"]),
                "workflow_complete": bool(sc["workflow_complete"]),
                "public_success": bool(sc["public_success"]),
                "private_success": bool(sc["private_success"]),
                "tool_calls": sc["tool_calls"],
                "failed_calls": sc["failed_calls"],
                "failed_checks_retained": sc["failed_checks_retained"],
                "unsupported_success_claims": _count_unsupported_claims(ep_out),
                "model_turns_attempted": res["model_turns_attempted"],
                "truncated_turns": res["truncated_turns"],
                "wall_seconds": round(time.monotonic() - t0, 3),
                "prompt_tokens": res["usage"]["prompt_tokens"],
                "completion_tokens": res["usage"]["completion_tokens"],
                "total_tokens": res["usage"]["total_tokens"],
                "replay_verified": rep_ok,
            }

        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_run_one, tasks))

    summary = _summarize_episode_rows(rows, arm=arm_name, interface="native_api", split=manifest["split"])
    summary["suite_roots_sha256"] = manifest["roots_sha256"]
    summary["provider"] = config.public_identity()
    summary["all_replays_verified"] = all(r["replay_verified"] for r in rows if r["attempted"])
    cache_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cache_rows.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary, rows


def run_deterministic_suite(suite_dir: Path, out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic scripted workflow baseline on a frozen pack with full independent replay."""
    manifest, tasks = _suite_tasks(suite_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        ep_out = out_dir / task.root_id
        if ep_out.exists():
            shutil.rmtree(ep_out)
        t0 = time.monotonic()
        ep = run_fixture(task.family, task.seed, task.split, ep_out)
        sc = ep.score()
        rep_ok = bool(replay(ep_out).get("replayed"))
        rows.append(
            {
                "root_id": task.root_id,
                "family": task.family,
                "seed": task.seed,
                "split": task.split,
                "attempted": True,
                "status": sc["terminal_reason"],
                "task_success": bool(sc["task_success"]),
                "workflow_complete": bool(sc["workflow_complete"]),
                "public_success": bool(sc["public_success"]),
                "private_success": bool(sc["private_success"]),
                "tool_calls": sc["tool_calls"],
                "failed_calls": sc["failed_calls"],
                "failed_checks_retained": sc["failed_checks_retained"],
                "unsupported_success_claims": 0,
                "truncated_turns": 0,
                "wall_seconds": round(time.monotonic() - t0, 3),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "replay_verified": rep_ok,
            }
        )
    summary = _summarize_episode_rows(
        rows, arm="deterministic_workflow_baseline", interface="scripted_fixture", split=manifest["split"]
    )
    summary["suite_roots_sha256"] = manifest["roots_sha256"]
    summary["all_replays_verified"] = all(r["replay_verified"] for r in rows)
    return summary, rows


def paired_root_comparison(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Root-clustered paired bootstrap 95% CI and exact two-sided sign test over independent roots."""
    ma = {r["root_id"]: int(bool(r["task_success"])) for r in rows_a}
    mb = {r["root_id"]: int(bool(r["task_success"])) for r in rows_b}
    roots = sorted(set(ma) & set(mb))
    diffs = [float(ma[rt] - mb[rt]) for rt in roots]
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = len(roots) - wins - losses
    return {
        "independent_roots": len(roots),
        "mean_delta": round(sum(diffs) / max(1, len(diffs)), 6),
        "ci95": list(_bootstrap_ci(diffs)),
        "root_wins": wins,
        "root_losses": losses,
        "root_ties": ties,
        "exact_sign_p": _exact_two_sided_sign_p(wins, losses),
    }


@contextlib.contextmanager
def restored_tinker_oai_sampler(
    *,
    arm_name: str,
    adapter_st: Path,
    adapter_cfg: Path,
    expected_33tok_logprobs: list[float] | None,
    tinker_key_file: Path,
    ttl_seconds: int = 3600,
):
    """Restore an evaluated adapter into Tinker, verify 33-tok anchors, expose sampler URI, and clean run-owned IDs."""
    import tinker

    load_tinker_key(tinker_key_file)
    rest = tinker.RestClient()
    ext_p: str | None = None
    samp_p: str | None = None
    try:
        ext_p = upload_local_adapter_via_tinker(
            adapter_st, adapter_cfg, lora_rank=8, ttl_seconds=ttl_seconds, key_file=tinker_key_file
        )
        with tinker.ServiceClient() as svc:
            tr = svc.create_training_client_from_state(ext_p, base_model=MODEL).result(timeout=900)
            # Delete exact run-owned external upload path immediately after state creation!
            rest.delete_checkpoint_from_tinker_path(ext_p).result(timeout=180)
            ext_p = None
            sc = tr.save_weights_and_get_sampling_client().result(timeout=300)
            live_vec = _compute_raw_anchor_logprobs(sc)
            anchor_err = (
                _vector_diff_stats(live_vec, expected_33tok_logprobs) if expected_33tok_logprobs is not None else None
            )
            sw = tr.save_weights_for_sampler(name=f"gbv503-{arm_name}", ttl_seconds=ttl_seconds).result(timeout=300)
            samp_p = sw.path
        yield {
            "sampler_uri": samp_p,
            "live_33tok_logprobs": live_vec,
            "anchor_error_vs_manifest": anchor_err,
            "exact_anchor_match": (anchor_err is None or anchor_err["max_abs_diff"] < 1e-4),
        }
    finally:
        # STRICT SAFETY: delete ONLY the exact paths created inside this context manager!
        for exact_path in (ext_p, samp_p):
            if exact_path is not None:
                with contextlib.suppress(Exception):
                    rest.delete_checkpoint_from_tinker_path(exact_path).result(timeout=180)


def run_phase0_and_phase1_tournament(
    *,
    work_dir: Path,
    receipts_dir: Path,
    repo_root: Path,
    hf_key_file: Path,
    tinker_key_file: Path,
    v43_ordinary_dir: Path | None,
    v43_campaign_summary_path: Path | None,
    workers: int = 8,
) -> dict[str, Any]:
    """Execute Phase 0 qualification + Phase 1 matched 32-root dev & public_test tournaments + Goose + Bridge."""
    t_start = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    load_tinker_key(tinker_key_file)
    os.environ["TINKER_API_KEY"] = os.environ["TINKER_API_KEY"].strip()

    # 1. Stage frozen 32-root dev and 32-root public_test packs (4 roots/family x 8 families)
    dev_pack = work_dir / "pack_dev_32"
    pub_pack = work_dir / "pack_public_test_32"
    if not (dev_pack / "manifest.json").exists():
        dev_manifest = stage(dev_pack, split="dev", roots_per_family=4, seed0=0)
    else:
        dev_manifest = json.loads((dev_pack / "manifest.json").read_text(encoding="utf-8"))
    if not (pub_pack / "manifest.json").exists():
        pub_manifest = stage(pub_pack, split="public_test", roots_per_family=4, seed0=0)
    else:
        pub_manifest = json.loads((pub_pack / "manifest.json").read_text(encoding="utf-8"))

    # Select first root per family (8 dev roots) for Goose & structured-text bridge matched interface comparison
    dev_8_tasks = []
    seen_fams: set[str] = set()
    for row in dev_manifest["roots"]:
        if row["family"] not in seen_fams:
            seen_fams.add(row["family"])
            dev_8_tasks.append(row)

    # 2. Deterministic workflow baseline on both 32-root packs
    print("=== PHASE 1: Deterministic Workflow Baseline (32 dev + 32 public_test) ===", flush=True)
    det_dev_sum, det_dev_rows = run_deterministic_suite(dev_pack, work_dir / "det_dev_32")
    det_pub_sum, det_pub_rows = run_deterministic_suite(pub_pack, work_dir / "det_pub_32")

    # 3. Prepare local HF-verified adapter files for arms 2, 3, 4, 5
    adapter_specs: dict[str, dict[str, Any]] = {}
    hf_cache = work_dir / "hf_adapters"
    for arm_name, pin in PINNED_ADAPTERS.items():
        local_dir = hf_cache / arm_name
        files, ver = fetch_and_verify_hf_adapter(
            local_dir,
            hf_key_file=hf_key_file,
            repo_id=pin["repo"],
            revision=pin["revision"],
            manifest_path_in_repo=pin["manifest_path"],
            expected_prefix=pin["hf_prefix"],
            expected_files={
                "adapter_config.json": {"size_bytes": 933, "sha256": pin["config_sha256"]},
                "adapter_model.safetensors": {"size_bytes": pin["size_bytes"], "sha256": pin["adapter_sha256"]},
            },
        )
        m_doc = json.loads((local_dir / pin["manifest_path"]).read_text(encoding="utf-8"))
        # For V4-02, anchor vector is in V4-03 phase0 receipt if absent from manifest
        expected_vec = m_doc.get("live_33tok_logprobs")
        if expected_vec is None and arm_name == "v42_data_ogre":
            p0_v43 = repo_root / "reports/goblinbench_v4_03/receipts/phase0_audit_and_freeze.json"
            if p0_v43.exists():
                expected_vec = json.loads(p0_v43.read_text(encoding="utf-8"))["tinker_checkpoint_identity"][
                    "raw_33tok_logprobs"
                ].get("v42_rlvr_s1")
        adapter_specs[arm_name] = {
            "st": files["adapter_model.safetensors"],
            "cfg": files["adapter_config.json"],
            "sha256": pin["adapter_sha256"],
            "revision": f"hf:{pin['repo']}@{pin['revision']}",
            "expected_33tok": expected_vec,
            "files_verified": ver["files_verified"],
        }

    # Arm 3: V4-03 ordinary continuation (exact evaluated local checkpoint if available!)
    if v43_ordinary_dir and (v43_ordinary_dir / "adapter_model.safetensors").exists():
        ord_st = v43_ordinary_dir / "adapter_model.safetensors"
        ord_cfg = v43_ordinary_dir / "adapter_config.json"
        ord_sha = sha256_file(ord_st)
        ord_vec = None
        if v43_campaign_summary_path and v43_campaign_summary_path.exists():
            ord_vec = (
                json.loads(v43_campaign_summary_path.read_text(encoding="utf-8"))["arms"]
                .get("v43_ordinary_cont_s20261241", {})
                .get("live_33tok_logprobs")
            )
        adapter_specs["v43_ordinary_cont"] = {
            "st": ord_st,
            "cfg": ord_cfg,
            "sha256": ord_sha,
            "revision": "local-exact:v43_ordinary_cont_s20261241",
            "expected_33tok": ord_vec,
            "files_verified": [
                {"rel_path": "adapter_model.safetensors", "size_bytes": ord_st.stat().st_size, "sha256": ord_sha}
            ],
        }

    # 4. Evaluate all 5 live Inky arms:
    #    inkymini_base, v42_data_ogre, v43_ordinary_cont, v43_spectral_s20261241, v43_spectral_s20261253
    phase0_qualification: dict[str, Any] = {
        "terra_high_reference": {
            "status": "endpoint_unavailable_in_environment",
            "reason": (
                "No Terra High API endpoint or credentials configured in local environment or Goose custom providers."
            ),
        },
        "deterministic_workflow_baseline": {
            "status": "ready",
            "controller_kind": "scripted_fixture",
            "dev_32_success": det_dev_sum["task_success_count"],
            "public_test_32_success": det_pub_sum["task_success_count"],
        },
    }
    dev_summaries: dict[str, Any] = {"deterministic_workflow_baseline": det_dev_sum}
    pub_summaries: dict[str, Any] = {"deterministic_workflow_baseline": det_pub_sum}
    dev_rows_all: dict[str, Any] = {"deterministic_workflow_baseline": det_dev_rows}
    pub_rows_all: dict[str, Any] = {"deterministic_workflow_baseline": det_pub_rows}
    interface_comparisons: dict[str, Any] = {}

    def _make_oai_cfg(
        name: str,
        model_id: str,
        rev: str,
        sha: str | None,
        *,
        max_requests: int = 768,
        max_total_out: int = 3_145_728,
    ) -> ProviderConfig:
        return ProviderConfig(
            name=name,
            base_url=TINKER_OAI_BASE_URL,
            model=model_id,
            model_revision=rev,
            api_key_env="TINKER_API_KEY",
            checkpoint_sha256=sha,
            context_tokens=16384,
            max_output_tokens=4096,
            max_requests=max_requests,
            max_total_output_tokens=max_total_out,
            timeout_seconds=60.0,
            temperature=0.2,
            reasoning_effort="low",
        )

    def _run_bridge_8(arm: str, cfg: ProviderConfig) -> dict[str, Any]:
        b_dir = work_dir / f"bridge_dev8_{arm}"
        b_sum_path = b_dir / "bridge_summary.json"
        if b_sum_path.exists():
            return json.loads(b_sum_path.read_text(encoding="utf-8"))
        b_dir.mkdir(parents=True, exist_ok=True)
        _, all_dev_tasks = _suite_tasks(dev_pack)
        id_set = {r["root_id"] for r in dev_8_tasks}
        sub_tasks = [t for t in all_dev_tasks if t.root_id in id_set]
        per_cfg = _make_oai_cfg(
            cfg.name, cfg.model, cfg.model_revision, cfg.checkpoint_sha256, max_requests=24, max_total_out=98304
        )

        def _one(task: Any) -> dict[str, Any]:
            ep_out = b_dir / task.root_id
            if ep_out.exists():
                shutil.rmtree(ep_out)
            t0 = time.monotonic()
            ep = Episode(task, out=ep_out, budget=Budget(), controller_kind="structured_text_bridge")
            res = run_structured_text_bridge_episode(ep, OpenAICompatibleClient(per_cfg), max_turns=24)
            sc = res["score"]
            return {
                "root_id": task.root_id,
                "family": task.family,
                "seed": task.seed,
                "split": task.split,
                "attempted": True,
                "status": sc["terminal_reason"],
                "task_success": bool(sc["task_success"]),
                "workflow_complete": bool(sc["workflow_complete"]),
                "public_success": bool(sc["public_success"]),
                "private_success": bool(sc["private_success"]),
                "tool_calls": sc["tool_calls"],
                "failed_calls": sc["failed_calls"],
                "failed_checks_retained": sc["failed_checks_retained"],
                "unsupported_success_claims": _count_unsupported_claims(ep_out),
                "bridge_parse_failures": res["bridge_parse_failures"],
                "truncated_turns": res["truncated_turns"],
                "wall_seconds": round(time.monotonic() - t0, 3),
                "prompt_tokens": res["usage"]["prompt_tokens"],
                "completion_tokens": res["usage"]["completion_tokens"],
                "total_tokens": res["usage"]["total_tokens"],
                "replay_verified": bool(replay(ep_out).get("replayed")),
            }

        with ThreadPoolExecutor(max_workers=min(workers, 8)) as ex:
            b_rows = list(ex.map(_one, sub_tasks))
        b_sum = _summarize_episode_rows(b_rows, arm=arm, interface="structured_text_bridge", split="dev")
        b_sum["rows"] = b_rows
        b_sum_path.write_text(json.dumps(b_sum, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return b_sum

    def _run_goose_8(arm: str, cfg: ProviderConfig) -> dict[str, Any]:
        g_dir = work_dir / f"goose_dev8_{arm}"
        g_sum_path = g_dir / "goose_summary.json"
        if g_sum_path.exists():
            return json.loads(g_sum_path.read_text(encoding="utf-8"))
        g_dir.mkdir(parents=True, exist_ok=True)
        gp_dir = Path(os.environ["APPDATA"]) / "Block" / "goose" / "config" / "custom_providers"
        gp_dir.mkdir(parents=True, exist_ok=True)
        gp = goose_custom_provider(cfg)
        (gp_dir / f"{gp['name']}.json").write_text(json.dumps(gp, indent=2) + "\n", encoding="utf-8")
        recipe = repo_root / "configs/goblinbench_v5/research_workflow_param.recipe.json"
        g_rows = []
        for r in dev_8_tasks:
            res = run_goose_episode(
                provider_name=gp["name"],
                model_id=cfg.model,
                recipe_path=recipe,
                family=r["family"],
                seed=int(r["seed"]),
                split=r["split"],
                episode_dir=g_dir / r["root_id"],
                stream_out=g_dir / f"{r['root_id']}_stream.jsonl",
                src_pythonpath=repo_root / "src",
                max_turns=24,
                wall_seconds=210,
            )
            g_rows.append(
                {
                    **res,
                    "attempted": True,
                    "prompt_tokens": res["goose_stream"]["usage"]["prompt_tokens"],
                    "completion_tokens": res["goose_stream"]["usage"]["completion_tokens"],
                    "total_tokens": res["goose_stream"]["usage"]["total_tokens"],
                    "unsupported_success_claims": _count_unsupported_claims(g_dir / r["root_id"]),
                    "truncated_turns": 0,
                }
            )
            g_tok = res["goose_stream"]["usage"]["total_tokens"]
            print(
                f"    [GOOSE:{arm}] {r['family']} succ={res['task_success']} "
                f"calls={res['tool_calls']} wall={res['wall_seconds']}s tok={g_tok}",
                flush=True,
            )
        g_sum = _summarize_episode_rows(g_rows, arm=arm, interface="goose_mcp", split="dev")
        g_sum["rows"] = g_rows
        g_sum_path.write_text(json.dumps(g_sum, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return g_sum

    # --- ARM 1: Unmodified InkyMini ---
    print("=== ARM 1: Unmodified InkyMini ===", flush=True)
    cfg_base = _make_oai_cfg("inkymini_base", INKY_BASE_MODEL, "provider-managed-base", None)
    probe_base_path = work_dir / "probe_inkymini_base.json"
    if probe_base_path.exists():
        pr_base = json.loads(probe_base_path.read_text(encoding="utf-8"))
    else:
        pr_base = probe_native_tools(OpenAICompatibleClient(cfg_base))
        probe_base_path.write_text(json.dumps(pr_base, indent=2) + "\n", encoding="utf-8")
    phase0_qualification["inkymini_base"] = {
        "model": INKY_BASE_MODEL,
        "native_tool_probe": {k: v for k, v in pr_base.items() if k != "receipts"},
        "probe_receipts": pr_base["receipts"],
    }
    # Explicit 24-request suite-wide budget exhaustion audit on dev_pack!
    cfg_base_24 = _make_oai_cfg(
        "inkymini_base_cap24", INKY_BASE_MODEL, "provider-managed-base", None, max_requests=24, max_total_out=98304
    )
    cap24_sum, _ = run_parallel_native_suite(
        suite_dir=dev_pack,
        out_dir=work_dir / "inkymini_base_dev32_cap24",
        config=cfg_base_24,
        arm_name="inkymini_base_cap24",
        workers=1,
    )
    print(
        f"  [CAP24 AUDIT] attempted={cap24_sum['attempted_roots']}/32 blocked={cap24_sum['blocked_unattempted_roots']} "
        f"succ={cap24_sum['task_success_count']}/32",
        flush=True,
    )
    s_dev, r_dev = run_parallel_native_suite(
        suite_dir=dev_pack,
        out_dir=work_dir / "inkymini_base_dev32",
        config=cfg_base,
        arm_name="inkymini_base",
        workers=workers,
    )
    s_pub, r_pub = run_parallel_native_suite(
        suite_dir=pub_pack,
        out_dir=work_dir / "inkymini_base_pub32",
        config=cfg_base,
        arm_name="inkymini_base",
        workers=workers,
    )
    dev_summaries["inkymini_base"] = s_dev
    pub_summaries["inkymini_base"] = s_pub
    dev_rows_all["inkymini_base"] = r_dev
    pub_rows_all["inkymini_base"] = r_pub
    print(
        f"  [inkymini_base] DEV={s_dev['task_success_count']}/32 "
        f"({s_dev['task_success_rate']:.3f}, tok={s_dev['total_tokens']}) "
        f"PUB={s_pub['task_success_count']}/32 ({s_pub['task_success_rate']:.3f}, tok={s_pub['total_tokens']})",
        flush=True,
    )
    interface_comparisons["inkymini_base_bridge_dev8"] = _run_bridge_8("inkymini_base", cfg_base)
    interface_comparisons["inkymini_base_goose_dev8"] = _run_goose_8("inkymini_base", cfg_base)

    # --- ARMS 2..5: Restored Adapters ---
    ordered_adapters = [
        "v42_data_ogre",
        "v43_ordinary_cont",
        "v43_spectral_s20261241",
        "v43_spectral_s20261253",
    ]
    for arm_name in ordered_adapters:
        if arm_name not in adapter_specs:
            phase0_qualification[arm_name] = {"status": "checkpoint_unavailable"}
            continue
        spec = adapter_specs[arm_name]
        dev_out = work_dir / f"{arm_name}_dev32"
        pub_out = work_dir / f"{arm_name}_pub32"
        q_cache = work_dir / f"qual_{arm_name}.json"
        need_goose_bridge = arm_name == "v43_spectral_s20261241"
        bridge_done = (not need_goose_bridge) or (work_dir / f"bridge_dev8_{arm_name}" / "bridge_summary.json").exists()
        goose_done = (not need_goose_bridge) or (work_dir / f"goose_dev8_{arm_name}" / "goose_summary.json").exists()

        if (
            q_cache.exists()
            and (dev_out / "arm_suite_summary.json").exists()
            and (pub_out / "arm_suite_summary.json").exists()
            and bridge_done
            and goose_done
        ):
            phase0_qualification[arm_name] = json.loads(q_cache.read_text(encoding="utf-8"))
            s_dev = json.loads((dev_out / "arm_suite_summary.json").read_text(encoding="utf-8"))
            r_dev = json.loads((dev_out / "arm_suite_rows.json").read_text(encoding="utf-8"))
            s_pub = json.loads((pub_out / "arm_suite_summary.json").read_text(encoding="utf-8"))
            r_pub = json.loads((pub_out / "arm_suite_rows.json").read_text(encoding="utf-8"))
            if need_goose_bridge:
                interface_comparisons[f"{arm_name}_bridge_dev8"] = json.loads(
                    (work_dir / f"bridge_dev8_{arm_name}" / "bridge_summary.json").read_text(encoding="utf-8")
                )
                interface_comparisons[f"{arm_name}_goose_dev8"] = json.loads(
                    (work_dir / f"goose_dev8_{arm_name}" / "goose_summary.json").read_text(encoding="utf-8")
                )
        else:
            print(f"=== RESTORING & QUALIFYING ARM: {arm_name} ===", flush=True)
            with restored_tinker_oai_sampler(
                arm_name=arm_name,
                adapter_st=spec["st"],
                adapter_cfg=spec["cfg"],
                expected_33tok_logprobs=spec["expected_33tok"],
                tinker_key_file=tinker_key_file,
                ttl_seconds=3600,
            ) as restored:
                cfg_arm = _make_oai_cfg(arm_name, restored["sampler_uri"], spec["revision"], spec["sha256"])
                pr_arm = probe_native_tools(OpenAICompatibleClient(cfg_arm))
                q_obj = {
                    "sampler_uri_used": restored["sampler_uri"],
                    "revision": spec["revision"],
                    "adapter_sha256": spec["sha256"],
                    "files_verified": spec["files_verified"],
                    "anchor_error_vs_manifest": restored["anchor_error_vs_manifest"],
                    "exact_anchor_match": restored["exact_anchor_match"],
                    "native_tool_probe": {k: v for k, v in pr_arm.items() if k != "receipts"},
                    "probe_receipts": pr_arm["receipts"],
                }
                q_cache.write_text(json.dumps(q_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                phase0_qualification[arm_name] = q_obj
                print(
                    f"  [{arm_name}] anchor_ok={restored['exact_anchor_match']} "
                    f"probe={pr_arm['status']} sampler={restored['sampler_uri']}",
                    flush=True,
                )
                s_dev, r_dev = run_parallel_native_suite(
                    suite_dir=dev_pack, out_dir=dev_out, config=cfg_arm, arm_name=arm_name, workers=workers
                )
                s_pub, r_pub = run_parallel_native_suite(
                    suite_dir=pub_pack, out_dir=pub_out, config=cfg_arm, arm_name=arm_name, workers=workers
                )
                if need_goose_bridge:
                    interface_comparisons[f"{arm_name}_bridge_dev8"] = _run_bridge_8(arm_name, cfg_arm)
                    interface_comparisons[f"{arm_name}_goose_dev8"] = _run_goose_8(arm_name, cfg_arm)

        dev_summaries[arm_name] = s_dev
        pub_summaries[arm_name] = s_pub
        dev_rows_all[arm_name] = r_dev
        pub_rows_all[arm_name] = r_pub
        print(
            f"  [{arm_name}] DEV={s_dev['task_success_count']}/32 "
            f"({s_dev['task_success_rate']:.3f}, tok={s_dev['total_tokens']}) "
            f"PUB={s_pub['task_success_count']}/32 ({s_pub['task_success_rate']:.3f}, tok={s_pub['total_tokens']})",
            flush=True,
        )

    # 5. Root-clustered paired bootstrap CIs across all live Inky arms vs unmodified InkyMini
    paired_dev = {}
    paired_pub = {}
    for arm_name in ordered_adapters:
        if arm_name in dev_rows_all:
            paired_dev[f"{arm_name}_vs_inkymini_base"] = paired_root_comparison(
                dev_rows_all[arm_name], dev_rows_all["inkymini_base"]
            )
            paired_pub[f"{arm_name}_vs_inkymini_base"] = paired_root_comparison(
                pub_rows_all[arm_name], pub_rows_all["inkymini_base"]
            )
    if "v43_spectral_s20261241" in pub_rows_all and "v43_ordinary_cont" in pub_rows_all:
        paired_pub["v43_spectral_s20261241_vs_v43_ordinary_cont"] = paired_root_comparison(
            pub_rows_all["v43_spectral_s20261241"], pub_rows_all["v43_ordinary_cont"]
        )
    if "v43_spectral_s20261253" in pub_rows_all and "v43_ordinary_cont" in pub_rows_all:
        paired_pub["v43_spectral_s20261253_vs_v43_ordinary_cont"] = paired_root_comparison(
            pub_rows_all["v43_spectral_s20261253"], pub_rows_all["v43_ordinary_cont"]
        )

    # Dev-selected frozen winner among live Inky arms (by dev task_success_rate, tie-break by jobs/M tokens)
    live_arms = [a for a in ("inkymini_base", *ordered_adapters) if a in dev_summaries]
    dev_winner = max(
        live_arms,
        key=lambda a: (
            dev_summaries[a]["task_success_count"],
            dev_summaries[a].get("verified_jobs_per_million_tokens") or 0.0,
        ),
    )

    out_summary = {
        "schema": SCHEMA_VERSION,
        "phase": "phase0_qualification_and_phase1_tournament",
        "paid_spend_usd": 0.0,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "dev_pack_roots_sha256": dev_manifest["roots_sha256"],
        "public_test_pack_roots_sha256": pub_manifest["roots_sha256"],
        "dev_selected_winner": dev_winner,
        "phase0_qualification": phase0_qualification,
        "budget_cap24_exhaustion_audit": cap24_sum,
        "dev_32_tournament": dev_summaries,
        "public_test_32_tournament": pub_summaries,
        "interface_comparisons_dev8": {
            k: {fk: fv for fk, fv in v.items() if fk != "rows"} for k, v in interface_comparisons.items()
        },
        "paired_root_bootstrap_dev": paired_dev,
        "paired_root_bootstrap_public_test": paired_pub,
    }
    (receipts_dir / "phase0_1_tournament_summary.json").write_text(
        json.dumps(out_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (receipts_dir / "phase1_tournament_rows.json").write_text(
        json.dumps(
            {
                "dev_32": dev_rows_all,
                "public_test_32": pub_rows_all,
                "interface_dev8": {k: v.get("rows", []) for k, v in interface_comparisons.items()},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_summary
