"""Probe Prime Agent with synthetic data. Offline by default. Never exports raw session events."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

MODEL = "PrimeIntellect/INTELLECT-4"
PROVIDER = "prime-inference"
TASK = (
    "Use only the IPython tool on these synthetic values. No file, shell, network, or memory operations. "
    "In one cell set rows = [3, 8, 21, 34] and print('size',len(rows)). "
    "In a second cell use await rlm.spawn to ask one child named 'sum' for the sum of rows[2:] "
    "(send the two values, request a bare integer). Inherit the parent model without an override. "
    "Save its handle h and print('left',sum(rows[:2]),'child',h.model). "
    "In a third cell use r, = await rlm.collect([h],timeout_ms=60000), then "
    "print('joined',r.settled,r.answer_text,sum(rows[:2])+int(r.answer_text)). "
    'Return just a JSON object with the numeric total under "total".'
)


def script(child_fault: bool = False) -> dict[str, Any]:
    def cell(code: str) -> dict[str, Any]:
        return {"content": [{"type": "toolCall", "name": "ipython", "arguments": {"code": code}}]}

    child: list[Any] = []
    status = ""
    if child_fault:
        child.append(cell("print('isolated', 'rows' not in globals())\n"
                          "raise ValueError('synthetic child tool failure')"))
        status = "\nprint('child', r.status, r.error is None)"
    return {
        "responses": [
            cell("rows = [3,8,21,34]\nprint('size',len(rows))"),
            cell("h = await rlm.spawn('Sum '+str(rows[2:]), name='sum')\nprint('left',sum(rows[:2]),'child',h.model)"),
            cell("r, = await rlm.collect([h],timeout_ms=60000)\n"
                 "print('joined',r.settled,r.answer_text,sum(rows[:2])+int(r.answer_text))" + status),
            '{"total":66}',
        ],
        "children": {"sum": {"responses": [*child, "55"]}},
        "repeatLastResponse": True,
    }


def child_observations(work: Path) -> dict[str, bool]:
    """Read only the disposable scripted child's tool results. No raw source or output leaves the probe."""
    results = []
    for path in (work / "agent" / "session-artifacts").glob("*/sub-*/*.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                message = json.loads(line).get("message", {})
                if isinstance(message, dict) and message.get("role") == "toolResult":
                    results.append(message)
    tool = results[0] if len(results) == 1 else {}
    details = tool.get("details") or {}
    return {
        "independent_namespace": details.get("stdout", "").strip() == "isolated True",
        "child_cell_failed": details.get("status") == "error" and "synthetic child tool failure" in str(tool),
        "child_error_flag": tool.get("isError") is True,
    }


def summarize(output: str, live: bool, fault_dir: Path | None = None) -> dict[str, Any]:
    events = [json.loads(line) for line in output.splitlines() if line.strip()]
    messages = [e["message"] for e in events if e["type"] == "message_end" and e["message"]["role"] == "assistant"]
    expected = (PROVIDER, MODEL) if live else ("faux", "faux-1")
    matched = bool(messages) and all((m["provider"], m["model"]) == expected for m in messages)
    calls = [e for e in events if e["type"] == "tool_execution_end"]
    details = [e["result"].get("details") or {} for e in calls]
    outputs = [d.get("stdout", "").strip() for d in details]
    errors = sum(bool(e.get("isError")) or e["toolName"] != "ipython" or d.get("status") != "ok"
                 for e, d in zip(calls, details, strict=True))
    code = [p.get("arguments", {}).get("code", "") for m in messages for p in m["content"] if p["type"] == "toolCall"]
    final = "".join(p["text"] for p in messages[-1]["content"] if p["type"] == "text") if messages else ""
    try:
        correct = json.loads(final) == {"total": 66}
    except ValueError:
        correct = False
    expected_join = "joined True 55 66"
    extra = {}
    if fault_dir is not None:
        extra = child_observations(fault_dir)
        expected_join += "\nchild done True"
    child_route = len(outputs) >= 2 and outputs[1].endswith(" child " + "/".join(expected))
    steps = outputs == ["size 4", "left 11 child " + "/".join(expected), expected_join]
    spawn = any("rlm.spawn(" in c for c in code)
    collect = any("rlm.collect(" in c for c in code)
    return {
        "mode": "child-fault" if fault_dir else "live" if live else "scripted",
        "requested": "/".join(expected), "matched": matched, "child_selector_matched": child_route,
        "root_turns": len(messages), "root_tools": len(calls), "tool_errors": errors,
        "spawn_call": spawn, "collect_call": collect, "observations_match": steps, "answer_correct": correct,
        **extra,
        "passed": matched and not errors and spawn and collect and steps and correct
        and (fault_dir is None or (extra["independent_namespace"] and extra["child_cell_failed"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="prime-agent")
    parser.add_argument("--kernel-python", help="Preinstalled Prime Agent kernel interpreter for offline tests")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the account catalog without running inference")
    mode.add_argument("--live", action="store_true", help="Use Prime Agent in a temporary directory")
    mode.add_argument("--child-fault", action="store_true", help="Offline test of a child with a failed cell")
    parser.add_argument("--confirmed-free", action="store_true", help="Operator has verified free account coverage")
    args = parser.parse_args()
    if args.live and not args.confirmed_free:
        parser.error("Check free coverage for parent and child first. --live requires --confirmed-free.")
    binary = shutil.which(args.binary)
    if not binary:
        parser.error("Prime Agent binary missing. Provide --binary PATH.")
    exe = str(Path(binary).resolve())
    keep = ("PATH", "SYSTEMROOT", "LANG", "HOME", "USERPROFILE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "UV_CACHE_DIR")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(PRIME_AGENT_TELEMETRY="0", PI_SKIP_VERSION_CHECK="1")
    if args.kernel_python:
        env["PRIME_AGENT_KERNEL_PYTHON"] = str(Path(args.kernel_python).absolute())
    with tempfile.TemporaryDirectory() as work:
        def run(*flags: str) -> str:
            result = subprocess.run([exe, *flags], cwd=work, env=env, capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL, timeout=180)
            if result.returncode:
                raise SystemExit(f"Prime Agent exited {result.returncode}. Check the CLI, kernel and login.")
            return result.stdout

        flags = []
        if args.live or args.check:
            for key in ("PRIME_API_KEY", "PRIME_TEAM_ID", "PRIME_AGENT_CODING_AGENT_DIR"):
                if key in os.environ:
                    env[key] = os.environ[key]
            available = any(line.split()[:2] == [PROVIDER, MODEL]
                            for line in run("model", "list", "INTELLECT-4").splitlines())
            if args.check or not available:
                print(json.dumps({"model": MODEL, "available": available, "inference": False, "price_verified": False}))
                return 0 if available else 2
            flags = ["--provider", PROVIDER, "--model", MODEL]
        else:
            env.update(HOME=work, USERPROFILE=work, PRIME_AGENT_CODING_AGENT_DIR=str(Path(work) / "agent"),
                       PRIME_AGENT_FAUX_SCRIPT=json.dumps(script(args.child_fault)), PI_OFFLINE="1")
        if not args.child_fault:
            flags.append("--no-session")
        events = run("--mode", "json", "--no-context-files", "--no-skills", "--no-prompt-templates",
                     *flags, "-p", TASK)
        result = summarize(events, args.live, Path(work) if args.child_fault else None)
        print(json.dumps(result))
        return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
