"""Paired Goose rollouts over fresh decision-bench packets. Gold stays in this process."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from . import bench
from .lanes import Registry, is_loopback_url
from .ledger import canonical

Row = dict[str, Any]
ARMS = ("direct", "workspace", "recursive")
SCHEMA = "datagoblin.rlm_bench.v1"
REMINDERS = {
    "format": "Count the input records and check every quoted index is present exactly once. Omit Markdown.",
    "cell": "Use fresh variable names. Check delegation depth and remaining turns before asking another question.",
    "gate_verdict": "Check the split first. Check the direction of delta before comparing both thresholds.",
    "proposal_legality": "Test the recipe checks in order. Report the earliest failure, even if several apply.",
    "next_lane": "Check for an open move and exhausted move budget before selecting an open lane.",
}


def lessons(source: Path | None, model: str, registry: Registry) -> list[str]:
    """Reuse only fixed hints supported by misses on at least two different training packets."""
    if source is None:
        return []
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("schema") != SCHEMA or summary.get("split") != "train" or summary.get("fixture") is not False
            or summary.get("model") != model or summary.get("lanes_sha256") != registry.sha256
            or summary.get("rollouts_sha256") != bench.sha256_file(source / "rollouts.jsonl")):
        raise ValueError("lessons require an intact non-fixture train run with the same model and registry")
    # Only keys from this module can enter a new prompt. Ignore free text, answers and model-supplied advice.
    return [key for key in REMINDERS if len(set(summary["missed_groups"].get(key, []))) >= 2]


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    result: Row = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def grade(gold: list[Row], receipt: Row) -> Row:
    """Score exact terminal actions independently. Keep partial credit and failures for analysis."""
    try:
        answers = json.loads(receipt["answer"], object_pairs_hook=_unique)
    except (KeyError, TypeError, ValueError, RecursionError):
        answers = None
    names = {str(i) for i in range(len(gold))}
    valid = isinstance(answers, dict) and answers.keys() == names
    hits = []
    for i, task in enumerate(gold):
        answer = answers[str(i)] if valid else None
        kind, target = task["type"], task["gold"]
        exact_keys = isinstance(answer, dict) and answer.keys() == bench.target_for(kind, target).keys()
        hits.append(bool(exact_keys and bench.score_answer(kind, target, answer)))
    nodes = receipt.get("nodes", [])
    complete = (
        receipt.get("error") is None and len(nodes) == receipt.get("children", 0) + 1
        and {node["id"] for node in nodes} == set(range(len(nodes)))
        and all(node["error"] is None and node["failed_cells"] == 0 for node in nodes)
    )
    return {"correct": hits, "valid_format": valid, "clean": complete,
            "reward": sum(hits) / len(hits) if complete else 0.0}


def packet(tasks: list[Row]) -> tuple[str, str]:
    # Numbers local to this packet. No split, digest, gold, source file or internal task IDs.
    lines = [canonical({"index": i, "type": task["type"], "view": task["view"]}) for i, task in enumerate(tasks)]
    rules = "\n\n".join(f"{kind}\n{bench.RULES[kind]}" for kind in sorted({task["type"] for task in tasks}))
    prompt = (
        f"Solve all {len(tasks)} independent JSON-line records. Each rule describes one answer. "
        'Return ONLY a JSON object keyed by every index as a string, e.g. {"0":{...},"1":{...}}. '
        "Use the available tools if useful.\n\n" + rules
    )
    return prompt, "\n".join(lines)


def invoke(args: argparse.Namespace, prompt: str, path: Path, arm: str) -> Row:
    flags = {"direct": ["--direct"], "workspace": ["--max-depth", "0"], "recursive": ["--max-depth", "1"]}
    command = [str(args.binary), "rlm", "--prompt", prompt, "--context-file", str(path), "--model", args.model,
               "--base-url", args.base_url, "--temperature", str(args.temperature), "--tool-mode", args.tool_mode,
               "--max-turns", str(args.turns), "--timeout-secs", str(args.timeout), *flags[arm]]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              check=False, timeout=args.timeout + 10)
    except subprocess.TimeoutExpired:
        return {"error": "process timeout"}
    if not proc.stdout.strip():
        raise RuntimeError(f"GDK returned no receipt (exit {proc.returncode}): {proc.stderr[-500:]}")
    receipt: Row = json.loads(proc.stdout)
    if (receipt.get("schema") != "datagoblin.rlm.v1" or receipt.get("model") != args.model
            or receipt.get("direct") != (arm == "direct") or bool(proc.returncode) != bool(receipt.get("error"))):
        raise ValueError("GDK receipt does not match the requested trial")
    return receipt


def candidate(row: Row) -> Row | None:
    """Admit only successful train root trajectories for separate curation. Child credit is unknown."""
    receipt = row["receipt"]
    if (row["split"] != "train" or row["fixture"] or row["reward"] != 1 or not row["clean"]
            or row["arm"] != "recursive" or not receipt["children"]):
        return None
    root = next(n for n in receipt["nodes"] if n["id"] == 0)
    return {
        "id": f"{row['root']}/{row['sample']}", "root": row["root"], "split": "train",
        "family_id": "hillclimb-rlm", "source": receipt["model"], "evidence_class": "verified_terminal_only",
        "tools": receipt["tools"], "messages": root["messages"], "training_ready": False,
        "view_sha256": row["views"], "source_rights_review_required": True,
    }


def compare(args: argparse.Namespace) -> Row:
    if not is_loopback_url(args.base_url):
        raise ValueError("use a loopback model URL ending in /v1")
    if not (1 <= args.width <= 32 and 1 <= args.samples <= 16 and 1 <= args.groups <= 1000
            and 1 <= args.turns <= 256 and args.timeout > 0 and 0 <= args.temperature <= 2):
        raise ValueError("invalid rollout dimensions or limits")
    registry = Registry.load()
    hints = lessons(args.lessons_from, args.model, registry)
    tasks, gold = bench.make_tasks(args.split, args.seed, args.width * args.groups, registry)
    fixture = args.fixture or args.model.lower().startswith(("scripted", "fixture", "mock", "faux"))
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    totals: dict[str, Row] = {
        arm: dict(reward=0.0, hits=0, errors=0, clean=0, delegated=0, turns=0,
                  input_tokens=0, output_tokens=0, seconds=0.0)
        for arm in ARMS
    }
    candidates = 0
    misses: dict[str, set[int]] = {}
    wins = ties = losses = 0
    with (out / "rollouts.jsonl").open("x", encoding="utf-8") as ledger:
        for group in range(args.groups):
            selection = slice(group * args.width, (group + 1) * args.width)
            batch = tasks[selection]
            views = [t["view_sha256"] for t in batch]
            root = "rlm-" + hashlib.sha256(canonical(views).encode()).hexdigest()
            prompt, body = packet(batch)
            if hints:
                prompt += "\n\nReview checklist\n" + "\n".join(REMINDERS[key] for key in hints)
            path = out / f"records-{group:04d}.jsonl"
            path.write_text(body, encoding="utf-8")
            rows: dict[str, list[Row]] = {arm: [] for arm in ARMS}
            for sample in range(args.samples):
                # Rotate which arm goes first to spread warm-up cost.
                offset = (group + sample) % len(ARMS)
                for arm in ARMS[offset:] + ARMS[:offset]:
                    receipt = invoke(args, prompt, path, arm)
                    result = grade(gold[selection], receipt)
                    if args.split == "train" and not fixture and arm == "recursive" and not receipt.get("error"):
                        if not result["clean"]:
                            misses.setdefault("cell", set()).add(group)
                        elif not result["valid_format"]:
                            misses.setdefault("format", set()).add(group)
                        else:
                            for task, correct in zip(batch, result["correct"], strict=True):
                                if not correct:
                                    misses.setdefault(task["type"], set()).add(group)
                    rows[arm].append({"root": root, "views": views, "split": args.split, "group": group,
                                      "sample": sample, "arm": arm, "fixture": fixture, "receipt": receipt, **result})
                    stats = totals[arm]
                    stats["reward"] += result["reward"]
                    stats["hits"] += sum(result["correct"])
                    stats["clean"] += int(result["clean"])
                    stats["errors"] += int(bool(receipt.get("error")))
                    stats["delegated"] += int(bool(receipt.get("children")))
                    for key in ("turns", "input_tokens", "output_tokens", "seconds"):
                        stats[key] += receipt.get(key, 0)
                delta = rows["recursive"][-1]["reward"] - rows["direct"][-1]["reward"]
                wins += int(delta > 0)
                ties += int(delta == 0)
                losses += int(delta < 0)
            for attempts in rows.values():
                # Center within a fixed arm and packet. Never compare policy samples against another arm.
                mean = math.fsum(r["reward"] for r in attempts) / len(attempts)
                for row in attempts:
                    row["centered_reward"] = row["reward"] - mean if len(attempts) > 1 else None
                    ledger.write(canonical(row) + "\n")
                    if (example := candidate(row)) is not None:
                        with (out / "candidates.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(canonical(example) + "\n")
                        candidates += 1
            ledger.flush()
    n = args.groups * args.samples
    for stats in totals.values():
        stats["mean_reward"] = stats.pop("reward") / n
        stats["answer_accuracy"] = stats.pop("hits") / (args.width * n)
    summary = {
        "schema": SCHEMA, "model": args.model, "split": args.split, "fixture": fixture, "lanes_sha256": registry.sha256,
        "seed": args.seed, "groups": args.groups, "width": args.width, "samples": args.samples,
        "temperature": args.temperature,
        "tool_mode": args.tool_mode, "turn_limit": args.turns, "timeout_seconds": args.timeout,
        "applied_lessons": hints, "missed_groups": {key: sorted(groups) for key, groups in misses.items()},
        "lesson_source_sha256": bench.sha256_file(args.lessons_from / "summary.json") if args.lessons_from else None,
        "task_sha256": hashlib.sha256(canonical(tasks).encode()).hexdigest(),
        "rollouts_sha256": bench.sha256_file(out / "rollouts.jsonl"), "arms": totals, "candidates": candidates,
        "training_ready": False, "recursive_vs_direct": {"wins": wins, "ties": ties, "losses": losses},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", required=True, type=Path)
    cli.add_argument("--base-url", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--tool-mode", choices=("native", "text"), default="native")
    cli.add_argument("--split", choices=bench.SPLITS, default="dev")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--groups", type=int, default=2)
    cli.add_argument("--width", type=int, default=4)
    cli.add_argument("--samples", type=int, default=1)
    cli.add_argument("--temperature", type=float, default=0)
    cli.add_argument("--turns", type=int, default=16)
    cli.add_argument("--timeout", type=int, default=300)
    cli.add_argument("--fixture", action="store_true", help="Scripted wiring check. Disable candidate export.")
    cli.add_argument("--lessons-from", type=Path, help="Apply reminders from an earlier train output directory")
    cli.add_argument("--out", required=True, type=Path)
    return cli


def main() -> int:
    summary = compare(parser().parse_args())
    print(canonical(summary))
    return int(any(arm["errors"] for arm in summary["arms"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
