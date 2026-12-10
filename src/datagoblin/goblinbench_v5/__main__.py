"""CLI for public workflow tasks, API controllers, Goose MCP and trace export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import Budget, Episode, replay
from .providers import OpenAICompatibleClient, ProviderConfig, goose_custom_provider, probe_native_tools
from .runner import export_candidates, run_api, run_suite, serve, stage, write_json
from .tasks import FAMILIES, SPLITS, make_task


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="GoblinBench v5: measured research workflows through bounded tools.",
        epilog="Examples: selfcheck --out /tmp/gb5-check; "
        "stage --split dev --out /tmp/gb5-dev; "
        "probe --config configs/goblinbench_v5/providers.example.json --profile inkymini --out /tmp/gb5-probe.json",
    )
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("selfcheck", help="Run scripted repairs as an offline wiring check.")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--roots-per-family", type=int, default=2)
    for name in ("run", "serve"):
        item = commands.add_parser(name, help="Run native API control." if name == "run" else "Serve MCP over stdio.")
        item.add_argument("--family", choices=FAMILIES, default="root_statistics")
        item.add_argument("--seed", type=int, default=0)
        item.add_argument("--split", choices=SPLITS, default="dev")
        item.add_argument("--out", type=Path, required=True)
        item.add_argument("--tool-calls", type=int, default=32)
        item.add_argument("--edits", type=int, default=4)
        item.add_argument("--checks", type=int, default=5)
        item.add_argument("--wall-seconds", type=float, default=180)
        if name == "run":
            item.add_argument("--config", type=Path, required=True)
            item.add_argument("--profile", required=True)
            item.add_argument("--max-turns", type=int, default=24)
    for name in ("probe", "goose-config"):
        help_text = "Probe native tools." if name == "probe" else "Render Goose provider JSON."
        item = commands.add_parser(name, help=help_text)
        item.add_argument("--config", type=Path, required=True)
        item.add_argument("--profile", required=True)
        item.add_argument("--out", type=Path, required=True)
    item = commands.add_parser("run-suite", help="Evaluate a frozen pack under one shared API request/output budget.")
    item.add_argument("--suite", type=Path, required=True)
    item.add_argument("--config", type=Path, required=True)
    item.add_argument("--profile", required=True)
    item.add_argument("--out", type=Path, required=True)
    item.add_argument("--max-turns", type=int, default=24)
    item.add_argument("--tool-calls", type=int, default=32)
    item.add_argument("--edits", type=int, default=4)
    item.add_argument("--checks", type=int, default=5)
    item.add_argument("--wall-seconds", type=float, default=180)
    item = commands.add_parser("replay", help="Re-execute and verify an episode's recorded actions.")
    item.add_argument("--episode", type=Path, required=True)
    item.add_argument("--out", type=Path)
    item = commands.add_parser("stage", help="Write public task manifests and public task files.")
    item.add_argument("--split", choices=SPLITS, required=True)
    item.add_argument("--roots-per-family", type=int, default=2)
    item.add_argument("--seed0", type=int, default=0)
    item.add_argument("--out", type=Path, required=True)
    item = commands.add_parser("export", help="Export replayed native API train traces as unapproved SFT candidates.")
    item.add_argument("--episodes", type=Path, nargs="+", required=True)
    item.add_argument("--out", type=Path, required=True)
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.command in {"probe", "goose-config", "run", "run-suite"}:
        config = ProviderConfig.load(args.config, args.profile)
    if args.command in {"probe", "goose-config"}:
        # Check the destination before a live probe can consume a request.
        if args.out.exists():
            raise FileExistsError(args.out)
        if args.command == "probe":
            result = probe_native_tools(OpenAICompatibleClient(config))
        else:
            result = goose_custom_provider(config)
        write_json(args.out, result)
    elif args.command == "run-suite":
        budget = Budget(args.tool_calls, args.edits, args.checks, args.wall_seconds)
        result = run_suite(args.suite, args.out, OpenAICompatibleClient(config),
                           max_turns=args.max_turns, budget=budget)
    elif args.command in {"run", "serve"}:
        budget = Budget(args.tool_calls, args.edits, args.checks, args.wall_seconds)
        episode = Episode(make_task(args.family, args.seed, args.split), budget=budget, out=args.out,
                          controller_kind="native_api" if args.command == "run" else "goose_mcp_unqualified")
        if args.command == "serve":
            serve(episode)
            return 0
        result = run_api(episode, OpenAICompatibleClient(config), max_turns=args.max_turns)
    elif args.command == "selfcheck":
        from .fixtures import selfcheck

        result = selfcheck(args.out, args.roots_per_family)
        write_json(args.out / "summary.json", result)
    elif args.command == "replay":
        result = replay(args.episode)
        if args.out is not None:
            write_json(args.out, result)
    elif args.command == "stage":
        result = stage(args.out, split=args.split, roots_per_family=args.roots_per_family, seed0=args.seed0)
    else:
        result = export_candidates(args.episodes, args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "selfcheck":
        return 0 if result["all_passed"] else 1
    if args.command == "probe":
        return 0 if result["status"] == "ready" else 1
    if args.command == "run":
        return 0 if result["score"]["task_success"] else 1
    if args.command == "run-suite":
        return 0 if result["successful_roots"] == result["total_roots"] and result["total_roots"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
