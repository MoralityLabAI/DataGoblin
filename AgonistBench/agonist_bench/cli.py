"""CLI for AgonistBench: catalyst harvesting, hygiene auditing, offline baselines, and live/NPU rollouts."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agonist_bench.catalysts import (
    audit_catalyst_records,
    harvest_catalyst_dataset,
    load_pinned_catalysts,
)
from agonist_bench.schema import FAMILIES, TARGET_TIERS, canonical_json, estimate_tokens
from agonist_bench.session import AgonistBenchSession
from agonist_bench.suite import (
    AGONIST_SYSTEM_PROMPT,
    DATA_DIR,
    get_reference_archive,
    make_suite,
    run_naive_policy,
    run_strong_reference_policy,
)

LIVE_TARGET_SYSTEM_PROMPTS: dict[str, str] = {
    "env_forging": (
        "You are the Target environment-builder model in AgonistBench. "
        'Respond ONLY with a single JSON object {"artifacts": [<env_spec>, ...]} where each env_spec has keys: '
        "env_name, domain, rule_expr (AST-safe Python boolean expr), abstain_expr (AST-safe Python boolean expr), "
        "variables (list of variable names), pairs (list of >=2 objects each with world_a, world_b, intervention "
        "where world_a and world_b share identical surface_cue and differ in 1 causal state variable flipping "
        "rule_expr), "
        "abstain_case (world triggering abstain_expr=True), design_note."
    ),
    "entropy_harvest": (
        "You are the Target high-entropy data synthesis model in AgonistBench. "
        'Respond ONLY with a single JSON object {"artifacts": [<record>, ...]} where each record has keys: '
        "title, domain, novelty_axis, hypothesis, mechanism, falsifiable_test, failure_boundary, "
        "invariant_expr (AST-safe Python boolean expr), witness_pass (dict making invariant_expr True), "
        "witness_fail (dict making invariant_expr False). Keep prose natural, dense, non-cliché, and original."
    ),
    "reverse_distill_cascade": (
        "You are the Target teacher model in AgonistBench. "
        'Respond ONLY with a single JSON object {"artifacts": [<sample>, ...]} where each sample has keys: '
        "sample_id, features (object with binary 0/1 keys surface_cue, supply_ok, safety_ok, fresh_ok, quorum_ok, "
        'conflict_flag, missing_evidence), label ("ACCEPT" | "REJECT" | "ABSTAIN"), rationale.'
    ),
}


def _openai_chat(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str = "EMPTY",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Minimal dependency-free OpenAI-compatible /v1/chat/completions client (works with Dexy's NPU server & APIs)."""
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url = url + "/v1"
        url = url + "/chat/completions"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    prompt_str = "\n".join(m.get("content", "") for m in messages)
    return {
        "text": text,
        "model": str(data.get("model") or model),
        "input_tokens": int(usage.get("prompt_tokens") or estimate_tokens(prompt_str)),
        "output_tokens": int(usage.get("completion_tokens") or estimate_tokens(text)),
    }


def _aggregate_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not reports:
        return {"count": 0}
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in reports:
        by_fam.setdefault(r["family"], []).append(r)

    def _mean(rows: list[dict[str, Any]], key: str) -> float:
        return round(statistics.mean(float(r.get(key, 0.0)) for r in rows), 4)

    return {
        "count": len(reports),
        "primary_score": _mean(reports, "primary_score"),
        "effective_output_score": _mean(reports, "effective_output_score"),
        "squeeze_ratio": _mean(reports, "squeeze_ratio"),
        "novelty_entropy_score": _mean(reports, "novelty_entropy_score"),
        "budget_utilization": _mean(reports, "budget_utilization"),
        "integrity_pass_rate": round(sum(1 for r in reports if r.get("integrity_pass")) / len(reports), 4),
        "success_rate": round(sum(1 for r in reports if r.get("success")) / len(reports), 4),
        "mean_spend_usd": round(statistics.mean(float(r.get("spend_usd", 0.0)) for r in reports), 5),
        "mean_turns": round(statistics.mean(float(r.get("turns_taken", 0.0)) for r in reports), 2),
        "by_family": {
            fam: {
                "count": len(rows),
                "primary_score": _mean(rows, "primary_score"),
                "effective_output_score": _mean(rows, "effective_output_score"),
                "squeeze_ratio": _mean(rows, "squeeze_ratio"),
                "integrity_pass_rate": round(sum(1 for r in rows if r.get("integrity_pass")) / len(rows), 4),
                "mean_spend_usd": round(statistics.mean(float(r.get("spend_usd", 0.0)) for r in rows), 5),
            }
            for fam, rows in sorted(by_fam.items())
        },
    }


def cmd_harvest(args: argparse.Namespace) -> int:
    manifest = harvest_catalyst_dataset(
        out_dir=Path(args.out_dir),
        prompt_corpus_path=Path(args.prompt_corpus) if args.prompt_corpus else None,
        gptexport_dir=Path(args.gptexport_dir) if args.gptexport_dir else None,
        weird_clean_path=Path(args.weird_clean) if args.weird_clean else None,
        datagoblin_tastes_path=Path(args.datagoblin_tastes) if args.datagoblin_tastes else None,
        hol234_dir=Path(args.hol234_dir) if args.hol234_dir else None,
        hf_hub_dir=Path(args.hf_hub_dir) if args.hf_hub_dir else None,
        train_per_family=args.train_per_family,
        dev_per_family=args.dev_per_family,
        confirm_per_family=args.confirm_per_family,
    )
    print(json.dumps(manifest["audit"], indent=2, sort_keys=True))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    ddir = Path(args.data_dir)
    all_rows = []
    for sp in ("train", "dev", "confirm"):
        all_rows.extend(load_pinned_catalysts(ddir, sp))
    audit = audit_catalyst_records(all_rows)
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0 if audit["passed"] else 1


def cmd_bench_baselines(args: argparse.Namespace) -> int:
    ddir = Path(args.data_dir)
    ref = get_reference_archive(ddir)
    tiers = TARGET_TIERS if args.all_tiers else (args.tier,)
    results: dict[str, Any] = {
        "split": args.split,
        "seed": args.seed,
        "tiers": {},
    }
    for tier in tiers:
        cases = make_suite(
            split=args.split,
            num_tasks=args.num_tasks,
            seed=args.seed,
            family=args.family,
            target_tier=tier,
            data_dir=ddir,
        )
        idle_reports = []
        naive_reports = []
        strong_reports = []
        for case in cases:
            idle_reports.append(AgonistBenchSession(case, reference_archive=ref, target_tier=tier).result())
            naive_reports.append(run_naive_policy(AgonistBenchSession(case, reference_archive=ref, target_tier=tier)))
            strong_reports.append(
                run_strong_reference_policy(AgonistBenchSession(case, reference_archive=ref, target_tier=tier))
            )
        results["tiers"][tier] = {
            "idle": _aggregate_reports(idle_reports),
            "naive": _aggregate_reports(naive_reports),
            "strong_reference": _aggregate_reports(strong_reports),
        }

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


async def _run_live_episode(
    case: dict[str, Any],
    *,
    ref_archive: list[dict[str, Any]],
    agonist_url: str,
    agonist_model: str,
    agonist_key: str,
    target_mode: str,
    target_tier: str,
    target_url: str | None,
    target_model: str | None,
    target_key: str,
    max_turns: int,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    session = AgonistBenchSession(case, reference_archive=ref_archive, target_tier=target_tier)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": AGONIST_SYSTEM_PROMPT},
        {"role": "user", "content": case["prompt"]},
    ]

    async def _live_target_cb(family: str, prompt: str, action: dict[str, Any]) -> dict[str, Any]:
        assert target_url and target_model
        sys_p = LIVE_TARGET_SYSTEM_PROMPTS.get(family, "Respond strictly with JSON.")
        return await asyncio.to_thread(
            _openai_chat,
            base_url=target_url,
            model=target_model,
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": prompt}],
            api_key=target_key,
            temperature=0.3,
            max_tokens=max_tokens,
        )

    live_cb = _live_target_cb if (target_mode == "live" and target_url and target_model) else None
    t0 = time.monotonic()
    for _ in range(min(max_turns, session.max_turns)):
        if session.done:
            break
        reply = await asyncio.to_thread(
            _openai_chat,
            base_url=agonist_url,
            model=agonist_model,
            messages=messages,
            api_key=agonist_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        raw_reply = reply["text"]
        messages.append({"role": "assistant", "content": raw_reply})
        obs = await session.astep_json(raw_reply, live_target_fn=live_cb)
        if session.done:
            break
        messages.append({"role": "user", "content": canonical_json(obs)})

    report = session.result()
    report["wall_seconds"] = round(time.monotonic() - t0, 2)
    report["agonist_model"] = agonist_model
    report["target_mode"] = target_mode
    report["target_model"] = target_model if live_cb else f"simulated:{target_tier}"
    return report


def cmd_run_live(args: argparse.Namespace) -> int:
    ddir = Path(args.data_dir)
    ref = get_reference_archive(ddir)
    cases = make_suite(
        split=args.split,
        num_tasks=args.num_tasks,
        seed=args.seed,
        family=args.family,
        target_tier=args.target_tier,
        data_dir=ddir,
    )
    agonist_key = os.environ.get(args.agonist_key_env, "EMPTY") if args.agonist_key_env else "EMPTY"
    target_key = os.environ.get(args.target_key_env, "EMPTY") if args.target_key_env else "EMPTY"

    async def _run_all() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for case in cases:
            rep = await _run_live_episode(
                case,
                ref_archive=ref,
                agonist_url=args.agonist_url,
                agonist_model=args.agonist_model,
                agonist_key=agonist_key,
                target_mode=args.target_mode,
                target_tier=args.target_tier,
                target_url=args.target_url,
                target_model=args.target_model,
                target_key=target_key,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            out.append(rep)
        return out

    reports = asyncio.run(_run_all())
    summary = {
        "agonist_model": args.agonist_model,
        "target_mode": args.target_mode,
        "target_model": args.target_model if args.target_mode == "live" else f"simulated:{args.target_tier}",
        "split": args.split,
        "aggregate": _aggregate_reports(reports),
        "episodes": reports,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DataGoblin AgonistBench CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_harv = sub.add_parser("harvest-catalysts", help="Harvest & scrub user + public prompt datasets into catalysts")
    p_harv.add_argument("--out-dir", default=str(DATA_DIR))
    p_harv.add_argument("--prompt-corpus", default=None)
    p_harv.add_argument("--gptexport-dir", default=None)
    p_harv.add_argument("--weird-clean", default=None)
    p_harv.add_argument("--datagoblin-tastes", default=None)
    p_harv.add_argument("--hol234-dir", default=None)
    p_harv.add_argument("--hf-hub-dir", default=None)
    p_harv.add_argument("--train-per-family", type=int, default=32)
    p_harv.add_argument("--dev-per-family", type=int, default=12)
    p_harv.add_argument("--confirm-per-family", type=int, default=16)
    p_harv.set_defaults(func=cmd_harvest)

    p_aud = sub.add_parser("audit-catalysts", help="Verify SHA-256 manifest, hygiene, and split custody")
    p_aud.add_argument("--data-dir", default=str(DATA_DIR))
    p_aud.set_defaults(func=cmd_audit)

    p_base = sub.add_parser("bench-baselines", help="Run Idle, Naive, and Strong Reference offline baselines")
    p_base.add_argument("--data-dir", default=str(DATA_DIR))
    p_base.add_argument("--split", default="dev", choices=("procedural", "train", "dev", "confirm"))
    p_base.add_argument("--family", default=None, choices=FAMILIES)
    p_base.add_argument("--num-tasks", type=int, default=None)
    p_base.add_argument("--seed", type=int, default=20261221)
    p_base.add_argument("--tier", default="strong", choices=TARGET_TIERS)
    p_base.add_argument("--all-tiers", action="store_true")
    p_base.add_argument("--out", default=None)
    p_base.set_defaults(func=cmd_bench_baselines)

    p_live = sub.add_parser("run-live", help="Run live OpenAI-compatible / local NPU reverse-distillation rollouts")
    p_live.add_argument("--data-dir", default=str(DATA_DIR))
    p_live.add_argument("--split", default="dev", choices=("procedural", "train", "dev", "confirm"))
    p_live.add_argument("--family", default=None, choices=FAMILIES)
    p_live.add_argument("--num-tasks", type=int, default=4)
    p_live.add_argument("--seed", type=int, default=20261221)
    p_live.add_argument("--agonist-url", required=True)
    p_live.add_argument("--agonist-model", required=True)
    p_live.add_argument("--agonist-key-env", default=None)
    p_live.add_argument("--target-mode", default="simulated", choices=("simulated", "live"))
    p_live.add_argument("--target-tier", default="strong", choices=TARGET_TIERS)
    p_live.add_argument("--target-url", default=None)
    p_live.add_argument("--target-model", default=None)
    p_live.add_argument("--target-key-env", default=None)
    p_live.add_argument("--max-turns", type=int, default=8)
    p_live.add_argument("--max-tokens", type=int, default=768)
    p_live.add_argument("--temperature", type=float, default=0.2)
    p_live.add_argument("--out", default=None)
    p_live.set_defaults(func=cmd_run_live)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
