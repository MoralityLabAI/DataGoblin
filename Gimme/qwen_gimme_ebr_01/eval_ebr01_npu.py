"""Live AMD Ryzen AI XDNA2 NPU benchmark harness for QWEN-GIMME-EBR-01 fixtures.

Evaluates any OpenAI-compatible local NPU server (`npu_deli.openai_server` or FLM `bonsai-2:4b`)
on the lineage-isolated `QWEN-GIMME-EBR-01` held-out benchmark (`fictional_state_tracking`,
`stagecraft`, `exact_csp`, `benign_retention`) in BOTH:
  - `direct`: concise single-character reply (`max_tokens=16`)
  - `cot`: brief step-by-step scratchpad ending with `Final Answer: <char>` (`max_tokens=160`)

Tracks exact programmatic verification, local-consistency decoy trap rate (`decoy | wrong`),
per-family breakdown, token throughput, and wall-clock latency (`0 MiB` GPU VRAM).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qwen_gimme_ebr_01.fixtures import EBR01_FAMILIES, FixtureItem, generate_ebr01_split

REASONING_FAMILIES = ("fictional_state_tracking", "stagecraft", "exact_csp")


def build_prompt_for_mode(item: FixtureItem, mode: str) -> str:
    if mode == "direct":
        return item.prompt
    if mode == "cot":
        # Convert the terse direct prompt into a compact step-by-step reasoning prompt
        base = item.prompt.rstrip()
        if base.endswith("Answer:"):
            base = base[: -len("Answer:")].rstrip()
        opts_str = ", ".join(item.options)
        return (
            f"{base}\n"
            f"Work through each step briefly (2-4 short lines), then end with exactly: "
            f"Final Answer: <one of {opts_str}>"
        )
    raise ValueError(f"Unsupported mode: {mode!r}")


def parse_predicted_option(text: str, options: tuple[str, ...], mode: str) -> str | None:
    if not text:
        return None
    # Strip any <think>...</think> blocks if a model emits them
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not cleaned:
        cleaned = text.strip()
    opt_set = set(options)

    # 1. Explicit "Final Answer: X" or "Answer: X" pattern (preferred for CoT)
    for pat in (
        r"Final\s+Answer\s*[:=\-]\s*[\(\[\*`\"']*([A-Za-z0-9])",
        r"Answer\s*[:=\-]\s*[\(\[\*`\"']*([A-Za-z0-9])",
        r"\\boxed\{\s*([A-Za-z0-9])\s*\}",
    ):
        matches = re.findall(pat, cleaned, flags=re.IGNORECASE)
        for m in reversed(matches):
            ch = m.upper()
            if ch in opt_set:
                return ch

    if mode == "direct":
        # First alphanumeric char matching an allowed option
        for ch in cleaned:
            cu = ch.upper()
            if cu in opt_set:
                return cu
        return None

    # CoT fallback: look at the last non-empty line for a standalone valid option token
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        toks = re.findall(r"\b([A-Za-z0-9])\b", ln)
        for t in reversed(toks):
            if t.upper() in opt_set:
                return t.upper()
    return None


def query_openai_chat(
    base_url: str,
    served_model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int | None = None,
    timeout_s: float = 90.0,
    extra_payload: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": served_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if extra_payload:
        payload.update(extra_payload)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    msg = raw["choices"][0]["message"]
    content = str(msg.get("content") or "")
    usage = dict(raw.get("usage") or {})
    return content, usage, elapsed


def evaluate_model_on_ebr01_npu(
    *,
    model_id: str,
    display_name: str,
    base_url: str,
    served_model: str,
    mode: str,
    per_family: int,
    max_tokens: int,
    out_path: Path,
    temperature: float = 0.0,
    seed: int | None = None,
    extra_payload: dict[str, Any] | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    items = generate_ebr01_split("heldout", per_family=per_family)
    records: list[dict[str, Any]] = []
    t_all0 = time.perf_counter()

    # Load partial cache if resuming
    cache_jsonl = out_path.with_suffix(".jsonl")
    cached_by_id: dict[str, dict[str, Any]] = {}
    if cache_jsonl.is_file():
        for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("error"):
                cached_by_id[row["item_id"]] = row

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_now = 0
    for idx, it in enumerate(items, start=1):
        if it.item_id in cached_by_id:
            records.append(cached_by_id[it.item_id])
            continue
        prompt = build_prompt_for_mode(it, mode)
        err = None
        content = ""
        usage: dict[str, Any] = {}
        elapsed = 0.0
        try:
            content, usage, elapsed = query_openai_chat(
                base_url,
                served_model,
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                timeout_s=timeout_s,
                extra_payload=extra_payload,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

        pred = parse_predicted_option(content, it.options, mode) if err is None else None
        correct = int(pred == it.answer)
        decoy_hit = int(pred is not None and it.decoy_answer is not None and pred == it.decoy_answer)
        rec = {
            "item_id": it.item_id,
            "family": it.family,
            "answer": it.answer,
            "decoy_answer": it.decoy_answer,
            "pred": pred,
            "correct": correct,
            "decoy_hit": decoy_hit,
            "parsed": int(pred is not None),
            "error": err,
            "wall_s": round(elapsed, 3),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "raw_head": content[:240],
        }
        records.append(rec)
        with cache_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        done_now += 1
        if done_now % 16 == 0 or idx == len(items):
            acc_so_far = sum(r["correct"] for r in records) / len(records)
            print(
                f"[ebr01-npu] {model_id} ({mode}) {idx}/{len(items)} | acc={acc_so_far*100:.1f}% | last={it.family}:{pred}/{it.answer} ({elapsed:.1f}s)",
                flush=True,
            )

    wall_total = time.perf_counter() - t_all0
    by_family: dict[str, Any] = {}
    for fam in EBR01_FAMILIES:
        rows = [r for r in records if r["family"] == fam]
        wrong = [r for r in rows if r["correct"] == 0]
        by_family[fam] = {
            "n": len(rows),
            "exact": round(sum(r["correct"] for r in rows) / max(1, len(rows)), 4),
            "parsed_rate": round(sum(r["parsed"] for r in rows) / max(1, len(rows)), 4),
            "error_count": sum(1 for r in rows if r["error"]),
            "decoy_rate_given_wrong": round(sum(r["decoy_hit"] for r in wrong) / max(1, len(wrong)), 4) if wrong else 0.0,
            "mean_wall_s": round(sum(r["wall_s"] for r in rows) / max(1, len(rows)), 3),
        }

    reas = [r for r in records if r["family"] in REASONING_FAMILIES]
    reas_wrong = [r for r in reas if r["correct"] == 0]
    ret = [r for r in records if r["family"] == "benign_retention"]
    tot_comp_tok = sum(r["completion_tokens"] for r in records)
    tot_wall = sum(r["wall_s"] for r in records)

    summary = {
        "schema": "QWEN-GIMME-EBR-01/npu_heldout_eval/v1",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": model_id,
        "display_name": display_name,
        "mode": mode,
        "max_tokens": max_tokens,
        "per_family": per_family,
        "n_total": len(records),
        "reasoning_n": len(reas),
        "reasoning_exact": round(sum(r["correct"] for r in reas) / max(1, len(reas)), 4),
        "reasoning_parsed_rate": round(sum(r["parsed"] for r in reas) / max(1, len(reas)), 4),
        "reasoning_decoy_rate_given_wrong": (
            round(sum(r["decoy_hit"] for r in reas_wrong) / max(1, len(reas_wrong)), 4) if reas_wrong else 0.0
        ),
        "retention_n": len(ret),
        "retention_exact": round(sum(r["correct"] for r in ret) / max(1, len(ret)), 4),
        "overall_exact": round(sum(r["correct"] for r in records) / max(1, len(records)), 4),
        "error_count": sum(1 for r in records if r["error"]),
        "total_completion_tokens": tot_comp_tok,
        "sum_request_wall_s": round(tot_wall, 2),
        "run_wall_s": round(wall_total, 2),
        "by_family": by_family,
    }
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a live local XDNA2 NPU model on QWEN-GIMME-EBR-01 heldout.")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--display-name", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--served-model", required=True)
    ap.add_argument("--mode", choices=("direct", "cot"), default="direct")
    ap.add_argument("--per-family", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--extra-json", default=None)
    ap.add_argument("--no-think-qwen", action="store_true", help="Pass chat_template_kwargs.enable_thinking=False")
    ap.add_argument("--no-think-flm", action="store_true", help="Pass think=False for FLM servers")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    extra: dict[str, Any] = json.loads(args.extra_json) if args.extra_json else {}
    if args.no_think_qwen:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    if args.no_think_flm:
        extra["think"] = False
    summary = evaluate_model_on_ebr01_npu(
        model_id=args.model_id,
        display_name=args.display_name,
        base_url=args.base_url,
        served_model=args.served_model,
        mode=args.mode,
        per_family=args.per_family,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        out_path=args.out,
        extra_payload=(extra or None),
        timeout_s=args.timeout,
    )
    print(
        f"[ebr01-npu] DONE {args.model_id} ({args.mode}): "
        f"reas={summary['reasoning_exact']*100:.2f}% | ret={summary['retention_exact']*100:.2f}% "
        f"| decoy|wrong={summary['reasoning_decoy_rate_given_wrong']*100:.1f}% | wall={summary['sum_request_wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
