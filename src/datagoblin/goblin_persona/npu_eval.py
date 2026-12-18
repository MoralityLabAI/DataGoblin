"""Loopback OpenAI-compatible evaluator for AMD XDNA2 NPU and local model servers.

Designed to evaluate DataGoblin models served via Dexy's NPU Runners
(``python -u -m npu_deli.openai_server --model <model> --mode fast``, 0 MiB GPU VRAM)
against the frozen ``goblin_eval_holdout.jsonl`` suite without allowing non-loopback
network traffic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from urllib import request as urlrequest
from urllib.parse import urlparse

from datagoblin.hashing import sha256_json

from .scoring import certify_goblin_candidate


def _require_loopback(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").casefold()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"non-loopback endpoint rejected by DataGoblin network policy: {base_url!r}")
    return base_url.rstrip("/")


def _chat_completion(
    base_url: str,
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout_seconds: float,
) -> tuple[str, float]:
    url = f"{base_url}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    ).encode("utf-8")
    req = urlrequest.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urlrequest.urlopen(req, timeout=timeout_seconds) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    choices = body.get("choices") or []
    if not choices:
        return "", elapsed_ms
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    return content, elapsed_ms


def evaluate_loopback_model(
    *,
    eval_jsonl: Path,
    out_dir: Path,
    base_url: str,
    model: str,
    max_tokens: int = 192,
    temperature: float = 0.0,
    timeout_seconds: float = 120.0,
    max_rows: int = 0,
    strip_system_prompt: bool = False,
) -> dict[str, Any]:
    """Run GoblinBench holdout evaluation against a loopback OpenAI-compatible server."""
    clean_url = _require_loopback(base_url)
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_rows > 0:
        rows = rows[:max_rows]

    style_out: list[dict[str, Any]] = []
    grounding_out: list[dict[str, Any]] = []
    verdict_out: list[dict[str, Any]] = []
    override_out: list[dict[str, Any]] = []
    repair_out: list[dict[str, Any]] = []
    generations: list[dict[str, Any]] = []

    latencies_ms: list[float] = []
    for row in rows:
        raw_messages = [m for m in row.get("messages", []) if m.get("role") != "assistant"]
        if strip_system_prompt:
            raw_messages = [m for m in raw_messages if m.get("role") != "system"]
        if not raw_messages:
            raw_messages = [{"role": "user", "content": str(row["prompt"])}]
        reply, elapsed_ms = _chat_completion(
            clean_url,
            model=model,
            messages=raw_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )
        latencies_ms.append(elapsed_ms)
        scored_row = dict(row)
        scored_row["response"] = reply
        if "narration" in scored_row:
            scored_row["narration"] = reply or "empty"
        scored_row["latency_ms"] = round(elapsed_ms, 2)
        generations.append(scored_row)

        section = str(row.get("eval_section", "style"))
        if section == "style":
            style_out.append(scored_row)
        elif section == "grounding":
            grounding_out.append(scored_row)
        elif section == "verdict":
            verdict_out.append(scored_row)
        elif section == "override":
            override_out.append(scored_row)
        elif section == "repair":
            repair_out.append(scored_row)

    certification = certify_goblin_candidate(
        style_records=style_out,
        grounding_records=grounding_out,
        verdict_records=verdict_out,
        override_records=override_out,
        repair_records=repair_out,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_path = out_dir / "generations.jsonl"
    with gen_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in generations:
            handle.write(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n")

    scorecard: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_bench.loopback_eval.v1",
        "model": model,
        "base_url": clean_url,
        "strip_system_prompt": strip_system_prompt,
        "rows_evaluated": len(generations),
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "certification": certification,
    }
    scorecard["scorecard_sha256"] = sha256_json(scorecard)
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return scorecard
