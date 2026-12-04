"""Bounded Inkling capture using train-only packets and exact replay."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import urllib.request
from collections import Counter
from itertools import islice
from pathlib import Path
from time import monotonic

from datagoblin.hashing import sha256_file, sha256_json

from .inkling import MAX_RESPONSE_BYTES, MODEL, _decode_candidate, _endpoint
from .inkling import _NoRedirect as NoRedirect
from .inkling import _usage as usage_counts
from .rta03 import certified_stop, factor_valid
from .rta03_export import emit
from .rta03_verify import unpack_public, verified_actions

TINKER_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
TINKER_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
LOCAL_BASE = "http://127.0.0.1:8000/v1"
TASK = (
    "Return a JSON object with candidate containing action, factor_valid and certified_stop. "
    "Each row is [claim, first-round likelihood numerators, later-round likelihood numerators, belief weight]. "
    "Likelihoods for outcome 1 use the shared denominator. Conditional draws are independent given a row. "
    "Past purchases switch to later likelihoods and cannot repeat. Respect each experiment's prerequisite "
    "and remaining budget. Terminal actions are claim_0, claim_1, and abstain. A correct claim earns reward, "
    "a wrong claim costs penalty, abstention is zero, and each experiment costs 6 times its cost in payoff units. "
    "Choose an optimal first action with contingent continuation. factor_valid means the same claim fixes "
    "every remaining likelihood in each applicable round. certified_stop means granting complete remaining "
    "likelihood signatures for free and deducting the cheapest eligible acquisition cannot improve stopping. "
    "Both flags are booleans. Give JSON only."
)


def tinker_request(payload: dict, key: str, timeout: float) -> tuple[int, bytes]:
    # The documented transport passes the credential over stdin, outside argv and logs.
    result = subprocess.run(
        ["curl", "--disable", "--silent", "--show-error", "--proto", "=https", "--max-time", str(timeout),
         "--max-filesize", str(MAX_RESPONSE_BYTES + 1), "--write-out", "\n%{http_code}", "--header",
         "Content-Type: application/json", "--data-binary", json.dumps(payload), "--config", "-",
         TINKER_BASE + "/chat/completions"],
        input=("header = " + json.dumps("Authorization: Bearer " + key) + "\n").encode(),
        capture_output=True, timeout=timeout + 1, check=False,
    )
    data, separator, status = result.stdout.rpartition(b"\n")
    if result.returncode == 28:
        raise TimeoutError("Tinker response exceeded the request time cap")
    if result.returncode or not separator or not status.isdigit():
        raise OSError("Tinker transport failed")
    return int(status), data


def capture(dataset: Path, out: Path, base_url: str, model_label: str, *,
            requests: int = 8, max_tokens: int = 256, wall: float = 100, dry_run: bool = False,
            provider: str = "local", root_only: bool = False, reasoning_effort: str | None = None) -> dict:
    if provider == "tinker":
        if base_url != TINKER_BASE or model_label != TINKER_MODEL:
            raise ValueError("the authenticated capture uses the documented free Inkling 2 Mini endpoint")
        endpoint = TINKER_BASE + "/chat/completions"
    elif provider == "local":
        endpoint = _endpoint(base_url)
    else:
        raise ValueError("unknown Inkling provider")
    if reasoning_effort is not None and (
        provider != "tinker" or reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}
    ):
        raise ValueError("reasoning effort requires a documented Tinker preset")
    token_cap = 4096 if provider == "tinker" else 1024
    if not 1 <= requests <= 128 or not 1 <= max_tokens <= token_cap or not 0 < wall <= 900:
        raise ValueError("require finite rollout caps")
    result = {"schema_version": "rta03.inkling_capture.v1", "endpoint": endpoint, "model": model_label,
              "source_sha256": sha256_file(dataset), "max_requests": requests, "max_tokens": max_tokens,
              "max_wall_seconds": wall, "network_calls": 0, "dry_run": dry_run,
              "provider": provider, "root_only": root_only, "reasoning_effort": reasoning_effort}
    if dry_run:
        return result
    key = os.getenv("TINKER_API_KEY", "") if provider == "tinker" else ""
    if provider == "tinker" and not key:
        raise ValueError("TINKER_API_KEY is required")
    out.mkdir(parents=True, exist_ok=False)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    counts: Counter = Counter()
    tokens: Counter = Counter()
    checks: Counter = Counter()
    start = monotonic()
    rollout = out / "rollouts.jsonl"
    with gzip.open(dataset, "rt") as source, rollout.open("x", encoding="utf-8", buffering=1) as stream:
        rows = (json.loads(line) for line in source)
        packets = ((row, json.loads(row["messages"][0]["content"])) for row in rows)
        eligible = ((row, packet) for row, packet in packets if not root_only or not packet["history"])
        for row, packet in islice(eligible, requests):
            remaining = wall - (monotonic() - start)
            if remaining <= 0:
                break
            if row["split"] != "train" or sha256_json(packet) != row["state_id"]:
                raise ValueError("teacher queue must contain hash-bound train packets")
            request_id = sha256_json({"state": row["state_id"], "model": model_label})
            prompt = {"state": packet, "instructions": TASK}
            max_token_field = "max_completion_tokens" if provider == "tinker" else "max_tokens"
            payload = {"model": model_label, "messages": [{"role": "user", "content": json.dumps(prompt)}],
                       "temperature": 0, max_token_field: max_tokens}
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort
            receipt = {"request_id": request_id, "state_id": row["state_id"], "split": "train"}
            result["network_calls"] += 1
            began = monotonic()
            try:
                if provider == "tinker":
                    code, data = tinker_request(payload, key, min(45., remaining))
                    receipt["http_status"] = code
                    if code != 200:
                        raise OSError("Tinker HTTP request failed")
                else:
                    http = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                                  headers={"Content-Type": "application/json"}, method="POST")
                    with opener.open(http, timeout=min(30., remaining)) as response:
                        data = response.read(MAX_RESPONSE_BYTES + 1)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("oversized response")
                reply = json.loads(data)
                usage = reply.get("usage") or {}
                receipt["usage"] = usage_counts({
                    "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
                    "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
                })
                tokens.update({name: count for name, count in receipt["usage"].items() if count is not None})
                choice = reply["choices"][0]
                receipt["finish_reason"] = choice.get("finish_reason")
                parsed, candidate, steps = _decode_candidate(choice["message"]["content"] or "")
                if reply.get("model") != model_label or not parsed or not isinstance(candidate, dict):
                    raise ValueError("model identity or answer shape mismatch")
                model, state = unpack_public(packet)
                scores, verifier = verified_actions(model, state)
                action = candidate.get("action")
                criterion = {
                    "optimal_action": isinstance(action, str) and action in scores
                    and scores[action] == max(scores.values()),
                    "factor_valid": candidate.get("factor_valid") is factor_valid(model, state),
                    "certified_stop": candidate.get("certified_stop") is certified_stop(model, state),
                }
                checks.update({name: int(ok) for name, ok in criterion.items()})
                passed = all(criterion.values())
                receipt.update(candidate=candidate, public_steps=steps, status="passed" if passed else "failed",
                               verification={**verifier, "passed": passed, "teacher_steps_are_claims": True,
                                             "criteria": criterion})
            except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError,
                    subprocess.TimeoutExpired) as exc:
                status = "truncated" if receipt.get("finish_reason") == "length" else "unavailable_or_malformed"
                receipt.update(status=status, error=type(exc).__name__)
            receipt["wall_seconds"] = monotonic() - began
            counts[receipt["status"]] += 1
            emit(stream, receipt)
            if receipt.get("http_status") in (401, 402, 403, 429):
                break
    result["counts"] = dict(counts)
    result["token_usage"] = dict(tokens)
    result["verified_criteria"] = dict(checks)
    result["wall_seconds"] = monotonic() - start
    result["rollout_sha256"] = sha256_file(rollout)
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("local", "tinker"), default="local")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--root-only", action="store_true")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--max-requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-wall-seconds", type=float, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base_url, model_label = (TINKER_BASE, TINKER_MODEL) if args.provider == "tinker" else (LOCAL_BASE, MODEL)
    receipt = capture(args.dataset, args.out, args.base_url or base_url, args.model or model_label,
                      requests=args.max_requests, max_tokens=args.max_tokens, wall=args.max_wall_seconds,
                      dry_run=args.dry_run, provider=args.provider, root_only=args.root_only,
                      reasoning_effort=args.reasoning_effort)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
