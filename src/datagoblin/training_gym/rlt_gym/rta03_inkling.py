"""Bounded local Inkling capture using train-only packets and exact replay."""
from __future__ import annotations

import argparse
import gzip
import json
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


def capture(dataset: Path, out: Path, base_url: str, model_label: str, *,
            requests: int = 8, max_tokens: int = 256, wall: float = 100, dry_run: bool = False) -> dict:
    endpoint = _endpoint(base_url)
    if not 1 <= requests <= 128 or not 1 <= max_tokens <= 1024 or not 0 < wall <= 900:
        raise ValueError("require finite local rollout caps")
    result = {"schema_version": "rta03.inkling_capture.v1", "endpoint": endpoint, "model": model_label,
              "source_sha256": sha256_file(dataset), "max_requests": requests, "max_tokens": max_tokens,
              "max_wall_seconds": wall, "network_calls": 0, "dry_run": dry_run}
    if dry_run:
        return result
    out.mkdir(parents=True, exist_ok=False)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    counts: Counter = Counter()
    start = monotonic()
    with gzip.open(dataset, "rt") as source, (out / "rollouts.jsonl").open("x", encoding="utf-8") as stream:
        for line in islice(source, requests):
            remaining = wall - (monotonic() - start)
            if remaining <= 0:
                break
            row = json.loads(line)
            packet = json.loads(row["messages"][0]["content"])
            if row["split"] != "train" or sha256_json(packet) != row["state_id"]:
                raise ValueError("teacher queue must contain hash-bound train packets")
            request_id = sha256_json({"state": row["state_id"], "model": model_label})
            prompt = {"state": packet, "instructions": "Return candidate as JSON with action, factor_valid and "
                      "certified_stop. Both certificate flags are booleans. Give optional brief public_steps."}
            payload = {"model": model_label, "messages": [{"role": "user", "content": json.dumps(prompt)}],
                       "temperature": 0, "max_tokens": max_tokens}
            http = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                          headers={"Content-Type": "application/json"}, method="POST")
            receipt = {"request_id": request_id, "state_id": row["state_id"], "split": "train"}
            result["network_calls"] += 1
            began = monotonic()
            try:
                with opener.open(http, timeout=min(30., remaining)) as response:
                    data = response.read(MAX_RESPONSE_BYTES + 1)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("oversized response")
                reply = json.loads(data)
                parsed, candidate, steps = _decode_candidate(reply["choices"][0]["message"]["content"])
                receipt["usage"] = usage_counts(reply.get("usage", {}))
                if reply.get("model") != model_label or not parsed or not isinstance(candidate, dict):
                    raise ValueError("model identity or answer shape mismatch")
                model, state = unpack_public(packet)
                scores, verifier = verified_actions(model, state)
                action = candidate.get("action")
                passed = (
                    isinstance(action, str) and action in scores and scores[action] == max(scores.values())
                    and candidate.get("factor_valid") is factor_valid(model, state)
                    and candidate.get("certified_stop") is certified_stop(model, state)
                )
                receipt.update(candidate=candidate, public_steps=steps, status="passed" if passed else "failed",
                               verification={**verifier, "passed": passed, "teacher_steps_are_claims": True})
            except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError) as exc:
                receipt.update(status="unavailable_or_malformed", error=type(exc).__name__)
            receipt["wall_seconds"] = monotonic() - began
            counts[receipt["status"]] += 1
            emit(stream, receipt)
    result["counts"] = dict(counts)
    result["rollout_sha256"] = sha256_file(out / "rollouts.jsonl")
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-wall-seconds", type=float, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    receipt = capture(args.dataset, args.out, args.base_url, args.model, requests=args.max_requests,
                      max_tokens=args.max_tokens, wall=args.max_wall_seconds, dry_run=args.dry_run)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
