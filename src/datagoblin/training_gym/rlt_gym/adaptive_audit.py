"""Replay the capture receipts without invoking a model or fitting on confirmation roots."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from datagoblin.hashing import sha256_file
from datagoblin.serialization import canonical_json

from .adaptive_corpus import reverify
from .adaptive_repair import (
    CAPTURE_SPLITS,
    MAX_TOKENS,
    MODEL_ARMS,
    fork_messages,
    grade,
    messages,
    parse,
    schema,
    write_json,
)
from .tasks import load_suite, reference_answer


def _visible_lines(path):
    """Take one snapshot, omitting only a concurrent writer's final partial line."""
    if not path.exists():
        return []
    data = path.read_bytes()
    return [json.loads(line) for line in data.split(b"\n")[:-1] if line]


def _request_hash(prompt, temperature, seed):
    payload = json.dumps([prompt, temperature, seed, MAX_TOKENS], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def audit_split(capture, split, tasks, demos, seed):
    expected = {t["lineage_id"]: t for t in tasks if t["split"] == split and t["lineage_id"] not in demos}
    demos_by_family = {t["family"]: t for t in demos.values()}
    rows = _visible_lines(capture / f"{split}.jsonl")
    events = _visible_lines(capture / f"{split}_attempts.jsonl")
    # The writer flushes all model events before writing a completed root row.
    by_root = defaultdict(dict)
    input_tokens = output_tokens = exact = normalized = verifier_calls = 0
    seconds = 0.0
    for event in events:
        task = expected[event["root"]]
        arms = by_root[event["root"]]
        arm, outcome = event["arm"], event["outcome"]
        if arm in arms:
            raise ValueError("capture repeats an endpoint attempt")
        if arm == "direct":
            if arms:
                raise ValueError("direct reply must be first")
            prompt, temperature, decoder_seed = messages(task), 0, 17
        else:
            prompt = messages(task, demos_by_family[task["family"]])
            if arm == "example":
                if tuple(arms) != ("direct",):
                    raise ValueError("demonstrated reply must follow direct")
                temperature, decoder_seed = 0, 17
            else:
                first = arms["example"]
                expected_arm = MODEL_ARMS[len(arms) - 2]
                if arm != expected_arm or first["passed"]:
                    raise ValueError("retry does not match the paired failure protocol")
                prompt = fork_messages(prompt, arm, first["raw"], first["receipt"]["code"], task["prompt"])
                temperature, decoder_seed = 0.7, seed
        if outcome["request_digest"] != _request_hash(prompt, temperature, decoder_seed):
            raise ValueError("captured reply is bound to a different prompt")
        answer = outcome["answer"]
        if canonical_json(parse(outcome["raw"])) != canonical_json(answer):
            raise ValueError("captured raw reply and decoded answer disagree")
        raw_check = grade(task, answer)
        schema_check = grade(task, schema(task, answer))
        if (raw_check != outcome["receipt"] or schema_check != outcome["normalized_receipt"]
                or raw_check["passed"] is not outcome["passed"]
                or schema_check["passed"] is not outcome["normalized_pass"]):
            raise ValueError("capture verdict failed independent replay")
        arms[arm] = outcome
        exact += raw_check["passed"]
        normalized += schema_check["passed"]
        in_count, out_count = outcome["tokens"]
        input_tokens += in_count
        output_tokens += out_count
        seconds += outcome["seconds"]
        verifier_calls += outcome["verifier_calls"]

    seen = set()
    by_error = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        root = row["root"]
        if root in seen or row["seed"] != seed:
            raise ValueError("unexpected completed root")
        seen.add(root)
        reverify(expected[root], row)
        example = row["example"]
        model_outcomes = {"direct": row["direct"], "example": example,
                          **{name: row["forks"][name] for name in MODEL_ARMS if name in row["forks"]}}
        if model_outcomes != by_root[root]:
            raise ValueError("root row and endpoint attempt log disagree")
        if not example["passed"]:
            for arm, outcome in row["forks"].items():
                bucket = by_error[example["receipt"]["code"]][arm]
                bucket["roots"] += 1
                bucket["exact_recovery"] += outcome["passed"]
                bucket["normalized_recovery"] += outcome["normalized_pass"]
                bucket["semantic_recovery"] += not example["normalized_pass"] and outcome["normalized_pass"]
    return {
        "complete": seen == expected.keys(), "expected_roots": len(expected), "complete_roots": len(seen),
        "attempted_roots": len(by_root), "endpoint_calls": len(events), "raw_verified_replies": exact,
        "normalized_verified_replies": normalized, "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
        "endpoint_seconds": seconds, "reported_verifier_calls": verifier_calls, "on_failure_by_error": by_error,
    }


def audit(suite, capture, *, split=None):
    manifest, tasks = load_suite(suite)
    contract_path = capture / "contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract["suite"] != manifest["manifest_digest"]:
        raise ValueError("capture and suite disagree")
    demos = {t["lineage_id"]: t for t in tasks if t["lineage_id"] in contract["demo_roots"]}
    families = {t["family"] for t in tasks}
    if len(demos) != len(families) or {t["family"] for t in demos.values()} != families:
        raise ValueError("missing demonstration families")
    if any(t["split"] != "train" or not grade(t, reference_answer(t))["passed"] for t in demos.values()):
        raise ValueError("demonstration fails training custody or verification")
    splits = (split,) if split else CAPTURE_SPLITS
    return {
        "schema": "dg-rlt02.capture_audit.v1", "suite": contract["suite"], "model": contract["model"],
        "capture_contract_sha256": sha256_file(contract_path),
        "splits": {name: audit_split(capture, name, tasks, demos, contract["seed"]) for name in splits},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--split", choices=CAPTURE_SPLITS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.split is None and not (args.capture / "completed.json").is_file():
        parser.error("a cross-split audit requires a completed capture; select one split for a progress snapshot")
    write_json(args.out, audit(args.suite, args.capture, split=args.split))


if __name__ == "__main__":
    main()
