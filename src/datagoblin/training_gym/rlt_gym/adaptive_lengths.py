"""Collect tokenizer-matched controls for retry information content."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import Request

from .adaptive_audit import _request_hash, audit
from .adaptive_repair import Endpoint, fork_messages, messages, outcome, paired_contrast, parse, write_json
from .corpus import records
from .tasks import load_suite

MATCHES = {
    "code_vs_request_matched": ("code", "request"),
    "prior_vs_request_matched": ("prior", "request"),
    "feedback_vs_request_matched": ("feedback", "request"),
    "feedback_vs_code_matched": ("feedback", "code"),
    "feedback_vs_prior_matched": ("feedback", "prior"),
}


def token_counter(endpoint):
    root = endpoint.url.removesuffix("/v1/chat/completions")
    if root == endpoint.url:
        raise ValueError("the length controls require a llama.cpp /v1 endpoint")

    def send(route, payload):
        req = Request(root + route, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with endpoint.opener.open(req, timeout=endpoint.timeout) as reply:
            data = reply.read(1_048_577)
        if len(data) > 1_048_576:
            raise ValueError("tokenizer response exceeds bound")
        return json.loads(data)

    def count(prompt):
        rendered = send("/apply-template", {"messages": prompt})["prompt"]
        return len(send("/tokenize", {"content": rendered, "add_special": True, "parse_special": True})["tokens"])

    return count


def padded(prompt, count, target):
    """Match realized input tokens with periods that contain no task or verifier information."""
    result = [dict(message) for message in prompt]
    original = result[-1]["content"]
    start = count(result)
    padding = target - start
    if not 0 <= padding <= 1024:
        raise ValueError("requested token match is outside the padding budget")
    # Most tokenizers encode each space-period as one token, with small boundary effects.
    for length in range(max(0, padding - 4), padding + 5):
        result[-1]["content"] = original + " ." * length
        if count(result) == target:
            return result
    raise ValueError("could not match the rendered input token count exactly")


def collect(suite, capture, out, endpoint, *, split):
    verification = audit(suite, capture, split=split)
    if not verification["splits"][split]["complete"]:
        raise ValueError("length controls require a complete source split")
    _, task_rows = load_suite(suite)
    tasks = {task["lineage_id"]: task for task in task_rows}
    contract = json.loads((capture / "contract.json").read_text(encoding="utf-8"))
    if endpoint.model != contract["model"]:
        raise ValueError("source capture and length-control endpoint model disagree")
    demos = {tasks[root]["family"]: tasks[root] for root in contract["demo_roots"]}
    seed = contract["seed"]
    count = token_counter(endpoint)
    out.mkdir(parents=True, exist_ok=False)
    pairs = []
    with (out / "controls.jsonl").open("x", encoding="utf-8") as stream:
        for row in records(capture / f"{split}.jsonl"):
            example = row["example"]
            if example["passed"]:
                continue
            task = tasks[row["root"]]
            base = messages(task, demos[task["family"]])
            prompts = {arm: fork_messages(base, arm, example["raw"], example["receipt"]["code"], task["prompt"])
                       for arm in ("request", "code", "prior", "feedback")}
            row["forks"] = dict(row["forks"])
            for name, (information, control) in MATCHES.items():
                target = row["forks"][information]["tokens"][0]
                if count(prompts[information]) != target:
                    raise ValueError("tokenizer no longer reproduces logged input tokens")
                matched = padded(prompts[control], count, target)
                raw, tokens, elapsed = endpoint(matched, 0.7, seed)
                if tokens[0] != target:
                    raise ValueError("model reported different input token usage for the matched control")
                answer = outcome(task, parse(raw), tokens, elapsed, raw, 1)
                answer["request_digest"] = _request_hash(matched, 0.7, seed)
                row["forks"][name] = answer
                stream.write(json.dumps({"root": row["root"], "matched_to": information, "control": name,
                                         "outcome": answer}, allow_nan=False) + "\n")
                stream.flush()
            pairs.append(row)
    write_json(out / "paired.json", {
        "source_contract_sha256": verification["capture_contract_sha256"], "split": split,
        "contrasts": [paired_contrast(pairs, arm, name) for name, (arm, _) in MATCHES.items()],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=("train", "calibration", "ordinary_test", "ood_test"))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    collect(args.suite, args.capture, args.out, Endpoint(args.base_url, args.model, 120), split=args.split)


if __name__ == "__main__":
    main()
