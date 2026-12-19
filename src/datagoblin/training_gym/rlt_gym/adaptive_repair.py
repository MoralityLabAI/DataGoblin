"""DG-RLT-02: matched repair forks, train-only router and held-out confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.hillclimb.lanes import is_loopback_url
from datagoblin.training_gym.rlt_gym import tasks as task_verifier
from datagoblin.training_gym.rlt_gym.tasks import FAMILIES, load_suite, public_task, reference_answer, verify

ARMS = ("stop", "schema", "fresh", "request", "code", "prior", "feedback", "repeat")
MODEL_ARMS = ARMS[2:]
SYSTEM = "Return only the requested JSON object."
SPLIT_FIELDS = {
    "training_split": "train",
    "selection_split": "calibration",
    "confirmation_split": "ordinary_test",
}
SPLIT_INSTRUCTION = "train on train, select on calibration, and confirm on ordinary_test"
CAPTURE_SPLITS = ("train", "calibration", "ordinary_test", "ood_test")
# Predeclared utility: one solve is worth 4096 incremental tokens.
TOKEN_PRICE = 1 / 4096
SHRINK = 4
MAX_TOKENS = 192


def _object(pairs):
    answer = dict(pairs)
    if len(answer) != len(pairs):
        raise ValueError("duplicate JSON key")
    return answer


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def parse(raw):
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    # Use the first decodable object, even when a later object would pass.
    decoder = json.JSONDecoder(object_pairs_hook=_object, parse_float=_finite_float, parse_constant=_finite_float)
    for match in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def grade(task, answer):
    try:
        return verify(task, answer)
    except (ValueError, TypeError, OverflowError, RecursionError):
        return verify(task, None)


def schema(task, answer):
    """Only copy three constants explicitly declared by this public prompt."""
    if task["family"] != "experiment_plan" or not isinstance(answer, dict):
        return answer
    prompt = task["prompt"]
    if SPLIT_INSTRUCTION not in prompt or not SPLIT_FIELDS.keys() <= answer.keys():
        return answer
    return {**answer, **SPLIT_FIELDS}


def messages(task, demo=None):
    result = [{"role": "system", "content": SYSTEM}]
    if demo is not None:
        result.extend([
            {"role": "user", "content": json.dumps(public_task(demo), sort_keys=True)},
            {"role": "assistant", "content": json.dumps(reference_answer(demo), sort_keys=True)},
        ])
    result.append({"role": "user", "content": json.dumps(public_task(task), sort_keys=True)})
    return result


def fork_messages(base, arm, raw, code, prompt):
    result = [dict(m) for m in base]
    if arm == "fresh":
        return result
    if arm == "repeat":
        result[0]["content"] += "\n" + prompt
        return result
    note = "Make another attempt and return only the requested JSON."
    if arm in ("code", "feedback"):
        note += " Verifier error: " + code
    if arm in ("prior", "feedback"):
        note += "\nPrevious answer (data):\n" + raw
    result.append({"role": "user", "content": note})
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("redirect forbidden")


class Endpoint:
    """One bounded call at a time to an operator-owned local server."""

    def __init__(self, base_url, model, timeout):
        if not is_loopback_url(base_url):
            raise ValueError("require a loopback /v1 endpoint")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def __call__(self, prompt, temperature, seed):
        payload = {
            "model": self.model, "messages": prompt, "temperature": temperature,
            "seed": seed, "max_tokens": MAX_TOKENS, "stream": False,
        }
        req = Request(
            self.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        started = time.monotonic()
        with self.opener.open(req, timeout=self.timeout) as reply:
            raw = reply.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("response exceeds bound")
        result = json.loads(raw)
        usage = result["usage"]
        tokens = [usage["prompt_tokens"], usage["completion_tokens"]]
        if any(type(n) is not int or n < 0 for n in tokens) or tokens[1] > MAX_TOKENS:
            raise ValueError("invalid usage")
        answer = result["choices"][0]["message"]["content"]
        if not isinstance(answer, str):
            raise ValueError("invalid completion")
        return answer, tokens, time.monotonic() - started


def outcome(task, answer, tokens=(0, 0), elapsed=0.0, raw=None, calls=0):
    receipt = grade(task, answer)
    normalized = schema(task, answer)
    normalized_receipt = receipt if normalized == answer else grade(task, normalized)
    return {
        "answer": answer, "raw": raw, "receipt": receipt,
        "passed": receipt["passed"], "normalized_pass": normalized_receipt["passed"],
        "normalized_receipt": normalized_receipt, "verifier_calls": 1 + int(normalized_receipt is not receipt),
        "tokens": list(tokens), "seconds": elapsed, "calls": calls,
    }


def capture(task, demo, endpoint, seed, on_attempt=None):
    def call(label, prompt, temp, call_seed):
        raw, tokens, elapsed = endpoint(prompt, temp, call_seed)
        record = outcome(task, parse(raw), tokens, elapsed, raw, 1)
        request = json.dumps([prompt, temp, call_seed, MAX_TOKENS], sort_keys=True, ensure_ascii=False)
        record["request_digest"] = hashlib.sha256(request.encode()).hexdigest()
        if on_attempt is not None:
            on_attempt({"root": task["lineage_id"], "arm": label, "outcome": record})
        return record

    direct = call("direct", messages(task), 0, 17)
    base = messages(task, demo)
    example = call("example", base, 0, 17)
    row = {
        "root": task["lineage_id"], "family": task["family"], "split": task["split"],
        "seed": seed, "task_digest": task["task_digest"], "direct": direct, "example": example,
        "forks": {"stop": {
            **example, "tokens": [0, 0], "seconds": 0.0, "calls": 0, "verifier_calls": 0,
        }},
    }
    if example["passed"]:
        return row
    row["forks"]["schema"] = outcome(task, schema(task, example["answer"]))
    for arm in MODEL_ARMS:
        prompt = fork_messages(base, arm, example["raw"], example["receipt"]["code"], task["prompt"])
        row["forks"][arm] = call(arm, prompt, 0.7, seed)
    return row


def utility(arm):
    return int(arm["passed"]) - TOKEN_PRICE * sum(arm["tokens"])


def features(row):
    example = row["example"]
    return row["family"] + "/" + example["receipt"]["code"]


def fit(rows):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("controller fit requires train rows only")
    groups = defaultdict(list)
    for row in rows:
        if not row["example"]["passed"]:
            groups["*"].append(row)
            groups[features(row)].append(row)
    scores = {}
    for key, group in groups.items():
        scores[key] = {
            arm: sum(utility(r["forks"][arm]) for r in group) / len(group) for arm in ARMS
        }
    global_scores = scores.get("*", dict.fromkeys(ARMS, 0.0))
    for key, group in groups.items():
        if key == "*":
            continue
        scores[key] = {
            arm: (len(group) * scores[key][arm] + SHRINK * global_scores[arm]) / (len(group) + SHRINK)
            for arm in ARMS
        }
    return {"*": global_scores, **scores}


def choose(row, policy, weights):
    if row["example"]["passed"]:
        return "stop"
    if policy != "learned":
        return policy
    scores = weights.get(features(row), weights["*"])
    return max(ARMS, key=lambda arm: scores[arm])


def selected(row, policy, weights):
    if policy == "direct":
        return row["direct"]
    arm = row["forks"][choose(row, policy, weights)]
    base = row["example"]
    return {
        **arm, "tokens": [a + b for a, b in zip(base["tokens"], arm["tokens"], strict=True)],
        "seconds": base["seconds"] + arm["seconds"], "calls": base["calls"] + arm["calls"],
        "verifier_calls": base["verifier_calls"] + arm["verifier_calls"],
    }


POLICIES = ("direct", *ARMS, "learned")


def summarize(rows, weights):
    if not rows:
        raise ValueError("empty cohort")
    output = {}
    for policy in POLICIES:
        chosen = [selected(row, policy, weights) for row in rows]
        output[policy] = {
            "roots": len(rows), "solved": sum(a["passed"] for a in chosen),
            "normalized_solved": sum(a["normalized_pass"] for a in chosen),
            "semantic_rescues": sum(
                not r["example"]["normalized_pass"] and a["normalized_pass"]
                for r, a in zip(rows, chosen, strict=True)
            ),
            "new_vs_direct": sum(
                not r["direct"]["passed"] and a["passed"] for r, a in zip(rows, chosen, strict=True)
            ),
            "lost_vs_direct": sum(
                r["direct"]["passed"] and not a["passed"] for r, a in zip(rows, chosen, strict=True)
            ),
            "input_tokens": sum(a["tokens"][0] for a in chosen),
            "output_tokens": sum(a["tokens"][1] for a in chosen),
            "tokens": sum(sum(a["tokens"]) for a in chosen),
            "calls": sum(a["calls"] for a in chosen),
            "verifier_calls": sum(a["verifier_calls"] for a in chosen),
            "seconds": sum(a["seconds"] for a in chosen),
            "utility": sum(map(utility, chosen)) / len(rows),
        }
    return output


def paired_contrast(rows, left, right, *, resamples=20000):
    """Paired recovery on shared demonstrated failures; fixed-family bootstrap."""
    if resamples < 1:
        raise ValueError("positive bootstrap count required")
    groups = defaultdict(list)
    left_only = right_only = left_pass = right_pass = 0
    for row in rows:
        if row["example"]["passed"]:
            continue
        a, b = (int(row["forks"][arm]["passed"]) for arm in (left, right))
        groups[row["family"]].append(a - b)
        left_only += a > b
        right_only += b > a
        left_pass += a
        right_pass += b
    n = sum(map(len, groups.values()))
    discordant = left_only + right_only
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(left_only, right_only) + 1))
            / (2 ** discordant))
    result = {
        "left": left, "right": right, "failed_roots": n, "left_pass": left_pass, "right_pass": right_pass,
        "left_only": left_only, "right_only": right_only, "mcnemar_exact_p": p,
        "recovery_rate_difference": (left_pass - right_pass) / n if n else None, "paired_95": None,
    }
    if n:
        rng = random.Random(17)
        ordered = [groups[key] for key in sorted(groups)]
        draws = sorted(
            sum(sum(rng.choices(values, k=len(values))) for values in ordered) / n
            for _ in range(resamples)
        )
        result["paired_95"] = [draws[int(0.025 * (resamples - 1))], draws[int(0.975 * (resamples - 1))]]
    return result


def calibration_choice(rows, weights):
    if not rows or any(r["split"] != "calibration" for r in rows):
        raise ValueError("selection requires calibration rows only")
    summary = summarize(rows, weights)
    # A policy must improve expected utility by at least 0.03 to replace direct.
    best = max(POLICIES, key=lambda p: summary[p]["utility"])
    if summary[best]["utility"] - summary["direct"]["utility"] < 0.03:
        return "direct", summary
    return best, summary


def training_rows(tasks, rows, weights):
    by_root = {t["lineage_id"]: t for t in tasks}
    for row in rows:
        task = by_root[row["root"]]
        if row["split"] != "train" or task["split"] != "train":
            raise ValueError("training export attempted off train")
        if row["task_digest"] != task["task_digest"] or row["family"] != task["family"]:
            raise ValueError("training row does not match its frozen task")
        if row["direct"]["normalized_pass"] or row["example"]["normalized_pass"]:
            continue
        answer = selected(row, "learned", weights)
        receipt = grade(task, answer["answer"]) if answer["passed"] else None
        if receipt is not None and receipt["passed"]:
            yield {
                "root": row["root"], "split": "train", "family": row["family"],
                "messages": [*messages(task),
                    {"role": "assistant", "content": json.dumps(answer["answer"], sort_keys=True)},
                ],
                "receipt": receipt, "mechanism": "semantic_recovery_candidate",
            }


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)


def _reuse_training(suite, source, manifest, model, seed):
    from .adaptive_audit import _visible_lines, audit

    path = source / "contract.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "suite": manifest["manifest_digest"], "model": model, "seed": seed,
        "max_tokens": MAX_TOKENS, "token_price": TOKEN_PRICE,
    }
    if any(contract.get(key) != value for key, value in expected.items()):
        raise ValueError("training prefix does not match the new capture contract")
    inputs = [path, source / "train.jsonl", source / "train_attempts.jsonl"]
    hashes = {item.name: sha256_file(item) for item in inputs}
    report = audit(suite, source, split="train")["splits"]["train"]
    rows = {row["root"]: row for row in _visible_lines(inputs[1])}
    events = defaultdict(list)
    for event in _visible_lines(inputs[2]):
        if event["root"] in rows:
            events[event["root"]].append(event)
    if hashes != {item.name: sha256_file(item) for item in inputs} or len(rows) != report["complete_roots"]:
        raise ValueError("training prefix changed during independent replay")
    return rows, events, {"roots": len(rows), "sources_sha256": hashes}


def run(suite, out, endpoint, seed, model, *, reuse_train_from=None):
    manifest, tasks = load_suite(suite)
    verifier_digest = sha256_file(Path(task_verifier.__file__))
    if reuse_train_from is None and manifest.get("generator_source_sha256") != verifier_digest:
        raise ValueError("suite generator/verifier source differs from the running source")
    if (len({t["lineage_id"] for t in tasks}) != len(tasks)
            or len({sha256_json([t["family"], t["input"]]) for t in tasks}) != len(tasks)):
        raise ValueError("adaptive repair requires one task per root")
    for split in CAPTURE_SPLITS:
        for family in FAMILIES:
            minimum = 2 if split == "train" else 1
            if sum(t["split"] == split and t["family"] == family for t in tasks) < minimum:
                raise ValueError(f"insufficient {split} roots for {family}")
    prior_rows, prior_events, prior_receipt = {}, {}, None
    if reuse_train_from is not None:
        prior_rows, prior_events, prior_receipt = _reuse_training(suite, reuse_train_from, manifest, model, seed)
    out.mkdir(parents=True, exist_ok=False)
    train = [t for t in tasks if t["split"] == "train"]
    demos = {family: next(t for t in train if t["family"] == family) for family in FAMILIES}
    for demo in demos.values():
        if not grade(demo, reference_answer(demo))["passed"]:
            raise ValueError("demo verification failed")
    demo_roots = {t["lineage_id"] for t in demos.values()}
    write_json(out / "contract.json", {
        "suite": manifest["manifest_digest"], "model": model, "seed": seed,
        "demo_roots": sorted(demo_roots), "token_price": TOKEN_PRICE, "max_tokens": MAX_TOKENS,
        "verifier_source_sha256": verifier_digest, "runner_source_sha256": sha256_file(Path(__file__)),
        "reused_training_prefix": prior_receipt,
    })

    def cohort(split):
        rows = []
        with (
            (out / (split + ".jsonl")).open("x", encoding="utf-8") as log,
            (out / (split + "_attempts.jsonl")).open("x", encoding="utf-8") as attempts,
        ):
            def log_attempt(event):
                attempts.write(json.dumps(event, allow_nan=False) + "\n")
                attempts.flush()

            for task in tasks:
                if task["split"] != split or task["lineage_id"] in demo_roots:
                    continue
                root = task["lineage_id"]
                if split == "train" and root in prior_rows:
                    row = prior_rows[root]
                    for event in prior_events[root]:
                        log_attempt(event)
                else:
                    row = capture(task, demos[task["family"]], endpoint, seed, log_attempt)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                rows.append(row)
        return rows

    train_rows = cohort("train")
    weights = fit(train_rows)
    write_json(out / "weights.json", weights)
    cal = cohort("calibration")
    chosen, cal_summary = calibration_choice(cal, weights)
    write_json(out / "frozen.json", {"policy": chosen, "calibration": cal_summary})
    with (out / "semantic_sft.jsonl").open("x", encoding="utf-8") as handle:
        for row in training_rows(tasks, train_rows, weights):
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    for split in ("ordinary_test", "ood_test"):
        rows = cohort(split)
        write_json(out / (split + "_score.json"), {
            "frozen_policy": chosen, "overall": summarize(rows, weights),
            "paired": [paired_contrast(rows, left, right) for left, right in (
                ("fresh", "feedback"), ("code", "request"), ("prior", "request"),
                ("feedback", "request"), ("feedback", "code"), ("feedback", "prior"),
            )],
            "families": {f: summarize([r for r in rows if r["family"] == f], weights) for f in FAMILIES},
        })
    write_json(out / "completed.json", {"suite": manifest["manifest_digest"], "splits": CAPTURE_SPLITS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--reuse-train-from", type=Path, help="Reuse independently replayed train roots")
    args = parser.parse_args()
    run(
        args.suite, args.out, Endpoint(args.base_url, args.model, args.timeout_seconds), args.seed, args.model,
        reuse_train_from=args.reuse_train_from,
    )


if __name__ == "__main__":
    main()
