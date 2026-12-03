"""Matched-byte synthetic text and fixed-budget n-gram pretraining ablation."""
from __future__ import annotations

import argparse
import gzip
import json
import resource
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import log
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from .rta03 import (
    DEN,
    OPERATORS,
    Model,
    State,
    exact_scores,
    factor_valid,
    generate,
    likelihood,
    options,
    run_operator,
)
from .rta03_pilot import CHOICES, evaluate, facts, mine, paired_interval
from .rta03_verify import unpack_public

ARMS = ("P0", "P1", "P2", "P3", "P4", "P5", "CC", "AC", "CB", "AB")
SYMBOLS = "GPFS"


@dataclass(frozen=True)
class Lesson:
    key: str
    digest: str
    context: str
    operator: int
    factor: bool
    observation_rate: float
    signature_informative: bool
    budget: int
    support: bool
    wording: str


def public_features(model: Model, state: State) -> tuple[str, float]:
    available = options(model, state)
    if not available:
        return "00000", .5
    values = facts(model, state)
    key = f"{state.budget}{int(values[0][2] == 'balanced')}{int(values[2][2].startswith('weak'))}"
    key += f"{int(bool(state.used))}{int(values[-1][2] == 'factorizable')}"
    i = min(available, key=lambda j: model.experiments[j].name)
    rate = sum(w * p for w, p in zip(state.weights, likelihood(model, state.used, i), strict=True))
    return key, rate / (DEN * sum(state.weights))


def probes(lesson: Lesson) -> str:
    ctx = lesson.key
    observed = Random(f"observed/{lesson.digest}/{ctx}").random() < lesson.observation_rate
    return (f" Next tool @{ctx} {SYMBOLS[lesson.operator]}. Model %{ctx} {int(lesson.factor)}. "
            f"Obs ?{ctx} {int(observed)}. Math #{ctx} {int(lesson.signature_informative)}.\n")


def render(lesson: Lesson, form: str) -> bytes:
    common = f"{lesson.wording} {lesson.context} Remaining budget is {lesson.budget}."
    bodies = {
        "P0": f"{common} This record summarizes the decision, available observations and test resources.",
        "P1": f"First record the prior. {common} Compare expected action values, then record the justified move.",
        "P2": f"{common} Group equal future likelihood signatures and retain joint outcome masses before maximization.",
        "A": f"{common} Integrate latent row weights against paired likelihoods before maximizing each branch.",
        "B": f"{common} Check dependence, drift and whether the collapse error could reverse the action ranking.",
        "P4": f"{common} With shared noise, multiply per-latent likelihoods before summing. "
              "Falsify marginal multiplication with repeated matched errors.",
    }
    return (bodies[form] + probes(lesson)).encode()


def lesson_for(model: Model, state: State, digest: str, verified: str, predicates: tuple,
               wording: str) -> Lesson:
    key, rate = public_features(model, state)
    context = [a[2] for a in facts(model, state)]
    cost = {name: OPERATORS[name].charge for name in CHOICES}
    candidates = [run_operator(operator, model, state) for operator in CHOICES]
    compatible = [i for i, (action, valid) in enumerate(candidates) if action == verified and valid]
    operator = min(compatible, key=lambda i: cost[CHOICES[i]]) if compatible else 2
    groups = {}
    for row, weight in zip(model.rows, state.weights, strict=True):
        signature = (row.later,) if state.used else (row.initial, row.later)
        counts = groups.setdefault(signature, [0, 0])
        counts[row.claim] += weight
    total = sum(state.weights)
    positive = sum(c[1] for c in groups.values())
    signature_informative = any(c[1] * total != positive * sum(c) for c in groups.values())
    return Lesson(key, digest, ", ".join(context), operator, factor_valid(model, state), rate, signature_informative,
                  state.budget, any(p.applies(facts(model, state)) for p in predicates), wording)


def load_train(path: Path, limit: int) -> list[Lesson]:
    predicates = mine(24)
    seen = set()
    lessons = []
    vocabulary = ("Inspect the sample.", "Review the trace.", "Audit the measurement.", "Recheck the reading.")
    with gzip.open(path, "rt") as stream:
        for line in stream:
            item = json.loads(line)
            prompt, target = (json.loads(m["content"]) for m in item["messages"])
            if item["state_id"] in seen or item["split"] != "train" or not item["verification"]["passed"]:
                continue
            seen.add(item["state_id"])
            model, state = unpack_public(prompt)
            lessons.append(lesson_for(model, state, item["state_id"], target["action"], predicates,
                                      vocabulary[int(item["state_id"][:8], 16) % len(vocabulary)]))
            if len(lessons) == limit:
                return lessons
    raise ValueError("insufficient verified train states")


def packed(documents, tokens: int) -> bytes:
    output = bytearray()
    for document in documents:
        output += document[:tokens - len(output)]
        if len(output) == tokens:
            return bytes(output)
    raise ValueError("token budget exceeds eligible nonrepeated pool")


def build(lessons: list[Lesson], tokens: int, seed: int) -> dict[str, bytes]:
    rng = Random(seed)
    pool = rng.sample(lessons, len(lessons))
    data = {arm: packed((render(item, arm) for item in pool), tokens) for arm in ("P0", "P1", "P2", "P4")}
    left, right = pool[::2], pool[1::2]
    # Use the same inventories in both pairing arms; only pairing and order vary.
    aligned_a = sorted(left, key=lambda row: (row.support, row.key, row.digest))
    aligned_b = sorted(right, key=lambda row: (row.support, row.key, row.digest))
    docs_a = [render(item, "A") for item in aligned_a]
    docs_b = [render(item, "B") for item in aligned_b]
    pair_count = min(len(docs_a), len(docs_b))
    pair_indices = rng.sample(range(pair_count), pair_count)
    paired_a, paired_b = [], []
    remaining = tokens
    tail = b""
    for i in pair_indices:
        a, b = docs_a[i], docs_b[i]
        if len(a) + len(b) > remaining:
            tail = (a + b)[:remaining]
            break
        paired_a.append(a)
        paired_b.append(b)
        remaining -= len(a) + len(b)
    # Reuse the same final fragment, including its boundary, in both arms.
    if sum(map(len, paired_a)) + sum(map(len, paired_b)) + len(tail) != tokens:
        raise ValueError("pairing pool cannot fill the token budget")
    data["P3"] = b"".join(part for pair in zip(paired_a, paired_b, strict=True) for part in pair) + tail
    rng.shuffle(paired_b)
    data["P5"] = b"".join(part for pair in zip(paired_a, paired_b, strict=True) for part in pair) + tail
    for arm in ("CC", "AC", "CB", "AB"):
        first = packed((render(item, "A" if arm[0] == "A" else "P0") for item in left), tokens // 2)
        second = packed((render(item, "B" if arm[1] == "B" else "P0") for item in right), tokens - len(first))
        data[arm] = first + second
    return data


class ByteModel:
    def __init__(self, data: bytes) -> None:
        self.counts = Counter()
        self.totals = Counter()
        self.unigram = Counter(data)
        self.tokens = len(data)
        context = 0
        for b in data:
            self.counts[(context << 8) | b] += 1
            self.totals[context] += 1
            context = ((context << 8) | b) & ((1 << 56) - 1)

    def prob(self, context: int, b: int) -> float:
        base = (self.unigram[b] + 1) / (self.tokens + 256)
        return (self.counts[(context << 8) | b] + 4 * base) / (self.totals[context] + 4)

    def distribution(self, prefix: str, choices: str) -> list[float]:
        ctx = int.from_bytes(prefix.encode()[-7:], "big")
        results = [self.prob(ctx, ord(c)) for c in choices]
        total = sum(results)
        return [p / total for p in results]

    def loss(self, data: bytes) -> float:
        ctx = 0
        total = 0.
        for b in data:
            total -= log(self.prob(ctx, b))
            ctx = ((ctx << 8) | b) & ((1 << 56) - 1)
        return total / len(data)


def evaluate_proxy(proxy: ByteModel, model: Model, state: State, lesson: Lesson) -> dict[str, float]:
    def policy(m: Model, s: State) -> tuple[str, bool, int]:
        key, _ = public_features(m, s)
        distribution = proxy.distribution(f"Next tool @{key} ", SYMBOLS)
        i = max(range(len(distribution)), key=distribution.__getitem__)
        action, valid = run_operator(CHOICES[i], m, s)
        charge = OPERATORS[CHOICES[i]].charge + 2
        if not valid:
            action, _ = run_operator("pair", m, s)
            charge += OPERATORS["pair"].charge
        return action, valid, charge

    key = lesson.key
    operator = proxy.distribution(f"Next tool @{key} ", SYMBOLS)
    observation = proxy.distribution(f"Obs ?{key} ", "01")[1]
    math = proxy.distribution(f"Math #{key} ", "01")
    outcome = evaluate(model, state, state, policy)
    return {
        "next_byte_nats": proxy.loss(render(lesson, "P0")),
        "operator_accuracy": float(max(range(len(operator)), key=operator.__getitem__) == lesson.operator),
        "factor_accuracy": float((proxy.distribution(f"Model %{key} ", "01")[1] > .5) == lesson.factor),
        "observation_log_loss": -lesson.observation_rate * log(observation)
                                - (1 - lesson.observation_rate) * log(1 - observation),
        "math_probe_accuracy": float((math[1] > .5) == lesson.signature_informative),
        "downstream_net": outcome["net"],
        "policy_wall_seconds": outcome.get("wall_seconds", 0.),
        "expected_decisions": outcome.get("decisions", 0.),
    }


def run(dataset: Path, out: Path, tokens: int, split: str, namespace: str) -> dict:
    start = perf_counter()
    lessons = load_train(dataset, max(14000, tokens // 70))
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for i in range(32):
        model, state, _ = generate(split, i, namespace=namespace)
        scores = exact_scores(model, state)
        best = max(scores, key=scores.__getitem__)
        lesson = lesson_for(model, state, "", best, (), "Survey the public record.")
        cases.append((model, state, lesson))
    records: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    receipts = {}
    interactions: dict[int, list[float]] = {i: [] for i in range(len(cases))}
    for seed in (17, 41, 83):
        datasets = build(lessons, tokens, seed)
        receipts[str(seed)] = {}
        utilities = {}
        for arm, data in datasets.items():
            path = out / f"{arm}-{seed}.bytes"
            path.write_bytes(data)
            receipts[str(seed)][arm] = {"file": path.name, "sha256": sha256(data).hexdigest(), "tokens": len(data)}
            proxy = ByteModel(data)
            scores = [evaluate_proxy(proxy, *case) for case in cases]
            records[arm].extend(scores)
            utilities[arm] = [r["downstream_net"] for r in scores]
        for i in interactions:
            interactions[i].append(utilities["AB"][i] - utilities["AC"][i] - utilities["CB"][i] + utilities["CC"][i])
    result = {
        "schema_version": "rta03.matched_byte_proxy.v1", "tokenizer": "identity UTF-8 bytes", "split": split,
        "training_source": dataset.name, "tokens_per_arm_seed": tokens, "init": "empty counts; unit unigram prior",
        "optimizer": "one count update per byte; seven-byte context with unigram backoff",
        "roots": len(cases), "arms": {a: {k: mean(r[k] for r in rows) for k in rows[0]} for a, rows in records.items()},
        "interaction": paired_interval(interactions), "datasets": receipts, "wall_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="verified train SFT in gzip JSONL format")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=1000000)
    parser.add_argument("--split", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--namespace-file", type=Path)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("token budget must be positive")
    if args.split == "confirm" and not args.namespace_file:
        parser.error("confirmation requires a separate namespace")
    namespace = args.namespace_file.read_text().strip() if args.namespace_file else "matched-byte-development"
    if not namespace:
        parser.error("namespace must be nonempty")
    result = run(args.dataset, args.out, args.tokens, args.split, namespace)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
