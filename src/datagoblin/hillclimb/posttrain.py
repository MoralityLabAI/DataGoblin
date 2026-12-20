"""CPU post-training for the GDK harness selector using paired, independently graded rollouts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from . import bench, rlm_bench
from .lanes import Registry
from .ledger import canonical
from .rlm_bench import ARMS

SCHEMA = "datagoblin.gdk_route.v1"
FLAGS = {"direct": ["--direct"], "workspace": ["--max-depth", "0"], "recursive": ["--max-depth", "1"]}
Row = dict[str, Any]


@dataclass(frozen=True)
class Packet:
    width: int
    # Per-arm averages over samples of the same packet.
    rewards: tuple[float, ...]
    calls: tuple[float, ...]


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def replay(directory: Path, split: str, used: set[str]) -> tuple[list[Packet], Row]:
    """Recreate the private keys locally and ignore any reward fields supplied by a proposer."""
    meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    reg = Registry.load()
    path = directory / "rollouts.jsonl"
    if (meta.get("schema") != rlm_bench.SCHEMA or meta.get("fixture") is not False or meta.get("split") != split
            or meta.get("lanes_sha256") != reg.sha256 or meta.get("rollouts_sha256") != bench.sha256_file(path)
            or type(meta.get("seed")) is not int or meta["model"].lower().startswith(("scripted", "fixture", "faux",
                                                                                     "mock"))):
        raise ValueError(f"require intact, seeded, non-fixture {split} rollouts")
    groups, width, samples = meta["groups"], meta["width"], meta["samples"]
    if not (1 <= groups <= 1000 and 1 <= width <= 32 and 1 <= samples <= 16):
        raise ValueError("invalid dimensions")
    tasks, gold = bench.make_tasks(split, meta["seed"], groups * width, reg)
    views = [t["view_sha256"] for t in tasks]
    if meta["task_sha256"] != digest(tasks) or used.intersection(views):
        raise ValueError("task drift or duplicate views")
    used.update(views)
    observations: dict[tuple[int, str, int], tuple[float, int]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=rlm_bench._unique)
            group, arm, sample = key = row["group"], row["arm"], row["sample"]
            part = slice(group * width, (group + 1) * width)
            if (key in observations or group not in range(groups) or sample not in range(samples) or arm not in ARMS
                    or row["split"] != split or row["fixture"] is not False or row["views"] != views[part]
                    or row["root"] != "rlm-" + digest(views[part])):
                raise ValueError("unpaired, duplicated or ineligible trajectory")
            receipt = row["receipt"]
            turns = receipt.get("turns")
            if (receipt.get("schema") != "datagoblin.rlm.v1" or receipt.get("model") != meta["model"]
                    or receipt.get("tool_mode") != meta["tool_mode"] or receipt.get("direct") is not (arm == "direct")
                    or type(turns) is not int or not 1 <= turns <= meta["turn_limit"]
                    or (arm == "direct" and turns != 1) or (arm != "recursive" and receipt["children"])
                    or receipt["limits"]["depth"] != (0 if arm == "workspace" else 1)):
                raise ValueError("receipt or call accounting mismatch")
            score = rlm_bench.grade(gold[part], receipt)
            observations[key] = score["reward"], turns
    if len(observations) != groups * samples * len(ARMS):
        raise ValueError("incomplete paired data")
    packets = []
    for group in range(groups):
        def means(field: int, group: int = group) -> tuple[float, ...]:
            return tuple(fmean(observations[group, arm, s][field] for s in range(samples)) for arm in ARMS)
        packets.append(Packet(width, means(0), means(1)))
    return packets, meta


def demo(split: str, capacity: int = 8) -> list[Packet]:
    """Bounded arithmetic simulation. An external sum grades actual page reads, with no language model."""
    rng = random.Random("gdk-page-v1/" + split)
    result = []
    for width in (4, 8, 12, 16, 24, 32):
        for _ in range(80 if split == "train" else 40):
            rows = [(rng.randrange(4) == 0, rng.randint(1, 99)) for _ in range(width)]
            gold = sum(value for match, value in rows if match)
            direct = sum(v for hit, v in rows[:capacity] if hit)
            selected = [v for hit, v in rows if hit]
            pages = [selected[i:i + capacity] for i in range(0, len(selected), capacity)] or [[]]
            workspace = sum(v for page in pages for v in page)
            recursive = sum(map(sum, pages))
            answers = (direct, workspace, recursive)
            result.append(Packet(width, tuple(float(a == gold) for a in answers),
                                 (1, 1 + len(pages), 1 + 2 * len(pages))))
    return result


def fit(train: list[Packet], penalty: float) -> dict[str, list[float]]:
    """Exact full-feedback softmax policy gradient, balanced by packet within each width."""
    if not train or not 0 <= penalty <= 1:
        raise ValueError("require training packets and a finite call penalty in [0,1]")
    grouped: dict[int, list[Packet]] = defaultdict(list)
    for packet in train:
        grouped[packet.width].append(packet)
    policy = {}
    for width, packets in grouped.items():
        values = [fmean(p.rewards[i] - penalty * p.calls[i] for p in packets) for i in range(len(ARMS))]
        logits = [0.0] * len(ARMS)
        for step in range(201):
            weights = [math.exp(v - max(logits)) for v in logits]
            probs = [w / sum(weights) for w in weights]
            if step == 200:
                break
            baseline = sum(p * v for p, v in zip(probs, values, strict=True))
            logits = [z + p * (v - baseline) for z, p, v in zip(logits, probs, values, strict=True)]
        policy[str(width)] = probs
    return policy


def choose(policy: dict[str, list[float]], width: int) -> int:
    if str(width) not in policy:
        raise ValueError("width absent from training")
    return max(range(len(ARMS)), key=policy[str(width)].__getitem__)


def evaluate(dev: list[Packet], policy: dict[str, list[float]], penalty: float) -> Row:
    def metrics(indices: list[int]) -> Row:
        reward = fmean(p.rewards[i] for p, i in zip(dev, indices, strict=True))
        calls = fmean(p.calls[i] for p, i in zip(dev, indices, strict=True))
        return {"reward": reward, "calls": calls, "utility": reward - penalty * calls}

    scores = {arm: metrics([i] * len(dev)) for i, arm in enumerate(ARMS)}
    scores["router"] = metrics([choose(policy, p.width) for p in dev])
    return scores


def experiment(args: argparse.Namespace) -> Row:
    simulated = args.command == "demo"
    used: set[str] = set()
    sources: list[str] = []
    contract: Row = {}

    def load(split: str) -> list[Packet]:
        if simulated:
            return demo(split)
        packets = []
        for directory in getattr(args, split):
            batch, meta = replay(directory, split, used)
            settings = {k: meta[k] for k in ("model", "temperature", "tool_mode", "turn_limit", "timeout_seconds",
                                             "lanes_sha256", "applied_lessons", "lesson_source_sha256")}
            if contract and contract != settings:
                raise ValueError("incompatible collection settings")
            contract.update(settings)
            sources.append(meta["rollouts_sha256"])
            packets.extend(batch)
        return packets

    train = load("train")
    policy = fit(train, args.penalty)
    artifact = {"schema": SCHEMA, "simulation": simulated, "contract": dict(contract), "arms": list(ARMS),
                "penalty": args.penalty, "train_sources": sources.copy(), "probabilities": policy,
                "train_packets": len(train), "updates": 200}
    frozen = canonical(artifact)
    dev = load("dev")
    report = {"simulation": simulated, "policy_sha256": digest(artifact), "dev_packets": len(dev),
              "dev_sources": sources[len(artifact["train_sources"]):], "dev": evaluate(dev, policy, args.penalty),
              "choices": {k: ARMS[choose(policy, int(k))] for k in policy}, "language_model_updated": False}
    if simulated:
        report["capacity_shift"] = {str(size): evaluate(demo("dev", size), policy, args.penalty) for size in (4, 16)}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "policy.json").write_text(frozen, encoding="utf-8")
    (args.out / "evaluation.json").write_text(canonical(report), encoding="utf-8")
    return report


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("demo", "fit"):
        sub = commands.add_parser(name)
        sub.add_argument("--penalty", type=float, default=0.04, help="Reward units per whole-tree call")
        sub.add_argument("--out", type=Path, required=True)
        if name == "fit":
            for split in ("train", "dev"):
                sub.add_argument("--" + split, type=Path, nargs="+", required=True)
    route = commands.add_parser("route")
    route.add_argument("--policy", type=Path, required=True)
    route.add_argument("--width", type=int, required=True)
    args = cli.parse_args()
    if args.command == "route":
        saved = json.loads(args.policy.read_text(encoding="utf-8"))
        if saved["schema"] != SCHEMA or saved["arms"] != list(ARMS):
            raise ValueError("unknown policy")
        arm = ARMS[choose(saved["probabilities"], args.width)]
        print(canonical({"arm": arm, "simulation": saved["simulation"], "rlm_flags": FLAGS[arm]}))
    else:
        print(canonical(experiment(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
