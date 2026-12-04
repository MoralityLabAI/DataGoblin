"""Follow-up training for choosing verified research tools under matched budgets."""

from __future__ import annotations

import argparse
import json
import secrets
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

from Agonist.tinker_gym import Journal
from datagoblin.hashing import sha256_file, sha256_json

from . import creativity, hill_train, routing_task
from .hill_train import BASE, EFFORT, LIMITS, ROUND1, Hosted, aggregate, configured_tinker_credential, paired
from .run import read, write
from .teacher import TINKER_MODEL

ROUTE_LIMITS = {**LIMITS, "generation_per_task": 1024, "max_completion_tokens": 32_000,
                "max_updates": 4, "training_tokens": 25_000, "learning_rate": 0.0003}


def code_hash():
    paths = [Path(__file__), *(Path(m.__file__) for m in (creativity, hill_train, routing_task))]
    return sha256_json({path.name: sha256_file(path) for path in paths})


def prepare(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out / "freeze.json").exists():
        raise ValueError("output directory already contains a frozen study")
    seed = secrets.randbits(64)
    suite = routing_task.generate(seed)
    training = {row["id"]: routing_task.score(row, row["answer"]) for row in suite["train"]}
    study = {"schema": "ci-inky-route-v1", "suite_sha256": sha256_json(suite), "code_sha256": code_hash(),
             "seed_commitment": sha256_json(seed), "limits": ROUTE_LIMITS, "model": TINKER_MODEL, "effort": EFFORT,
             "counts": {split: len(rows) for split, rows in suite.items()},
             "train_admissible": sum(v["pass"] for v in training.values()),
             "selection": "retain baseline on a development tie; report matched held-out performance of both"}
    write(out / "sealed-suite.json", suite)
    write(out / "train-certificates.json", training)
    write(out / "freeze.json", study)
    return study


def utility(rows):
    return {**aggregate(rows),
            "actions": Counter(r["verdict"].get("action", "unparsed") for r in rows),
            "solver_work": sum(r["verdict"].get("search_work", 0) for r in rows)}


def run(out, *, live):
    if not live:
        raise ValueError("pass --live to activate the frozen hosted training run")
    files = ("freeze.json", "sealed-suite.json", "train-certificates.json")
    study, suite, certificates = (read(out / f) for f in files)
    if study["code_sha256"] != code_hash() or study["suite_sha256"] != sha256_json(suite):
        raise ValueError("frozen route study changed")
    if study["model"] != TINKER_MODEL or study["limits"] != ROUTE_LIMITS:
        raise ValueError("frozen provider or resource settings changed")
    creativity.validate_splits(suite)
    if 2 * sum(len(suite[k]) for k in ("development", "confirmation")) * ROUTE_LIMITS["generation_per_task"] >= (
        ROUTE_LIMITS["max_completion_tokens"]
    ):
        raise ValueError("sampling plan exceeds cap")
    training = [row for row in suite["train"] if certificates[row["id"]]["pass"]]
    Random(117).shuffle(training)
    journal = Journal(out / "provider", mode="clean")
    start = monotonic()
    with configured_tinker_credential():
        hosted = Hosted(journal, lesson=routing_task, limits=ROUTE_LIMITS)
        base_dev = hosted.sample("dev", BASE, None, suite["development"])
        print(f"Route development baseline {aggregate(base_dev)['exact']}/{len(base_dev)}", flush=True)
        adapter = hosted.train(ROUND1, training, certificates)
        trained_dev = hosted.sample("dev", ROUND1, adapter["sampler"], suite["development"])
        base_score, trained_score = utility(base_dev), utility(trained_dev)
        selected = ROUND1 if trained_score["exact"] > base_score["exact"] else BASE
        journal.event("frozen-selection", {"selected": selected, "base_dev": base_score, "trained_dev": trained_score})
        print(f"Route development adapter {trained_score['exact']}/{len(trained_dev)}", flush=True)
        base_eval = hosted.sample("confirmation", BASE, None, suite["confirmation"])
        trained_eval = hosted.sample("confirmation", ROUND1, adapter["sampler"], suite["confirmation"])
        hosted.service.close("success").result(timeout=60)
    fixed = [routing_task.counterfactual(row, routing_task.typed_baseline(row)) for row in suite["confirmation"]]
    report = {"study": study, "training": adapter, "selected": selected,
              "development": {"base": base_score, "adapter": trained_score},
              "held_out": {"base": utility(base_eval), "adapter": utility(trained_eval),
                           "paired": paired(base_eval, trained_eval),
                           "typed_router": {"exact": sum(r["pass"] for r in fixed), "total": len(fixed),
                                            "solver_work": sum(r["search_work"] for r in fixed)}},
              "wall_seconds": round(monotonic() - start, 3), "provider": journal.summary()}
    write(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        print(json.dumps(prepare(args.out)))
    else:
        result = run(args.out, live=args.live)
        print(json.dumps({k: result[k] for k in ("selected", "development", "held_out", "wall_seconds")}))


if __name__ == "__main__":
    main()
