"""TF-07: offline factory audit on the existing native RLT gym.

This is a frozen-reservoir readout fit, not a pretrained LM or RL experiment.
Only public development tasks are generated. No provider or checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json

from .dynamics import NativeRanker
from .runner import rollout, verify_episode
from .tasks import FAMILIES, generate_tasks, public_task, reference_answer, verify

ARMS = ("uniform", "novelty", "uniform_sham")
FIT_SEEDS = (7, 19, 91)
DEPTH = 4
# Public synthetic fixture seeds only. Historical suites are never loaded.
SUITE_SEED = 770071
SELECTION_SEED = 770072


def tokens(task: dict[str, Any]) -> frozenset[str]:
    """Selection sees public fields, never candidate contents or verified labels."""
    return frozenset(re.findall(r"[\w.+-]+", canonical_json(public_task(task)).lower()))


def distance(left: frozenset[str], right: frozenset[str]) -> Fraction:
    union = left | right
    return Fraction(len(left ^ right), len(union)) if union else Fraction(0)


def select(
    train: list[dict[str, Any]], arm: str, seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Match strata by family and exact candidate count, retain unique roots."""
    if arm not in ARMS or any(t["split"] != "train" for t in train):
        raise ValueError("unknown arm or non-training task")
    if len({t["lineage_id"] for t in train}) != len(train):
        raise ValueError("repeated training lineage")
    strata = defaultdict(list)
    for task in train:
        strata[(task["family"], len(task["candidates"]))].append(task)
    rng = random.Random(seed + int(arm == "uniform_sham"))
    result = []
    comparisons = 0
    for _, values in sorted(strata.items()):
        values = sorted(values, key=lambda t: t["task_id"])
        rng.shuffle(values)
        count = max(1, len(values) // 2)
        if arm != "novelty":
            result.extend(values[:count])
            continue
        view = {t["task_id"]: tokens(t) for t in values}
        picked = [values[0]]
        remaining = values[1:]
        while len(picked) < count:
            scores = []
            for t in remaining:
                scores.append(min(distance(view[t["task_id"]], view[p["task_id"]]) for p in picked))
                comparisons += len(picked)
            best = max(range(len(scores)), key=scores.__getitem__)
            picked.append(remaining.pop(best))
        result.extend(picked)
    return sorted(result, key=lambda t: t["task_id"]), {
        "public_distance_comparisons": comparisons,
        "selected_tasks": len(result),
        "candidate_labels_per_fit": sum(len(t["candidates"]) for t in result),
    }


def stratum_counts(rows: list[dict[str, Any]]) -> Counter:
    return Counter((t["family"], len(t["candidates"])) for t in rows)


def audit(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Native reference/control audit; same environment owns reference and grader."""
    if not tasks or any(t["split"] not in {"train", "calibration"} for t in tasks):
        raise ValueError("development-only audit")
    if len({t["lineage_id"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate lineage")
    if len({sha256_json([t["family"], t["input"]]) for t in tasks}) != len(tasks):
        raise ValueError("duplicate world")
    out = {}
    receipts = []
    for split in ("train", "calibration"):
        for family in FAMILIES:
            group = [t for t in tasks if t["split"] == split and t["family"] == family]
            stats = Counter()
            for t in group:
                gold = verify(t, reference_answer(t))
                blank = verify(t, {})
                generic = verify(t, {"answer": "Use the supplied information."})
                pool = [verify(t, c) for c in t["candidates"]]
                if not gold["passed"] or blank["passed"] or generic["passed"] or not any(
                    p["passed"] for p in pool
                ):
                    raise ValueError(f"grader control failed: {t['task_id']}")
                stats.update({
                    "tasks": 1, "reference_pass": 1, "blank_reject": 1, "generic_reject": 1,
                    "pool_covered": 1, "first_candidate_pass": int(pool[0]["passed"]),
                    "positive_candidates": sum(p["passed"] for p in pool),
                    "candidate_checks": len(pool), "verifier_calls": len(pool) + 3,
                })
                receipts.append([t["task_digest"], gold, blank, generic, pool])
            out[f"{split}/{family}"] = dict(stats)
    return {"cells": out, "receipts_digest": sha256_json(receipts), "receipts": receipts}


def run(per_family: int = 12) -> tuple[dict[str, Any], dict[str, Any]]:
    if type(per_family) is not int or not 2 <= per_family <= 16:
        raise ValueError("public pilot per_family must be 2..16")
    tasks = generate_tasks(seed=SUITE_SEED, per_family=per_family, development_only=True)
    train = [t for t in tasks if t["split"] == "train"]
    dev = [t for t in tasks if t["split"] == "calibration"]
    choices = {}
    timing = {"selection_seconds": {}, "fits": []}
    # Freeze selections before invoking any independent verifier labels.
    for arm in ARMS:
        begun = time.monotonic()
        picked, work = select(train, arm, SELECTION_SEED)
        timing["selection_seconds"][arm] = time.monotonic() - begun
        if arm != "uniform" and stratum_counts(picked) != stratum_counts(choices["uniform"][0]):
            raise AssertionError("unequal strata")
        choices[arm] = (picked, work)
    report = audit(tasks)
    fits = []
    for seed in FIT_SEEDS:
        for arm in ARMS:
            chosen, work = choices[arm]
            started = time.monotonic()
            model = NativeRanker(seed)
            meta = model.fit(chosen, training_mode="rlt", planned_depth=DEPTH)
            fit_seconds = time.monotonic() - started
            if meta["training_verifier_calls"] != work["candidate_labels_per_fit"]:
                raise AssertionError("unexpected native label cost")
            if meta["training_readout_examples"] != DEPTH * work["candidate_labels_per_fit"]:
                raise AssertionError("unexpected native readout cost")
            results = []
            started = time.monotonic()
            for task in dev:
                episode = rollout(
                    task, model, mode="rlt", planned_depth=DEPTH, seed=seed, verified_stop=False,
                )
                verify_episode(task, episode)
                if episode["outcome"]["censored"]:
                    raise ValueError("censored engineering rollout")
                results.append({
                    "task_digest": task["task_digest"], "family": task["family"],
                    "correct": episode["outcome"]["passed"], "episode_digest": episode["episode_digest"],
                    "verifier_calls": episode["outcome"]["verifier_calls"],
                })
            timing["fits"].append({
                "seed": seed, "arm": arm, "fit_seconds": fit_seconds,
                "score_and_reverify_seconds": time.monotonic() - started,
            })
            fits.append({
                "seed": seed, "arm": arm, "initialization_digest": meta["initialization_digest"],
                "model_digest": model.model_digest, "training_fingerprint": meta["training_fingerprint"],
                "training_receipts_digest": meta["training_receipts_digest"],
                "training_tasks": meta["training_tasks"], "training_candidates": meta["training_candidates"],
                "training_positive_candidates": meta["training_positive_candidates"],
                "training_readout_examples": meta["training_readout_examples"],
                "training_block_calls": meta["training_block_calls"],
                "correct": sum(r["correct"] for r in results), "episodes": len(results),
                "outcomes": results,
            })
    for seed in FIT_SEEDS:
        group = [r for r in fits if r["seed"] == seed]
        assert len({r["initialization_digest"] for r in group}) == 1
        assert len({(r["training_tasks"], r["training_candidates"], r["training_readout_examples"])
                    for r in group}) == 1
    source = Path(__file__).parent
    receipt = {
        "schema": "TF-07/v1", "evidence": "native engineering smoke, frozen reservoir and fitted readout",
        "scope": "public synthetic development, shared corpus", "training_ready": False,
        "pretrained_checkpoint_runs": 0, "provider_calls": 0,
        "suite_seed": SUITE_SEED, "selection_seed": SELECTION_SEED,
        "suite_digest": sha256_json(tasks), "per_family": per_family, "tasks": len(tasks),
        "audit": report, "selection": {
            arm: {**work, "task_ids": [t["task_id"] for t in picked]}
            for arm, (picked, work) in choices.items()
        },
        "fits": fits, "source_sha256": {
            name: sha256_file(source / name)
            for name in ("tf07_factory.py", "tasks.py", "dynamics.py", "runner.py")
        },
    }
    return receipt, timing


def preflight_input(receipt: dict[str, Any]) -> dict[str, Any]:
    fits = {(f["seed"], f["arm"]): f for f in receipt["fits"]}
    pilot = []
    for seed in FIT_SEEDS:
        u, n, s = (fits[seed, a] for a in ARMS)
        total = u["episodes"]
        pilot.append({
            "unit_id": f"fit-{seed}", "paired_effect": str(Fraction(n["correct"] - u["correct"], total)),
            "sham_effects": [str(Fraction(s["correct"] - u["correct"], total))],
        })
    return {
        "schema_version": 1, "experiment_id": "TF-07",
        "independent_unit": "paired reservoir fit seed, shared synthetic corpus; independence unverified",
        "alpha": "1/20", "scientific_min_effect": "1/20", "target_effect": "1/10",
        "measurement_resolution": str(Fraction(1, fits[FIT_SEEDS[0], "uniform"]["episodes"])),
        "sham_quantile": "19/20", "sham_confidence": "19/20", "planned_comparisons": 1,
        "confirm_units_planned": 128, "pilot_from_development_only": True,
        "heldout_sealed": False, "units_independent": False, "pilot": pilot,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-family", type=int, default=12)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    receipt, timing = run(args.per_family)
    args.out.mkdir(parents=True)
    for name, obj in (
        ("receipt.json", receipt), ("timing.json", timing), ("preflight_input.json", preflight_input(receipt)),
    ):
        serialized = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
        (args.out / name).write_text(serialized, encoding="utf-8")
    summary = {
        "tasks": receipt["tasks"], "audit": receipt["audit"]["cells"],
        "selection": {a: {k: v for k, v in x.items() if k != "task_ids"} for a, x in receipt["selection"].items()},
        "fits": [{k: f[k] for k in ("seed", "arm", "correct", "episodes", "training_candidates",
                                  "training_readout_examples")} for f in receipt["fits"]],
        "receipt_sha256": sha256_file(args.out / "receipt.json"),
        "timing": timing, "native_lm_runs": 0,
    }
    print("TF07_SUMMARY " + canonical_json(summary))


if __name__ == "__main__":
    main()
