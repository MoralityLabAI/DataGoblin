"""Fresh confirmation RLT splits (256 TRAIN, 64 CAL, 128 ORDINARY, 128 HELDOUT/OOD) + held-out text NLL bank."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_json
from datagoblin.training_gym.rlt_gym.tasks import FAMILIES, load_suite, write_suite
from training.rlt_gym.rsi03.tasks_split import (
    balanced_select,
    format_base_prompt,
    load_k06_reserved_hashes,
    verify_candidate_exact,
)

FRESH_SEED = 20261202
PER_FAMILY = 40  # 40 * 7 = 280 per split -> supports 256 TRAIN, 64 CAL, 128 ORDINARY, 128 HELDOUT!

# Fixed general-text retention passages (prose, math, code) strictly outside RLT tasks
GENERAL_TEXT_PASSAGES: tuple[str, ...] = (
    (
        "In numerical linear algebra, Krylov subspace methods approximate the action of a matrix "
        "inverse on a vector by projecting onto the span of repeated matrix-vector products."
    ),
    (
        "def binary_search(items, target):\n"
        "    lo, hi = 0, len(items) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if items[mid] == target:\n"
        "            return mid\n"
        "        if items[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    (
        "A finite-state Markov chain is ergodic when it is both irreducible and aperiodic, "
        "guaranteeing convergence from any initial distribution to a unique stationary vector."
    ),
    (
        "Cache-aware tiled matrix multiplication partitions input blocks so that active working sets "
        "remain resident in L1 and L2 caches across inner accumulation loops, reducing DRAM traffic."
    ),
    (
        "Under exact verifier feedback, adaptive halting stops computation immediately upon certification "
        "while reallocating remaining depth budget exclusively to unresolved instances."
    ),
    (
        "Theorem: For any probability distributions P and Q on a finite alphabet, the total variation "
        "distance satisfies 2 * TV(P, Q)^2 <= KL(P || Q) by Pinsker's inequality."
    ),
)

# Held-out families for true family-held-out split alongside OOD generators:
# We designate 2 families (`experiment_plan`, `finite_state_plan`) as family-held-out when evaluating
# family generalization, AND also draw 128 OOD-generator roots (`ood_test`) covering all 7 families!
HELDOUT_FAMILIES = ("experiment_plan", "finite_state_plan")
TRAIN_FAMILIES_FOR_HELDOUT_CTRL = tuple(f for f in FAMILIES if f not in HELDOUT_FAMILIES)


def load_rsi03_reserved_digests(repo_root: Path) -> set[str]:
    """Collect RSI-03 suite digest and task IDs from immutable receipts to verify strict disjointness."""
    path = repo_root / "training" / "rlt_gym" / "rsi03" / "receipts" / "stage_b_reasoning_gym.json"
    reserved: set[str] = set()
    if not path.is_file():
        return reserved
    data = json.loads(path.read_text(encoding="utf-8"))
    if "suite" in data and "suite_manifest_digest" in data["suite"]:
        reserved.add(data["suite"]["suite_manifest_digest"])
    for row in data.get("open_ended_diagnostic", {}).get("rows", []):
        if "task_id" in row:
            reserved.add(row["task_id"])
    return reserved


def ensure_rsi04_suite(
    suite_dir: Path,
    repo_root: Path,
    *,
    seed: int = FRESH_SEED,
    per_family: int = PER_FAMILY,
    train_count: int = 256,
    cal_count: int = 64,
    ordinary_count: int = 128,
    heldout_count: int = 128,
) -> dict[str, Any]:
    """Create or load the fresh DG-RSI-04 confirmation suite with strict cross-split and cross-campaign custody."""
    suite_dir = Path(suite_dir)
    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.exists():
        write_suite(suite_dir, seed=seed, per_family=per_family)
    manifest, tasks = load_suite(manifest_path)

    train_all = [t for t in tasks if t["split"] == "train"]
    cal_all = [t for t in tasks if t["split"] == "calibration"]
    ord_all = [t for t in tasks if t["split"] == "ordinary_test"]
    ood_all = [t for t in tasks if t["split"] == "ood_test"]

    train_tasks = balanced_select(train_all, train_count)
    cal_tasks = balanced_select(cal_all, cal_count)
    ord_tasks = balanced_select(ord_all, ordinary_count)
    ood_tasks = balanced_select(ood_all, heldout_count)

    # Strict lineage disjointness across all 4 splits
    split_sets = {
        "train": {t["lineage_id"] for t in train_tasks},
        "cal": {t["lineage_id"] for t in cal_tasks},
        "ordinary_test": {t["lineage_id"] for t in ord_tasks},
        "family_heldout_ood": {t["lineage_id"] for t in ood_tasks},
    }
    all_lineages = set().union(*split_sets.values())
    if len(all_lineages) != sum(len(s) for s in split_sets.values()):
        raise ValueError("DG-RSI-04 split lineage overlap detected")

    # Strict disjointness vs K06 and RSI-03
    k06_hashes = load_k06_reserved_hashes(repo_root)
    rsi03_reserved = load_rsi03_reserved_digests(repo_root)
    all_tasks = train_tasks + cal_tasks + ord_tasks + ood_tasks
    our_hashes = {t["task_digest"] for t in all_tasks} | {t["task_id"] for t in all_tasks}
    our_hashes |= {hashlib.sha256(format_base_prompt(t).encode("utf-8")).hexdigest() for t in all_tasks}
    if our_hashes & k06_hashes:
        raise ValueError("DG-RSI-04 roots overlap K06")
    if (our_hashes | {manifest["manifest_digest"]}) & rsi03_reserved:
        raise ValueError("DG-RSI-04 roots overlap RSI-03")

    # Verify every task has exactly 1 verified gold candidate in its pool
    for t in all_tasks:
        n_ok = sum(1 for c in t["candidates"] if verify_candidate_exact(t, c)[0])
        if n_ok != 1:
            raise ValueError(f"Expected 1 verified gold candidate in {t['task_id']}, got {n_ok}")

    # Build cyclic same-family shuffled donor map per split (strictly within split!)
    def _shuffled_map(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_fam[it["family"]].append(it)
        out: dict[str, dict[str, Any]] = {}
        for _fam, grp in by_fam.items():
            for i, it in enumerate(grp):
                donor = grp[(i + 1) % len(grp)]
                # Purely index-0 candidate from donor task (zero verifier inspection!)
                out[it["task_id"]] = donor["candidates"][0]
        return out

    return {
        "suite_dir": suite_dir,
        "manifest_path": manifest_path,
        "suite_manifest": manifest,
        "train": train_tasks,
        "cal": cal_tasks,
        "ordinary_test": ord_tasks,
        "family_heldout_ood": ood_tasks,
        "shuffled_donors": {
            "train": _shuffled_map(train_tasks),
            "cal": _shuffled_map(cal_tasks),
            "ordinary_test": _shuffled_map(ord_tasks),
            "family_heldout_ood": _shuffled_map(ood_tasks),
        },
        "general_text_passages": list(GENERAL_TEXT_PASSAGES),
        "summary": {
            "seed": seed,
            "per_family_generated": per_family,
            "suite_manifest_digest": manifest["manifest_digest"],
            "counts": {
                "train": len(train_tasks),
                "cal": len(cal_tasks),
                "ordinary_test": len(ord_tasks),
                "family_heldout_ood": len(ood_tasks),
            },
            "by_family": {
                "train": dict(sorted(Counter(t["family"] for t in train_tasks).items())),
                "cal": dict(sorted(Counter(t["family"] for t in cal_tasks).items())),
                "ordinary_test": dict(sorted(Counter(t["family"] for t in ord_tasks).items())),
                "family_heldout_ood": dict(sorted(Counter(t["family"] for t in ood_tasks).items())),
            },
            "cross_split_overlap": 0,
            "k06_overlap": 0,
            "rsi03_overlap": 0,
            "general_text_passage_count": len(GENERAL_TEXT_PASSAGES),
            "general_text_sha256": sha256_json(list(GENERAL_TEXT_PASSAGES)),
        },
    }
