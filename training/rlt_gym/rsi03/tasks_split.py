"""Fresh procedural RLT TRAIN (32) and CAL (64) split generation and prompt formatting."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_json
from datagoblin.serialization import canonical_json
from datagoblin.training_gym.rlt_gym.tasks import (
    FAMILIES,
    _check_candidate,
    load_suite,
    public_task,
    write_suite,
)

SUITE_SEED = 20261201
PER_FAMILY = 10
TRAIN_COUNT = 32
CAL_COUNT = 64


def balanced_select(tasks: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Deterministically select `count` tasks balanced round-robin across all 7 RLT families."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        groups[task["family"]].append(task)
    ordered = [sorted(groups[f], key=lambda item: item["task_id"]) for f in FAMILIES if f in groups]
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < count:
        added = False
        for group in ordered:
            if idx < len(group) and len(selected) < count:
                selected.append(group[idx])
                added = True
        if not added:
            break
        idx += 1
    if len(selected) != count:
        raise ValueError(f"could only select {len(selected)} tasks, needed {count}")
    return selected


def load_k06_reserved_hashes(repo_root: Path) -> set[str]:
    """Collect all K06 dev/confirm root hashes so DG-RSI-03 roots remain strictly disjoint."""
    ledger = repo_root / "Agonist" / "cpu_runner" / "receipts" / "rsi-k06-real" / "candidate_ledger.json"
    reserved: set[str] = set()
    if not ledger.is_file():
        return reserved
    data = json.loads(ledger.read_text(encoding="utf-8"))

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("root_hashes", "prompt_hashes") and isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            reserved.add(item)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    return reserved


def ensure_fresh_suite(
    suite_dir: Path,
    repo_root: Path,
    *,
    seed: int = SUITE_SEED,
    per_family: int = PER_FAMILY,
    train_count: int = TRAIN_COUNT,
    cal_count: int = CAL_COUNT,
) -> dict[str, Any]:
    """Freeze or load the fresh procedural RLT suite and return disjoint TRAIN/CAL splits."""
    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.exists():
        write_suite(suite_dir, seed=seed, per_family=per_family)
    manifest, tasks = load_suite(manifest_path)

    train_all = [t for t in tasks if t["split"] == "train"]
    cal_all = [t for t in tasks if t["split"] == "calibration"]
    train_tasks = balanced_select(train_all, train_count)
    cal_tasks = balanced_select(cal_all, cal_count)

    train_lineages = {t["lineage_id"] for t in train_tasks}
    cal_lineages = {t["lineage_id"] for t in cal_tasks}
    if train_lineages & cal_lineages:
        raise ValueError("TRAIN and CAL lineages overlap")

    k06_hashes = load_k06_reserved_hashes(repo_root)
    our_hashes = {t["task_digest"] for t in train_tasks + cal_tasks}
    our_hashes |= {hashlib.sha256(format_base_prompt(t).encode("utf-8")).hexdigest() for t in train_tasks + cal_tasks}
    if our_hashes & k06_hashes:
        raise ValueError("Fresh procedural roots collided with K06 dev/confirm roots")

    return {
        "suite_dir": suite_dir,
        "manifest_path": manifest_path,
        "suite_manifest": manifest,
        "train": train_tasks,
        "cal": cal_tasks,
        "summary": {
            "seed": seed,
            "per_family_generated": per_family,
            "suite_manifest_digest": manifest["manifest_digest"],
            "train_count": len(train_tasks),
            "cal_count": len(cal_tasks),
            "train_by_family": dict(sorted(Counter(t["family"] for t in train_tasks).items())),
            "cal_by_family": dict(sorted(Counter(t["family"] for t in cal_tasks).items())),
            "train_cal_lineage_overlap": 0,
            "k06_reserved_hash_count": len(k06_hashes),
            "k06_overlap": 0,
        },
    }


def compact_world_text(task: dict[str, Any]) -> str:
    """Compact deterministic textual rendering of the public task world."""
    pub = public_task(task)
    world_json = canonical_json(pub["input"])
    if len(world_json) > 180:
        world_json = world_json[:180]
    return f"Task:{pub['family']} E:{pub['evidence_epoch']}\nW:{world_json}"


def format_base_prompt(task: dict[str, Any]) -> str:
    """Single-attempt student prompt (contains zero split/pool/target leaks)."""
    return f"{compact_world_text(task)}\nJSON:"


def format_refinement_prompt(
    task: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    include_verifier: bool = False,
) -> str:
    """Autoregressive refinement prompt carrying prior candidate(s) and optional verifier feedback."""
    lines = [compact_world_text(task)]
    for idx, step in enumerate(history, 1):
        cand_str = canonical_json(step["candidate"])
        if include_verifier:
            status = "PASS" if step["passed"] else f"FAIL:{step['code']}"
            lines.append(f"Try{idx}:{cand_str} [{status}]")
        else:
            lines.append(f"Try{idx}:{cand_str}")
    lines.append("NextJSON:" if not include_verifier else "FixOrKeepJSON:")
    return "\n".join(lines)


def format_candidate(candidate: dict[str, Any]) -> str:
    return canonical_json(candidate)


def verify_candidate_exact(task: dict[str, Any], candidate: Any) -> tuple[bool, str]:
    """Run the exact environment-owned verifier on a candidate object."""
    try:
        passed, code = _check_candidate(task["family"], task["input"], candidate)
        return bool(passed), str(code)
    except Exception:
        return False, "verifier_exception"


def parse_json_candidate(text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract the first balanced JSON object from open-ended model output."""
    start = text.find("{")
    if start < 0:
        return None, "no_json_object"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = text[start : i + 1]
                    try:
                        obj = json.loads(snippet)
                        if isinstance(obj, dict):
                            return obj, "parsed"
                        return None, "non_object_json"
                    except json.JSONDecodeError:
                        return None, "json_decode_error"
    return None, "unclosed_json"


def task_root_digest(task: dict[str, Any]) -> str:
    return sha256_json({"task_id": task["task_id"], "lineage_id": task["lineage_id"]})
