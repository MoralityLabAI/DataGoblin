"""Generate and freeze the operator-owned FILT-LDT-17 finite-machine inventory."""
from __future__ import annotations

import argparse
import json
import secrets
from collections import Counter
from pathlib import Path

from training.rlt_gym.ldt35.gym import Machine

from .planner_bench import teacher
from .portfolio import minimize
from .rollout_audit import (
    MAX_MANIFEST,
    SCHEMA,
    canonical,
    inventory,
    read_bytes,
    semantic_fingerprint,
    sha,
    sha_field,
    train_config,
)

SIZES = {"train": 64, "dev": 32, "test": 32}  # The v1 auditor calls the confirmation split "test".
PROFILE = "filt-ldt-17.v1"


def freeze(path: Path, value: dict) -> str:
    raw = canonical(value).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(raw)
    path.chmod(0o400)
    return sha(raw)


def validate(path: Path, expected: str) -> list[dict]:
    """Verify the pinned inventory and train bytes without opening held-out configs."""
    raw = read_bytes(path, MAX_MANIFEST)
    if sha(raw) != sha_field(expected):
        raise ValueError("custody digest mismatch")
    entries, groups, actual = inventory(path)
    header = json.loads(raw)
    if (actual != expected or header.get("profile") != PROFILE
            or header.get("approval") != "pending_operator_approval"
            or header.get("training_ready") is not False):
        raise ValueError("unexpected custody profile")
    rows = list(entries.values())
    if Counter(row["split"] for row in rows) != SIZES:
        raise ValueError("incorrect split inventory")
    if len({root for root, _ in groups.values()}) != len(rows):
        raise ValueError("duplicate semantic fingerprint or lineage")
    train = []
    for row in rows:
        sha_field(row["config_sha256"])
        if row["split"] == "train":
            relative = f"train/{row['task_id']}.json"
            candidate = path.parent.resolve() / relative
            if row.get("config") != relative or candidate.resolve() != candidate:
                raise ValueError("unexpected train config location")
            train_config(path.parent, row)
            train.append(row)
        elif "config" in row:
            raise ValueError("held-out config location in capture inventory")
    panel = train[:8]
    if (header.get("capture_panel") != [row["task_id"] for row in panel]
            or sha(read_bytes(path, MAX_MANIFEST)) != actual):
        raise ValueError("capture panel or inventory changed")
    return panel


def generate(directory: Path, confirmation: Path) -> str:
    directory, confirmation = directory.resolve(), confirmation.resolve()
    if directory.is_relative_to(confirmation) or confirmation.is_relative_to(directory):
        raise ValueError("confirmation needs a separate operator directory")
    if directory.exists() or confirmation.exists():
        raise ValueError("both destinations must be fresh")
    directory.mkdir(mode=0o700)
    confirmation.mkdir(mode=0o700)
    entries: list[dict] = []
    semantics: set[str] = set()
    lineages: set[str] = set()
    for split, count in SIZES.items():
        base = confirmation if split == "test" else directory / split
        if split != "test":
            base.mkdir(mode=0o700)
        for index in range(count):
            while True:
                seed = secrets.token_bytes(32)
                lineage = sha(b"filt17-independent-draw:" + seed)
                cfg = teacher(int.from_bytes(seed, "big"))
                machine = cfg["teacher"]
                n = len(machine["Y"])
                alphabet = cfg["alphabet"]
                if n < 3 or alphabet > 4 or len(minimize(Machine.parse(machine, alphabet, n), alphabet).outputs) != n:
                    continue
                cfg.update(task_id=f"f17-{split}-{index:03d}", version="1", split=split, state_bound=n,
                           query_budget=128, symbol_budget=4096, max_word_length=32, tool_budget=96)
                fingerprint = semantic_fingerprint(cfg)
                if fingerprint not in semantics and lineage not in lineages:
                    break
            semantics.add(fingerprint)
            lineages.add(lineage)
            name = cfg["task_id"] + ".json"
            config_path = base / name
            digest = freeze(config_path, cfg)
            if sha(read_bytes(config_path, 65536)) != digest:
                raise ValueError("config persistence failed")
            row = {"task_id": cfg["task_id"], "version": "1", "split": split, "semantic_sha256": fingerprint,
                   "lineage_id": lineage, "config_sha256": digest}
            if split == "train":
                row["config"] = f"train/{name}"
            entries.append(row)
    manifest = {"schema": SCHEMA, "profile": PROFILE, "split_inventory_complete": True, "tasks": entries,
                "approval": "pending_operator_approval", "training_ready": False,
                "capture_panel": [r["task_id"] for r in entries[:8]]}
    # Publish the final name only after the existing auditor accepts all train bindings.
    pending = directory / "custody.pending"
    digest = freeze(pending, manifest)
    validate(pending, digest)
    pending.rename(directory / "custody.json")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--confirmation", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps({"manifest_sha256": generate(args.directory, args.confirmation),
                      "splits": SIZES, "approval": "pending_operator_approval"}))


if __name__ == "__main__":
    main()
