"""Independent integer replay of CATLOOP-11 finite depth receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SCALE = 1_000_000
DEPTH = 64


def label(word: list[int]) -> int:
    bit = 0
    for op in word:
        if op == 2:
            bit ^= 1
        elif op >= 3:
            bit = 0
    return bit


def predict(q: list[int], word: list[int]) -> int:
    n, d = 0, 1
    for op in word:
        a, b = q[2 * op:2 * op + 2]
        n, d = a * d + (b - a) * n, d * SCALE
    return int(2 * n >= d)


def certificate(q: list[int], depth: int = DEPTH) -> tuple[list[bool], int]:
    if len(q) != 10 or any(type(v) is not int or not 0 <= v <= SCALE for v in q):
        raise ValueError("invalid quantized endpoints")
    if type(depth) is not int or not 1 <= depth <= DEPTH:
        raise ValueError("depth outside audit contract")
    states: dict[int, tuple[int, int]] = {0: (0, 0)}
    d = 1
    valid = []
    for _ in range(depth):
        candidates: dict[int, list[int]] = {0: [], 1: []}
        for bit, bounds in states.items():
            for op in range(5):
                dest = bit ^ 1 if op == 2 else 0 if op >= 3 else bit
                a, b = q[2 * op:2 * op + 2]
                candidates[dest].extend(a * d + (b - a) * n for n in bounds)
        states = {bit: (min(v), max(v)) for bit, v in candidates.items() if v}
        d *= SCALE
        valid.append(2 * states[0][1] < d <= 2 * states[1][0])
    first = next((i for i, ok in enumerate(valid) if not ok), depth)
    return valid, first


def audit(receipt: dict) -> dict:
    if receipt["schema"] != "catloop.counterexample.pilot.v1":
        raise ValueError("unexpected schema")
    cfg = receipt["config"]
    seeds = [211, 223, 239, 251, 263, 277, 293, 307]
    arms = ["fixed_balanced", "yoked_random", "yoked_hard_mining", "counterexample"]
    if cfg["scale"] != SCALE or cfg["certDepth"] != DEPTH:
        raise ValueError("unexpected certificate contract")
    if cfg["seeds"] != seeds or cfg["arms"] != arms:
        raise ValueError("unexpected experiment grid")
    if (cfg["warmup"], cfg["rounds"], cfg["batch"]) != (64, 192, 16):
        raise ValueError("unexpected selected-label budget")
    seen = {}
    failures = []
    for row in receipt["results"]:
        key = (row["seed"], row["arm"])
        if key in seen or key[0] not in seeds or key[1] not in arms:
            raise ValueError("duplicate or unexpected cell")
        if row["selectedLabels"] != 4096:
            raise ValueError("label budget mismatch")
        q = row["endpoints"]
        flags, depth = certificate(q)
        if row["depth"] != depth or row["certifiedAtDepth"] != flags:
            raise ValueError("certificate mismatch")
        witness = row["firstFailure"]
        if depth < DEPTH:
            if not isinstance(witness, dict):
                raise ValueError("missing witness")
            word = witness["word"]
            if (not isinstance(word, list) or len(word) != depth + 1
                    or any(type(op) is not int or not 0 <= op < 5 for op in word)):
                raise ValueError("invalid witness word")
            y, pred = label(word), predict(q, word)
            if y == pred or witness["y"] != y or witness["predicted"] != pred:
                raise ValueError("witness replay mismatch")
            if witness["depth"] != depth + 1:
                raise ValueError("wrong witness depth")
            failures.append({"seed": key[0], "arm": key[1], "word": word, "label": y,
                             "prediction": pred, "split": "development", "training_ready": False})
        elif witness is not None:
            raise ValueError("unexpected witness at cap")
        seen[key] = row
    if set(seen) != {(s, a) for s in seeds for a in arms}:
        raise ValueError("incomplete grid")
    paired = []
    for seed in seeds:
        a = seen[seed, "counterexample"]
        b = seen[seed, "yoked_random"]
        c = seen[seed, "yoked_hard_mining"]
        if not a["adaptiveTokens"] == b["adaptiveTokens"] == c["adaptiveTokens"]:
            raise ValueError("selected-token yoking mismatch")
        paired.append({"seed": seed, "witness_depth": a["depth"],
                       "random_depth": b["depth"], "difference": a["depth"] - b["depth"]})
    return {"schema": "datagoblin.catloop.counterexample_audit.v1",
            "verified_cells": len(seen), "verified_first_failures": len(failures),
            "depth_cap": DEPTH, "paired": paired, "development_failures": failures,
            "training_ready": False,
            "scope": ("Exact finite certificate replay; token counts are receipt assertions; "
                      "no retraining or confirmation.")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.input.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("receipt byte limit")
    raw = args.input.read_bytes()
    result = audit(json.loads(raw))
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "development_failures"}))


if __name__ == "__main__":
    main()
