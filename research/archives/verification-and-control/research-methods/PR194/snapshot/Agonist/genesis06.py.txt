"""GEN-06: one-round verified failure-driven curriculum selection."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from Agonist.genesis01 import FREE, LOW, FreeProvider, grade_reason, reason_prompt, sft_row
from Agonist.tinker_gym import Journal, canonical, digest

VERSION = "genesis06.v1"
FAMILIES = ("affine", "pointer")
BANDS = ("short", "medium", "long")
CAP = 512


def task_at(split, family, band, index):
    if split not in {"train", "dev", "fixture"} or family not in FAMILIES or band not in BANDS:
        raise ValueError("invalid namespace")
    if split == "train" and band == "long":
        raise ValueError("long band reserved for transfer")
    root = digest([VERSION, split, family, band, index])
    rng = random.Random(int(root[:16], 16))
    steps = {"short": 4, "medium": 12, "long": 32}[band] + rng.randrange(4)
    if family == "affine":
        p = rng.choice([31, 43, 59, 71, 97])
        x = rng.randrange(p)
        ops = [[rng.randrange(1, p), rng.randrange(p)] for _ in range(steps)]
        public = {"start": x, "modulus": p, "operations": ops,
                  "rule": "For each [a,b], replace x by (a*x+b) modulo modulus."}
        trace = []
        for a, b in ops:
            x = (a * x + b) % p
            trace.append(x)
    else:
        n = 32
        nxt = [rng.randrange(n) for _ in range(n)]
        x = rng.randrange(n)
        public = {"start": x, "next": nxt, "steps": steps,
                  "rule": "Use zero-based indices. Repeat x=next[x] for steps iterations."}
        trace = []
        for _ in range(steps):
            x = nxt[x]
            trace.append(x)
    return {"root": root, "split": split, "family": family, "band": band,
            "public": public, "answer": x, "certificate": trace}


def select(pool, outcomes, per_cell, arm):
    if arm not in {"failure_first", "success_first", "uniform"}:
        raise ValueError("unknown arm")
    chosen = []
    for family in FAMILIES:
        for band in BANDS[:2]:
            cell = [t for t in pool if (t["family"], t["band"]) == (family, band)]
            if len(cell) < per_cell:
                raise ValueError("insufficient cell")
            if any(t["split"] != "train" for t in cell):
                raise ValueError("nontraining root in candidate pool")
            # A fixed hash permutation is shared across arms, independent of outcomes.
            cell.sort(key=lambda t: digest([VERSION, "permutation", t["root"]]))
            if arm == "failure_first":
                cell.sort(key=lambda t: outcomes[t["root"]])
            elif arm == "success_first":
                cell.sort(key=lambda t: not outcomes[t["root"]])
            chosen.extend(cell[:per_cell])
    return chosen


def run_curriculum(provider, per_cell=4, pool_per_cell=8, dev_per_cell=4):
    if not 1 <= per_cell <= pool_per_cell <= 16 or not 1 <= dev_per_cell <= 16:
        raise ValueError("invalid per-cell sizes")
    pool = [task_at("train", family, band, i)
            for family in FAMILIES for band in BANDS[:2] for i in range(pool_per_cell)]
    outcomes = {}
    pool_records = []
    for t in pool:
        out = provider.sample(f"curriculum:pool:{t['root']}", reason_prompt(t), LOW, CAP)
        ok = grade_reason(t, out["object"])
        outcomes[t["root"]] = ok
        pool_records.append({"root": t["root"], "family": t["family"], "band": t["band"],
                             "correct": ok, "clean": out["clean"],
                             "output_tokens": out["output_tokens"]})
    arms = {"base": None}
    selections = {}
    for arm in ("failure_first", "success_first", "uniform"):
        tasks = select(pool, outcomes, per_cell, arm)
        selections[arm] = [t["root"] for t in tasks]
    if set(selections["failure_first"]) == set(selections["success_first"]):
        return {"status": "insufficient_selection_contrast", "pool": pool_records,
                "selections": selections}
    for arm, roots in selections.items():
        by_root = {t["root"]: t for t in pool}
        tasks = [by_root[root] for root in roots]
        rows = [sft_row(t, reason_prompt(t), {"answer": t["answer"]}) for t in tasks]
        arms[arm] = provider.fit("curriculum:" + arm, rows)

    records = []
    for family in FAMILIES:
        for band in BANDS:
            for i in range(dev_per_cell):
                t = task_at("dev", family, band, i)
                for arm, sampler in arms.items():
                    out = provider.sample(f"curriculum:dev:{arm}:{t['root']}",
                                          reason_prompt(t), LOW, CAP, sampler)
                    records.append({"root": t["root"], "family": family, "band": band,
                                    "arm": arm, "correct": grade_reason(t, out["object"]),
                                    "clean": out["clean"], "input_tokens": out["input_tokens"],
                                    "output_tokens": out["output_tokens"]})
    return {"status": "complete", "pool": pool_records, "selections": selections,
            "records": records}


def fixture():
    roots = set()
    for split in ("train", "dev", "fixture"):
        for family in FAMILIES:
            for band in BANDS[:2] if split == "train" else BANDS:
                for i in range(16):
                    t = task_at(split, family, band, i)
                    assert t["root"] not in roots
                    roots.add(t["root"])
                    assert grade_reason(t, t, True)
                    assert not grade_reason(t, {"answer": t["answer"] + 1})
    return {"status": "fixture_pass", "roots": len(roots), "provider_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "curriculum"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--accept-storage-charges", action="store_true")
    parser.add_argument("--per-cell", type=int, default=4)
    parser.add_argument("--pool-per-cell", type=int, default=8)
    parser.add_argument("--dev-per-cell", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "fixture":
        print(canonical(fixture()))
        return
    if not args.live or not args.accept_storage_charges or not args.out:
        parser.error("live mode requires --live --accept-storage-charges --out")
    if not 1 <= args.per_cell <= args.pool_per_cell <= 16 or not 1 <= args.dev_per_cell <= 16:
        parser.error("invalid per-cell sizes")
    journal = Journal(args.out, "clean")
    journal.event("genesis:contract", {"version": VERSION, "mode": args.mode, "model": FREE,
                                       "per_cell": args.per_cell, "pool_per_cell": args.pool_per_cell,
                                       "dev_per_cell": args.dev_per_cell, "cap": CAP})
    result = run_curriculum(FreeProvider(journal), args.per_cell, args.pool_per_cell,
                            args.dev_per_cell)
    journal.event("genesis:result", result)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(canonical({"status": result["status"], "journal": journal.summary()}))


if __name__ == "__main__":
    main()
