"""GEN-05: finite specialist population, with independently scored tradeoffs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from Agonist.genesis01 import FREE, LOW, FreeProvider, grade_reason, reason_prompt, sft_row
from Agonist.genesis06 import FAMILIES, task_at
from Agonist.tinker_gym import Journal, canonical, digest

VERSION = "genesis05.v1"
CAP = 512
ARMS = ("affine", "pointer", "mixed", "mixed_certificate")


def training_population(count):
    if not 4 <= count <= 32 or count % 4:
        raise ValueError("count must be a multiple of four in 4..32")
    pools = {
        family: [task_at("train", family, ("short", "medium")[i % 2], 20000 + i)
                 for i in range(count)]
        for family in FAMILIES
    }
    mixed = [pools[family][i] for i in range(count // 2) for family in FAMILIES]
    tasks = {"affine": pools["affine"], "pointer": pools["pointer"],
             "mixed": mixed, "mixed_certificate": mixed}
    rows = {}
    for arm, group in tasks.items():
        rows[arm] = []
        for t in group:
            target = {"answer": t["answer"]}
            if arm == "mixed_certificate":
                target["certificate"] = t["certificate"]
            rows[arm].append(sft_row(t, reason_prompt(t), target))
    return tasks, rows


def panel(split, count):
    if split not in {"calibration", "transfer"} or not 2 <= count <= 32 or count % 2:
        raise ValueError("invalid evaluation panel")
    offset = 30000 if split == "calibration" else 40000
    bands = ("short", "medium") if split == "calibration" else ("medium", "long")
    return [task_at("dev", family, bands[i % 2], offset + i)
            for family in FAMILIES for i in range(count)]


def profiles(records):
    """Descriptive Pareto fronts; no selection, deployment, or new fit."""
    arms = sorted({r["arm"] for r in records})
    result = {}
    for arm in arms:
        data = [r for r in records if r["arm"] == arm]
        keys = sorted({(r["family"], r["band"]) for r in data})
        vector = {}
        for family, band in keys:
            cell = [r for r in data if (r["family"], r["band"]) == (family, band)]
            vector[f"{family}:{band}"] = sum(r["correct"] for r in cell) / len(cell)
        result[arm] = {"accuracy_by_cell": vector,
                       "mean_generated_tokens": sum(r["output_tokens"] for r in data) / len(data)}
    for arm, a in result.items():
        x = list(a["accuracy_by_cell"].values()) + [-a["mean_generated_tokens"]]
        dominated_by = []
        for other, b in result.items():
            if other == arm:
                continue
            y = list(b["accuracy_by_cell"].values()) + [-b["mean_generated_tokens"]]
            if all(v >= u for u, v in zip(x, y, strict=True)) and any(
                v > u for u, v in zip(x, y, strict=True)
            ):
                dominated_by.append(other)
        a["dominated_by"] = dominated_by
        a["pareto_nondominated"] = not dominated_by
    return result


def run_population(provider, count, per_family):
    tasks, rows = training_population(count)
    arms = {"base": None}
    lineage = {"base": {"parent": None, "training_roots": []}}
    for arm in ARMS:
        arms[arm] = provider.fit("population:" + arm, rows[arm])
        lineage[arm] = {"parent": "base", "training_roots": [t["root"] for t in tasks[arm]],
                        "dataset_sha256": digest(rows[arm]), "row_count": len(rows[arm]),
                        "training_recipe": arm}
    records = []
    for split in ("calibration", "transfer"):
        for t in panel(split, per_family):
            for arm, sampler in arms.items():
                out = provider.sample(f"population:{split}:{arm}:{t['root']}",
                                      reason_prompt(t), LOW, CAP, sampler)
                records.append({"root": t["root"], "panel": split, "family": t["family"],
                                "band": t["band"], "arm": arm, "correct": grade_reason(t, out["object"]),
                                "clean": out["clean"], "input_tokens": out["input_tokens"],
                                "output_tokens": out["output_tokens"]})
    return {"status": "complete", "lineage": lineage, "records": records,
            "profiles": {name: profiles([r for r in records if r["panel"] == name])
                         for name in ("calibration", "transfer")}}


def fixture():
    tasks, rows = training_population(16)
    assert all(len(v) == 16 for v in rows.values())
    assert tasks["mixed"] == tasks["mixed_certificate"]
    assert all(t["family"] == "affine" for t in tasks["affine"])
    assert all(t["family"] == "pointer" for t in tasks["pointer"])
    train = {t["root"] for group in tasks.values() for t in group}
    cal = {t["root"] for t in panel("calibration", 8)}
    transfer = {t["root"] for t in panel("transfer", 8)}
    assert train.isdisjoint(cal | transfer) and cal.isdisjoint(transfer)
    return {"status": "fixture_pass", "unique_train_roots": len(train),
            "calibration_roots": len(cal), "transfer_roots": len(transfer), "provider_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "population"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--accept-storage-charges", action="store_true")
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--per-family", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "fixture":
        print(canonical(fixture()))
        return
    if not args.live or not args.accept_storage_charges or not args.out:
        parser.error("live mode requires --live --accept-storage-charges --out")
    if not 4 <= args.train <= 32 or args.train % 4 or not 2 <= args.per_family <= 32 or args.per_family % 2:
        parser.error("invalid bounded population dimensions")
    journal = Journal(args.out, "clean")
    journal.event("genesis:contract", {"version": VERSION, "mode": args.mode, "model": FREE,
                                       "train": args.train, "per_family": args.per_family,
                                       "arms": list(ARMS), "cap": CAP})
    result = run_population(FreeProvider(journal), args.train, args.per_family)
    journal.event("genesis:result", result)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(canonical({"status": result["status"], "journal": journal.summary()}))


if __name__ == "__main__":
    main()
