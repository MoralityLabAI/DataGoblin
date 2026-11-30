"""GEN-08: paired latent-state transfer across different problem representations."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from Agonist.genesis01 import FREE, LOW, FreeProvider, grade_reason, sft_row
from Agonist.tinker_gym import Journal, canonical, digest

VERSION = "genesis08.v1"
DOMAINS = ("array", "graph", "register")
CAP = 512
NODES = 8
ACTIONS = ("amber", "blue", "coral", "dusk")


def task_at(split, i):
    if split not in {"train", "dev", "fixture"}:
        raise ValueError("invalid namespace")
    root = digest([VERSION, split, i])
    rng = random.Random(int(root[:16], 16))
    # Train uses short programs only; development includes held-out longer ones.
    long = split != "train" and i % 2 == 1
    count = rng.randint(18, 24) if long else rng.randint(5, 9)
    tables = {}
    for action in ACTIONS:
        perm = list(range(NODES))
        rng.shuffle(perm)
        tables[action] = perm
    program = [rng.choice(ACTIONS) for _ in range(count)]
    start = rng.randrange(NODES)
    x = start
    for action in program:
        x = tables[action][x]
    return {"root": root, "split": split, "tables": tables, "program": program,
            "start": start, "answer": x, "band": "long" if long else "short"}


def problem(task, domain):
    if domain not in DOMAINS:
        raise ValueError("unknown representation")
    tables = task["tables"]
    if domain == "array":
        return {"representation": "array transformations", "tables": tables,
                "start": task["start"], "program": task["program"],
                "rule": "For each name in program, x=tables[name][x] (zero-based)."}
    if domain == "graph":
        edges = [[state, action, dest] for action in ACTIONS
                 for state, dest in enumerate(tables[action])]
        # Use a deterministic unrelated order, not grouped by label or source.
        random.Random(int(digest([task["root"], domain])[:16], 16)).shuffle(edges)
        return {"representation": "labeled directed graph", "edges": edges,
                "initial_vertex": task["start"], "walk_labels": task["program"],
                "rule": "Each edge is [source,label,destination]. Start at initial_vertex "
                        "and follow each label in walk_labels in order."}
    return {"representation": "register machine",
            "cases": {str(state): {a: tables[a][state] for a in ACTIONS}
                      for state in range(NODES)},
            "initial_register": task["start"], "instructions": task["program"],
            "rule": "Each instruction is a name. Replace the register with "
                    "cases[current register as a string][instruction]."}


def prompt(task, domain):
    return canonical({"problem": problem(task, domain),
                      "instruction": "Return JSON with integer answer, the final state."})


def training_rows(tasks, arm):
    if arm not in {"array", "graph", "mixed"}:
        raise ValueError("unrecognized training arm")
    if any(t["split"] != "train" for t in tasks):
        raise ValueError("training requires train roots")
    return [sft_row(t, prompt(t, ("array", "graph")[i % 2] if arm == "mixed" else arm),
                    {"answer": t["answer"]})
            for i, t in enumerate(tasks)]


def run_transfer(provider, ntrain, ndev):
    if not 4 <= ntrain <= 64 or not 4 <= ndev <= 64 or ntrain % 2:
        raise ValueError("even train size and bounded evaluation required")
    train = [task_at("train", i) for i in range(ntrain)]
    dev = [task_at("dev", i) for i in range(ndev)]
    arms = {"base": None}
    for arm in ("array", "graph", "mixed"):
        arms[arm] = provider.fit("transfer:" + arm, training_rows(train, arm))
    records = []
    for task in dev:
        for domain in DOMAINS:
            for arm, snapshot in arms.items():
                out = provider.sample(f"transfer:{arm}:{domain}:{task['root']}",
                                      prompt(task, domain), LOW, CAP, snapshot)
                records.append({"root": task["root"], "arm": arm, "domain": domain,
                                "band": task["band"], "correct": grade_reason(task, out["object"]),
                                "clean": out["clean"], "input_tokens": out["input_tokens"],
                                "output_tokens": out["output_tokens"]})
    return {"status": "complete", "train_roots": [t["root"] for t in train],
            "records": records}


def fixture():
    roots = set()
    for split in ("train", "dev", "fixture"):
        for i in range(64):
            t = task_at(split, i)
            assert t["root"] not in roots
            roots.add(t["root"])
            assert all(sorted(p) == list(range(NODES)) for p in t["tables"].values())
            assert len({prompt(t, d) for d in DOMAINS}) == 3
            assert all("answer" not in problem(t, d) for d in DOMAINS)
            assert t["band"] == ("long" if split != "train" and i % 2 else "short")
    return {"status": "fixture_pass", "roots": len(roots), "provider_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "transfer"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--accept-storage-charges", action="store_true")
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--dev", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "fixture":
        print(canonical(fixture()))
        return
    if not args.live or not args.accept_storage_charges or not args.out:
        parser.error("live mode requires --live --accept-storage-charges --out")
    if not 4 <= args.train <= 64 or not 4 <= args.dev <= 64 or args.train % 2:
        parser.error("even train size and bounded evaluation required")
    journal = Journal(args.out, "clean")
    journal.event("genesis:contract", {"version": VERSION, "mode": args.mode, "model": FREE,
                                       "train": args.train, "dev": args.dev, "cap": CAP,
                                       "domains": list(DOMAINS)})
    result = run_transfer(FreeProvider(journal), args.train, args.dev)
    journal.event("genesis:result", result)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(canonical({"status": result["status"], "journal": journal.summary()}))


if __name__ == "__main__":
    main()
