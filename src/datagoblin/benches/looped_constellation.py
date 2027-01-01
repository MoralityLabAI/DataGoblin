"""Looped Model Constellation verification bench (v0 offline smoke).

Crosswalk: verify module interface and terminal task result independently; compare
cheap rules, no-module, fixed-compute and matched controls; distinguish toy
construction from mature neural transfer. Offline, deterministic, CPU only.
No promotion metric; receipts are hash-checked evidence records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

BENCH_VERSION = "looped-constellation-v0"


# ---------- independent family solvers (cheap rules control + oracle recompute) ----------

def solve_modular(prompt: str) -> str | None:
    m = re.search(r"remainder when (\d+) times (\d+) is divided by (\d+)", prompt)
    if not m:
        return None
    a, b, mod = (int(x) for x in m.groups())
    return str((a * b) % mod)


FAMILY_SOLVERS: dict[str, Callable[[str], str | None]] = {"modular": solve_modular}


def independent_recompute(family: str, prompt: str) -> str | None:
    solver = FAMILY_SOLVERS.get(family)
    return solver(prompt) if solver else None


# ---------- arms ----------

def arm_cheap_rules(task: dict) -> dict:
    ans = independent_recompute(task["family"], task["prompt"])
    return {"answer": ans, "visits": 0, "boundary": None, "provenance": "cheap_rules"}


def arm_no_module(task: dict) -> dict:
    # single-visit direct readout: abstain (no looped module present)
    return {"answer": None, "visits": 1, "boundary": None, "provenance": "no_module"}


def arm_fixed_compute(task: dict) -> dict:
    # budget-matched non-recurrent control: same calls, no carried state across visits
    return {"answer": None, "visits": 2, "boundary": None, "provenance": "fixed_compute"}


def arm_toy_module(task: dict) -> dict:
    # scripted looped module, toy construction: echoes carried state, no trained weights
    visits = 3
    boundary = {"planned_visits": visits, "realized_visits": visits,
                "carried_state_placement": "echo", "clock": "fixed",
                "weights_receipt": None}
    return {"answer": None, "visits": visits, "boundary": boundary, "provenance": "toy_module"}


ARMS = {"cheap_rules": arm_cheap_rules, "no_module": arm_no_module,
        "fixed_compute": arm_fixed_compute, "toy_module": arm_toy_module}


# ---------- verification ----------

def verify_interface(record: dict) -> dict:
    if record.get("boundary") is None:
        return {"interface_ok": True, "note": "no boundary module present"}
    b = record["boundary"]
    ok = (isinstance(b.get("planned_visits"), int) and isinstance(b.get("realized_visits"), int)
          and b.get("carried_state_placement") and b.get("clock"))
    return {"interface_ok": bool(ok), "fields": sorted(b.keys())}


def verify_terminal(task: dict, record: dict, oracle: str | None) -> dict:
    ans = record.get("answer")
    match = (ans is not None and oracle is not None and str(ans).strip() == str(oracle).strip())
    recompute = independent_recompute(task["family"], task["prompt"])
    recompute_agrees = (recompute is None) or (oracle is not None and str(recompute).strip() == str(oracle).strip())
    return {"matches_oracle": bool(match), "oracle_recompute_agrees": bool(recompute_agrees),
            "abstained": ans is None}


def distinguish_toy(records: list) -> dict:
    trained = [r for r in records if r.get("boundary") and r["boundary"].get("weights_receipt")]
    toy = [r for r in records if r.get("provenance") == "toy_module"]
    return {"mature_neural_transfer_present": bool(trained),
            "toy_flagged": [r["provenance"] for r in toy]}


def run_bench(tasks: list, oracles: dict, arms: list | None = None) -> dict:
    arms = arms or list(ARMS)
    results = []
    for task in tasks[:12]:
        oracle = oracles.get(task["root_id"])
        oracle_text = oracle.get("answer_text") if isinstance(oracle, dict) else oracle
        for name in arms:
            rec = ARMS[name](task)
            iv = verify_interface(rec)
            tv = verify_terminal(task, rec, oracle_text)
            results.append({"root_id": task["root_id"], "family": task["family"],
                            "split": task.get("split"), "arm": name,
                            "interface": iv, "terminal": tv,
                            "provenance": rec["provenance"]})
    summary = {}
    for name in arms:
        rows = [r for r in results if r["arm"] == name]
        match = sum(1 for r in rows if r["terminal"]["matches_oracle"])
        abstain = sum(1 for r in rows if r["terminal"]["abstained"])
        iface_bad = sum(1 for r in rows if not r["interface"]["interface_ok"])
        summary[name] = {"episodes": len(rows), "terminal_matches": match,
                         "abstained": abstain, "interface_failures": iface_bad}
    toy = distinguish_toy([{"provenance": r["provenance"], "boundary": r["interface"]} for r in results])
    receipt = {"bench": BENCH_VERSION, "arms": summary, "toy_vs_mature": toy,
               "rows": results}
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    receipt["receipt_sha256"] = digest
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arms", default="")
    args = p.parse_args()
    with open(args.tasks, encoding="utf-8") as handle:
        tasks = [json.loads(line) for line in handle if line.strip()]
    oracles = {}
    with open(args.oracle, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            oracles[row["root_id"]] = row
    arms = args.arms.split(",") if args.arms else None
    receipt = run_bench(tasks, oracles, arms)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(receipt, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"arms": receipt["arms"], "receipt_sha256": receipt["receipt_sha256"][:16]}, indent=1))


if __name__ == "__main__":
    main()
