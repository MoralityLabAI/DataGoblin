"""Steward-side two-turn release and scoring for an external DG-META-02 driver."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datagoblin.training_gym.meta_neural import ARMS, HOLDOUT, features

SYSTEM = ("Choose one untried loop design to maximize diagnostic accuracy within the budget. "
          "Features: length/16, baseline accuracy, first-loop accuracy, loss/4, norm/8, "
          "state-swap accuracy drop. Output JSON with key try. No promotion authority.")


def load_roots(run):
    rows = [json.loads(p.read_text()) for p in sorted(run.glob("root-dev-*.json"))]
    rows = [r for r in rows if r["split"] == "dev" and set(r["arms"]) == set(ARMS)]
    if not rows or len({r["root"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate complete development roots")
    return rows


def initial(row):
    return {"residual": row["arms"]["residual"]["diag"]["acc"]}


def request(row, seen):
    observation = {"diagnostics": features(row, True), "observed": seen,
                   "remaining": [a for a in ARMS if a not in seen], "requests_left": 3 - len(seen)}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(observation)}]
    binding = json.dumps([row["root"], messages], sort_keys=True)
    task_id = hashlib.sha256(binding.encode()).hexdigest()
    return {"task_id": task_id, "messages": messages}


def predictions(path, allowed):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if set(row) != {"task_id", "try"} or row["task_id"] not in allowed or row["task_id"] in result:
            raise ValueError("invalid prediction schema, unknown or duplicate task ID")
        result[row["task_id"]] = row["try"]
    return result


def write_jsonl(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def first_requests(rows):
    return [request(row, initial(row)) for row in rows]


def advance(rows, first):
    requests = first_requests(rows)
    guesses = predictions(first, {r["task_id"] for r in requests})
    cases = []
    for row, req in zip(rows, requests, strict=True):
        seen = initial(row)
        arm = guesses.get(req["task_id"])
        if arm in ARMS[1:]:
            seen[arm] = row["arms"][arm]["diag"]["acc"]
            cases.append((row, seen, request(row, seen)))
    return cases


def score(rows, first, second):
    cases = advance(rows, first)
    guesses = predictions(second, {req["task_id"] for _, _, req in cases})
    completed = {}
    for row, seen, req in cases:
        arm = guesses.get(req["task_id"])
        if arm in ARMS and arm not in seen:
            seen[arm] = row["arms"][arm]["diag"]["acc"]
            selected = max(seen, key=seen.get)
            completed[row["root"]] = {"selected": selected, "actions": list(seen)[1:],
                                      "score": row["arms"][selected]["score"]}
    records = []
    for row in rows:
        outcome = completed.get(row["root"], {"selected": None, "actions": [], "score": 0.0})
        records.append({"root": row["root"], "family": row["family"], "valid": row["root"] in completed,
                        **outcome, "regret": max(a["score"] for a in row["arms"].values()) - outcome["score"]})
    panels = {}
    for name in ("in_family", "heldout_family"):
        group = [r for r in records if (r["family"] in HOLDOUT) == (name == "heldout_family")]
        panels[name] = {"n": len(group), "valid": sum(r["valid"] for r in group),
                        "mean_score": sum(r["score"] for r in group) / len(group) if group else None}
    return {"promotion_authorized": False, "panels": panels, "rows": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("stage", "advance", "score"))
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--first", type=Path)
    p.add_argument("--second", type=Path)
    a = p.parse_args()
    rows = load_roots(a.run)
    if a.phase == "stage":
        write_jsonl(a.out, first_requests(rows))
    elif a.phase == "advance" and a.first:
        write_jsonl(a.out, [req for _, _, req in advance(rows, a.first)])
    elif a.phase == "score" and a.first and a.second:
        with a.out.open("x") as f:
            json.dump(score(rows, a.first, a.second), f, indent=2)
    else:
        p.error("advance requires --first; score requires --first and --second")


if __name__ == "__main__":
    main()
