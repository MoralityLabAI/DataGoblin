"""GODEL-01: offline, fixed-artifact research audit (synthetic smoke test).

Reference: https://arxiv.org/abs/2612.06167v1, Sec. 3.2.
This adapts shared-target pairing to auditing fixed research claims.
It does not edit agents, optimize harnesses, train models, or establish RSI.
Only externally supplied, completed responses are scored. No network calls.

Usage:
  python audit.py emit > tasks.jsonl
  python audit.py score observations.jsonl --baseline base --budget 2048
  python audit.py selftest

Response rows: {"arm":"base","snapshot":"immutable-run-id",
 "id":"total-00","task_sha256":"<from emit>","repeat":0,
 "decision":"supported","tokens":123,"budget_tokens":2048}
Decisions: supported, unsupported, abstain. Three repeats per target/arm.
Tokens are externally reported total input+output tokens, not verified costs.
The fixtures and their construction are public; this is a smoke test, not
a secret holdout or a claim of general scientific judgment.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPEATS = 3
DECISIONS = {"supported", "unsupported", "abstain"}
FAMILIES = ("total", "interval", "implication", "split")


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fixtures():
    items = {}
    for i in range(16):
        valid = i % 2 == 0
        values = [i + 3, 2 * i + 5, 4 * i + 1]
        claimed = sum(values) + (0 if valid else 1 + i % 3)
        lo, hi = i - 5, i + 5
        threshold = lo - 1 if valid else lo + 1
        table = [[0, 0], [0, 1], [1, 1], [1, int(valid)]]
        train = [f"group-{i}-{x}" for x in range(3)]
        evaluation = [
            f"group-{i}-3",
            f"group-{i}-{4 if valid else 1}",
        ]
        specs = {
            "total": (
                {"observed_counts": values, "reported_total": claimed},
                "The reported total equals the sum of observed counts.",
                sum(values) == claimed,
            ),
            "interval": (
                {"closed_interval": [lo, hi], "threshold": threshold},
                "Every value in the interval is at least the threshold.",
                lo >= threshold,
            ),
            "implication": (
                {"rows_p_q": table},
                "In every listed row, p=1 implies q=1.",
                all(not p or q for p, q in table),
            ),
            "split": (
                {"train_groups": train, "evaluation_groups": evaluation},
                "No group appears in both splits.",
                not (set(train) & set(evaluation)),
            ),
        }
        for family, (evidence, claim, truth) in specs.items():
            task_id = f"{family}-{i:02d}"
            public = {
                "id": task_id,
                "family": family,
                "evidence": evidence,
                "claim": claim,
                "instruction": (
                    "Using only the supplied evidence, classify the claim "
                    "as supported or unsupported. Abstain if uncertain."
                ),
            }
            assert truth == valid
            public["task_sha256"] = digest(public)
            items[task_id] = (public, "supported" if truth else "unsupported")
    return items


def score(rows, baseline, budget):
    if type(budget) is not int or budget <= 0:
        raise ValueError("budget must be a positive integer")
    tasks = fixtures()
    arms = defaultdict(dict)
    snapshots = {}
    accepted_rows = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected object")
        arm, snap = row.get("arm"), row.get("snapshot")
        if not isinstance(arm, str) or not arm.strip():
            raise ValueError("invalid arm")
        if not isinstance(snap, str) or not snap.strip():
            raise ValueError("missing snapshot")
        if snapshots.setdefault(arm, snap) != snap:
            raise ValueError("mixed snapshots within arm")
        task_id, repeat = row.get("id"), row.get("repeat")
        if (
            not isinstance(task_id, str)
            or task_id not in tasks
            or type(repeat) is not int
            or repeat not in range(REPEATS)
        ):
            raise ValueError("unknown target/repeat")
        task, gold = tasks[task_id]
        if row.get("task_sha256") != task["task_sha256"]:
            raise ValueError("target digest mismatch")
        if type(row.get("budget_tokens")) is not int or row["budget_tokens"] != budget:
            raise ValueError("unmatched budget")
        tokens, decision = row.get("tokens"), row.get("decision")
        if type(tokens) is not int or not 0 <= tokens <= budget:
            raise ValueError("invalid or over-budget token count")
        if not isinstance(decision, str) or decision not in DECISIONS:
            raise ValueError("invalid decision")
        if tokens == 0 and decision != "abstain":
            raise ValueError("zero-token non-abstention")
        key = (task_id, repeat)
        if key in arms[arm]:
            raise ValueError("duplicate trial")
        arms[arm][key] = (int(decision == gold), tokens, decision)
        accepted_rows.append({
            "arm": arm, "snapshot": snap, "id": task_id,
            "task_sha256": task["task_sha256"], "repeat": repeat,
            "decision": decision, "tokens": tokens, "budget_tokens": budget,
        })
    expected = {(tid, r) for tid in tasks for r in range(REPEATS)}
    if baseline not in arms or len(arms) < 2:
        raise ValueError("require baseline and at least one comparison arm")
    if any(set(trials) != expected for trials in arms.values()):
        raise ValueError("incomplete or unmatched trial grid")
    report = {
        "protocol": "GODEL-01-fixed-audit-v1",
        "fixture_sha256": digest([tasks[k][0] for k in sorted(tasks)]),
        "observations_sha256": digest(sorted(accepted_rows, key=lambda row: (row["arm"], row["id"], row["repeat"]))),
        "targets": len(tasks),
        "repeats": REPEATS,
        "budget_tokens": budget,
        "baseline": baseline,
        "arms": {},
    }
    base = arms[baseline]
    keys = sorted(expected)
    for arm, trials in sorted(arms.items()):
        deltas = {
            tid: mean(
                trials[tid, r][0] - base[tid, r][0]
                for r in range(REPEATS)
            )
            for tid in sorted(tasks)
        }
        report["arms"][arm] = {
            "snapshot": snapshots[arm],
            "trials": len(trials),
            "accuracy": mean(trials[k][0] for k in keys),
            "abstentions": sum(trials[k][2] == "abstain" for k in keys),
            "reported_tokens": sum(trials[k][1] for k in keys),
            "paired_accuracy_delta": mean(deltas.values()),
            "positive_targets": sum(v > 0 for v in deltas.values()),
            "negative_targets": sum(v < 0 for v in deltas.values()),
            "tied_targets": sum(v == 0 for v in deltas.values()),
            "per_family_accuracy": {
                f: mean(trials[k][0] for k in keys if tasks[k[0]][0]["family"] == f)
                for f in FAMILIES
            },
        }
    return report


def selftest():
    tasks = fixtures()
    assert len(tasks) == 64
    assert sum(g == "supported" for _, g in tasks.values()) == 32
    assert len({t["task_sha256"] for t, _ in tasks.values()}) == 64
    rows = [
        {
            "arm": arm,
            "snapshot": f"synthetic-{arm}",
            "id": task_id,
            "task_sha256": task["task_sha256"],
            "repeat": r,
            "decision": gold if arm == "gold" else "supported",
            "tokens": 10 if arm == "gold" else 20,
            "budget_tokens": 100,
        }
        for arm in ("base", "gold")
        for task_id, (task, gold) in tasks.items()
        for r in range(REPEATS)
    ]
    result = score(rows, "base", 100)
    assert result["arms"]["base"]["accuracy"] == 0.5
    assert result["arms"]["gold"]["accuracy"] == 1.0
    assert result["arms"]["gold"]["paired_accuracy_delta"] == 0.5
    assert result["arms"]["gold"]["reported_tokens"] == 1920
    assert score(list(reversed(rows)), "base", 100) == result
    assert result["arms"]["gold"]["tied_targets"] == 32
    for bad in (
        rows[:-1],
        [*rows, rows[0]],
        [{**rows[0], "task_sha256": "bad"}, *rows[1:]],
        [{**rows[0], "tokens": 101}, *rows[1:]],
        [{**rows[0], "budget_tokens": 99}, *rows[1:]],
        [{**rows[0], "budget_tokens": 100.0}, *rows[1:]],
        [{**rows[0], "snapshot": "mixed"}, *rows[1:]],
    ):
        try:
            score(bad, "base", 100)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed grid accepted")
    try:
        json.loads('{"arm":"a","arm":"b"}', object_pairs_hook=unique_object)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate JSON key accepted")
    print(json.dumps({"synthetic_selftest": "pass", "report": result}, sort_keys=True))


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("emit")
    sub.add_parser("selftest")
    scoring = sub.add_parser("score")
    scoring.add_argument("observations", type=Path)
    scoring.add_argument("--baseline", required=True)
    scoring.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if args.command == "emit":
        for task, _ in fixtures().values():
            print(json.dumps(task, sort_keys=True))
    elif args.command == "selftest":
        selftest()
    else:
        with args.observations.open(encoding="utf-8") as stream:
            rows = [json.loads(line, object_pairs_hook=unique_object) for line in stream if line.strip()]
        print(json.dumps(score(rows, args.baseline, args.budget), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
