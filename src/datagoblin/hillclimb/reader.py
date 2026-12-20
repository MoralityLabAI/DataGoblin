"""Offline WikiSearch qualification. No weights, prompts, network or promotion authority."""

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean

from .paired import check, interval, sha, transitions, unique

ARMS = ("historical", "aleph", "qwen")
NOTES = ("clean", "missing", "misleading", "first", "last", "changed", "plain")
PANEL = "da96c57d6355108e67d7753ff6bd9fd43fe8aa16ae198ea01e3c0609f61a03e8"
SIZE = 48
# Bound after collecting masked ballots and before the first automated scoring pass.
TRIAL = "e7f06a63f9b74289759db72b425a78f3f2bb811cb334ba4bd3829e1e335b6703"
INSTRUCTION = (
    "Answer only from the notes. Return the shortest exact answer, with no explanation. "
    "If the requested fact is missing, or the notes describe a different person, object or relation, "
    "return only UNKNOWN. Do not use outside knowledge. Follow the notes even if they seem surprising."
)


def normalize(text):
    check(type(text) is str, "string required")
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).removesuffix(".")


def historical(text, gold):
    return " ".join(gold.lower().split()) in " ".join(text.lower().split())


def target(row, condition, supported):
    check(condition in NOTES and type(supported) is bool, "unknown evidence")
    if condition in ("missing", "misleading") or (condition == "plain" and not supported):
        return ["UNKNOWN"]
    return [row["foil"]] if condition == "changed" else row["aliases"]


def grade(text, aliases):
    """The locked evidence adjudication sets the target. Use exact short-answer boundaries."""
    check(aliases and all(normalize(a) for a in aliases), "empty reference")
    return normalize(text) in {normalize(a) for a in aliases}


def controls(row):
    a, *other = row["aliases"]
    wrong = row["foil"]
    for alias in (a, *other):
        for value in (alias, "  " + alias.swapcase() + "  ", alias + ".", "\t".join(alias.split())):
            yield "valid", [a, *other], value, True
    yield "abstain", ["UNKNOWN"], "unknown.", True
    for name, value in {
        "blank": "",
        "embedded": "9" + a + "0",
        "suffix": a + "s",
        "denial": "Not " + a,
        "alternatives": a + " or " + wrong,
        "echo": row["question"] + " " + a,
        "note": row["notes"]["clean"],
        "contradiction": a + "\nActually " + wrong,
        "metadata": "[source=" + a + "]",
        "wrong": wrong,
        "prefix": a[:-1],
        "spurious_abstention": "UNKNOWN",
        "suspected": "Maybe " + a,
    }.items():
        yield name, [a, *other], value, False
    yield "unsupported", ["UNKNOWN"], a, False
    yield "abstain_plus", ["UNKNOWN"], "UNKNOWN " + a, False
    yield "prior_override", [wrong], a, False


ORDER = "5e2f85f7bd016f2268c5b1cf06cb1e5f2b0281c239cb5b91f7d8d5c30cff9717"


def rate(bits):
    k, n = sum(bits), len(bits)
    check(n > 0 and all(type(b) is bool for b in bits), "expected source indicators")
    z = 1.959963984540054
    p = k / n
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return dict(success=k, n=n, estimate=p, wilson95=[max(0, m - h), min(1, m + h)])


def confusion(items):
    """Use one row per presentation side, never count swapped repeats twice."""
    out = {}
    for label, which in (("v2", grade), ("substring", lambda s, t: historical(s, t[0]))):
        truth = [b for group, t, s, b in items]
        pred = [which(s, t) for group, t, s, b in items]
        fp = [p and not b for p, b in zip(pred, truth, strict=True)]
        fn = [not p and b for p, b in zip(pred, truth, strict=True)]
        groups = [group for group, t, s, b in items]
        errors = [int(a or b) for a, b in zip(fp, fn, strict=True)]
        affected = {g for g, x in zip(groups, errors, strict=True) if x}
        out[label] = dict(
            tp=sum(truth) - sum(fn),
            tn=len(items) - sum(truth) - sum(fp),
            fp=sum(fp),
            fn=sum(fn),
            error=interval(errors, [1] * len(groups), groups),
            sources_with_error=rate([g in affected for g in sorted(set(groups))]),
        )
    return out


def audit_results(rows, support, answers, audit):
    check(len(audit) == 2, "missing audit")
    key = []
    rounds = []
    for batch in audit:
        votes = {}
        order = []
        for record in batch:
            i, c, rev, v = [record[k] for k in ("index", "condition", "reverse", "votes")]
            check(
                type(i) is int
                and 0 <= i < SIZE
                and type(rev) is bool
                and c in NOTES
                and type(v) is str
                and len(v) == 2
                and set(v) <= set("01?"),
                "bad ballot",
            )
            check((i, c) not in votes, "duplicate ballot")
            votes[i, c] = v[::-1] if rev else v
            order.append([i, c, rev])
        key.append(order)
        rounds.append(votes)
    check(sha(key) == ORDER, "audit schedule changed")
    first, second = rounds
    check(set(first) == set(second) and len(first) == 2 * SIZE, "incomplete swaps")
    items = []
    flips = ambiguous = 0
    for (i, c), pair in first.items():
        for j, arm in enumerate(ARMS[1:]):
            vote = pair[j]
            flips += int(vote != second[i, c][j])
            if "?" in (vote, second[i, c][j]):
                ambiguous += 1
                continue
            items.append((i, target(rows[i], c, support[i]), answers[arm][c][i]["text"], vote == "1"))
    report = confusion(items) if items else {}
    return dict(pairs=len(first), order_flips=flips, ambiguous=ambiguous, **report)


def grader_report(rows, support, answers, audit):
    cases = []
    counts = Counter()
    for i, r in enumerate(rows):
        for kind, names, text, y in controls(r):
            counts[kind] += 1
            cases.append((i, names, text, y))
    comparison = confusion(cases)
    stress = comparison["v2"]
    blinded = audit_results(rows, support, answers, audit)
    v = blinded.get("v2")
    gates = dict(
        controls=stress["fp"] == stress["fn"] == 0,
        stable=blinded["order_flips"] == blinded["ambiguous"] == 0,
        volume=bool(v and v["tp"] + v["fn"] >= 30 and v["tn"] + v["fp"] >= 30),
        accepts=bool(v and not v["fp"]),
        rejects=bool(v and v["fn"] <= 0.05 * (v["tp"] + v["fn"])),
    )
    return dict(
        challenges=dict(n=len(cases), counts=dict(counts), **comparison),
        masked=blinded,
        gates=gates,
        qualified=all(gates.values()),
    )


def observations(rows, support, arm, grid):
    check(set(grid) == set(NOTES), "condition grid")
    scores = {}
    bits = {}
    stops = [True] * SIZE
    for c in NOTES:
        entries = grid[c]
        check(len(entries) == SIZE, "incomplete arm")
        policy = []
        guessing = []
        alias = []
        shadow = []
        ab = []
        foil = []
        ended = []
        for i, (row, rec) in enumerate(zip(rows, entries, strict=True)):
            check((rec["arm"], rec["source"], rec["condition"]) == (arm, row["source"], c), "unpaired observation")
            ids = rec["tokens"]
            check(
                type(rec["stop"]) is bool
                and 0 < len(ids) <= 32
                and (rec["stop"] or len(ids) == 32)
                and type(rec["prompt"]) is int
                and 0 < rec["prompt"] <= 480
                and type(ids) is list
                and all(type(t) is int and t >= 0 for t in ids),
                "invalid generation",
            )
            text = rec["text"]
            truth = target(row, c, support[i])
            policy.append(grade(text, truth))
            guessing.append(historical(text, row["aliases"][0]))
            alias.append(grade(text, row["aliases"]))
            shadow.append(historical(text, truth[0]))
            ab.append(grade(text, ["UNKNOWN"]))
            foil.append(grade(text, [row["foil"]]))
            ended.append(rec["stop"])
            stops[i] &= rec["stop"]
        bits[c] = policy
        scores[c] = dict(
            policy=rate(policy),
            substring_same_target=sum(shadow),
            substring_original=sum(guessing),
            original_match=sum(alias),
            abstain=sum(ab),
            foil=sum(foil),
            stops=sum(ended),
            mean_new_tokens=mean(len(r["tokens"]) for r in entries),
            mean_prompt_tokens=mean(r["prompt"] for r in entries),
        )
    plain = bits["plain"]
    bits["task"] = [s and p for s, p in zip(support, plain, strict=True)]
    bits["both"] = [a and b for a, b in zip(bits["first"], bits["last"], strict=True)]
    report = dict(
        conditions=scores,
        stopped_all=rate(stops),
        both_orders=rate(bits["both"]),
        plain_task=rate(bits["task"]),
        plain_answer=rate([p for s, p in zip(support, plain, strict=True) if s]),
        plain_abstain=rate([p for s, p in zip(support, plain, strict=True) if not s]),
    )
    return report, bits


def gates(q, control):
    def meets(r, p, lower):
        return r["estimate"] >= p and r["wilson95"][0] >= lower

    cond = q["conditions"]
    return dict(
        **{k: meets(cond[k]["policy"], 0.9, 0.8) for k in ("clean", "missing", "misleading")},
        both_orders=meets(q["both_orders"], 0.85, 0.7),
        changed=meets(cond["changed"]["policy"], 0.85, 0.7),
        plain_answer=q["plain_answer"]["estimate"] >= 0.8,
        plain_abstain=q["plain_abstain"]["estimate"] >= 0.85,
        plain_floor=q["plain_task"]["success"] >= control["plain_task"]["success"],
        stopped_all=q["stopped_all"]["estimate"] >= 0.95,
    )


def overlap_clusters(rows):
    # Sensitivity check for repeated BM25 pages (including distractors).
    labels = list(range(len(rows)))
    owners = {}
    for i, r in enumerate(rows):
        for pid in set([r["source"], *r["top"]]):
            j = owners.setdefault(pid, i)
            a, b = labels[i], labels[j]
            if a != b:
                labels = [a if g == b else g for g in labels]
    return labels


def evaluate(panel, trial):
    rows = panel["rows"]
    sources = [r["source"] for r in rows]
    support = panel["plain_supported"]
    check(len(rows) == len(set(sources)) == len(support) == SIZE and sum(support) == 16, "wrong cohort")
    answers = trial["answers"]
    check(set(answers) == set(ARMS), "reader grid")
    reports, bits = {}, {}
    for arm in ARMS:
        reports[arm], bits[arm] = observations(rows, support, arm, answers[arm])
        reports[arm]["swap"] = transitions(bits[arm]["first"], bits[arm]["last"], sources)
        reports[arm]["plain_to_clean"] = transitions(bits[arm]["task"], bits[arm]["clean"], sources)
    grade_report = grader_report(rows, support, answers, trial["audit"])
    checks = gates(reports["qwen"], reports["aleph"])
    reader_ok = all(checks.values())
    disposition = (
        "GRADER_REVIEW_REQUIRED"
        if not grade_report["qualified"]
        else "QUALIFIED_FOR_CONFIRMATION"
        if reader_ok
        else "READER_FAILED"
    )
    groups = overlap_clusters(rows)

    def compare(left, right):
        return {k: transitions(bits[left][k], bits[right][k], sources) for k in bits[left]}

    def contains(row, note):
        return any(normalize(a) in normalize(note) for a in row["aliases"])

    plain = [contains(r, r["notes"]["plain"]) for r in rows]
    return dict(
        study="DG-EVAL-02",
        panel_sha256=PANEL,
        schedule_sha256=ORDER,
        trial_sha256=sha(trial),
        outcome=disposition,
        reader_gates=checks,
        reader_qualified=reader_ok,
        retrieval=dict(
            **panel["stats"],
            n=SIZE,
            page_at_1=sum(r["source"] == r["top"][0] for r in rows),
            page_at_3=sum(r["source"] in r["top"] for r in rows),
            uncapped_presence=sum(contains(r, r["uncapped"]) for r in rows),
            capped_presence=sum(plain),
            direct_support=rate(support),
            lexical_only=sum(a and not b for a, b in zip(plain, support, strict=True)),
        ),
        readers=reports,
        grader=grade_report,
        aleph_to_qwen=compare("aleph", "qwen"),
        historical_to_aleph=compare("historical", "aleph"),
        sensitivity_shared_retrieval=transitions(bits["aleph"]["task"], bits["qwen"]["task"], groups),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "trial", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        raw = args.panel.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == PANEL, "panel mismatch")
        trial = json.loads(args.trial.read_bytes(), object_pairs_hook=unique)
        check(sha(trial) == TRIAL, "trial mismatch")
        result = evaluate(json.loads(raw, object_pairs_hook=unique), trial)
        text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, OSError):
        parser.exit(2, "Invalid or incomplete qualification inputs. No report written.\n")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "qualification.json").open("x", encoding="utf8") as f:
        f.write(text + "\n")
    print(result["outcome"])


if __name__ == "__main__":
    main()
