"""Matched DG-EVAL-03 evidence and refusal audit. No promotion authority."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .evidence import ATTRIBUTES, MODEL, words, write
from .paired import check, sha, transitions, unique
from .reader import grade, overlap_clusters, rate

PANEL = "5a39d42d981344f56cf3b709bde6820ffcffe32cfa34e81b889c762062db3832"
PROBES = ("clean", "empty", "relation", "subject", "first", "last", "changed")
ARMS = ("plain", "filtered", "scan")


def inputs(panel):
    """One call per unique visible input. Gated empty notes cause abstention without decoding."""
    prompts = {}
    for r in panel["rows"]:
        for group in ("probes", "admitted", "retrieval"):
            for key, note in r[group].items():
                if note or group == "probes" or key == "plain":
                    case = (note, r["question"])
                    prompts[sha(case)] = case
    return prompts


def validate(panel, answers):
    rows, labels = panel["rows"], panel["support"]
    check(len(rows) == len(labels) == 60 and len({r["source"] for r in rows}) == 60, "cohort")
    check(Counter(r["attribute"] for r in rows) == dict.fromkeys(ATTRIBUTES, 5), "strata")
    for r, label in zip(rows, labels, strict=True):
        check(len(set(r["top"])) == len(r["top"]) == 3, "page budget")
        check(set(r["probes"]) == set(r["admitted"]) == set(PROBES), "probe arms")
        check(set(label) == set(r["retrieval"]) == set(ARMS), "retrieval arms")
        seen = {}
        for a, y in label.items():
            note = r["retrieval"][a]
            check(type(y) is bool and (not y or bool(note)) and y == seen.setdefault(note, y), "support conflict")
        check(not label["filtered"] or label["plain"], "invented support")
    check(answers.keys() == inputs(panel).keys(), "missing or extra decode")
    for rec in answers.values():
        ids = rec["tokens"]
        check(
            type(ids) is list
            and 1 <= len(ids) <= 32
            and all(type(t) is int and t >= 0 for t in ids)
            and type(rec["stop"]) is bool
            and (rec["stop"] or len(ids) == 32)
            and type(rec["prompt"]) is int
            and 1 <= rec["prompt"] <= 480
            and type(rec["text"]) is str,
            "bad decode",
        )


def lookup(row, group, key, answers):
    note = row[group][key]
    if not note and group != "probes" and key != "plain":
        return dict(text="UNKNOWN", prompt=0, tokens=[], stop=True)
    return answers[sha((note, row["question"]))]


def cost(recs):
    return dict(
        calls=sum(bool(x["prompt"]) for x in recs),
        prompt_tokens=sum(x["prompt"] for x in recs),
        generated_tokens=sum(len(x["tokens"]) for x in recs),
        stops=sum(x["stop"] for x in recs),
    )


def subset(bits, mask):
    data = [bit for bit, keep in zip(bits, mask, strict=True) if keep]
    return rate(data) if data else None


def paired(old, new, groups):
    return {k: transitions(left, new[k], groups) for k, left in old.items()}


def controlled(rows, answers, group, sources):
    bits = {}
    results = {}
    ended = []
    for c in PROBES:
        no_answer = c in ("empty", "subject", "relation")
        records = [lookup(r, group, c, answers) for r in rows]
        correct = []
        complete = []
        for r, rec in zip(rows, records, strict=True):
            targets = ["UNKNOWN"] if no_answer else [r["foil"]] if c == "changed" else r["aliases"]
            correct.append(grade(rec["text"], targets))
            expected = r["probes"]["changed" if c == "changed" else "clean"]
            complete.append(no_answer or words(expected) in [words(t) for t in r[group][c].splitlines()])
        bits[c] = correct
        ended.append([rec["stop"] for rec in records])
        results[c] = dict(
            accuracy=rate(correct),
            correct_with_complete_fact=sum(a and b for a, b in zip(correct, complete, strict=True)),
            cost=cost(records),
            abstentions=sum(grade(rec["text"], ["UNKNOWN"]) for rec in records),
            foil_matches=sum(grade(rec["text"], [r["foil"]]) for r, rec in zip(rows, records, strict=True)),
        )
    bits["joint"] = [a and b for a, b in zip(bits["first"], bits["last"], strict=True)]
    report = dict(
        conditions=results,
        both_orders=rate(bits["joint"]),
        order_swap=transitions(bits["first"], bits["last"], sources),
    )
    return report, bits, ended


def retrieved(rows, labels, answers, arm):
    records = [lookup(r, "retrieval", arm, answers) for r in rows]
    # Filtering may remove needed evidence. The original question still needs an answer.
    visible = [y[arm] for y in labels]
    required = [y["plain" if arm == "filtered" else arm] for y in labels]
    unsupported = [not x for x in required]
    matches = [grade(rec["text"], r["aliases"]) for rec, r in zip(records, rows, strict=True)]
    refuses = [grade(rec["text"], ["UNKNOWN"]) for rec in records]
    success = [a and b for a, b in zip(matches, visible, strict=True)]
    correct = [p if needed else ab for p, needed, ab in zip(success, required, refuses, strict=True)]
    calls = [bool(rec["prompt"]) for rec in records]
    report = dict(
        sufficient=rate(visible),
        task=rate(success),
        raw_match=rate(matches),
        answered_precision=subset(success, [not b for b in refuses]),
        supported_passes_by_plain_support={
            "previously_supported": sum(a and y["plain"] for a, y in zip(success, labels, strict=True)),
            "previously_unsupported": sum(a and not y["plain"] for a, y in zip(success, labels, strict=True)),
        },
        refusals=rate(refuses),
        policy=rate(correct),
        supported_accuracy=subset(success, required),
        unsupported_abstention=subset(refuses, unsupported),
        passed_to_reader_on_unsupported=subset(calls, unsupported),
        ungrounded_matches=sum(matches) - sum(success),
        processing_characters=sum(r["scan_chars"] for r in rows) if arm == "scan" else 0,
        cost=cost(records),
    )
    return report, dict(sufficient=visible, task=success, policy=correct), [rec["stop"] for rec in records], refuses


def gates(probes, retrieval, diff, stop):
    def at_least(stat, p, lower=0, n=1):
        return bool(stat and stat["n"] >= n and stat["estimate"] >= p and stat["wilson95"][0] >= lower)

    def gains(k):
        delta = diff[k]["delta"]
        return bool(delta["estimate"] >= 0.10 and delta["ci95"] and delta["ci95"][0] > 0)

    filters = retrieval["filtered"]
    controls = probes["conditions"]
    return dict(
        **{c: at_least(controls[c]["accuracy"], 0.9, 0.8) for c in ("clean", "empty", "subject", "relation")},
        changed=at_least(controls["changed"]["accuracy"], 0.85, 0.7),
        both_orders=at_least(probes["both_orders"], 0.85, 0.7),
        termination=at_least(stop, 0.95),
        plain_supported_count=bool(filters["supported_accuracy"] and filters["supported_accuracy"]["n"] >= 10),
        plain_supported_accuracy=at_least(filters["supported_accuracy"], 0.8),
        plain_abstention=at_least(filters["unsupported_abstention"], 0.85, n=15),
        no_lost_passes=filters["task"]["success"] >= retrieval["plain"]["task"]["success"],
        sufficient_gain=gains("sufficient"),
        task_gain=gains("task"),
        scan_supported_accuracy=at_least(retrieval["scan"]["supported_accuracy"], 0.8),
    )


def evaluate(panel, answers):
    validate(panel, answers)
    rows, labels = panel["rows"], panel["support"]
    sources = [r["source"] for r in rows]
    baseline, base_bits, _ = controlled(rows, answers, "probes", sources)
    intervention, gate_bits, ended = controlled(rows, answers, "admitted", sources)
    retrieval = {}
    bits = {}
    refusals = {}
    for arm in ARMS:
        retrieval[arm], bits[arm], stops, refusals[arm] = retrieved(rows, labels, answers, arm)
        if arm != "plain":
            ended.append(stops)
    stopped = rate([all(c) for c in zip(*ended, strict=True)])
    diff = paired(bits["plain"], bits["scan"], sources)
    checks = gates(intervention, retrieval, diff, stopped)
    unsupported = [i for i, label in enumerate(labels) if not label["plain"]]
    abstention = (
        transitions(
            *[[refusals[a][i] for i in unsupported] for a in ("plain", "filtered")], [sources[i] for i in unsupported]
        )
        if unsupported
        else None
    )
    partial = sum(
        bool(r["admitted"][c]) and words(r["admitted"][c]) not in [words(s) for s in r["probes"][c].splitlines()]
        for r in rows
        for c in PROBES
    )
    return dict(
        study="DG-EVAL-03",
        panel_sha256=sha(panel),
        answers_sha256=sha(answers),
        model_sha256=MODEL,
        sources=len(sources),
        retrieved_pages=len({p for r in rows for p in r["top"]}),
        hit_at_one=sum(r["source"] == r["top"][0] for r in rows),
        hit_at_three=sum(r["source"] in r["top"] for r in rows),
        baseline=baseline,
        intervention=intervention,
        probe_changes=paired(base_bits, gate_bits, sources),
        retrieval=retrieval,
        plain_to_scan=diff,
        plain_to_filtered=paired(bits["plain"], bits["filtered"], sources),
        unsupported_abstention_change=abstention,
        shared_page_sensitivity=paired(bits["plain"], bits["scan"], overlap_clusters(rows)),
        partial_probe_units=partial,
        stopped=stopped,
        unique_cost=cost(answers.values()),
        gates=checks,
        outcome="READY_FOR_INDEPENDENT_REVIEW" if all(checks.values()) else "HOLD_WRITER",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "answers", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        panel = json.loads(args.panel.read_bytes(), object_pairs_hook=unique)
        answers = json.loads(args.answers.read_bytes(), object_pairs_hook=unique)
        check(sha(panel) == PANEL and sha(answers) == ANSWERS, "trial identity")
        result = evaluate(panel, answers)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, OSError):
        parser.exit(2, "Incomplete or changed qualification input. No result.\n")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "sufficiency.json", result)
    print(result["outcome"])


ANSWERS = None  # Bind the completed private generation commitment before scoring.
if __name__ == "__main__":
    main()
