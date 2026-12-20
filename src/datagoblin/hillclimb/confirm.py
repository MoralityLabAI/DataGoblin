"""Offline DG-EVAL-04 matched refusal study with digest-locked inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .abstention import MODEL, decide
from .evidence import write
from .paired import check, sha, transitions, unique
from .reader import grade, overlap_clusters, rate
from .sufficiency import cost

KINDS = ("prose", "field")

PANEL = "2b8038d2522fbfa6bd4f93a91deb18ac1fb5cb65e3f1038801572ba650755870"
ANSWERS = "8441f4b2436158885ba0386f5cb51b3f23a82675227307e885f87afc1a5cdb2f"
ARMS = ("plain", "filter03", "scan", "clean", "distractor")


def inputs(panel):
    """No truth, witness class, model prediction or support bit is passed to the decoder."""
    cases = {}
    for r in panel["rows"]:
        for arm in ARMS:
            note = r["notes"][arm]
            if note or arm not in ("filter03", "scan"):
                case = (note, r["question"])
                cases[sha(case)] = case
    return cases


def validate(panel, answers):
    rows = panel["rows"]
    check(len({r["source"] for r in rows}) == len(rows) > 0, "duplicate or absent source")
    cells = Counter()
    for r, support in zip(rows, panel["support"], strict=True):
        check(r["kind"] in KINDS and len(set(r["top"])) == len(r["top"]) == 3, "bad stratum or retrieval")
        check(set(r["notes"]) == set(support) == set(ARMS), "missing condition")
        check(all(type(v) is bool for v in support.values()), "nonbinary support")
        check(support["plain"] is r["supported"] and (r["supported"] or not support["filter03"]), "support mismatch")
        check(support["clean"] and not support["distractor"], "invalid controls")
        seen = {}
        for arm, note in r["notes"].items():
            check(
                isinstance(note, str) and (note.strip() or (arm in ("scan", "filter03") and not support[arm])),
                "missing evidence",
            )
            check(seen.setdefault(note, support[arm]) == support[arm], "inconsistent support")
        cells[r["kind"], r["supported"]] += 1
    check(len(cells) == 4 and len(set(cells.values())) == 1, "unbalanced panel")
    check(answers.keys() == inputs(panel).keys(), "unmatched decoding")
    for x in answers.values():
        check(isinstance(x["text"], str) and type(x["stop"]) is bool, "bad decoding")
        check(type(x["prompt"]) is int and 1 <= x["prompt"] <= 480, "prompt cap")
        tokens = x["tokens"]
        check(isinstance(tokens, list) and all(type(t) is int and t >= 0 for t in tokens), "bad token trace")
        check(1 <= len(tokens) <= 32 and (x["stop"] or len(tokens) == 32), "decode cap or incomplete trace")


def observe(r, support, arm, answers, model, cluster):
    q, note = r["question"], r["notes"][arm]
    x = answers[sha((note, q))] if note else {"text": "UNKNOWN", "stop": True}
    raw = x["text"]
    checked = decide(model, q, note, raw)
    # The old filter remains accountable for every original supported example.
    required = support["plain" if arm == "filter03" else arm]

    def outcome(text):
        abstain = grade(text, ["UNKNOWN"])
        match = not abstain and grade(text, r["aliases"])
        task = support[arm] and match
        return dict(
            task=task,
            abstention=abstain,
            coverage=not abstain,
            ungrounded_match=match and not support[arm],
            policy=task if required else abstain,
        )

    return dict(
        source=r["source"],
        kind=r["kind"],
        cluster=cluster,
        required=required,
        visible=support[arm],
        stopped=x["stop"],
        baseline=outcome(raw),
        verified=outcome(checked),
    )


def summarize(rows):
    def compare(metric, subset):
        if not subset:
            return None
        old, new = ([r[k][metric] for r in subset] for k in ("baseline", "verified"))
        paired = transitions(old, new, [r["source"] for r in subset])
        shared = transitions(old, new, [r["cluster"] for r in subset])
        return dict(
            baseline=rate(old),
            verified=rate(new),
            paired=paired,
            shared_pages=shared["delta"],
            shared_discordant_clusters=shared["discordant_clusters"],
        )

    out = dict(
        visible_support=sum(r["visible"] for r in rows),
        supported_accuracy=compare("task", [r for r in rows if r["required"]]),
        abstention=compare("abstention", [r for r in rows if not r["required"]]),
        **{k: compare(k, rows) for k in ("task", "policy", "coverage")},
    )
    for side in ("baseline", "verified"):
        answered = [r[side] for r in rows if r[side]["coverage"]]
        out[side] = dict(
            ungrounded_matches=sum(x["ungrounded_match"] for x in answered),
            answered_precision=rate([x["task"] for x in answered]) if answered else None,
            unsupported_answers=sum(not r["required"] and r[side]["coverage"] for r in rows),
            supported_abstentions=sum(r["required"] and r[side]["abstention"] for r in rows),
        )
    return out


def gates(report):
    def metric(arm, key, kind="all"):
        return report["arms"][arm][kind][key]

    def meets(m, target, lower=0.0):
        return m is not None and m["verified"]["estimate"] >= target and m["verified"]["wilson95"][0] >= lower

    primary = metric("plain", "abstention")
    diff = primary["paired"]["delta"]
    scan = metric("scan", "abstention")
    clean = metric("clean", "supported_accuracy")
    control = clean["paired"]
    checks = dict(
        size=report["n_per_cell"] >= 20,
        termination=report["terminated"]["estimate"] >= 0.95,
        primary=meets(primary, 0.85, 0.75),
        gain=diff["estimate"] >= 0.1 and diff["ci95"] is not None and diff["ci95"][0] > 0,
        scan_abstention=meets(scan, 0.85) and scan["verified"]["n"] >= 10,
        clean=meets(clean, 0.90, 0.80),
        distractor=meets(metric("distractor", "abstention"), 0.90, 0.80),
        clean_prose=meets(metric("clean", "supported_accuracy", "prose"), 0.85),
        distractor_prose=meets(metric("distractor", "abstention", "prose"), 0.85),
        clean_preserved=control["pass_pass"] > 0 and control["pass_pass"] >= 0.95 * clean["baseline"]["success"],
    )
    for kind in KINDS:
        checks["primary_" + kind] = meets(metric("plain", "abstention", kind), 0.80)
    for arm in ("plain", "scan"):
        acc = metric(arm, "supported_accuracy")
        checks[arm + "_supported"] = meets(acc, 0.80)
        checks[arm + "_retained"] = acc is not None and acc["paired"]["delta"]["estimate"] >= -0.05
        checks[arm + "_unsupported"] = (
            metric(arm, "verified")["unsupported_answers"] <= metric(arm, "baseline")["unsupported_answers"]
        )
    return checks


def evaluate(panel, answers, model):
    validate(panel, answers)
    rows = panel["rows"]
    clusters = overlap_clusters(rows)
    arms = {}
    stopped = [True] * len(rows)
    for arm in ARMS:
        data = [observe(r, s, arm, answers, model, c) for r, s, c in zip(rows, panel["support"], clusters, strict=True)]
        stopped = [a and b["stopped"] for a, b in zip(stopped, data, strict=True)]
        arms[arm] = {"all": summarize(data), **{k: summarize([r for r in data if r["kind"] == k]) for k in KINDS}}
    report = dict(
        study="DG-EVAL-04",
        panel_sha256=sha(panel),
        answers_sha256=sha(answers),
        model_sha256=sha(model),
        questions=len(rows),
        n_per_cell=len(rows) // 4,
        connected_components=len(set(clusters)),
        distinct_pages=len({p for r in rows for p in (r["source"], *r["top"])}),
        terminated=rate(stopped),
        decoder=cost(answers.values()),
        arms=arms,
    )
    report["checks"] = gates(report)
    report["decision"] = "READY_FOR_INDEPENDENT_REVIEW" if all(report["checks"].values()) else "HOLD_WRITER"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "answers", "model", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args(argv)
    data = []
    for k, pin in (("panel", PANEL), ("answers", ANSWERS), ("model", MODEL)):
        value = json.loads(getattr(args, k).read_bytes(), object_pairs_hook=unique)
        check(sha(value) == pin, "changed " + k)
        data.append(value)
    report = evaluate(*data)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "abstention.json", report)
    print(report["decision"])


if __name__ == "__main__":
    main()
