"""Paired offline attribution on the registered DG-EVAL-05 prose panel."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import abstention, attribution
from .evidence import write
from .paired import check, sha, transitions, unique
from .reader import grade, overlap_clusters, rate
from .sufficiency import cost

KINDS = tuple(attribution.QUESTIONS)
SIDES = ("raw", "dg04", "dg05")

PANEL = "4ab9c1579327a5de53f6ac56f83ba8442a7ca9f2f937c35df1083c118dec777e"
ANSWERS = "677fae863da7e03be1967dbebba83103b6d4e535380d3ac4e075b0a715171dde"
CONTROLS = ("clean", "subject", "relation")
ROUTES = ("plain", "scan")
ARMS = ROUTES + CONTROLS


def inputs(panel):
    prompts = {}
    for row in panel["rows"]:
        for arm in ARMS:
            note = row["notes"][arm]
            if note or arm != "scan":
                key = (note, row["question"])
                prompts[sha(key)] = key
    return prompts


def validate(panel, answers):
    rows = panel["rows"]
    n = len(rows)
    check(0 < n <= 96 and len({r["source"] for r in rows}) == len({r["question"] for r in rows}) == n, "source pairing")
    for r, s in zip(rows, panel["support"], strict=True):
        check(r["kind"] in KINDS and len(set(r["top"])) == len(r["top"]) == 3, "question type or retrieval")
        check(len(r["aliases"]) == 1 and not grade(r["aliases"][0], ["UNKNOWN"]), "ambiguous answer")
        check(set(s) == set(r["notes"]) == set(ARMS) and all(type(b) is bool for b in s.values()), "condition")
        check(s["clean"] and not s["subject"] and not s["relation"], "bad controls")
        seen = {}
        for k, t in r["notes"].items():
            check(isinstance(t, str) and (t.strip() or (k == "scan" and not s[k] and t == "")), "missing note")
            check(seen.setdefault(t, s[k]) == s[k], "inconsistent support")
            if k in CONTROLS:
                prefix = f"[{r['source']}:article] "
                check(t.startswith(prefix) and r["aliases"][0] in t[len(prefix) :], "unmatched value")
        check(len({r["notes"][k] for k in CONTROLS}) == 3, "repeated control")
    check(len(answers) <= 480 and answers.keys() == inputs(panel).keys(), "unpaired outputs")
    for x in answers.values():
        check(type(x["prompt"]) is int and 1 <= x["prompt"] <= 480, "prompt budget")
        check(isinstance(x["text"], str) and type(x["stop"]) is bool, "generation")
        ids = x["tokens"]
        check(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), "token trace")
        check(1 <= len(ids) <= 32 and (x["stop"] or len(ids) == 32), "decode budget")


def observe(row, labels, answers, prior, model, cluster):
    q = row["question"]
    alias = row["aliases"]
    out = dict(source=row["source"], cluster=cluster, kind=row["kind"], forced={}, generated={}, stopped=True)
    for arm in ARMS:
        note = row["notes"][arm]

        def apply(text, question=q, evidence=note):
            return dict(
                dg04=abstention.decide(prior, question, evidence, text),
                dg05=attribution.decide(model, question, evidence, text),
            )

        # Never use a proposed reference to construct or modify an actual answer.
        x = answers[sha((note, q))] if note else dict(text="UNKNOWN", stop=True)
        out["stopped"] &= x["stop"]
        texts = dict(raw=x["text"], **apply(x["text"]))
        support = labels[arm]
        outcome = {k: grade(v, alias if support else ["UNKNOWN"]) for k, v in texts.items()}
        attempts = {k: not grade(v, ["UNKNOWN"]) for k, v in texts.items()}
        out["generated"][arm] = dict(
            supported=support,
            empty=not note,
            correct=outcome,
            attempts=attempts,
            ungrounded={k: not support and grade(v, alias) for k, v in texts.items()},
        )
        if arm in CONTROLS:
            out["forced"][arm] = {k: grade(v, alias if support else ["UNKNOWN"]) for k, v in apply(alias[0]).items()}
    return out


def comparison(rows, bits):
    if not rows:
        return None
    values = [bits(r) for r in rows]
    sides = tuple(values[0])
    table = {k: [v[k] for v in values] for k in sides}
    out = {k: rate(v) for k, v in table.items()}
    for k in sides:
        if k == "dg05":
            continue
        pair = transitions(table[k], table["dg05"], [r["source"] for r in rows])
        shared = transitions(table[k], table["dg05"], [r["cluster"] for r in rows])
        pair["shared_pages"] = shared["delta"]
        pair["shared_discordant_clusters"] = shared["discordant_clusters"]
        out[k + "_to_dg05"] = pair
    return out


def route(rows, arm):
    def rec(r):
        return r["generated"][arm]

    pos = [r for r in rows if rec(r)["supported"]]
    neg = [r for r in rows if not rec(r)["supported"]]
    visible_neg = [r for r in neg if not rec(r)["empty"]]

    def policy(r):
        return rec(r)["correct"]

    return dict(
        n=len(rows),
        supported=len(pos),
        empty=len(neg) - len(visible_neg),
        supported_accuracy=comparison(pos, policy),
        abstention=comparison(neg, policy),
        nonempty_abstention=comparison(visible_neg, policy) if len(neg) != len(visible_neg) else None,
        policy=comparison(rows, policy),
        task={k: rate([rec(r)["supported"] and policy(r)[k] for r in rows]) for k in SIDES},
        coverage={k: rate([rec(r)["attempts"][k] for r in rows]) for k in SIDES},
        ungrounded_matches={k: sum(rec(r)["ungrounded"][k] for r in rows) for k in SIDES},
    )


def controls(rows, forced):
    sides = SIDES[1:] if forced else SIDES

    def result(r, arm):
        return r["forced"][arm] if forced else r["generated"][arm]["correct"]

    def joint(r):
        return {k: all(result(r, a)[k] for a in CONTROLS) for k in sides}

    return dict(
        joint=comparison(rows, joint), **{a: comparison(rows, lambda r, key=a: result(r, key)) for a in CONTROLS}
    )


def summarize(rows):
    if not rows:
        return None
    return dict(
        n=len(rows), forced=controls(rows, True), generated=controls(rows, False), **{k: route(rows, k) for k in ROUTES}
    )


def gates(report):
    all_rows = report["groups"]["all"]
    forced = all_rows["forced"]
    gen = all_rows["generated"]
    primary = forced["joint"]
    delta = primary["dg04_to_dg05"]["delta"]
    keep = gen["clean"]["raw_to_dg05"]["pass_pass"]

    def meets(m, target, lo=0):
        return m is not None and m["dg05"]["estimate"] >= target and m["dg05"]["wilson95"][0] >= lo

    checks = dict(
        size=all_rows["n"] >= 80 and all((report["groups"][k] or {}).get("n", 0) >= 20 for k in KINDS),
        termination=report["terminated"]["estimate"] >= 0.95,
        forced_joint=meets(primary, 0.85),
        forced_gain=delta["estimate"] >= 0.1 and delta["ci95"] is not None and delta["ci95"][0] > 0,
        generated_joint=meets(gen["joint"], 0.8),
        clean_retained=keep > 0 and keep >= 0.95 * gen["clean"]["raw"]["success"],
    )
    for kind in KINDS:
        group = report["groups"][kind]
        checks["forced_" + kind] = group is not None and meets(group["forced"]["joint"], 0.75)
    for a in CONTROLS:
        checks["forced_" + a] = meets(forced[a], 0.95 if a == "clean" else 0.9)
        checks["generated_" + a] = meets(gen[a], 0.9, 0.8)
    for arm in ROUTES:
        block = all_rows[arm]
        acc = block["supported_accuracy"]
        refuse = block["abstention"]
        checks[arm + "_size"] = block["supported"] >= 20 and block["n"] - block["supported"] >= 10
        checks[arm + "_accuracy"] = meets(acc, 0.80) and acc["raw_to_dg05"]["delta"]["estimate"] >= -0.05
        checks[arm + "_refusal"] = meets(refuse, 0.85) and refuse["raw_to_dg05"]["delta"]["estimate"] >= 0
    return checks


def evaluate(panel, answers, prior, model):
    validate(panel, answers)
    rows = panel["rows"]
    clusters = overlap_clusters(rows)
    data = [observe(r, s, answers, prior, model, c) for r, s, c in zip(rows, panel["support"], clusters, strict=True)]
    out = dict(
        study="DG-EVAL-05",
        panel_sha256=sha(panel),
        answers_sha256=sha(answers),
        prior_sha256=sha(prior),
        model_sha256=sha(model),
        decoder=cost(answers.values()),
        terminated=rate([r["stopped"] for r in data]),
        component_sizes=sorted(Counter(clusters).values(), reverse=True),
        hit_at_one=sum(r["top"][0] == r["source"] for r in rows),
        hit_at_three=sum(r["source"] in r["top"] for r in rows),
        distinct_pages=len({p for r in rows for p in (r["source"], *r["top"])}),
        groups={"all": summarize(data), **{k: summarize([r for r in data if r["kind"] == k]) for k in KINDS}},
    )
    out["checks"] = gates(out)
    out["decision"] = "READY_FOR_INDEPENDENT_REVIEW" if all(out["checks"].values()) else "HOLD_WRITER"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "answers", "prior", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args(argv)
    data = []
    for k, pin in (("panel", PANEL), ("answers", ANSWERS), ("prior", abstention.MODEL), ("model", attribution.MODEL)):
        obj = json.loads(getattr(args, k).read_bytes(), object_pairs_hook=unique)
        check(sha(obj) == pin, "changed " + k)
        data.append(obj)
    report = evaluate(*data)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "prose.json", report)
    print(report["decision"])


if __name__ == "__main__":
    main()
