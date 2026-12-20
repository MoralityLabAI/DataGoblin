"""DG-EVAL-07. Score work assignment on matched prose with the frozen reader."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import name_eval, resolution, work_credit
from .evidence import write
from .name_eval import ARMS, CONTROLS, EVENTS, ROUTES
from .paired import check, sha, transitions, unique
from .reader import grade, overlap_clusters, rate
from .sufficiency import cost

PANEL = "7cfee3a6b408455262373bb54cb580550ff9a1ff8b3d945ee7776e2dfda6e67d"
ANSWERS = "4995b1230126b0d206ba16e070f1244b66b167dd606fa92acce89f5a5b79badd"
SIDES = ("raw", "dg06", "dg07")
QUOTA = {"director": 40, "film_year": 40}
KINDS = tuple(QUOTA)


def validate(panel, answers):
    rows = panel["rows"]
    # The previous closed panel schema checks a name-overlap flag. Supply
    # a constant for that retired stratum only inside the structural check.
    name_eval.validate(dict(panel, rows=[dict(r, near=False) for r in rows]), answers)
    check(Counter(r["kind"] for r in rows) == QUOTA, "relation balance")
    for k, n in QUOTA.items():
        subset = [r for r in rows if r["kind"] == k]
        check(sum(r["first"] for r in subset) * 2 == n, "order balance")
        for key in ("qgroup", "frame", "role_group", "swapped_frame"):
            counts = Counter(r[key] for r in subset)
            check(len(counts) == 8 and set(counts.values()) == {5}, "wording balance")


def observe(row, labels, answers, prior, model, cluster):
    q = row["question"]
    prompt = resolution.canonical(q)
    alias = row["aliases"]
    out = {key: row[key] for key in ("source", "kind", "qgroup", "frame", "role_group", "first")}
    out.update(
        cluster=cluster,
        forced={},
        generated={},
        stopped=True,
        parsed=prompt == resolution.FORMS[row["kind"]].replace("@", row["source"].replace("_", " ")),
    )
    for arm in ARMS:
        note = row["notes"][arm]

        def apply(text, question=prompt, evidence=note):
            return dict(
                dg06=resolution.decide(prior, question, evidence, text),
                dg07=work_credit.decide(model, question, evidence, text),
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


def comparison(rows, bits, wording=False):
    if not rows:
        return None
    values = [bits(r) for r in rows]
    sides = tuple(values[0])
    table = {k: [v[k] for v in values] for k in sides}
    out = {k: rate(v) for k, v in table.items()}
    for k in sides:
        if k == "dg07":
            continue
        pair = transitions(table[k], table["dg07"], [r["source"] for r in rows])
        shared = transitions(table[k], table["dg07"], [r["cluster"] for r in rows])
        pair["shared_pages"] = shared["delta"]
        pair["shared_discordant_clusters"] = shared["discordant_clusters"]
        if wording:
            for name in ("qgroup", "frame", "role_group"):
                pair[name] = transitions(table[k], table["dg07"], [r[name] for r in rows])["delta"]
        out[k + "_to_dg07"] = pair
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


def event(r, mode, name):
    def ok(arm):
        return r["forced"][arm] if mode == "forced" else r["generated"][arm]["correct"]

    return {k: all(ok(arm)[k] for arm in EVENTS[name]) for k in (SIDES[1:] if mode == "forced" else SIDES)}


def controls(rows, mode, overall):
    return {
        k: comparison(rows, lambda r, key=k: event(r, mode, key), wording=overall and k in ("pair", "joint"))
        for k in EVENTS
    }


def summarize(rows, overall=False):
    if not rows:
        return None
    return dict(
        n=len(rows),
        forced=controls(rows, "forced", overall),
        generated=controls(rows, "generated", overall),
        **{k: route(rows, k) for k in ROUTES},
    )


def strata(data):
    out = {}
    for k, flag in (("first", True), ("second", False)):
        rows = [r for r in data if r["first"] == flag]
        out[k] = {mode: comparison(rows, lambda r, m=mode: event(r, m, "pair")) for mode in ("forced", "generated")}
    return out


def gates(report):
    all_rows = report["groups"]["all"]
    forced = all_rows["forced"]
    gen = all_rows["generated"]
    delta = forced["pair"]["dg06_to_dg07"]["delta"]
    keep = gen["clean"]["raw_to_dg07"]["pass_pass"]

    def meets(m, target, lo=0):
        return m is not None and m["dg07"]["estimate"] >= target and m["dg07"]["wilson95"][0] >= lo

    checks = dict(
        size=all((report["groups"][k] or {}).get("n") == n for k, n in QUOTA.items()),
        adapter=report["parsed"]["estimate"] == 1,
        termination=report["terminated"]["estimate"] >= 0.95,
        forced_pair=meets(forced["pair"], 0.85),
        forced_gain=delta["estimate"] >= 0.1 and delta["ci95"] is not None and delta["ci95"][0] > 0,
        forced_legacy_joint=meets(forced["legacy_joint"], 0.85),
        generated_joint=meets(gen["joint"], 0.8),
        clean_retained=keep > 0 and keep >= 0.95 * gen["clean"]["raw"]["success"],
    )
    for kind in KINDS:
        group = report["groups"][kind]
        checks["pair_" + kind] = group is not None and meets(group["forced"]["pair"], 0.75)
    for key, group in report["strata"].items():
        checks["pair_" + key] = meets(group["forced"], 0.75)
    for arm in CONTROLS:
        checks["forced_" + arm] = meets(forced[arm], 0.95 if arm == "clean" else 0.9)
        checks["generated_" + arm] = meets(gen[arm], 0.90, 0.8)
    for arm in ROUTES:
        block = all_rows[arm]
        acc = block["supported_accuracy"]
        refuse = block["abstention"]
        checks[arm + "_size"] = block["supported"] >= 20 and block["n"] - block["supported"] >= 10
        checks[arm + "_accuracy"] = meets(acc, 0.80) and acc["raw_to_dg07"]["delta"]["estimate"] >= -0.05
        checks[arm + "_refusal"] = meets(refuse, 0.85) and refuse["raw_to_dg07"]["delta"]["estimate"] >= 0
    return checks


def evaluate(panel, answers, prior, model):
    validate(panel, answers)
    rows = panel["rows"]
    clusters = overlap_clusters(rows)
    data = [observe(r, s, answers, prior, model, c) for r, s, c in zip(rows, panel["support"], clusters, strict=True)]
    out = dict(
        study="DG-EVAL-07",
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
        parsed=rate([r["parsed"] for r in data]),
        strata=strata(data),
        groups={"all": summarize(data, True), **{k: summarize([r for r in data if r["kind"] == k]) for k in KINDS}},
    )
    out["errors_per_frame"] = {}
    for arm, field in (("positive", "frame"), ("subject", "frame"), ("relation", "role_group")):
        errors = Counter()
        for r in data:
            errors[r[field]] += int(not r["forced"][arm]["dg07"])
        out["errors_per_frame"][arm] = sorted(errors.values(), reverse=True)
    out["checks"] = gates(out)
    out["decision"] = "READY_FOR_INDEPENDENT_REVIEW" if all(out["checks"].values()) else "HOLD_WRITER"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "answers", "prior", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args(argv)
    data = []
    for k, pin in (("panel", PANEL), ("answers", ANSWERS), ("prior", resolution.MODEL), ("model", work_credit.MODEL)):
        obj = json.loads(getattr(args, k).read_bytes(), object_pairs_hook=unique)
        check(sha(obj) == pin, "changed " + k)
        data.append(obj)
    report = evaluate(*data)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "work.json", report)
    print(report["decision"])


if __name__ == "__main__":
    main()
