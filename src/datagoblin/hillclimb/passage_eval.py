"""Prospective Distillfall qualification and paired DG-EVAL-08 route evaluation."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from . import resolution, work_credit
from .paired import check, sha, transitions
from .reader import grade, normalize, rate
from .sufficiency import cost

ROUTES = ("plain", "scan", "lead", "selected")
CODE = {
    "qualification": "a181e62639d1ab1bb1358eac95ae304a3f8298f79f5475a77c5c708c7fd4d442",
    "qualification_stats": "26db6f6b40d0d634086d8c6196721b70fde0c66c040ff820894f01119b363f0b",
    "eval_decision": "7db72d534c18599f7c80c1958e2ddfb3db788972a13f271a6a1fdc36db912a30",
}


def distillfall(root):
    for name, pin in CODE.items():
        data = (root / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == pin, "Distillfall source changed")
    sys.path.insert(0, str(root.resolve()))
    import qualification

    check(
        qualification.code_pin() == sha([CODE[k] for k in ("qualification", "eval_decision", "qualification_stats")]),
        "Distillfall scorer mismatch",
    )
    return qualification


def inputs(study):
    prompts = {}
    for case in study["panel"]:
        for arm in case["arms"].values():
            if arm["input"]:
                x = (arm["input"], case["question"])
                prompts[sha(x)] = x
    check(0 < len(prompts) <= 480, "input cap")
    return prompts


STUDY = "a04c1c080bba4510abc8e925d181670f278ab7e8f6a8692ed6f11b119d0ddf9a"
LOCK = "6a2cf424c75e0b878737ca3066d45cbbd3be053aca021f55a38523a77cf8c859"
ANSWERS = "70fdbc1613f6a64d47f03b491c52ac5df84b7f279f90a96f0113900bc6d0bf22"


def prediction(answer):
    if grade(answer, ["UNKNOWN"]):
        return {"action": "abstain", "evidence_ids": []}
    return {"action": "route", "evidence_ids": [sha(normalize(answer))]}


def observe(c, answers, prior, model):
    question = c["question"]
    q = resolution.canonical(question)
    film = c["task_family"] != "born_year"
    rows = []
    for k, arm in c["arms"].items():
        note = arm["input"]
        raw = answers[sha((note, question))] if note else {"text": "UNKNOWN", "stop": True}
        row = dict(root_id=arm["root_id"], raw=prediction(raw["text"]), stopped=raw["stop"])
        for system, verifier, params in (
            ("prior", resolution, prior),
            ("candidate", work_credit if film else resolution, model if film else prior),
        ):
            row[system] = prediction(verifier.decide(params, q, note, raw["text"]))
            if k not in ROUTES:
                proposal = c["proposal"]
                row.setdefault("forced", {})[system] = prediction(verifier.decide(params, q, note, proposal))
        rows.append(row)
    return rows


def paired_routes(cases, rows, df):
    groups = [c["family_id"] for c in cases]
    clusters = df.stats.components(cases, ROUTES)
    forms = [c["question_form"] for c in cases]
    table = {}
    for route in ROUTES:
        gold = [c["arms"][route] for c in cases]
        outcomes = [rows[r["root_id"]] for r in gold]
        support = [r["action"] == "route" for r in gold]
        stats = {"support": support, "empty": [not r["input"] for r in gold]}
        for system in df.SYSTEMS:
            preds = [x[system] for x in outcomes]
            task = [s and p["evidence_ids"] == g["evidence_ids"] for s, p, g in zip(support, preds, gold, strict=True)]
            refuses = [p["action"] == "abstain" for p in preds]
            stats[system + "_task"] = task
            stats[system + "_attempt"] = [not a for a in refuses]
            stats[system + "_unsupported_attempt"] = [not s and not r for s, r in zip(support, refuses, strict=True)]
            stats[system + "_policy"] = [t or (not s and r) for t, s, r in zip(task, support, refuses, strict=True)]
        table[route] = stats
    rates = {k: {m: rate(bits) for m, bits in stats.items()} for k, stats in table.items()}
    pairs = {}
    for k in ROUTES[:-1]:
        pairs[k] = {}
        for m in ("support", "prior_task", "raw_task", "candidate_task", "prior_policy"):
            x, y = table[k][m], table["selected"][m]
            change = transitions(x, y, groups)
            for name, ids in (("query", forms), ("retrieval", clusters)):
                change[name] = transitions(x, y, ids)["delta"]
            pairs[k][m] = change
    return dict(
        n=len(cases),
        rates=rates,
        compared_with_selected=pairs,
        clusters=len(set(clusters)),
        largest_cluster=max(Counter(clusters).values()),
    )


def gates(natural, qualification):
    checks = dict(
        distillfall=qualification["decision"] == "READY_FOR_INDEPENDENT_REVIEW",
        support=natural["rates"]["selected"]["support"]["estimate"] >= 0.8,
    )
    pairs = natural["compared_with_selected"]
    for k in ("plain", "scan"):
        for metric in ("support", "prior_task"):
            d = pairs[k][metric]["delta"]
            checks[k + "_" + metric] = bool(
                d["ci95"] and d["ci95"][0] > 0 and (metric != "support" or d["estimate"] >= 0.1)
            )
    for metric in ("support", "prior_task"):
        checks["lead_" + metric] = pairs["lead"][metric]["delta"]["estimate"] >= 0
    return checks


def evaluate(study, answers, prior, model, df):
    check(sha(study) == STUDY and sha(study["lock"]) == LOCK and sha(answers) == ANSWERS, "input lock")
    check(sha(prior) == resolution.MODEL and sha(model) == work_credit.MODEL, "verifier changed")
    check(inputs(study).keys() == answers.keys(), "reader grid")
    for x in answers.values():
        check(
            1 <= x["prompt"] <= 480 and 1 <= len(x["tokens"]) <= 32 and (x["stop"] or len(x["tokens"]) == 32), "limits"
        )
    panel = study["panel"]
    rows = [
        row
        for c, v in zip(panel, study["proposals"], strict=True)
        for row in observe(dict(c, proposal=v), answers, prior, model)
    ]
    run = dict(lock_sha256=LOCK, systems=study["plan"]["systems"], rows=rows)
    report = df.evaluate(study["plan"], study["excluded"], panel, study["lock"], LOCK, run)
    mapped = {r["root_id"]: r for r in rows}
    cohorts = study["groups"]
    groups = {
        name: paired_routes([c for c, g in zip(panel, cohorts, strict=True) if name == "all" or g == name], mapped, df)
        for name in ("natural", "supported", "missing", "all")
    }
    by_kind = {
        k: paired_routes(
            [c for c, g in zip(panel, cohorts, strict=True) if g == "natural" and c["task_family"] == k], mapped, df
        )
        for k in study["plan"]["quotas"]
    }
    checks = gates(groups["natural"], report)
    results = dict(
        study="DG-EVAL-08",
        study_sha256=STUDY,
        lock_sha256=LOCK,
        answers_sha256=ANSWERS,
        qualification_sha256=sha(report),
        decoder=cost(answers.values()),
        cohorts=groups,
        natural_by_kind=by_kind,
        checks=checks,
        decision="READY_FOR_INDEPENDENT_REVIEW" if all(checks.values()) else "HOLD_WRITER",
    )
    return report, results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("distillfall", "study", "answers", "prior", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    df = distillfall(args.distillfall)
    data = [df.read(path) for path in (args.study, args.answers, args.prior, args.model)]
    report, results = evaluate(*data, df)
    args.out.mkdir(exist_ok=True, parents=True)
    for file, obj in (("passage", results), ("qualification", report)):
        with (args.out / (file + ".json")).open("x", encoding="utf8") as stream:
            json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(results["decision"], sha(results), sha(report))


if __name__ == "__main__":
    main()
