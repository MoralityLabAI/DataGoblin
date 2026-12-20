"""Check published aggregate arithmetic and cross-check against the locked Distillfall report."""

import argparse
import json
from pathlib import Path

from datagoblin.hillclimb.paired import CELLS, DRAWS, check, sha, unique
from datagoblin.hillclimb.passage import MODEL
from datagoblin.hillclimb.passage_eval import ANSWERS, LOCK, ROUTES, STUDY, distillfall, gates
from datagoblin.hillclimb.reader import rate

SYSTEMS = ("raw", "prior", "candidate")
METRICS = {"support", "prior_task", "raw_task", "candidate_task", "prior_policy"}


def read(name):
    data = (Path(__file__).parent / "evidence" / (name + ".json")).read_bytes()
    return json.loads(data, object_pairs_hook=unique)


def cohort(c):
    n = c["n"]
    totals = {}
    check(set(c["rates"]) == set(ROUTES) and set(c["compared_with_selected"]) == set(ROUTES[:-1]), "routes")
    for k, rates in c["rates"].items():
        x = totals[k] = {m: r["success"] for m, r in rates.items()}
        for m, r in rates.items():
            t = x[m]
            check(0 <= t <= n and r == rate([True] * t + [False] * (n - t)), "rate")
        check(x["empty"] + x["support"] <= n, "empty support")
        for s in SYSTEMS:
            task = x[s + "_task"]
            bad = x[s + "_unsupported_attempt"]
            check(task <= x[s + "_attempt"] - bad <= x["support"], "coverage")
            check(x[s + "_policy"] == task + n - x["support"] - bad, "abstentions")
            check(bad + x["support"] + x["empty"] <= n, "unsupported attempt")
    for k, pairs in c["compared_with_selected"].items():
        check(set(pairs) == METRICS, "paired endpoints")
        for m, pair in pairs.items():
            a, b, d, e = [pair[cell] for cell in CELLS]
            check(min(a, b, d, e) >= 0 and a + b + d + e == n == pair["n"], "transition total")
            check(a + b == totals[k][m] and a + d == totals["selected"][m], "marginals")
            check(b + d == pair["discordant"] == pair["discordant_clusters"], "discordance")
            check(pair["delta"]["clusters"] == n and pair["retrieval"]["clusters"] == c["clusters"], "units")
            for field in ("delta", "query", "retrieval"):
                check(pair[field]["estimate"] == (d - b) / n, "difference")
    return totals


def reconcile(all_rows, parts):
    check(all_rows["n"] == sum(p["n"] for p in parts), "denominator")
    for k, rates in all_rows["rates"].items():
        for m, r in rates.items():
            check(r["success"] == sum(p["rates"][k][m]["success"] for p in parts), "subgroups")
    for k, pairs in all_rows["compared_with_selected"].items():
        for m, t in pairs.items():
            for cell in CELLS:
                check(t[cell] == sum(p["compared_with_selected"][k][m][cell] for p in parts), "subgroup matrix")


def verify(r, q, freeze):
    lock = freeze["lock"]
    check(sha(lock) == freeze["lock_sha256"] == r["lock_sha256"] == q["lock_sha256"] == LOCK, "lock")
    check(freeze["study_sha256"] == r["study_sha256"] == STUDY and r["answers_sha256"] == ANSWERS, "inputs")
    check(sha(q) == r["qualification_sha256"] and q["draws"] == DRAWS and q["training_ready"] is False, "scorer")
    groups, kinds = r["cohorts"], r["natural_by_kind"]
    check({k: v["n"] for k, v in kinds.items()} == dict(director=10, film_year=10, born_year=8), "primary")
    check({k: v["n"] for k, v in groups.items() if k != "all"} == freeze["cohorts"], "sample")
    for part in [*kinds.values(), groups["natural"], groups["missing"], groups["supported"]]:
        cohort(part)
    reconcile(groups["natural"], list(kinds.values()))
    reconcile(groups["all"], [groups[k] for k in freeze["cohorts"]])
    totals = cohort(groups["all"])
    n = groups["all"]["n"]
    check(n == lock["cases"] == lock["families"] == 60 and lock["roots"] == n * 8, "panel")
    check(lock["nonempty_inputs"] == 8 * n - sum(x["empty"] for x in totals.values()), "cells")
    decoder = r["decoder"]
    check(0 < decoder["calls"] == freeze["distinct_inputs"] <= lock["nonempty_inputs"] <= 480, "calls")
    check(
        decoder["generated_tokens"] <= decoder["calls"] * 32 and decoder["prompt_tokens"] <= decoder["calls"] * 480,
        "decoder",
    )
    check(set(q["routes"]) == set(ROUTES), "qualification routes")
    for k, item in q["routes"].items():
        x = totals[k]
        check(x["support"] == item["supported"] == item["supported_families"] == freeze["support"][k] >= 20, "positive")
        check(n - x["support"] == item["unsupported"] == item["unsupported_families"] >= 10, "negative")
        check(item["empty"] == x["empty"] and q["checks"][k + "_size"], "support floor")
        for s in SYSTEMS:
            check(item["task"][s]["passes"]["success"] == x[s + "_task"], "task")
            check(item["task"][s]["coverage"]["success"] == x[s + "_attempt"], "attempts")
            check(item["policy"][s]["success"] == x[s + "_policy"], "policy")
    check(r["checks"] == gates(groups["natural"], q), "gates")
    for report in (q, r):
        verdict = "READY_FOR_INDEPENDENT_REVIEW" if all(report["checks"].values()) else "HOLD_WRITER"
        check(report["decision"] == verdict, "decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distillfall", type=Path, help="Also recompute the qualification gates with pinned code")
    args = parser.parse_args()
    fit, screen, enrollment = [read(k) for k in ("fit", "sources", "enrollment")]
    check(fit["model_sha256"] == MODEL, "passage weights")
    check(screen["examined"] == screen["eligible"] + sum(screen["excluded"].values()), "inventory")
    flow = read("flow")
    extra = sum(flow["other_relations_excluded"].values())
    check(sum(screen["candidates"].values()) == enrollment["screened"] + extra, "screen")
    check(flow["reserved_families"] == enrollment["cohorts"]["natural"] + enrollment["cohorts"]["missing"], "reserved")
    check(enrollment["overlap"] == 0, "template reuse")
    freeze = read("freeze")
    check(enrollment["cohorts"] == freeze["cohorts"] and enrollment["forms"] == freeze["lock"]["forms"], "cohorts")
    results = read("passage")
    report = read("qualification")
    verify(results, report, freeze)
    for k, metrics in results["cohorts"]["natural"]["compared_with_selected"].items():
        wins = sum(flow["natural_prior_rescues_by_old_failure"][k].values())
        losses = sum(flow["natural_prior_losses_by_new_failure"][k].values())
        check((wins, losses) == (metrics["prior_task"]["fail_pass"], metrics["prior_task"]["pass_fail"]), "flow")
    lost = report["routes"]["selected"]["supported_accuracy"]["raw_to_candidate"]["pass_fail"]
    check(sum(flow["selected_candidate_filtered_correct"].values()) == lost, "filter loss")
    if args.distillfall:
        df = distillfall(args.distillfall)
        check(df.gates(report, freeze["lock"]["limits"], False) == report["checks"], "Distillfall gates")
    print(results["decision"], sha(results), results["qualification_sha256"])
