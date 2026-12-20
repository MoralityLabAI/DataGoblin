"""Check released qualification counts, denominators, margins and decision without private inputs."""

import json
import math
from pathlib import Path

from datagoblin.hillclimb.evidence import CONFIRM, MODEL, TRAIN
from datagoblin.hillclimb.paired import check, unique
from datagoblin.hillclimb.reader import rate
from datagoblin.hillclimb.sufficiency import ANSWERS, ARMS, PANEL, PROBES, gates

N = 60


def count(value, n=N):
    if not n:
        check(value is None, "conditional denominator")
        return 0
    k = value["success"]
    check(type(k) is int and 0 <= k <= n, "count")
    check(rate([True] * k + [False] * (n - k)) == value, "rate or interval")
    return k


def matrix(table, a, b, n=N):
    pp, pf, fp, ff = [table[k] for k in ("pass_pass", "pass_fail", "fail_pass", "fail_fail")]
    check(min(pp, pf, fp, ff) >= 0 and pp + pf + fp + ff == table["n"] == n, "matrix size")
    check(pp + pf == a and pp + fp == b and pf + fp == table["discordant"], "matrix margins")
    delta = table["delta"]
    check(math.isclose(delta["estimate"], (b - a) / n), "effect")
    check(
        1 <= delta["clusters"] <= n and 0 <= table["discordant_clusters"] <= min(pf + fp, delta["clusters"]), "clusters"
    )
    if delta["clusters"] >= 2:
        lo, hi = delta["ci95"]
        check(-1 <= lo <= delta["estimate"] <= hi <= 1, "interval")


def cost(rec, n):
    c = rec["calls"]
    check(0 <= c <= n and n - c <= rec["stops"] <= n, "call total")
    check(c <= rec["generated_tokens"] <= 32 * c and c <= rec["prompt_tokens"] <= 480 * c, "generation cap")


def verify(report, training, sources):
    v = report
    check(v["study"] == "DG-EVAL-03" and v["sources"] == N, "cohort")
    check(v["panel_sha256"] == PANEL and v["answers_sha256"] == ANSWERS, "commitments")
    check(v["model_sha256"] == training["model_sha256"] == MODEL, "frozen model")
    check(sources["train_sha256"] == TRAIN and sources["confirm_sha256"] == CONFIRM, "partitions")
    check(
        sources["train"] + sources["confirm"] == sources["unique_available"]
        and sources["public_pages"] == sources["excluded"] + sources["eligible"]
        and sources["unique_available"] <= sources["eligible"] - sources["previous_union"],
        "partition size",
    )
    check(0 <= v["hit_at_one"] <= v["hit_at_three"] <= N and v["retrieved_pages"] <= 3 * N, "retrieval")
    n = v["unique_cost"]["calls"]
    check(N <= n <= N * (len(ARMS) + 2 * len(PROBES)), "input count")
    cost(v["unique_cost"], n)

    conditions = []
    for group in ("baseline", "intervention"):
        b = v[group]
        hits = {}
        for c in PROBES:
            x = b["conditions"][c]
            hits[c] = count(x["accuracy"])
            check(0 <= x["correct_with_complete_fact"] <= hits[c], "grounded probe")
            cost(x["cost"], N)
            if c in ("empty", "relation", "subject"):
                check(hits[c] == x["abstentions"], "abstention")
            if c == "changed":
                check(hits[c] == x["foil_matches"], "substitution")
        hits["joint"] = count(b["both_orders"])
        check(hits["joint"] == b["order_swap"]["pass_pass"], "joint count")
        matrix(b["order_swap"], hits["first"], hits["last"])
        conditions.append(hits)
    for key, a in conditions[0].items():
        matrix(v["probe_changes"][key], a, conditions[1][key])

    book = v["retrieval"]
    plain_s = count(book["plain"]["sufficient"])
    for arm in ARMS:
        r = book[arm]
        visible = count(r["sufficient"])
        required = plain_s if arm == "filtered" else visible
        hits = count(r["task"])
        check(sum(r["supported_passes_by_plain_support"].values()) == hits, "task breakdown")
        check(count(r["answered_precision"], N - count(r["refusals"])) == hits, "selective accuracy")
        check(hits <= visible <= required and hits == count(r["supported_accuracy"], required), "eligible answers")
        check(count(r["raw_match"]) == hits + r["ungrounded_matches"], "raw answers")
        refused = count(r["unsupported_abstention"], N - required)
        check(refused <= count(r["refusals"]) and count(r["policy"]) == hits + refused, "policy totals")
        calls = count(r["passed_to_reader_on_unsupported"], N - required)
        check(N - required - calls <= refused, "skipped calls")
        check(0 <= r["processing_characters"] <= (N * 3 * 3500 if arm == "scan" else 0), "scan budget")
        cost(r["cost"], N)
        if arm == "plain":
            continue
        for key in ("task", "sufficient", "policy"):
            a, b = count(book["plain"][key]), count(r[key])
            matrix(v["plain_to_" + arm][key], a, b)
            if arm == "scan":
                matrix(v["shared_page_sensitivity"][key], a, b)
    matrix(
        v["unsupported_abstention_change"],
        *[count(book[k]["unsupported_abstention"], N - plain_s) for k in ("plain", "filtered")],
        N - plain_s,
    )
    count(v["stopped"])
    checks = gates(v["intervention"], book, v["plain_to_scan"], v["stopped"])
    check(checks == v["gates"], "criteria")
    verdict = "READY_FOR_INDEPENDENT_REVIEW" if all(checks.values()) else "HOLD_WRITER"
    check(v["outcome"] == verdict, "verdict")
    return verdict


def read(name):
    d = Path(__file__).with_name("evidence")
    return json.loads((d / f"{name}.json").read_bytes(), object_pairs_hook=unique)


if __name__ == "__main__":
    print(verify(read("sufficiency"), read("training"), read("sources")))
