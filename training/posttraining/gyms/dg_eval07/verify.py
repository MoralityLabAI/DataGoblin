"""Audit released arithmetic and locks. No private examples or model weights required."""

import json
from pathlib import Path

from datagoblin.hillclimb import resolution, work_credit
from datagoblin.hillclimb.evidence import TRAIN
from datagoblin.hillclimb.paired import CELLS, check, sha, unique
from datagoblin.hillclimb.reader import rate
from datagoblin.hillclimb.work_eval import ANSWERS, EVENTS, KINDS, PANEL, QUOTA, ROUTES, SIDES, gates

SOURCES = "ae4fe5414fae06aa485d22ea84d41f26c7d58d1d9305874d096eeb21125a5dc7"
WORDING = "7008a6ee4b124493f8dc87b6e04549b6d07dcc7a3dd2cee0c8455ee49099f00a"


def count(stat, n):
    k = stat["success"]
    check(type(k) is int and 0 <= k <= n and rate([True] * k + [False] * (n - k)) == stat, "rate or Wilson interval")
    return k


def delta(x, d, n, clusters):
    check(x["estimate"] == d / n and 1 <= x["clusters"] <= n, "effect")
    if clusters is not None:
        check(x["clusters"] == clusters, "cluster count")
    if x["clusters"] == 1:
        check(x["ci95"] is None, "one group")
    else:
        lo, hi = x["ci95"]
        check(-1 <= lo <= hi <= 1, "interval")


def compare(m, n, forced=False):
    sides = SIDES[1:] if forced else SIDES
    if n == 0:
        check(m is None, "unsupported denominator")
        return dict.fromkeys(sides, 0)
    counts = {k: count(m[k], n) for k in sides}
    for k in sides[:-1]:
        t = m[k + "_to_dg07"]
        pp, pf, fp, ff = [t[c] for c in CELLS]
        check(min(pp, pf, fp, ff) >= 0 and pp + pf + fp + ff == n == t["n"], "paired size")
        check(pp + pf == counts[k] and pp + fp == counts["dg07"], "margins")
        check(pf + fp == t["discordant"] == t["discordant_clusters"], "discordance")
        check(0 <= t["shared_discordant_clusters"] <= min(t["discordant"], t["shared_pages"]["clusters"]), "shared")
        delta(t["delta"], fp - pf, n, n)
        delta(t["shared_pages"], fp - pf, n, None)
    return counts


def group(g):
    n = g["n"]
    out = {}
    for mode in ("forced", "generated"):
        counts = {k: compare(g[mode][k], n, mode == "forced") for k in EVENTS}
        for key, arms in EVENTS.items():
            for side, j in counts[key].items():
                cells = [counts[k][side] for k in arms]
                check(sum(cells) - (len(arms) - 1) * n <= j <= min(cells), "joint")
        for k, m in g[mode].items():
            out[mode, k] = m
    for k in ROUTES:
        v = g[k]
        m = v["supported"]
        e = v["empty"]
        check(v["n"] == n and 0 <= m <= n and 0 <= e <= n - m, "support")
        task = compare(v["supported_accuracy"], m)
        abstain = compare(v["abstention"], n - m)
        policy = compare(v["policy"], n)
        active = compare(v["nonempty_abstention"], n - m - e if e else 0)
        for s in SIDES:
            check(task[s] + abstain[s] == policy[s], "policy accounting")
            check(count(v["task"][s], n) == task[s], "task accounting")
            answered = count(v["coverage"][s], n)
            check(task[s] + n - m - abstain[s] <= answered <= n - abstain[s], "coverage")
            check(0 <= v["ungrounded_matches"][s] <= n - m - abstain[s], "ungrounded matches")
            if e:
                check(active[s] + e == abstain[s], "automatic refusals")
        for key in ("supported_accuracy", "abstention", "policy"):
            out[k, key] = v[key]
    return out


def verify(r, fit, sources, wording):
    check(sha(wording) == WORDING and wording["source_receipt_sha256"] == SOURCES, "wording lock")
    check(wording["overlap"] == 0 and wording["development_sha256"] == fit["wording_sha256"], "wording overlap")
    check(wording["fresh_forms"] == 64 and wording["quota"] == QUOTA and sources["examined"] == 6500, "panel")
    check(sources["eligible"] + sum(sources["excluded"].values()) == sources["examined"], "index")

    check(sha(sources) == SOURCES and fit["train_sha256"] == TRAIN, "source lock")
    check(fit["model_sha256"] == r["model_sha256"] == work_credit.MODEL, "fit")
    check(
        sum(fit[t + "_" + v] for t in ("valid", "invalid") for v in ("kept", "refused")) == fit["calibration_n"],
        "fit totals",
    )
    check(r["study"] == "DG-EVAL-07" and r["panel_sha256"] == PANEL and r["answers_sha256"] == ANSWERS, "input locks")
    check(r["prior_sha256"] == resolution.MODEL, "prior")
    n = r["groups"]["all"]["n"]
    check(n == sum(r["groups"][k]["n"] for k in KINDS) == sum(r["component_sizes"]) == 80, "sample")
    check(all(r["groups"][k]["n"] == QUOTA[k] for k in KINDS), "strata")
    d = r["decoder"]
    calls = d["calls"]
    check(count(r["terminated"], n) == n and d["stops"] == calls <= 6 * n, "decoding")
    check(calls <= d["prompt_tokens"] <= 480 * calls and calls <= d["generated_tokens"] <= 32 * calls, "cap")
    check(0 <= r["hit_at_one"] <= r["hit_at_three"] <= n <= r["distinct_pages"] <= sources["eligible"], "retrieval")
    groups = {k: group(v) for k, v in r["groups"].items()}
    for label, m in groups["all"].items():
        for side in ("raw_to_dg07", "dg06_to_dg07"):
            if side not in m:
                continue
            for cell in CELLS:
                check(m[side][cell] == sum(groups[k][label][side][cell] for k in KINDS if groups[k][label]), "strata")
    forced = r["groups"]["all"]["forced"]
    check(count(r["parsed"], n) == n, "adapter")
    for mode in ["forced", "generated"]:
        primary = r["groups"]["all"][mode]["pair"]
        for side in ("raw", "dg06"):
            if side not in primary:
                continue
            tag = side + "_to_dg07"
            pair = primary[tag]
            for by in ("frame", "qgroup", "role_group"):
                delta(pair[by], pair["fail_pass"] - pair["pass_fail"], n, 16)
            for left, right in (("first", "second"),):
                lm, rm = [r["strata"][k][mode] for k in (left, right)]
                for m in (lm, rm):
                    compare(m, n // 2, mode == "forced")
                check(all(lm[tag][c] + rm[tag][c] == pair[c] for c in CELLS), "order strata")
    check(set(r["errors_per_frame"]) == {"positive", "subject", "relation"}, "diagnostics")
    for k, v in r["errors_per_frame"].items():
        check(
            len(v) == 16 and all(0 <= x <= 5 for x in v) and sum(v) == n - forced[k]["dg07"]["success"],
            "wording errors",
        )
    expected = gates(r)
    decision = "READY_FOR_INDEPENDENT_REVIEW" if all(expected.values()) else "HOLD_WRITER"
    check(r["checks"] == expected and r["decision"] == decision, "decision")


if __name__ == "__main__":

    def load(name):
        return json.loads(
            (Path(__file__).parent / "evidence" / (name + ".json")).read_bytes(), object_pairs_hook=unique
        )

    verify(load("work"), load("fit"), load("sources"), load("wording"))
    print("DG-EVAL-07 aggregate checks passed")
