"""Audit released arithmetic and locks. No private examples or model weights required."""

import json
from pathlib import Path

from datagoblin.hillclimb import attribution, resolution
from datagoblin.hillclimb.evidence import TRAIN
from datagoblin.hillclimb.name_eval import ANSWERS, EVENTS, KINDS, PANEL, QUOTA, ROUTES, SIDES, gates
from datagoblin.hillclimb.paired import CELLS, check, sha, unique
from datagoblin.hillclimb.reader import rate

SOURCES = "02a054c75a075842852de5a16f87eaf10e1b4204f9c2b9dbeb11effa4ba236db"
WORDING = "d4e688705ee3a8609d86d836cf25002d63fa4bbda6b6005e1e0d9be25e4c33b7"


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
        t = m[k + "_to_dg06"]
        pp, pf, fp, ff = [t[c] for c in CELLS]
        check(min(pp, pf, fp, ff) >= 0 and pp + pf + fp + ff == n == t["n"], "paired size")
        check(pp + pf == counts[k] and pp + fp == counts["dg06"], "margins")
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


def verify(r, fit, sources, errors, wording):
    check(sha(wording) == WORDING and wording["source_receipt_sha256"] == SOURCES, "wording lock")
    check(wording["overlap"] == 0 and wording["development_sha256"] == fit["wording_sha256"], "wording overlap")
    check(sources["eligible"] + sum(sources["excluded"].values()) == sources["examined"], "index")

    check(sha(sources) == SOURCES and fit["train_sha256"] == TRAIN, "source lock")
    check(fit["model_sha256"] == r["model_sha256"] == resolution.MODEL, "fit")
    check(
        sum(fit[t + "_" + v] for t in ("valid", "invalid") for v in ("kept", "refused")) == fit["calibration_n"],
        "fit totals",
    )
    check(r["study"] == "DG-EVAL-06" and r["panel_sha256"] == PANEL and r["answers_sha256"] == ANSWERS, "input locks")
    check(r["prior_sha256"] == attribution.MODEL, "prior")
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
        for side in ("raw_to_dg06", "dg05_to_dg06"):
            if side not in m:
                continue
            for cell in CELLS:
                check(m[side][cell] == sum(groups[k][label][side][cell] for k in KINDS if groups[k][label]), "strata")
    for key in ("panel_sha256", "prior_sha256", "model_sha256"):
        check(errors[key] == r[key], "analysis lock")
    forced = r["groups"]["all"]["forced"]
    check(count(r["parsed"], n) == n, "adapter")
    for mode in ["forced", "generated"]:
        primary = r["groups"]["all"][mode]["pair"]
        for side in ("raw", "dg05"):
            if side not in primary:
                continue
            tag = side + "_to_dg06"
            pair = primary[tag]
            for by in ("frame", "qgroup", "role_group"):
                delta(pair[by], pair["fail_pass"] - pair["pass_fail"], n, 24)
            for left, right in (("near", "distant"), ("first", "second")):
                lm, rm = [r["strata"][k][mode] for k in (left, right)]
                for m in (lm, rm):
                    compare(m, n // 2, mode == "forced")
                check(all(lm[tag][c] + rm[tag][c] == pair[c] for c in CELLS), "name strata")
    titles = errors["complete_by_title"]
    check(
        all(
            titles["all_literal"][c] + titles["all_nonliteral"][c] == forced["clean"]["dg05_to_dg06"][c] for c in CELLS
        ),
        "title totals",
    )
    for k, v in errors["errors_per_frame"].items():
        check(len(v) == 24 and sum(v) == n - forced[k]["dg06"]["success"], "wording errors")
    check(
        sum(m["accepted"] for m in errors["wrong_role"].values()) == n - forced["relation"]["dg06"]["success"],
        "role totals",
    )
    check(r["checks"] == gates(r) and not all(r["checks"].values()) and r["decision"] == "HOLD_WRITER", "decision")


if __name__ == "__main__":

    def load(name):
        return json.loads(
            (Path(__file__).parent / "evidence" / (name + ".json")).read_bytes(), object_pairs_hook=unique
        )

    verify(load("names"), load("fit"), load("sources"), load("errors"), load("wording"))
    print("DG-EVAL-06 aggregate checks passed")
