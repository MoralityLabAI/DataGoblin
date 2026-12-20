"""Audit released arithmetic and locks. No private examples or model weights required."""

import json
from pathlib import Path

from datagoblin.hillclimb import abstention, attribution
from datagoblin.hillclimb.evidence import TRAIN
from datagoblin.hillclimb.paired import CELLS, check, sha, unique
from datagoblin.hillclimb.prose import ANSWERS, CONTROLS, KINDS, PANEL, ROUTES, SIDES, gates
from datagoblin.hillclimb.reader import rate

SOURCES = "d189e25eec75d9e1d148db298882082590d3074c7932c9f84e25f559740d4d21"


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
        t = m[k + "_to_dg05"]
        pp, pf, fp, ff = [t[c] for c in CELLS]
        check(min(pp, pf, fp, ff) >= 0 and pp + pf + fp + ff == n == t["n"], "paired size")
        check(pp + pf == counts[k] and pp + fp == counts["dg05"], "margins")
        check(pf + fp == t["discordant"] == t["discordant_clusters"], "discordance")
        check(0 <= t["shared_discordant_clusters"] <= min(t["discordant"], t["shared_pages"]["clusters"]), "shared")
        delta(t["delta"], fp - pf, n, n)
        delta(t["shared_pages"], fp - pf, n, None)
    return counts


def group(g):
    n = g["n"]
    out = {}
    for mode in ("forced", "generated"):
        counts = {k: compare(g[mode][k], n, mode == "forced") for k in (*CONTROLS, "joint")}
        for side, j in counts["joint"].items():
            cells = [counts[k][side] for k in CONTROLS]
            check(sum(cells) - 2 * n <= j <= min(cells), "joint")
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


def verify(r, fit, sources, errors):
    check(sha(sources) == SOURCES and fit["train_sha256"] == TRAIN, "source lock")
    check(fit["model_sha256"] == r["model_sha256"] == attribution.MODEL, "fit")
    check(
        sum(fit[t + "_" + v] for t in ("valid", "invalid") for v in ("kept", "refused")) == fit["calibration_n"],
        "fit totals",
    )
    check(r["study"] == "DG-EVAL-05" and r["panel_sha256"] == PANEL and r["answers_sha256"] == ANSWERS, "input locks")
    check(r["prior_sha256"] == abstention.MODEL, "prior")
    n = r["groups"]["all"]["n"]
    check(n == sum(r["groups"][k]["n"] for k in KINDS) == sum(r["component_sizes"]) == 96, "sample")
    check(all(r["groups"][k]["n"] == 32 for k in KINDS), "strata")
    d = r["decoder"]
    calls = d["calls"]
    check(count(r["terminated"], n) == n and d["stops"] == calls <= 5 * n, "decoding")
    check(calls <= d["prompt_tokens"] <= 480 * calls and calls <= d["generated_tokens"] <= 32 * calls, "cap")
    check(0 <= r["hit_at_one"] <= r["hit_at_three"] <= n <= r["distinct_pages"] <= sources["eligible"], "retrieval")
    groups = {k: group(v) for k, v in r["groups"].items()}
    for label, m in groups["all"].items():
        for side in ("raw_to_dg05", "dg04_to_dg05"):
            if side not in m:
                continue
            for cell in CELLS:
                check(m[side][cell] == sum(groups[k][label][side][cell] for k in KINDS if groups[k][label]), "strata")
    for key in ("panel_sha256", "prior_sha256", "model_sha256"):
        check(errors[key] == r[key], "analysis lock")
    forced = r["groups"]["all"]["forced"]
    check(sum(errors["clean_loss_first_flag"].values()) == n - forced["clean"]["dg05"]["success"], "loss count")
    for arm, v in errors["accepted_errors"].items():
        check(0 <= v["also_seen_on_valid"] <= v["accepted"] == n - forced[arm]["dg05"]["success"], "unsafe")
    joint = forced["joint"]["dg04_to_dg05"]
    patterns = errors["joint_by_template_pair"]
    check(sum(errors["pattern_sizes"]) == n and all(joint[k] == patterns[k] for k in CELLS), "template accounting")
    delta(patterns["delta"], joint["fail_pass"] - joint["pass_fail"], n, len(errors["pattern_sizes"]))
    check(r["checks"] == gates(r) and not all(r["checks"].values()) and r["decision"] == "HOLD_WRITER", "decision")


if __name__ == "__main__":

    def load(name):
        return json.loads(
            (Path(__file__).parent / "evidence" / (name + ".json")).read_bytes(), object_pairs_hook=unique
        )

    verify(load("prose"), load("fit"), load("sources"), load("errors"))
    print("DG-EVAL-05 aggregate checks passed")
