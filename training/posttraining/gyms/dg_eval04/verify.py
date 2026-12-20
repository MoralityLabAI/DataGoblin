"""Verify public DG-EVAL-04 aggregates without private prompts, judgments or weights."""

import json
from pathlib import Path

from datagoblin.hillclimb.abstention import FRESH, MODEL, ORDER
from datagoblin.hillclimb.confirm import ANSWERS, ARMS, KINDS, PANEL, gates
from datagoblin.hillclimb.evidence import CONFIRM, TRAIN
from datagoblin.hillclimb.paired import CELLS, check, unique
from datagoblin.hillclimb.reader import rate


def count(value, n):
    if not n:
        check(value is None, "empty denominator")
        return 0
    k = value["success"]
    check(type(k) is int and 0 <= k <= n and value == rate([True] * k + [False] * (n - k)), "rate or interval")
    return k


def margins(metric, n):
    if not n:
        check(metric is None, "empty subset")
        return 0, 0
    old, new = (count(metric[k], n) for k in ("baseline", "verified"))
    m = metric["paired"]
    pp, pf, fp, ff = [m[k] for k in CELLS]
    check(min(pp, pf, fp, ff) >= 0 and pp + pf + fp + ff == m["n"] == n, "matrix")
    check(pp + pf == old and pp + fp == new and pf + fp == m["discordant"] == m["discordant_clusters"], "margins")
    check(m["delta"]["clusters"] == n and 0 <= metric["shared_discordant_clusters"] <= pf + fp, "clusters")
    for d in (m["delta"], metric["shared_pages"]):
        check(d["estimate"] == (new - old) / n and 1 <= d["clusters"] <= n, "effect")
        if d["clusters"] == 1:
            check(d["ci95"] is None, "insufficient clusters")
        else:
            lo, hi = d["ci95"]
            check(-1 <= lo <= d["estimate"] <= hi <= 1, "interval")
    return old, new


def audit(group, n, support):
    task = margins(group["task"], n)
    policy = margins(group["policy"], n)
    coverage = margins(group["coverage"], n)
    abstain = margins(group["abstention"], n - support)
    check(0 <= group["visible_support"] <= support, "support")
    check(task == margins(group["supported_accuracy"], support), "task credit")
    check(
        task[1] <= task[0] <= group["visible_support"] and coverage[1] <= coverage[0] and abstain[1] >= abstain[0],
        "direction",
    )
    for i, side in enumerate(("baseline", "verified")):
        x = group[side]
        check(policy[i] == task[i] + abstain[i], "policy")
        check(x["unsupported_answers"] == n - support - abstain[i], "unsafe answer")
        check(x["supported_abstentions"] == n - coverage[i] - abstain[i], "over-refusal")
        check(count(x["answered_precision"], coverage[i]) == task[i], "precision")
        check(0 <= x["ungrounded_matches"] <= coverage[i] - task[i], "unearned match")


def verify(r, f, s, errors):
    n = r["questions"]
    check(r["study"] == "DG-EVAL-04" and n == 64 == r["n_per_cell"] * 4, "panel size")
    check(r["panel_sha256"] == PANEL and r["answers_sha256"] == ANSWERS, "panel or reader")
    check(r["model_sha256"] == f["model_sha256"] == MODEL and f["train_sha256"] == s["train_sha256"] == TRAIN, "fit")
    check(s["prior_pool_sha256"] == CONFIRM and s["order_sha256"] == ORDER and s["fresh_sha256"] == FRESH, "partition")
    check(s["prior_pool"] - s["prior_spent"] - s["additional_preview_exclusions"] == s["fresh"] == 485, "reserve")
    check(
        f["valid_recall"] == 502 / f["positives"] and f["invalid_acceptance"] == 3 / (f["analogues"] - f["positives"]),
        "calibration",
    )
    check(1 <= r["connected_components"] <= n <= r["distinct_pages"] <= s["fresh"], "pages")
    stopped = count(r["terminated"], n)
    d = r["decoder"]
    calls = d["calls"]
    check(2 * n <= calls <= 5 * n and n - stopped <= calls - d["stops"] <= 5 * (n - stopped), "calls and stops")
    check(calls <= d["prompt_tokens"] <= 480 * calls and calls <= d["generated_tokens"] <= 32 * calls, "caps")
    check(set(r["arms"]) == set(ARMS), "arms")
    for name, arm in r["arms"].items():
        for k in ("all", *KINDS):
            size = n if k == "all" else n // 2
            visible = arm[k]["visible_support"]
            expected = {"scan": visible, "clean": size, "distractor": 0}.get(name, size // 2)
            audit(arm[k], size, expected)
            if name != "filter03":
                check(expected == visible, "support balance")
        check(arm["all"]["visible_support"] == sum(arm[k]["visible_support"] for k in KINDS), "support total")
        for metric in ("task", "policy", "coverage", "supported_accuracy", "abstention"):
            for cell in CELLS:
                total, prose, field = (
                    part[metric]["paired"][cell] if part[metric] else 0
                    for part in (arm["all"], arm["prose"], arm["field"])
                )
                check(total == prose + field, "stratum total")
    check(r["checks"] == gates(r) and not all(r["checks"].values()) and r["decision"] == "HOLD_WRITER", "decision")
    for k in ("panel_sha256", "model_sha256", "answers_sha256"):
        check(errors[k] == r[k], "diagnostic input")
    sizes = errors["component_sizes"]
    check(sum(sizes) == n and len(sizes) == r["connected_components"], "component sizes")
    lost = r["arms"]["plain"]["all"]["task"]["paired"]["pass_fail"]
    check(lost == sum(errors["plain_lost"].values()) == sum(errors["plain_lost_first_flag"].values()), "lost")
    unsafe = r["arms"]["distractor"]["all"]["verified"]["unsupported_answers"]
    check(unsafe == sum(errors["distractor_answered"].values()), "unsafe")
    check(0 < errors["distinct_unsafe_vectors"] <= unsafe, "unsafe features")
    for arm, count_same in errors["same_winning_features_as_unsafe"].items():
        check(0 <= count_same <= r["arms"][arm]["all"]["task"]["verified"]["success"], "feature overlap")


if __name__ == "__main__":

    def read(k):
        return json.loads((Path(__file__).parent / "evidence" / (k + ".json")).read_bytes(), object_pairs_hook=unique)

    verify(read("abstention"), read("fit"), read("sources"), read("errors"))
    print("DG-EVAL-04 aggregate checks passed")
