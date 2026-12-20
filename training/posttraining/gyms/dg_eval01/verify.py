"""Check published accounting without weights, prompts or raw scores. Standard library only."""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(x):
    if not x:
        raise ValueError("inconsistent DG-EVAL-01 evidence")


def same(x, y):
    require(math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10))


def matrix(x, a, b, n):
    pp, pf, fp, ff = [x[k] for k in ("pass_pass", "pass_fail", "fail_pass", "fail_fail")]
    require(all(type(t) is int and t >= 0 for t in (pp, pf, fp, ff)))
    require(pp + pf == a and pp + fp == b and pp + pf + fp + ff == x["n"] == n and pf + fp == x["discordant"])
    same(x["delta"]["estimate"], (b - a) / n)


def verify(folder=HERE / "evidence"):
    def get(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))

    archive, loss, study = map(get, ("archive", "decomp", "study"))
    old = archive["original"]
    for split in ("dev_results", "held_out_results"):
        cells = old[split]
        a = cells["frozen_aleph"]["wiki"]["answer_correct"]
        for row in cells.values():
            b = row["wiki"]["answer_correct"]
            n = row["wiki"]["n"]
            same(round(b / n, 4), row["wiki"]["answer_acc"])
            if row["vs_frozen"]:
                for pp, pf, fp, ff in row["vs_frozen"]["possible_pp_pf_fp_ff"]:
                    require(min(pp, pf, fp, ff) >= 0 and pp + pf == a and pp + fp == b and sum([pp, pf, fp, ff]) == n)
    for domain, arms in loss.items():
        for name, v in arms.items():
            parts = [item for k, item in v["loss"].items() if k != "all"]
            total = v["loss"]["all"]
            require(sum(x["tokens"] for x in parts) == total["tokens"] == old[domain + "_dev"]["shifted_mask"])
            same(sum(x["nats"] for x in parts), total["nats"])
            for part in v["loss"].values():
                if part["tokens"]:
                    same(part["nll"] * part["tokens"], part["nats"])
                else:
                    require(part["nll"] is None)
            if domain == "smoldata":
                receipt = old["dev_results"][name]["smoldata"]
                require(receipt["supervised_tokens"] == total["tokens"])
                require(abs(receipt["assistant_nll_nats_per_tok"] - total["nll"]) < 0.0005)
            if name != "frozen_aleph":
                same(v["gain_per_scored_token"]["estimate"], arms["frozen_aleph"]["loss"]["all"]["nll"] - total["nll"])
    dory = archive["changed_reader_replay"]["arms"]
    for v in dory.values():
        require(v["all_correct"] == v["evidence_present_correct"] + v["retrieval_miss_correct"])
        matrix(v["vs_frozen"], dory["frozen_aleph"]["all_correct"], v["all_correct"], 36)
        matrix(v["vs_plain"], dory["plain_topk"]["all_correct"], v["all_correct"], 36)
    paired = study["matched"]
    require(paired["outcome"] == "GRADER_REVIEW_REQUIRED" and not paired["eligible"])
    points = {}
    for name, row in paired["checkpoints"].items():
        points[name] = (row["pass"], row["retention"], -row["cost"])
        same(row["pass"] * 36, study["writers"][name]["correct"])
        if name != paired["incumbent"]:
            for kind, metric, n in (("questions", "pass", 36), ("controls", "retention", 40)):
                matrix(
                    paired["paired"][name][kind],
                    round(n * paired["checkpoints"][paired["incumbent"]][metric]),
                    round(n * row[metric]),
                    n,
                )
    require(
        sorted(
            k
            for k, v in points.items()
            if not any(w != v and all(a >= b for a, b in zip(w, v, strict=True)) for w in points.values())
        )
        == paired["frontier"]
    )
    for tag in ("note_reader_cross", "identical_retrieval_cross", "plain_final_cross"):
        cross = study[tag]
        a, b, c, d = [cross["correct"][k] for k in "ABCD"]
        same(cross["evidence_old_reader"]["estimate"], (c - a) / 36)
        same(cross["reader_old_evidence"]["estimate"], (b - a) / 36)
        same(cross["interaction"]["estimate"], (d - c - b + a) / 36)
    run = study["intervention"]
    for label, counts in (("primary", "correct"), ("secondary", "note_hits")):
        for arm, result in run[label].items():
            matrix(result, run[counts][arm], run[counts]["weighted"], run["n"])
    for arm, item in run["prospective"].items():
        matrix(item["observed"], run["correct"][item["vs"]], run["correct"][arm], run["n"])
    require(run["retention"]["discordant"] == 0)
    print("DG-EVAL-01 aggregate arithmetic verified")


if __name__ == "__main__":
    verify()
