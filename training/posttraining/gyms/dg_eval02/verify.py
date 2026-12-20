"""Public arithmetic audit of the released aggregates. No weights or panels needed."""

import itertools
import json
import math
from pathlib import Path

from datagoblin.hillclimb.paired import check, unique
from datagoblin.hillclimb.reader import ARMS, NOTES, ORDER, PANEL, SIZE, TRIAL, gates, rate


def verify_rate(stat, n):
    k = stat["success"]
    check(type(k) is int and 0 <= k <= n, "invalid count")
    rebuilt = rate([True] * k + [False] * (n - k))
    check(stat == rebuilt, "proportion or interval mismatch")
    return k


def matrix(m, old, new, n=SIZE):
    pp, pf, fp, ff = (m[k] for k in ("pass_pass", "pass_fail", "fail_pass", "fail_fail"))
    check(min(pp, pf, fp, ff) >= 0 and pp + pf + fp + ff == m["n"] == n, "paired table")
    check(pp + pf == old and pp + fp == new and fp + pf == m["discordant"], "paired margins")
    check(math.isclose(m["delta"]["estimate"], (new - old) / n), "paired delta")
    check(0 <= m["discordant_clusters"] <= min(fp + pf, m["delta"]["clusters"]), "group count")
    lo, hi = m["delta"]["ci95"]
    check(-1 <= lo <= m["delta"]["estimate"] <= hi <= 1, "interval range")


def confusion(c, n):
    tp, fp, tn, fn = [c[k] for k in ("tp", "fp", "tn", "fn")]
    check(min(tp, fp, tn, fn) >= 0 and tp + fp + tn + fn == n, "confusion counts")
    check(c["error"]["clusters"] == SIZE and math.isclose(c["error"]["estimate"], (fp + fn) / n), "error rate")
    k = verify_rate(c["sources_with_error"], SIZE)
    check(k <= fp + fn and (k == 0) == (fp + fn == 0), "source errors")
    return tp + fn


def verify(v):
    check(v["panel_sha256"] == PANEL and v["schedule_sha256"] == ORDER, "design identity")
    check(v["study"] == "DG-EVAL-02" and v["trial_sha256"] == TRIAL, "receipt")
    r = v["retrieval"]
    check(r["eligible"] + r["excluded"] == r["public_pages"] == 2590 and r["unresolved_filenames"] == 0, "partition")
    check(r["n"] == SIZE and 0 <= r["page_at_1"] <= r["page_at_3"] <= SIZE, "retrieval")
    s = verify_rate(r["direct_support"], SIZE)
    check(s == 16 and s + r["lexical_only"] == r["capped_presence"] <= r["uncapped_presence"] <= SIZE, "support")
    counts = {}
    readers = v["readers"]
    for a in ARMS:
        book = readers[a]
        scores = book["conditions"]
        d = {c: verify_rate(scores[c]["policy"], SIZE) for c in NOTES}
        d["both"] = verify_rate(book["both_orders"], SIZE)
        d["task"] = verify_rate(book["plain_task"], SIZE)
        check(d["task"] == verify_rate(book["plain_answer"], s), "task support")
        check(d["plain"] == d["task"] + verify_rate(book["plain_abstain"], SIZE - s), "plain policy")
        check(d["both"] == book["swap"]["pass_pass"], "joint order")
        matrix(book["swap"], d["first"], d["last"])
        matrix(book["plain_to_clean"], d["task"], d["clean"])
        terminated = verify_rate(book["stopped_all"], SIZE)
        for c, t in scores.items():
            check(terminated <= t["stops"] <= SIZE and 1 <= t["mean_new_tokens"] <= 32, "decoder")
            field = "abstain" if c in ("missing", "misleading") else "foil" if c == "changed" else "original_match"
            if c != "plain":
                check(t[field] == d[c], "policy target")
        counts[a] = d
    for left, right in itertools.pairwise(ARMS):
        for c, k in counts[left].items():
            matrix(v[left + "_to_" + right][c], k, counts[right][c])
    matrix(v["sensitivity_shared_retrieval"], counts["aleph"]["task"], counts["qwen"]["task"])
    g = v["grader"]
    masks, tests = g["masked"], g["challenges"]
    check(masks["pairs"] == SIZE * 2 and tests["n"] == sum(tests["counts"].values()), "audit size")
    for table, n in ((masks, 2 * masks["pairs"] - masks["ambiguous"]), (tests, tests["n"])):
        check(confusion(table["v2"], n) == confusion(table["substring"], n), "shared references")
    a = masks["v2"]
    required = dict(
        controls=tests["v2"]["fn"] == tests["v2"]["fp"] == 0,
        stable=masks["order_flips"] == masks["ambiguous"] == 0,
        volume=min(a["tp"] + a["fn"], a["tn"] + a["fp"]) >= 30,
        accepts=a["fp"] == 0,
        rejects=a["fn"] <= 0.05 * (a["tp"] + a["fn"]),
    )
    check(g["gates"] == required and g["qualified"] == all(required.values()), "grader decision")
    expected = gates(readers["qwen"], readers["aleph"])
    check(v["reader_gates"] == expected and v["reader_qualified"] == all(expected.values()), "reader decision")
    verdict = (
        "GRADER_REVIEW_REQUIRED"
        if not g["qualified"]
        else ("QUALIFIED_FOR_CONFIRMATION" if all(expected.values()) else "READER_FAILED")
    )
    check(v["outcome"] == verdict, "screen outcome")
    return verdict


if __name__ == "__main__":
    receipt = Path(__file__).with_name("evidence") / "qualification.json"
    print(verify(json.loads(receipt.read_text(encoding="utf8"), object_pairs_hook=unique)))
