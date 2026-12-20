"""Post hoc aggregate feature collisions. Never change the locked scoring rule."""

import argparse
import json
from collections import Counter
from pathlib import Path

from datagoblin.hillclimb.abstention import MODEL, candidates, decide
from datagoblin.hillclimb.confirm import ANSWERS, PANEL, validate
from datagoblin.hillclimb.evidence import write
from datagoblin.hillclimb.paired import check, sha, unique
from datagoblin.hillclimb.reader import grade, overlap_clusters


def diagnosis(panel, answers, model):
    validate(panel, answers)
    rows = panel["rows"]
    lost, unsafe = Counter(), Counter()
    best = {"clean": Counter(), "distractor": Counter(), "plain": Counter()}
    errors = Counter()
    for r, s in zip(rows, panel["support"], strict=True):
        q = r["question"]
        for arm, histogram in best.items():
            note = r["notes"][arm]
            raw = answers[sha((note, q))]["text"]
            checked = decide(model, q, note, raw)
            abstain = grade(checked, ["UNKNOWN"])
            correct = s[arm] and grade(raw, r["aliases"])
            spans = candidates(q, note, raw)

            def logit(v):
                return sum(w * x for w, x in zip(model["weights"], v, strict=True))

            winner = tuple(max(spans, key=logit, default=[]))
            if arm == "plain" and correct and abstain:
                lost[r["attribute"]] += 1
                if not winner:
                    errors["missing_span"] += 1
                elif winner[8]:
                    errors["indirect_cue"] += 1
                elif not winner[3]:
                    errors["missing_relation"] += 1
                elif not winner[4]:
                    errors["unbound"] += 1
                else:
                    errors["other"] += 1
            if arm == "distractor" and not abstain:
                unsafe[r["attribute"]] += 1
                histogram[winner] += 1
            if arm != "distractor" and correct and not abstain:
                histogram[winner] += 1
    bad = best["distractor"]
    return dict(
        analysis="post_hoc",
        panel_sha256=PANEL,
        answers_sha256=ANSWERS,
        model_sha256=MODEL,
        top_one=sum(r["top"][0] == r["source"] for r in rows),
        prose=Counter(r["attribute"] for r in rows if r["kind"] == "prose"),
        empty_scan_prose=sum(not r["notes"]["scan"] for r in rows if r["kind"] == "prose"),
        scan_birthplace_for_year=sum(
            r["attribute"] == "born_year" and " — place of birth:" in r["notes"]["scan"] for r in rows
        ),
        component_sizes=sorted(Counter(overlap_clusters(rows)).values(), reverse=True),
        plain_lost=lost,
        plain_lost_first_flag=errors,
        distractor_answered=unsafe,
        distinct_unsafe_vectors=len(bad),
        same_winning_features_as_unsafe={
            arm: sum(hist[v] for v in bad) for arm, hist in best.items() if arm != "distractor"
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "answers", "model", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    data = []
    for path, pin in ((args.panel, PANEL), (args.answers, ANSWERS), (args.model, MODEL)):
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
        check(sha(obj) == pin, "changed input")
        data.append(obj)
    write(args.out, diagnosis(*data))
