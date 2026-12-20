"""Post hoc diagnostic counts. The registered estimates and gates are unchanged."""

import argparse
import json
from collections import Counter
from pathlib import Path

from assemble08 import BASE
from screen08 import SOURCES, load

from datagoblin.hillclimb import resolution, work_credit
from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.passage_eval import ANSWERS, ROUTES, STUDY, observe


def flow(private, prior, model):
    screen = load(private / "sources.json")
    pool = load(private / "pool.json")
    rows = load(private / "baselines.json")
    study = load(private / "study.json")
    answers = load(private / "answers.json")
    check(sha(screen) == SOURCES and sha(pool) == screen["pool_sha256"] and sha(rows) == BASE, "screen lock")
    check(sha(study) == STUDY and sha(answers) == ANSWERS, "study lock")
    check(sha(prior) == resolution.MODEL and sha(model) == work_credit.MODEL, "verifier lock")
    used = {pool[r["index"]]["pid"] for r in rows if r["cohort"] != "reserve"}
    seen = {r["index"] for r in rows}
    extra = [p for i, p in enumerate(pool) if i not in seen]
    check(len(seen) == len(rows) and all(p["pid"] in used for p in extra), "source accounting")
    different = Counter()
    filtered = Counter()
    rescues = {k: Counter() for k in ROUTES[:-1]}
    losses = {k: Counter() for k in ROUTES[:-1]}
    for c, cohort, proposal in zip(study["panel"], study["groups"], study["proposals"], strict=True):
        arms = c["arms"]
        if arms["lead"]["input"] != arms["selected"]["input"]:
            different[cohort] += 1
        outcomes = {r["root_id"]: r for r in observe(dict(c, proposal=proposal), answers, prior, model)}

        def status(k, verifier, arms=arms, outcomes=outcomes):
            arm = arms[k]
            row = outcomes[arm["root_id"]]
            if arm["action"] != "route":
                return "no_support"
            for system in ("raw", verifier):
                if row[system]["evidence_ids"] != arm["evidence_ids"]:
                    return "reader_miss" if system == "raw" else "filtered"
            return "pass"

        if status("selected", "candidate") == "filtered":
            filtered[c["task_family"]] += 1
        if cohort != "natural":
            continue
        new = status("selected", "prior")
        for k in ROUTES[:-1]:
            old = status(k, "prior")
            if new == "pass" and old != "pass":
                rescues[k][old] += 1
            if old == "pass" and new != "pass":
                losses[k][new] += 1
    return dict(
        reserved_families=len(used),
        other_relations_excluded=Counter(p["kind"] for p in extra),
        different_from_lead=different,
        selected_candidate_filtered_correct=filtered,
        natural_prior_rescues_by_old_failure=rescues,
        natural_prior_losses_by_new_failure=losses,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("private", "prior", "model"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(flow(args.private, load(args.prior), load(args.model)), sort_keys=True, indent=2))
