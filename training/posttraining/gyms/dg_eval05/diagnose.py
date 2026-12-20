"""Exploratory pattern clustering and feature overlap after the locked test."""

import argparse
import json
from collections import Counter
from pathlib import Path

from datagoblin.hillclimb import abstention, attribution
from datagoblin.hillclimb.evidence import write
from datagoblin.hillclimb.paired import check, sha, transitions, unique
from datagoblin.hillclimb.prose import CONTROLS, PANEL
from datagoblin.hillclimb.reader import grade


def pair_type(row):
    """Reconstruct authoring patterns without treating reused forms as independent."""
    name = row["source"].replace("_", " ").split(" (")[0]
    value = row["aliases"][0]

    def form(arm):
        text = row["notes"][arm].split("] ", 1)[1]
        check(name in text and value in text, "missing contrast")
        return text.replace(name, "@").replace(value, "%")

    return (row["kind"], form("subject"), form("relation"))


def vector_key(model, q, n, a):
    def logit(v):
        return sum(w * x for w, x in zip(model["weights"], v, strict=True))

    return tuple(max(attribution.vectors(q, n, a), key=logit, default=()))


def diagnose(panel, prior, model):
    groups = []
    bits = [[], []]
    loss = Counter()
    accepted = {k: Counter() for k in CONTROLS}
    for r in panel["rows"]:
        q = r["question"]
        v = r["aliases"][0]
        groups.append(pair_type(r))
        for side, (decide, m) in enumerate(((abstention.decide, prior), (attribution.decide, model))):
            passes = []
            for arm in CONTROLS:
                n = r["notes"][arm]
                kept = grade(decide(m, q, n, v), [v])
                passes.append(kept == (arm == "clean"))
                if side:
                    key = vector_key(m, q, n, v)
                    if kept:
                        accepted[arm][key] += 1
                    elif arm == "clean":
                        if not key:
                            loss["no_span"] += 1
                        elif not key[2]:
                            loss["no_subject"] += 1
                        elif not key[3]:
                            loss["unbound"] += 1
                        elif key[4] or key[11]:
                            loss["indirect_or_competing"] += 1
                        else:
                            loss["other"] += 1
            bits[side].append(all(passes))
    clean = accepted["clean"]
    collisions = {}
    for arm in ("subject", "relation"):
        bad = accepted[arm]
        collisions[arm] = dict(
            accepted=sum(bad.values()),
            distinct_patterns=len(bad),
            also_seen_on_valid=sum(n for k, n in bad.items() if k in clean),
            valid_sharing_pattern=sum(n for k, n in clean.items() if k in bad),
        )
    return dict(
        analysis="post_hoc_forced",
        panel_sha256=sha(panel),
        prior_sha256=sha(prior),
        model_sha256=sha(model),
        joint_by_template_pair=transitions(*bits, groups),
        pattern_sizes=sorted(Counter(groups).values()),
        clean_loss_first_flag=dict(loss),
        accepted_errors=collisions,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "prior", "model", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = []
    for path, pin in ((a.panel, PANEL), (a.prior, abstention.MODEL), (a.model, attribution.MODEL)):
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
        check(sha(obj) == pin, "changed input")
        data.append(obj)
    write(a.out, diagnose(*data))
