"""Post hoc wording concentration and literal name coverage. Never used for selection."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from datagoblin.hillclimb import attribution, resolution
from datagoblin.hillclimb.evidence import words, write
from datagoblin.hillclimb.name_eval import PANEL
from datagoblin.hillclimb.paired import check, sha, transitions, unique
from datagoblin.hillclimb.reader import grade


def diagnose(panel, prior, model):
    by_name = defaultdict(list)
    errors = defaultdict(Counter)
    role = defaultdict(Counter)
    for r in panel["rows"]:
        q = resolution.canonical(r["question"])
        value = r["aliases"][0]
        name = words(r["source"].split("_(")[0])
        for arm in ("clean", "positive", "relation"):
            note = r["notes"][arm]
            before = grade(attribution.decide(prior, q, note, value), [value])
            after = grade(resolution.decide(model, q, note, value), [value])
            if arm == "clean":
                prefix = words(note.split("] ", 1)[1].split(value, 1)[0])
                literal = f" {name} " in f" {prefix} "
                label = "literal" if literal else "nonliteral"
                by_name[(r["kind"], label)].append((before, after, r["source"]))
                by_name[("all", label)].append((before, after, r["source"]))
            else:
                frame = r["frame" if arm == "positive" else "role_group"]
                missed = after == (arm == "relation")
                errors[arm][frame] += int(missed)
                if arm == "relation" and after:
                    role[r["kind"]]["accepted"] += 1
                    role[r["kind"]]["new"] += int(not before)
    return dict(
        analysis="post_hoc_forced",
        panel_sha256=PANEL,
        prior_sha256=sha(prior),
        model_sha256=sha(model),
        complete_by_title={k + "_" + label: transitions(*zip(*v, strict=True)) for (k, label), v in by_name.items()},
        errors_per_frame={k: sorted(c.values(), reverse=True) for k, c in errors.items()},
        wrong_role={k: dict(c) for k, c in role.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "prior", "model", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = []
    for path, pin in ((a.panel, PANEL), (a.prior, attribution.MODEL), (a.model, resolution.MODEL)):
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
        check(sha(obj) == pin, "changed input")
        data.append(obj)
    write(a.out, diagnose(*data))
