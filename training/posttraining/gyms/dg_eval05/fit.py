"""Fit and calibrate only on the original DG-EVAL-03 training pages."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval04"))
from facts import ASK, candidates

from datagoblin.hillclimb.attribution import QUESTIONS, score, vectors
from datagoblin.hillclimb.evidence import TRAIN, words, write
from datagoblin.hillclimb.paired import check, sha, unique


def contrast(k, subject, value):
    """All contrast notes keep the candidate in view."""
    forms = {
        "born_year": ("was born in @", "was born on April 12, @", "was born elsewhere and retired in @", "sister"),
        "film_year": ("is a @ film", "was a @ drama film", "is a later film adapted from a @ book", "sequel"),
        "director": (
            "was directed by @",
            "is a film written and directed by @",
            "was directed by a newcomer and edited by @",
            "trailer",
        ),
    }
    first, second, wrong, related = [s.replace("@", value) for s in forms[k]]
    other = "Robin Gray" if k == "born_year" else "Winter Passage"
    yield True, f"{subject} {first}."
    yield True, f"{subject} {second}. The {related} was well known."
    yield True, f"According to the record, {subject} {first}."
    yield True, f"{other} appeared at the event. {subject} {second}."
    yield False, f"{subject} {wrong}."
    yield False, f"{subject} {first.replace('was ', 'was never ').replace('is ', 'is never ')}."
    yield False, f"The {related} of {subject} {second}."
    yield False, f"{subject} appeared on a list. {other} {first}."
    yield False, f"{subject} is discussed while {other} {second}."
    yield False, f"{subject} appeared on the bill and {other} {first}."
    yield False, f"{subject} is associated with a colleague. That colleague {first}."
    yield False, f"{subject}'s {related} {first}."
    yield False, f"{other} {first}. This concerns {subject}."
    yield False, f"{subject} {wrong}. The {related} {first}."


def examples(pages):
    for pid, page in pages.items():
        for _, k, title, aliases, witness in candidates(page):
            if k not in QUESTIONS:
                continue
            val = aliases[0]
            q = ASK[k].replace("@", title)
            if not words(val) or f" {words(val)} " in f" {words(q)} ":
                continue
            name = title.split("(")[0].strip()
            prefix = f"[{pid}:lead] "
            yield pid, q, prefix + witness, val, True
            for y, note in contrast(k, name, val):
                yield pid, q, prefix + note, val, y
                yield pid, q, note, val, y


def fit(pages):
    check(sha(pages) == TRAIN, "training boundary")
    held = set(sorted(pages)[::5])
    x, y, dev = [], [], []
    train = set()
    for pid, q, n, a, truth in examples(pages):
        if pid in held:
            dev.append((pid, q, n, a, truth))
        else:
            for row in vectors(q, n, a):
                train.add(pid)
                x.append(row)
                y.append(truth)
    mat = np.array(x, float)
    w = np.zeros(mat.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-mat @ w))
        h = mat.T @ ((p * (1 - p))[:, None] * mat) + np.eye(len(w))
        w -= np.linalg.solve(h, mat.T @ (p - y) + w)
    model = dict(weights=np.round(w, 8).tolist())
    logits = np.array([score(model, q, n, a) for _, q, n, a, _ in dev])
    truth = np.array([t[-1] for t in dev])
    choices = []
    for cutoff in np.arange(-8, 9, 0.25):
        keep = logits >= cutoff
        recall = float(keep[truth].mean())
        fp = float(keep[~truth].mean())
        choices.append((recall >= 0.98, round(recall - 2 * fp, 8), -abs(cutoff), float(cutoff)))
    model["threshold"] = max(choices)[-1]
    counts = Counter((bool(t), bool(k)) for t, k in zip(truth, logits >= model["threshold"], strict=True))
    return model, dict(
        train_sha256=TRAIN,
        model_sha256=sha(model),
        fit_pages=len(train),
        fit_spans=len(y),
        positive_spans=sum(y),
        calibration_pages=len({t[0] for t in dev}),
        calibration_n=len(dev),
        threshold=model["threshold"],
        valid_kept=counts[True, True],
        valid_refused=counts[True, False],
        invalid_kept=counts[False, True],
        invalid_refused=counts[False, False],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    m, r = fit(json.loads(args.train.read_bytes(), object_pairs_hook=unique))
    args.out.mkdir()
    write(args.out / "model.json", m)
    write(args.out / "fit.json", r)
    print(r)
