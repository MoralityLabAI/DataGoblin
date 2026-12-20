"""Fit exclusively on the pinned training pool and select a cutoff on separate training sources."""

import argparse
import json
from pathlib import Path

import numpy as np
from facts import ASK, candidates

from datagoblin.hillclimb.abstention import candidates as vectors
from datagoblin.hillclimb.abstention import score
from datagoblin.hillclimb.evidence import LABELS, TRAIN, words, write
from datagoblin.hillclimb.paired import check, sha


def examples(pages):
    for pid, page in pages.items():
        for kind, key, title, aliases, witness in candidates(page):
            q = ASK[key].replace("@", title)
            a = aliases[0]
            if not words(a) or " " + words(a) + " " in " " + words(q) + " ":
                continue
            raw = f"[{pid}:lead] {witness}"
            label = LABELS.get(key, key.replace("_", " "))
            foil = "1899" if key in {"born_year", "film_year", "debut"} else ("377" if a.isdigit() else "Morgan James")
            if words(foil) in words(witness):
                continue
            yield pid, q, raw, a, True
            yield pid, q, f"{title} has an unrelated exhibit in {foil}.", foil, False
            yield pid, q, f"[{pid}:lead] {witness} A different date was {foil}.", foil, False
            yield pid, q, f"{title}: reference to {foil}.", foil, False
            # Wrong span in a real positive passage, including the same value type.
            yield pid, q, f"{raw} alongside {foil}.", foil, False
            yield pid, q, f"[{pid}:lead] Review: {foil} | {witness}", foil, False
            yield pid, q, f"[{pid}:lead] The {label} of the trailer was {foil}.", foil, False
            if kind == "field":
                yield pid, q, f"{title} — {label}: {witness.split(' = ', 1)[1]}", a, True
            else:
                yield pid, q, f"[{pid}:lead] The following notes concern {title}. {witness}", a, True
                yield pid, q, f"{title}. {witness}", a, True
            yield pid, q, raw, "Unavailable answer", False
            yield pid, q, f"[other_article:lead] {witness}", a, False
            yield pid, q, f"[{pid}:lead] | caption = {a} | {label} = ", a, False
            yield pid, q, f"[{pid}:lead] {title} appeared in the catalogue alongside {a}.", a, False
            yield pid, q, f"[{pid}:lead] The {label} was not {a}.", a, False
            yield pid, q, f"[{pid}:lead] The {label} of the sequel was {a}.", a, False
            yield pid, q, f"[{pid}:lead] {label} = 9{a}0", a, False
            yield pid, q, f"[{pid}:lead] | {label} = \n[another_entry:lead] {label} = {a}", a, False


def fit(pages):
    check(sha(pages) == TRAIN, "wrong training digest")
    validation = set(sorted(pages)[::5])
    x, y, held = [], [], []
    train_roots = set()
    for pid, q, note, answer, truth in examples(pages):
        if pid in validation:
            held.append((pid, q, note, answer, truth))
            continue
        train_roots.add(pid)
        for vec in vectors(q, note, answer):
            x.append(vec)
            y.append(truth)
    a, b = np.array(x, float), np.array(y, float)
    w = np.zeros(a.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-(a @ w)))
        h = a.T @ ((p * (1 - p))[:, None] * a) + np.eye(len(w))
        w -= np.linalg.solve(h, a.T @ (p - b) + w)
    weights = np.round(w, 8).tolist()
    scores = np.array([score(weights, q, t, r) for _, q, t, r, _ in held])
    truth = np.array([t[-1] for t in held])
    choices = []
    for cutoff in np.arange(-8, 9, 0.25):
        keep = scores >= cutoff
        recall = float(keep[truth].mean())
        fp = float(keep[~truth].mean())
        choices.append((recall >= 0.98, round(recall - 2 * fp, 8), -abs(cutoff), cutoff, recall, fp))
    _, _, _, threshold, recall, fp = max(choices)
    model = dict(weights=weights, threshold=float(threshold))
    stats = dict(
        train_sha256=TRAIN,
        model_sha256=sha(model),
        train_sources=len(train_roots),
        fit_vectors=len(y),
        positive_vectors=sum(y),
        calibration_sources=len({r[0] for r in held}),
        analogues=len(held),
        positives=int(truth.sum()),
        valid_recall=recall,
        invalid_acceptance=fp,
        threshold=float(threshold),
    )
    return model, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    model, stats = fit(json.loads(args.train.read_bytes()))
    args.out.mkdir()
    write(args.out / "model.json", model)
    write(args.out / "fit.json", stats)
    print(stats)
