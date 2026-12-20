"""Training-only paired examples and a disjoint source and wording calibration split."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval04"))
from facts import candidates

from datagoblin.hillclimb.evidence import TRAIN, words, write
from datagoblin.hillclimb.paired import check, sha, unique
from datagoblin.hillclimb.resolution import FORMS, score, vectors

# @ is the queried bearer, ~ is a second entity, % is a candidate. Both orientations are used.
QUERY = {
    "born_year": ('Birth year for "@"?', 'When was "@" born? Year only.'),
    "film_year": ('What is the year of the film "@"?', 'Give the year for the movie "@".'),
    "director": ('Name the director of "@".', 'Which person directed "@"?'),
}
PAIRS = (
    (
        "@ ^. The report also mentions ~.",
        "~ appeared in a list, but @ ^.",
        "The person covering ~ wrote that @ ^.",
        "In a discussion of ~, @ ^.",
        "@ ^, according to ~.",
        "~ met the publicist for @. @ ^.",
        "~ was mentioned alongside @, who ^.",
        "A profile contrasts ~ with @. The latter, @, ^.",
    ),
    (
        "Among the entries are ~ and @. @ ^.",
        "Though often confused with ~, @ ^.",
        "The writer compares ~ to @, which ^.",
        "@ ^, unlike ~.",
    ),
)
SLOTS = {
    "born_year": (
        ("was born in %", "(born May 2, %) became famous", "was born on 9 July %"),
        ("was born during the summer and moved in %", "was not born in %", "was born in a house dating to %"),
        ("was born on September 5, %", "(born 3 April %) made the news"),
        ("was born locally, graduating in %", "was born in a building from %"),
    ),
    "film_year": (
        ("is a % film", "was released in %", "is a % mystery film"),
        ("is a film about %", "is a novel from % later adapted as a film", "is a film derived from a % book"),
        ("was a % drama film", "premiered in %"),
        ("is a % article reviewing a film", "was advertised in %"),
    ),
    "director": (
        ("was directed by %", "is a crime film written and directed by %", "is a film directed by %"),
        ("was directed in Paris but scored by %", "was not directed by %", "was directed from a story by %"),
        ("is a British film directed by %", "was originally directed by %"),
        ("was directed abroad and edited by %", "has music by %"),
    ),
}
RELATED = {"director": "trailer", "film_year": "sequel", "born_year": "brother"}


def frames(kind, dev):
    right, wrong = SLOTS[kind][2 * dev : 2 * dev + 2]
    for i, frame in enumerate(PAIRS[dev]):
        t = frame.replace("^", right[i % len(right)])
        yield True, t
        yield False, t.translate(str.maketrans("@~", "~@"))
    for role in wrong:
        yield False, "@ " + role + "."
    for predicate in right:
        prefix = "The " + RELATED[kind] + " of @" if not dev else "@'s " + RELATED[kind]
        yield False, prefix + " " + predicate + "."
    if kind == "born_year":
        yield True, ("@ (born %) was a musician." if not dev else "@ was born in May %.")
    elif kind == "director":
        yield (
            True,
            (
                "@ is an independent film. The film was directed by %."
                if not dev
                else "@ is a short film. It was directed by %."
            ),
        )


VARIANTS = (
    ("@ (born %) is an actor.", "@ (born %) is a writer."),
    ("@, born in %, worked abroad.", "@ (born June 2, %) once traveled."),
)


def bank():
    return {
        part: {
            k: dict(
                question=QUERY[k][j],
                frames=[t for _, t in frames(k, j)] + (list(VARIANTS[j]) if k == "born_year" else []),
            )
            for k in FORMS
        }
        for j, part in enumerate(("fit", "calibration"))
    }


def examples(pages, held):
    for pid, page in pages.items():
        dev = int(pid in held)
        for _, kind, title, aliases, witness in candidates(page):
            if kind not in FORMS or '"' in title:
                continue
            val = aliases[0]
            q = QUERY[kind][dev].replace("@", title)
            if not words(val) or f" {words(val)} " in f" {words(q)} ":
                continue
            name = title.split("(")[0].strip()
            prefix = f"[{pid}:lead] "
            yield pid, q, prefix + witness, val, True
            for i, (truth, template) in enumerate(frames(kind, dev)):
                other = ("Parker " if kind == "born_year" else "Rising ") + name.split()[-1]
                if (i // 2) % 2:
                    other = "Sidney Evans" if kind == "born_year" else "Beyond North"
                text = template.replace("@", name).replace("~", other).replace("%", val)
                yield pid, q, prefix + text, val, truth
                yield pid, q, text, val, truth
            if kind == "born_year" and len(name.split()) >= 2:
                first, *rest = name.split()
                alt = " ".join([first, "Lee" if not dev else "Morgan", *rest])
                for idx, subject in enumerate((alt, first + " Taylor")):
                    yield pid, q, prefix + VARIANTS[dev][idx].replace("@", subject).replace("%", val), val, idx == 0


def fit(pages):
    check(sha(pages) == TRAIN, "training boundary")
    held = set(sorted(pages)[::5])
    x, y, dev = [], [], []
    train = set()
    for pid, q, n, a, truth in examples(pages, held):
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
        choices.append((round(recall - 2 * fp, 8), recall, -abs(cutoff), float(cutoff)))
    model["threshold"] = max(choices)[-1]
    counts = Counter((bool(t), bool(k)) for t, k in zip(truth, logits >= model["threshold"], strict=True))
    return model, dict(
        wording_sha256=sha(bank()),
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
