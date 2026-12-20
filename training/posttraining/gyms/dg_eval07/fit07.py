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
from datagoblin.hillclimb.work_credit import score, vectors

QUERY = {
    "director": ('Who directed "@" for the screen?', 'Which director made the movie "@"?'),
    "film_year": ('What year saw the release of "@"?', 'Give the premiere year of the film "@".'),
}
# Preposition, possessive, predicate voice, modifier and work order vary.
WORKS = (
    ("trailer", "concert", "sequel", "remake", "documentary", "interview", "commercial", "restoration"),
    ("featurette", "teaser", "reissue", "reboot"),
)
PREDICATES = {
    "director": (
        ("was directed by %", "credited % as its producer", "% directed", "was edited by %"),
        ("has been directed by %", "was scored by %", "% helmed", "was produced by %"),
    ),
    "film_year": (
        ("was released in %", "started production in %", "was released on May 4, %", "was promoted in %"),
        ("premiered in %", "had a revival in %", "opened on 1 July %", "finished production in %"),
    ),
}


def frames(kind, dev):
    pred, bad, active, wrong = PREDICATES[kind][dev]
    for k, obj in enumerate(WORKS[dev]):
        work = "the " + obj + " for @" if not dev else "@'s " + obj
        film = "the film @" if not dev else "the movie @"
        for good, a, b in ((True, film, work), (False, work, film)):
            if k % 2:
                yield good, f"After a discussion of {b}, {a} {pred}."
            else:
                yield good, f"{a} {pred}. A notice also names {b}."
            if kind == "director":
                yield good, f"{active} {a} and later spoke about {b}."
            else:
                yield good, f"{a} {active}. Another item concerns {b}."
        yield False, f"The {obj} of @ {pred}." if not dev else f"An early {obj} about @ {pred}."
    yield False, f"@ {bad}."
    yield False, f"@ {wrong}."
    yield False, f"@ was never {pred.split(' ', 1)[1]}."
    yield True, f"@ {pred}."
    for rival in ("trailer", "restoration", "review") if not dev else ("featurette", "reboot"):
        yield False, f"The {rival} for the film @ {pred}."
        yield False, f"@ is a movie. The {rival} {pred}."
    yield False, f"@ inspired another film which {pred}."
    yield False, f"Another movie {pred}."
    yield True, f"@ is a drama film. The film {pred}."
    yield True, f"The movie @ {pred}."
    yield True, f"@ is a film which {pred}."
    yield True, f"@ is a drama film {pred.split(' ', 1)[1]}." if not dev else f"@, a film, {pred}."
    yield True, f"@ is a film. The movie {pred}."
    yield False, f"@ is a movie. A different film {pred}."
    yield False, f"The film @ and its soundtrack were advertised. Another feature {pred}."
    if kind == "director":
        yield False, "% directed the film Bright Lights about @." if not dev else "% helmed a drama about @."
        yield (
            False,
            "@ is a film which inspired a movie directed by %." if not dev else "@ spawned a film directed by %.",
        )
        yield (
            False,
            "@ was declined by the artist who was directed by %."
            if not dev
            else "@ made news when a scene was directed by %.",
        )
        yield True, "% directed the movie @." if not dev else "% helmed the film @."
        yield True, "@ is a 1990 crime film written and directed by %." if not dev else "@ is a film directed by %."
        yield (
            True,
            "@, a movie produced by Robin Star, was directed by %."
            if not dev
            else "@, a film scored by Jo Lane, was directed by %.",
        )
        yield (
            False,
            "@ is a film written by a singer directed by %." if not dev else "@ is a film about a show directed by %.",
        )
        yield True, "Directed by %, @ was controversial." if not dev else "@ was written and directed by %."
        yield True, "@ is a film. It was directed by %." if not dev else "@ is a film. The film has been directed by %."
        yield False, "@ is a film. Its director of photography was %." if not dev else "@ had a ceremony hosted by %."
    else:
        yield False, "@ is a drama whose album was released in %." if not dev else "@ had a trailer released in %."
        yield False, "@ inspired a radio serial released in %." if not dev else "@ featured a track that opened in %."
        yield True, "@ is a % drama film." if not dev else "@ is a % American film."
        yield True, "In %, @ was released." if not dev else "In %, @ premiered."
        yield False, "@ is a film about %." if not dev else "@ is a film based on a % novel."


def bank():
    return {
        part: {k: dict(question=QUERY[k][j], frames=[t for _, t in frames(k, j)]) for k in QUERY}
        for j, part in enumerate(("fit", "calibration"))
    }


def examples(pages, held):
    for pid, page in pages.items():
        dev = int(pid in held)
        for _, kind, title, aliases, witness in candidates(page):
            if kind not in QUERY or '"' in title:
                continue
            val = aliases[0]
            q = QUERY[kind][dev].replace("@", title)
            if not words(val) or f" {words(val)} " in f" {words(q)} ":
                continue
            name = title.split("(")[0].strip()
            prefix = f"[{pid}:lead] "
            yield pid, q, prefix + witness, val, True
            for truth, template in frames(kind, dev):
                text = template.replace("@", name).replace("%", val)
                yield pid, q, prefix + text, val, truth
                yield pid, q, text, val, truth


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
