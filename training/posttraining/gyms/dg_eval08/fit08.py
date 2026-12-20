"""Source-disjoint calibration on the DG-EVAL-03 training partition only."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval04"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from facts import candidates
from sources import load

from datagoblin.hillclimb.attribution import parse
from datagoblin.hillclimb.evidence import TRAIN, words, write
from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.passage import SIGNAL, feature, lead, ranked, spans
from datagoblin.hillclimb.resolution import canonical

QUESTIONS = {
    "director": ('Who directed the motion picture "@"?', 'Who is the director responsible for "@"?'),
    "film_year": ('Which year is given for the cinema release of "@"?', 'What film year is given for "@"?'),
    "born_year": ('In which year was the person "@" born?', 'Give the birth year associated with "@".'),
}
NOISE = {
    "director": ("The trailer for @ was directed by Avery Crane.", "A sequel to @ was directed by Kit Parks."),
    "film_year": ("The soundtrack for @ was released in 1970.", "A restoration of @ premiered in 1972."),
    "born_year": ("The father of @ was born in 1902.", "A sister of @ was born in 1931."),
}
FILL = ("An exhibition about @ was popular with visitors.", "A local paper published a special on @.")
EXTRA = {
    "director": ("@ had a trailer directed by Leila Grant.", "@ was followed by a sequel directed by Kai Bell."),
    "film_year": ("@ had a soundtrack released in 1927.", "@ had a remake released in 1936."),
    "born_year": ("@ had a brother born in 1943.", "@ had a daughter born in 1956."),
}
START = ("@ received an award in 1990.", "@ attended an event in 1986.")


def bank(dev):
    return [FILL[dev], START[dev], *[pair[dev] for table in (QUESTIONS, NOISE, EXTRA) for pair in table.values()]]


def examples(pages, dev):
    pool = []
    for pid, page in pages.items():
        for form, k, title, aliases, w in candidates(page):
            if form != "prose" or k not in SIGNAL or '"' in title:
                continue
            name = title.split(" (")[0]
            q = QUESTIONS[k][dev].replace("@", title)
            value = aliases[0]
            if len(w) > 360 or not words(value) or words(value) in words(q) or value not in w:
                continue
            pool.append((pid, k, title, name, q, value, w))
    for i, (pid, k, title, name, q, value, w) in enumerate(pool):
        rival = next(b for b in pool[i + 1 :] + pool[:i] if b[1] == k and b[0] != pid and b[5] != value)
        noise = NOISE[k][dev].replace("@", name)
        filler = FILL[dev].replace("@", name)
        extras = [EXTRA[k][dev].replace("@", name), START[dev].replace("@", name)]
        if any(value in t for t in (noise, filler, *extras)):
            continue
        for displaced in (False, True):
            paras = [noise, filler, w] if displaced else [w, filler, noise]
            paras.extend(extras)
            target = {"title": title, "content": "\n".join(paras)}
            foil = {"title": rival[2], "content": rival[6]}
            grid = [target, foil] if i % 2 else [foil, target]
            yield pid, q, k, w, grid, displaced


def fit(pages):
    check(sha(pages) == TRAIN, "wrong train split")
    held = set(sorted(pages)[::5])
    check(not set(bank(0)) & set(bank(1)), "development wording overlap")
    groups = [list(examples({p: v for p, v in pages.items() if (p in held) == d}, d)) for d in (0, 1)]
    x, y = [], []
    for _, q, k, w, grid, displaced in groups[0]:
        if displaced:
            continue
        kind, topic = parse(canonical(q))
        check(kind == k and topic, "question")
        for page in grid:
            for s in spans(page["content"], k):
                x.append(feature(k, topic, page["title"], s))
                y.append(s == w)
    mat = np.asarray(x, float)
    weights = np.zeros(mat.shape[1])
    for _ in range(32):
        z = mat @ weights
        p = 1 / (1 + np.exp(-z))
        h = mat.T @ ((p * (1 - p))[:, None] * mat) + np.eye(len(weights))
        weights -= np.linalg.solve(h, mat.T @ (p - y) + weights)
    weights = weights.round(8).tolist()
    dev = []
    for _, q, _, w, grid, displaced in groups[1]:
        score, _, span = max(ranked(weights, q, grid), key=lambda row: row[0])
        missing = [
            dict(page, content="\n".join(line for line in page["content"].splitlines() if line != w)) for page in grid
        ]
        lack = max(s for s, _, _ in ranked(weights, q, missing))
        target = next(page for page in grid if w in page["content"].splitlines())
        dev.append((displaced, score, span == w, lack, lead([target]).endswith(w)))

    def counts(t):
        return (sum(int(s >= t and good) for _, s, good, _, _ in dev), sum(int(neg >= t) for _, _, _, neg, _ in dev))

    cuts = []
    for t in np.arange(-8, 9, 0.25):
        valid, false = counts(t)
        cuts.append((valid - 2 * false, valid, -abs(t), float(t)))
    threshold = max(cuts)[-1]
    model = {"weights": weights, "threshold": threshold}
    receipt = {
        "train_sha256": TRAIN,
        "model_sha256": sha(model),
        "wording_sha256": sha([bank(0), bank(1)]),
        "fit_spans": len(y),
        "positive": sum(y),
        "fit_pages": len({r[0] for r in groups[0]}),
        "development_pages": len({r[0] for r in groups[1]}),
        "threshold": threshold,
    }
    for displaced, key in enumerate(("opening", "displaced")):
        rows = [r for r in dev if r[0] == displaced]
        receipt[key] = {
            "n": len(rows),
            "target_page_lead": sum(r[-1] for r in rows),
            "selected": sum(r[1] >= threshold and r[2] for r in rows),
            "false_keep_missing": sum(r[3] >= threshold for r in rows),
        }
    return model, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model, receipt = fit(load(args.train))
    args.out.mkdir()
    write(args.out / "model.json", model)
    write(args.out / "fit.json", receipt)
    print(receipt)
