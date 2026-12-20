"""One training-only extractive intervention. See INTERVENTION.md for registration."""

from __future__ import annotations

import json
import re

import numpy as np
from score_dev import SPLITS, rows, select, verify

TRAIN = "72cad573a2c998cbad08852d3e9424c0e12345083ae3c65dad9fb49b083f0337"


def data(root):
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]

    train = read(verify(root / "data/splits/wiki_train.jsonl", TRAIN))
    dev = read(verify(root / "data/splits/wiki_dev.jsonl", SPLITS["wiki"][0]))
    old = {r["page_id"] for r in rows(root, "wiki")}
    fresh = [r for r in dev[36:] if r["page_id"] not in old]
    if (
        {r["page_id"] for r in train} & {r["page_id"] for r in dev}
        or len(fresh) != 28
        or len({r["page_id"] for r in fresh}) != 21
    ):
        raise ValueError("source mismatch")
    return train, fresh


def candidates(question, prompt):
    def words(s):
        return set(re.findall("[a-z0-9]+", s.lower()))

    q = words(question)
    block = prompt.split("\n\nRetrieved passages:\n", 1)[1].split("\n\nWrite the compact", 1)[0]
    for rank, piece in enumerate(block.split("\n\nPassage ")):
        head, _, body = piece.partition("\n")
        tag = head.removeprefix("Passage ").split("] (", 1)[0] + "]"
        for sentence in re.split(r"(?<=[.?!])\s+", body):
            s = words(sentence)
            if s:
                overlap = len(s & q)
                features = [
                    1.0,
                    len(sentence) / 360,
                    float(any(c.isdigit() for c in sentence)),
                    rank / 2,
                    overlap / max(1, len(q)),
                    overlap / len(s),
                    len(q & words(head)) / max(1, len(q)),
                ]
                yield features, sentence, tag


def fit(train):
    examples = [
        (x, float(" ".join(r["answer"].lower().split()) in " ".join(s.lower().split())))
        for r in train
        for x, s, _ in candidates(r["question"], r["prompt_text"])
    ]
    x, y = map(np.array, zip(*examples, strict=True))
    if not 0 < sum(y) < len(y):
        raise ValueError("invalid training analogues")
    models = {}
    for arm, positive in (("control", 1.0), ("weighted", 4.0)):
        weight = np.where(y == 1, positive, 1.0)
        weight /= weight.mean()
        beta = np.zeros(x.shape[1])
        for _ in range(100):
            prob = 1 / (1 + np.exp(-(x @ beta)))
            beta -= 0.25 * (x.T @ ((prob - y) * weight)) / len(y)
        models[arm] = beta
    counts = dict(
        rows=len(train),
        input_and_target_tokens=sum(r["n_tokens"] for r in train),
        prompts=sum(r["n_tokens"] - r["n_sup_tokens"] - 1 for r in train),
        sentences=len(y),
        positive=int(sum(y)),
        features=x.shape[1],
        updates=100,
    )
    return models, counts


def render(d, question, prompt, beta):
    choices = sorted(candidates(question, prompt), key=lambda x: -(x[0] @ beta))
    note = "\n".join(f"{tag} {sentence}" for _, sentence, tag in choices)
    ids = d.encode(note)[:160]
    return d.tok.decode(ids, skip_special_tokens=False)


def evaluate(d, args):
    from redecode import ARC, reader_prompt, save

    train, fresh = data(args.root)
    models, counts = fit(train)
    save(args.out / "counts.json", counts)
    for arm in ("frozen_aleph", "ckpt_early", "ckpt_mid", "ckpt_final", "plain_topk", "control", "weighted"):
        select(d.m, args.root, arm if arm.startswith("ckpt") else "frozen_aleph")
        for i in range(0, len(fresh), 12):
            batch = fresh[i : i + 12]
            path = args.out / f"notes-{arm}-{i}.json"
            if path.exists():
                continue
            if arm in models:
                notes = [render(d, r["question"], r["prompt_text"], models[arm]) for r in batch]
            elif arm == "plain_topk":
                notes = [r["plain_topk_capped"] for r in batch]
            else:
                notes = [v["text"] for v in d.batch([r["prompt_text"] for r in batch], 160, 1024)]
            save(path, notes)
        print("evidence", arm, flush=True)
    select(d.m, args.root, "frozen_aleph")
    arc_path = verify(args.base.parent / "basil_vs_aleph_bench/suite_items_v1.json", ARC)
    arc = [d.retention(x) for x in json.loads(arc_path.read_text(encoding="utf8"))["ARC-Challenge"]]
    if arc != json.loads((args.repair / "arc-frozen_aleph.json").read_text()):
        raise ValueError("frozen ARC changed")
    save(args.out / "arc.json", arc)
    for path in sorted(args.out.glob("notes-*.json")):
        dest = path.with_name(path.name.replace("notes-", "answers-"))
        if dest.exists():
            continue
        start = int(path.stem.split("-")[-1])
        batch = fresh[start : start + 12]
        prompts = [
            reader_prompt(note, r["question"]) for note, r in zip(json.loads(path.read_text()), batch, strict=True)
        ]
        save(dest, d.batch(prompts, 32, 512))
        print("answers", path.name, flush=True)
