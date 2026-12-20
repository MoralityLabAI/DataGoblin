"""Validate private wording against development and earlier controlled notes before retrieval."""

import argparse
from collections import Counter
from pathlib import Path

from fit07 import bank
from reserve07 import load, save

from datagoblin.hillclimb.evidence import words, write
from datagoblin.hillclimb.paired import check, sha

SOURCES = "ae4fe5414fae06aa485d22ea84d41f26c7d58d1d9305874d096eeb21125a5dc7"
SELECTION = "569e0986c93d8197e6161a0e9cdc3f6e83a924f5ccf76178546f86e4f9086cf4"
LEGACY = "c4b55aa343c9d0fa50fe0e583312788f2012a8f7f46fc84706b5d71c81cefb4b"
WORDING = "6dd1dde3d88a31e578b21638b33d626ade019f5fda0289222f14fc43d584c802"
QUOTA = {"director": 40, "film_year": 40}


def fingerprint(template):
    # Collapse both subject slots so orientation alone cannot create a new frame.
    return words(template.replace("@", " entity ").replace("~", " entity ").replace("%", " value "))


def blocked(legacy):
    tables = bank()
    check(sha(tables) == WORDING and sha(legacy) == LEGACY, "wording bank")

    def templates(part):
        return {fingerprint(t) for b in tables[part].values() for t in [b["question"], *b["frames"]]}

    fit = templates("fit")
    dev = templates("calibration")
    check(not fit & dev, "overlapping development frames")
    return fit | dev | {fingerprint(t) for t in legacy}


def materialize(fact, choice):
    q, p, r, a, b = [choice[k] for k in ("question", "pair", "role", "film", "related")]
    check(q.count("@") == 1 and q.count('"') == 2 and p.count("^") == p.count("&") > 0, "slots")
    check(p.count("%") == 1 and r.count("@") == r.count("%") == 1, "contrast")
    check(a.count("@") == b.count("@") == 1 and words(a) != words(b), "work names")
    title = fact["title"]
    name = title.split(" (")[0]
    value = fact["value"]
    frame = p.replace("^", a).replace("&", b)
    opposite = p.replace("^", b).replace("&", a)

    def fill(text):
        return f"[{fact['pid']}:article] " + text.replace("@", name).replace("%", value)

    same, swap = fill(frame), fill(opposite)
    check(Counter(words(same).split()) == Counter(words(swap).split()) and swap != same, "unmatched swap")
    return dict(
        source=fact["pid"],
        kind=fact["kind"],
        aliases=[value],
        question=q.replace("@", title),
        first=p.index("^") < p.index("&"),
        qgroup=fingerprint(q),
        frame=fingerprint(frame),
        swapped_frame=fingerprint(opposite),
        role_group=fingerprint(r),
        notes=dict(positive=same, subject=swap, relation=fill(r)),
    )


def make(d, verify):
    stats = load(d / "sources.json")
    pool = load(d / "pool.json")
    choices = load(d / "selected.json")
    check(sha(stats) == SOURCES and sha(pool) == stats["pool_sha256"] and sha(choices) == SELECTION, "selection")
    forbidden = blocked(load(d / "legacy.json"))
    rows = [materialize(pool[c["index"]], c) for c in choices]
    check(len({r["source"] for r in rows}) == len(rows) == sum(QUOTA.values()), "page repeats")
    distinct = set()
    for kind, n in QUOTA.items():
        sample = [x for x in rows if x["kind"] == kind]
        cells = Counter(x["first"] for x in sample)
        check(len(cells) == 2 and set(cells.values()) == {n // 2}, "order balance")
        for key in ("qgroup", "frame", "swapped_frame", "role_group"):
            counts = Counter(x[key] for x in sample)
            check(len(counts) == 8 and set(counts.values()) == {n // 8}, "unbalanced wording")
            check(not distinct.intersection(counts) and not forbidden.intersection(counts), "reused wording")
            distinct.update(counts)
    receipt = dict(
        source_receipt_sha256=SOURCES,
        selection_sha256=SELECTION,
        development_sha256=WORDING,
        legacy_sha256=LEGACY,
        blocked_forms=len(forbidden),
        fresh_forms=len(distinct),
        independent_frames=48,
        overlap=len(distinct & forbidden),
        questions=len(rows),
        quota=QUOTA,
        stimuli_sha256=sha(rows),
    )
    if not verify:
        save(d / "stimuli.json", rows)
        write(d / "wording.json", receipt)
    check(load(d / "stimuli.json") == rows and load(d / "wording.json") == receipt, "changed stimuli")
    print(receipt)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    make(a.private, a.verify)
