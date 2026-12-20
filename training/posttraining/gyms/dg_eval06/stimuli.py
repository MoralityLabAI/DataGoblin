"""Validate private wording against development and earlier controlled notes before retrieval."""

import argparse
from collections import Counter
from pathlib import Path

from fit06 import bank
from reserve06 import load, save

from datagoblin.hillclimb.evidence import words, write
from datagoblin.hillclimb.paired import check, sha

SOURCES = "02a054c75a075842852de5a16f87eaf10e1b4204f9c2b9dbeb11effa4ba236db"
SELECTION = "1010bb52395a55c9653895960eb5a1e790f899cd12bb4435d27f2cee57ffbf93"
LEGACY = "1039178322f3fbdd209a2e763e1f761646387968009f43e0aeb80e5eebf6c02a"
WORDING = "9bb18c7b796c8601ca548ca35def432c47b9a5dcf6efd78bd0109c0022a2cab4"
QUOTA = {"director": 24, "film_year": 24, "born_year": 32}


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
    q, p, r, other = [choice[k] for k in ("question", "pair", "role", "alternate")]
    check(q.count("@") == 1 and p.count("@") and p.count("~") and p.count("%") == 1, "missing slot")
    check(r.count("@") == r.count("%") == 1 and "~" not in r, "role slots")
    title = fact["title"]
    name = title.split(" (")[0]
    value = fact["value"]
    check(words(name) != words(other) and words(value) not in words(other).split(), "ambiguous foil")
    near = bool(set(words(name).split()) & set(words(other).split()))

    def fill(t, x, y):
        return f"[{fact['pid']}:article] " + t.replace("@", x).replace("~", y).replace("%", value)

    same = fill(p, name, other)
    swap = fill(p, other, name)
    check(Counter(words(same).split()) == Counter(words(swap).split()) and swap != same, "unmatched swap")
    return dict(
        source=fact["pid"],
        kind=fact["kind"],
        aliases=[value],
        question=q.replace("@", title),
        near=near,
        first=p.index("@") < p.index("~"),
        qgroup=fingerprint(q),
        frame=fingerprint(p),
        role_group=fingerprint(r),
        notes=dict(positive=same, subject=swap, relation=fill(r, name, other)),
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
        cells = Counter((x["near"], x["first"]) for x in sample)
        check(len(cells) == 4 and set(cells.values()) == {n // 4}, "name balance")
        for key in ("qgroup", "frame", "role_group"):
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
