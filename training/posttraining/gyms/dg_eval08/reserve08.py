"""Extend the DG-EVAL-07 retirement ledger and freeze a new prose pool."""

import argparse
import hashlib
import json
import re
import secrets
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval07"))
from reserve07 import SECOND, articles, family, key, load, pool, save

from datagoblin.hillclimb.evidence import write
from datagoblin.hillclimb.paired import check, sha

INVENTORY = "2cf4734f28d3a9019776c0ffba18e733d0a0a36c61dd5eb2354483237152fa05"
PREFIX = 6700
MAXIMUM = 6500


def freeze(d, verify):
    old = d.parent / "wiki07"
    inv = load(old / "excluded.json")
    check(
        hashlib.sha256(json.dumps(inv, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == INVENTORY,
        "retirement ledger",
    )
    names = set(inv["families"])
    bodies = set(inv["bodies"])
    stream = articles(old / "train.parquet", SECOND)
    for _ in range(PREFIX):
        title, lines = next(stream)
        names.add(family(title))
        bodies.add(key("\n".join(lines)))
    inventory = dict(families=sorted(names - {""}), bodies=sorted(bodies))
    taken = set()
    pages = {}
    rejects = Counter()
    for t, lines in islice(stream, MAXIMUM):
        f = family(t)
        if not f or re.search(r'[\[\]:\n"]', t) or lines[0].startswith("#"):
            rejects["unsuitable"] += 1
            continue
        if f in names or f in taken:
            rejects["retired" if f in names else "duplicate_family"] += 1
            continue
        text = "\n".join(lines)
        content_id = key(text)
        if content_id in bodies:
            rejects["duplicate_body"] += 1
            continue
        taken.add(f)
        bodies.add(content_id)
        pages[t.replace(" ", "_")] = dict(title=t, content=f"# {t}\n{text}")
    check(len(pages) == len(taken) and not taken.intersection(names), "source collision")
    if not verify:
        order = sorted(pages)
        secrets.SystemRandom().shuffle(order)
        save(d / "order.json", order)
        save(d / "inventory.json", inventory)
    order = load(d / "order.json")
    check(
        set(order) == set(pages) and len(order) == len(pages) and load(d / "inventory.json") == inventory,
        "order or inventory",
    )
    facts = pool(pages, order)
    receipt = dict(
        shard_sha256=SECOND,
        previous_inventory=INVENTORY,
        retired_prefix=PREFIX,
        blocked_families=len(inventory["families"]),
        blocked_bodies=len(inventory["bodies"]),
        examined=len(pages) + sum(rejects.values()),
        excluded=dict(rejects),
        eligible=len(pages),
        candidates=dict(Counter(r["kind"] for r in facts)),
        inventory_sha256=sha(inventory),
        order_sha256=sha(order),
        pool_sha256=sha(facts),
        index_sha256=sha([(k, sha(v)) for k, v in pages.items()]),
    )
    if not verify:
        save(d / "pool.json", facts)
        write(d / "sources.json", receipt)
    check(load(d / "pool.json") == facts and load(d / "sources.json") == receipt, "source drift")
    print(receipt, sha(receipt))
    return pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    freeze(args.private, args.verify)
