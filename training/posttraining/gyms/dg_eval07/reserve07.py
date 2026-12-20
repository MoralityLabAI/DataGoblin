"""Fresh, complete WikiText articles on the second training shard."""

import argparse
import json
import re
import secrets
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval05"))
from reserve import PAGES, SHARD, checked, clean, family, key, load, pool, render, save

from datagoblin.hillclimb.paired import check, sha

SECOND = "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"
N = 6500


def articles(path, digest):
    import pyarrow.parquet as pq

    title = None
    lines = []
    for batch in pq.ParquetFile(checked(path, digest)).iter_batches(batch_size=5000, columns=["text"]):
        for raw in batch.column(0).to_pylist():
            text = raw.strip()
            if not text:
                continue
            if text.startswith("= ") and text.endswith(" =") and not text.startswith("= ="):
                if title and lines:
                    yield title, lines
                title = clean(text[2:-2])
                lines = []
            elif text.startswith("= ="):
                lines.append("## " + clean(text.strip("= ")))
            else:
                lines.append(clean(text))
    # Never include a partial article at the end of the shard.


def fresh(original, d, verify):
    import pyarrow.parquet as pq

    prev = d.parent / "wiki05"
    old = pq.read_table(checked(original, PAGES)).to_pylist()
    names = {family(r["title"]) for r in old}
    bodies = {key(render(r["content"].split("---", 1)[-1])) for r in old}
    prior = 0
    for title, lines in articles(prev / "train.parquet", SHARD):
        prior += 1
        names.add(family(title))
        bodies.add(key("\n".join(lines)))
    check(prior >= 13700, "previous coverage")
    stream = articles(d / "train.parquet", SECOND)
    taken = set()
    pages = {}
    rejected = Counter()
    for title, lines in islice(stream, N):
        f = family(title)
        pid = title.replace(" ", "_")
        if not f or re.search(r'[\[\]:\n"]', title) or lines[0].startswith("#"):
            rejected["unsuitable"] += 1
            continue
        if f in names or f in taken:
            rejected["retired" if f in names else "repeat_family"] += 1
            continue
        body = "\n".join(lines)
        digest = key(body)
        if digest in bodies:
            rejected["repeat_body"] += 1
            continue
        bodies.add(digest)
        taken.add(f)
        pages[pid] = dict(title=title, content=f"# {title}\n{body}")
    check(not taken & names and len(pages) == len(taken), "overlap")
    check(len(pages) + sum(rejected.values()) == N, "short shard")
    if not verify:
        order = sorted(pages)
        secrets.SystemRandom().shuffle(order)
        save(d / "order.json", order)
    order = load(d / "order.json")
    check(len(order) == len(pages) and set(order) == pages.keys(), "permutation")
    facts = pool(pages, order)
    stats = dict(
        shard_sha256=SHARD,
        original_sha256=PAGES,
        original=len(old),
        first_shard_complete=prior,
        fresh_shard_sha256=SECOND,
        examined=len(pages) + sum(rejected.values()),
        excluded=dict(rejected),
        eligible=len(pages),
        index_sha256=sha([(p, sha(v)) for p, v in pages.items()]),
        order_sha256=sha(order),
        pool_sha256=sha(facts),
        candidates=dict(Counter(r["kind"] for r in facts)),
    )
    if not verify:
        save(d / "pool.json", facts)
        with (d / "sources.json").open("x", encoding="utf8") as out:
            json.dump(stats, out, sort_keys=True, indent=2)
            out.write("\n")
    check(load(d / "pool.json") == facts and load(d / "sources.json") == stats, "source replay")
    print(stats)
    return pages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    fresh(a.original, a.private, a.verify)
