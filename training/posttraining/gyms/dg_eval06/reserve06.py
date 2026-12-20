"""Fresh, complete WikiText articles after the whole DG-EVAL-05 prefix and buffer."""

import argparse
import json
import re
import secrets
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval05"))
from reserve import LIMIT, PAGES, SHARD, articles, checked, family, key, load, pool, render, save

from datagoblin.hillclimb.paired import check, sha

PREFIX = LIMIT + 200
N = 6500
OLD_ORDER = "58bcfabb30ae7dc364ab0e898c935db5d93853efa29848817ba89456c88a091d"


def fresh(original, d, verify):
    import pyarrow.parquet as pq

    prev = d.parent / "wiki05"
    old_ids = load(prev / "order.json")
    check(sha(old_ids) == OLD_ORDER, "old reservation")
    old = pq.read_table(checked(original, PAGES)).to_pylist()
    names = {family(r["title"]) for r in old}
    bodies = {key(render(r["content"].split("---", 1)[-1])) for r in old}
    stream = articles(prev / "train.parquet")
    for title, lines in islice(stream, PREFIX):
        names.add(family(title))
        bodies.add(key("\n".join(lines)))
    check({family(k) for k in old_ids} <= names, "previous index")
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
    check(not taken & names and not pages.keys() & set(old_ids) and len(pages) == len(taken), "overlap")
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
        prefix=PREFIX,
        previous_order_sha256=OLD_ORDER,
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
