"""Custodian-only WikiText training-shard reservation and integrity replay."""

import argparse
import json
import re
import secrets
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from sources import PAGES, checked, family, load, save

from datagoblin.hillclimb.evidence import render, words
from datagoblin.hillclimb.paired import check, sha

SHARD = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
LIMIT = 7000


def clean(t):
    t = t.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r" +([?!;:.,%)\]])", r"\1", t)
    t = re.sub(r"([(\[]) +", r"\1", t)
    return re.sub(r" +(['\u2019](?:s|t|d|ll|ve|re))\b", r"\1", t)


def articles(path):
    import pyarrow.parquet as pq

    title = None
    lines = []
    for batch in pq.ParquetFile(checked(path, SHARD)).iter_batches(batch_size=5000, columns=["text"]):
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


def key(content):
    return sha("".join(c for c in content.casefold() if c.isalnum()))


def prepare(previous, shard):
    from itertools import islice

    import pyarrow.parquet as pq

    old = pq.read_table(checked(previous, PAGES)).to_pylist()
    names = {family(r["title"]) for r in old}
    bodies = {key(render(r["content"].split("---", 1)[-1])) for r in old}
    taken = set()
    pages = {}
    rejected = Counter()
    for title, lines in islice(articles(shard), LIMIT):
        name = family(title)
        pid = title.replace(" ", "_")
        if not name or re.search(r"[\[\]:\n]", title) or not lines[0] or lines[0].startswith("#"):
            rejected["malformed"] += 1
            continue
        if name in names or name in taken:
            rejected["prior_family" if name in names else "duplicate_family"] += 1
            continue
        body = "\n".join(lines)
        b = key(body)
        if b in bodies:
            rejected["duplicate_body"] += 1
            continue
        taken.add(name)
        bodies.add(b)
        pages[pid] = dict(title=title, content=f"# {title}\n{body}")
    check(not taken & names and len(taken) == len(pages), "source collision")
    check(len(pages) + sum(rejected.values()) == LIMIT, "short shard")
    return pages, dict(
        public_sha256=PAGES,
        shard_sha256=SHARD,
        original_pages=len(old),
        inspected=LIMIT,
        rejected=dict(rejected),
        eligible=len(pages),
        index_sha256=sha([(k, sha(v)) for k, v in pages.items()]),
    )


def screen(pid, page):
    title = page["title"]
    if re.search(r"\d{4}|[=?]", title) or len(title) > 75:
        return
    lead = page["content"].split("\n", 2)[1]
    text = lead[:540]
    name = words(title.split("(")[0])
    if not name or not set(name.split()) & set(words(text[:80]).split()):
        return
    birth = re.search(r"\bborn (?:[A-Z][a-z]+ \d{1,2},? |\d{1,2} [A-Z][a-z]+ )?((?:18|19|20)\d{2})\b", text[:160])
    if birth:
        yield "born_year", birth[1], lead[:500]
    film = re.search(r"\b(?:is|was) an? ((?:19|20)\d{2})\b[^.]{0,90}?\bfilm\b", text[:270])
    if film:
        yield "film_year", film[1], lead[:500]
    director = re.search(
        r"\bdirected by ((?:[A-Z][\w'\u2019.-]* ){1,3}[A-Z][\w'\u2019-]+)"
        r"(?=,|\.| and | from | based | with | starring )",
        text[:400],
    )
    if director and "film" in words(text[: director.start()]).split():
        yield "director", director[1], lead[:500]


def pool(pages, order):
    return [
        dict(pid=p, title=pages[p]["title"], kind=k, value=a, excerpt=s)
        for p in order
        for k, a, s in screen(p, pages[p])
        if f" {words(a)} " not in f" {words(p)} "
    ]


def reserve(previous, d, verify):
    pages, stats = prepare(previous, d / "train.parquet")
    if not verify:
        order = sorted(pages)
        secrets.SystemRandom().shuffle(order)
        save(d / "order.json", order)
    order = load(d / "order.json")
    check(len(order) == len(pages) and set(order) == pages.keys(), "order")
    facts = pool(pages, order)
    stats.update(order_sha256=sha(order), pool_sha256=sha(facts), candidates=dict(Counter(r["kind"] for r in facts)))
    if not verify:
        save(d / "pool.json", facts)
        (d / "sources.json").write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n", encoding="utf8")
    check(load(d / "pool.json") == facts and load(d / "sources.json") == stats, "reserve replay")
    print(stats)
    return pages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    reserve(a.previous, a.private, a.verify)
