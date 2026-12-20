"""Operator check of source disjointness and reconstruction, with no prior answer labels."""

import argparse
import re
from pathlib import Path

from sources import INDEX, PAGES, checked, cleaned, family, load, partition

from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.reader import PANEL, SIZE


def body(text):
    # Exact repeated body after ignoring the title and revision header.
    return " ".join(text.split("---", 1)[-1].casefold().split())


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "script", "panel"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    panel = load(checked(args.panel, PANEL))
    idx, stats = partition(args.data, args.script)
    check(stats == panel["stats"] and stats["unresolved_filenames"] == 0, "prior roots")
    fresh = set(idx.pages)
    rows = panel["rows"]
    roots = {r["source"] for r in rows}
    touched = roots | {p for r in rows for p in r["top"]}
    check(touched <= fresh and len(roots) == len(rows) == SIZE, "unseen pages")
    keys = {family(idx.pages[p]["title"]) for p in roots}
    check(len(keys) == SIZE, "family collision")
    old_digests = set()
    for p in pq.read_table(checked(args.data / "rare_wiki_pages.parquet", PAGES)).to_pylist():
        if str(p["id"]) not in fresh:
            old_digests.add(sha(body(p["content"])))
    digests = {sha(body(idx.pages[p]["content"])) for p in touched}
    check(not old_digests & digests and len(digests) == len(touched), "duplicate source content")
    old_queries = pq.read_table(checked(args.data / "wiki_trivia_v4.parquet", INDEX), columns=["question"])

    def words(s):
        return tuple(re.findall(r"\w+", s.casefold()))

    old = {words(q) for q in old_queries["question"].to_pylist()}
    new = {words(r["question"]) for r in rows}
    check(not old & new and len(new) == SIZE, "duplicate question")
    for r in rows:
        check(r["witness"] in cleaned(idx.pages[r["source"]]["content"]), "witness")
        check(r["top"] == idx.retrieve_pages(r["question"], 3), "query replay")
        actual = [idx.best_passage_for_query(p, r["question"], 360) for p in r["top"]]
        check(r["uncapped"] == "\n".join(f"[{sid}] {t}" for sid, t in actual), "passage replay")
    print(
        dict(
            families=len(keys),
            retrieval_union=len(touched),
            same_questions=len(old & new),
            same_page_bodies=len(old_digests & digests),
            replayed=len(rows),
        )
    )


if __name__ == "__main__":
    main()
