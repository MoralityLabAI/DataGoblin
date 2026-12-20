"""Custodian-only source partition from pinned public data and spent source identifiers."""

import argparse
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from recheck import body
from sources import PAGES, checked, family, load, partition, save

from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.reader import PANEL


def split(data, script, previous):
    import pyarrow.parquet as pq

    idx, stats = partition(data, script)
    spent = {p for r in load(checked(previous, PANEL))["rows"] for p in [r["source"], *r["top"]]}
    check(len(spent) == 132 and spent <= idx.pages.keys(), "spent roots")
    banned = {family(idx.pages[p]["title"]) for p in spent}
    pool = {p: r for p, r in idx.pages.items() if family(r["title"]) not in banned}
    pages = pq.read_table(checked(data / "rare_wiki_pages.parquet", PAGES)).to_pylist()
    seen = {sha(body(r["content"])) for r in pages if str(r["id"]) not in pool}
    singles = {}
    families = set()
    for p, r in pool.items():
        title = family(r["title"])
        key = sha(body(r["content"]))
        if key in seen or title in families:
            continue
        seen.add(key)
        families.add(title)
        singles[p] = r
    check(not set(singles) & spent and stats["unresolved_filenames"] == 0, "historical sources")
    return singles, dict(**stats, previous_union=len(spent), unique_available=len(singles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "script", "previous", "private"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    pages, stats = split(a.data, a.script, a.previous)
    path = a.private / "allocation.json"
    if not a.verify:
        keys = list(pages)
        secrets.SystemRandom().shuffle(keys)
        save(path, keys)
    ids = load(path)
    check(set(ids) == pages.keys() and len(set(ids)) == len(ids), "partition changed")
    for name, keys in (("train", ids[::2]), ("confirm", ids[1::2])):
        ordered = {i: pages[i] for i in keys}
        dst = a.private / (name + ".json")
        if a.verify:
            check(list(load(dst).items()) == list(ordered.items()), "partition content")
        else:
            save(dst, ordered)
        stats[name] = len(keys)
        stats[name + "_sha256"] = sha(ordered)
    stats["allocation_sha256"] = sha(ids)
    if a.verify:
        check(load(a.private / "sources.json") == stats, "source receipt")
    else:
        save(a.private / "sources.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
