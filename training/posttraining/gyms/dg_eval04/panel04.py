"""Bind preselected questions, then independently audit the previous filter and scan."""

import argparse
import sys
from pathlib import Path

from collect import TOKENIZER, cap, checked, load, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval03"))
from datagoblin.hillclimb.abstention import FRESH
from datagoblin.hillclimb.evidence import MODEL, route, search
from datagoblin.hillclimb.paired import check, sha

POOL = "ab9176261cb4609d0318939024f8b29689b2bc7b354fae28e0e86aeb39756212"
SELECT = "267db67249bc4863149784236e5c736c72164a751f2eabba11fa05190cfa0e63"
DECOYS = "02b1bb0b485aaf08c11372b6a24bd062f8aeb5319625f9ef7536d9d54ba7eeba"


def assemble(d, model, tok):
    pool = load(d / "pool.json")
    pages = load(d / "fresh.json")
    choices = load(d / "selection.json")
    foils = (d / "foils.txt").read_text(encoding="utf8").splitlines()
    check(sha(pool) == POOL and sha(pages) == FRESH and sha(model) == MODEL, "pool or scan")
    check(sha(choices) == SELECT and sha(foils) == DECOYS, "changed selection")
    rows = []
    for name in ("prose_supported", "field_supported", "prose_unsupported", "field_unsupported"):
        for i in choices["cells"][name]:
            row = pool[i]
            q = row["question"]
            kind, positive = name.split("_")
            check(kind == row["kind"], "witness type")
            foil = foils[len(rows)].replace("@", row["title"])
            plain = row["plain"]
            top = row["top"]
            notes = dict(
                plain=plain,
                clean=row["clean"],
                distractor=f"[{row['source']}:article] {foil}",
                filter03=cap(tok, route(model, q, plain)),
                scan=cap(tok, search(model, q, plain, [pages[p] for p in top])),
            )
            check(all(len(tok.encode(t, add_special_tokens=False).ids) <= 160 for t in notes.values()), "note budget")
            rows.append(
                dict(
                    kind=kind,
                    source=row["source"],
                    top=top,
                    question=q,
                    notes=notes,
                    attribute=row["key"],
                    aliases=choices["aliases"].get(str(i), row["aliases"]),
                    supported=positive == "supported",
                )
            )
    check(len(rows) == len({r["source"] for r in rows}) == len(foils), "unique pages")
    return rows


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("private", "scan_model", "tokenizer"):
        p.add_argument(k, type=Path)
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    d = args.private
    rows = assemble(d, load(args.scan_model), Tokenizer.from_file(str(checked(args.tokenizer, TOKENIZER))))
    path = d / "routes.json"
    if path.exists():
        check(rows == load(path), "changed notes")
    else:
        save(path, rows)
    if args.seal:
        panel = dict(rows=rows, support=load(d / "support.json"))
        path = d / "panel.json"
        if path.exists():
            check(load(path) == panel, "changed judgments")
        else:
            save(path, panel)
        print(sha(panel))
