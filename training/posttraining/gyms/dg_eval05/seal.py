"""Bind subject and relation controls to the reviewed routes without model outputs."""

import argparse
from pathlib import Path

from retrieve import TOKENIZER, checked, load, save

from datagoblin.hillclimb.paired import check, sha

ROUTES = "71cdc4c3fe0a4ef9e5ab9b860d896ef31a78d3aa6aae3e59f2405eeb054c8bf0"
FOILS = "14c839bb2075d5878413492cfc812e91547fab1b471d64978c5306b662d2da08"
SUPPORT = "791001bff16256fa6d528395e89109cc4d63972b53fee3e02a2b272c2223e291"


def assemble(d, tok):
    rows = load(d / "routes.json")
    foils = load(d / "foils.json")
    support = load(d / "support.json")
    check(sha(rows) == ROUTES and sha(foils) == FOILS and sha(support) == SUPPORT, "pre-generation judgments")
    for row, foil in zip(rows, foils, strict=True):
        check(set(foil) == {"subject", "relation"}, "controls")
        row["notes"].update(foil)
        notes = row["notes"]
        for k in ("subject", "relation", "clean"):
            prefix = f"[{row['source']}:article] "
            check(notes[k].startswith(prefix) and row["aliases"][0] in notes[k][len(prefix) :], "control value")
        check(all(len(tok.encode(t, add_special_tokens=False).ids) <= 160 for t in notes.values()), "budget")
    return dict(rows=rows, support=support)


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    obj = assemble(a.private, Tokenizer.from_file(str(checked(a.tokenizer, TOKENIZER))))
    path = a.private / "panel.json"
    if a.verify:
        check(obj == load(path), "confirmation panel")
    else:
        save(path, obj)
    print(sha(obj))
