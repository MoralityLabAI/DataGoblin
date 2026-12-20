"""Replay the unchanged BM25 and DG-EVAL-03 scan after the prose questions are fixed."""

import argparse
import importlib.util
import re
import sys
from pathlib import Path

from reserve import checked, load, reserve, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval04"))
from collect import TOKENIZER, cap
from facts import ASK
from sources import SCRIPT

from datagoblin.hillclimb.evidence import MODEL, search
from datagoblin.hillclimb.paired import check, sha

SOURCES = "d189e25eec75d9e1d148db298882082590d3074c7932c9f84e25f559740d4d21"
SELECTION = "3e4000ca8d0f081f77d616d1db0b97a195b204479538c2b4d473a769e9c5633b"


def retrieve(d, pages, script, model, tok):
    import pandas as pd

    check(sha(load(d / "sources.json")) == SOURCES and sha(model) == MODEL, "index or scan")
    pool = load(d / "pool.json")
    choice = load(d / "selection.json")
    check(sha(choice) == SELECTION and len({pool[i]["pid"] for i in choice}) == len(choice), "selection")
    spec = importlib.util.spec_from_file_location("frozen", checked(script, SCRIPT))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    index = old.PassageBM25(pd.DataFrame([dict(id=pid, **page) for pid, page in pages.items()]))
    check(index.pages == pages, "index scope")
    rows = []
    for i in choice:
        fact = pool[i]
        root = fact["pid"]
        q = ASK[fact["kind"]].replace("@", fact["title"])
        a = fact["value"]
        lead = pages[root]["content"].split("\n", 2)[1]
        start = lead.index(a) + len(a)
        boundary = re.search(r"[.!?](?=\s|$)", lead[start:])
        end = start + boundary.end() if boundary else len(lead)
        clean = cap(tok, f"[{root}:article] " + lead[:end])
        check(a in clean and len(tok.encode(clean, add_special_tokens=False).ids) <= 160, "missing witness")
        top = index.retrieve_pages(q, k=3)
        pairs = [index.best_passage_for_query(pid, q, 360) for pid in top]
        note = cap(tok, "\n".join(f"[{sid}] {s}" for sid, s in pairs))
        scan = cap(tok, search(model, q, note, [pages[p] for p in top]))
        rows.append(
            dict(
                source=root,
                top=top,
                kind=fact["kind"],
                aliases=[a],
                question=q,
                notes=dict(plain=note, scan=scan, clean=clean),
            )
        )
    return rows


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("previous", "private", "script", "model", "tokenizer"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    d = a.private
    pages = reserve(a.previous, d, True)
    rows = retrieve(d, pages, a.script, load(a.model), Tokenizer.from_file(str(checked(a.tokenizer, TOKENIZER))))
    if a.verify:
        check(rows == load(d / "routes.json"), "routes changed")
    else:
        save(d / "routes.json", rows)
    print(len(rows), sha(rows))
