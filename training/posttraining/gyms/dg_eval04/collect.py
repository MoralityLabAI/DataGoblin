"""Enumerate in the registered order. No scan, decoder or abstention decisions in sampling."""

import argparse
import importlib.util
import sys
from pathlib import Path

from facts import ASK, candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from panel import TOKENIZER
from sources import PAGES, SCRIPT, checked, load, save

from datagoblin.hillclimb.abstention import FRESH, ORDER
from datagoblin.hillclimb.evidence import render, words
from datagoblin.hillclimb.paired import check, sha


def cap(tok, note):
    return tok.decode(tok.encode(note, add_special_tokens=False).ids[:160], skip_special_tokens=False)


def enumerate_pool(pages, order, index, tok):
    check(sha(pages) == FRESH and sha(order) == ORDER and index.pages == pages, "fresh index")
    out = []
    for root in order:
        for kind, key, title, aliases, witness in candidates(pages[root]):
            q = ASK[key].replace("@", title)
            value = words(aliases[0])
            if not value or f" {value} " in f" {words(q)} ":
                continue
            clean = f"[{root}:article] {witness}"
            if len(tok.encode(clean, add_special_tokens=False).ids) > 160:
                continue
            top = index.retrieve_pages(q, k=3)
            if len(top) != 3:
                continue
            pairs = [index.best_passage_for_query(p, q, 360) for p in top]
            note = cap(tok, "\n".join(f"[{sid}] {t}" for sid, t in pairs))
            possible = any(f" {value} " in f" {words(s)} " for s in [note, render(note)])
            out.append(
                dict(
                    source=root,
                    kind=kind,
                    key=key,
                    title=title,
                    aliases=aliases,
                    question=q,
                    clean=clean,
                    top=top,
                    plain=note,
                    possible=possible,
                )
            )
    return out


def main():
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "script", "private", "tokenizer"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    d = args.private
    spec = importlib.util.spec_from_file_location("pinned", checked(args.script, SCRIPT))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    pages = load(d / "fresh.json")
    df = pq.read_table(checked(args.data / "rare_wiki_pages.parquet", PAGES)).to_pandas()
    index = old.PassageBM25(df.loc[df.id.astype(str).isin(pages)])
    tok = Tokenizer.from_file(str(checked(args.tokenizer, TOKENIZER)))
    pool = enumerate_pool(pages, load(d / "order.json"), index, tok)
    if args.verify:
        check(load(d / "pool.json") == pool, "changed candidate list")
    else:
        save(d / "pool.json", pool)
    print(len(pool), sha(pool))


if __name__ == "__main__":
    main()
