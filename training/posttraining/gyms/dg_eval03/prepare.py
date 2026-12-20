"""Prepare private retrieval and probe inputs before recording support and decoding."""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from panel import TOKENIZER
from sources import PAGES, SCRIPT, checked, load, save

from datagoblin.hillclimb.evidence import ATTRIBUTES, CONFIRM, MODEL, route, search, words
from datagoblin.hillclimb.paired import check, sha


def build(index, pages, templates, model, tok):
    def cap(note):
        ids = tok.encode(note, add_special_tokens=False).ids
        return tok.decode(ids[:160], skip_special_tokens=False)

    keys = list(pages)
    rows = []
    check(len(templates) == 60, "incomplete panel")
    for n, template in enumerate(templates):
        offset, positive, negative, ask, claim, near, alt = template.split("|")
        k = list(ATTRIBUTES)[n // 5]
        root = keys[int(offset)]
        source = pages[root]["content"]
        title = source.splitlines()[0].lstrip("# ")
        names = positive.split(";")
        question = ask.replace("@", title)

        def fill(t, subject, value):
            return t.replace("@", subject).replace("%", value)

        clean = fill(claim, title, names[0])
        distractor = fill(near, title, negative)
        probes = dict(
            clean=clean,
            empty="",
            relation=distractor,
            subject=fill(claim, alt, negative),
            first=clean + "\n" + distractor,
            last=distractor + "\n" + clean,
            changed=fill(claim, title, negative),
        )
        check(all(" " + words(s) + " " not in " " + words(question) + " " for s in names), "answer in question")
        top = index.retrieve_pages(question, k=3)
        pairs = [index.best_passage_for_query(p, question, 360) for p in top]
        plain = cap("\n".join(f"[{sid}] {t}" for sid, t in pairs))
        # Only the router sees unlabelled question and evidence. The model gets no flags or metadata.
        admitted = {c: cap(route(model, question, t)) for c, t in probes.items()}
        retrieval = dict(
            plain=plain,
            filtered=cap(route(model, question, plain)),
            scan=cap(search(model, question, plain, [index.pages[p] for p in top])),
        )
        check(
            all(
                len(tok.encode(s, add_special_tokens=False).ids) <= 160
                for s in [*probes.values(), *admitted.values(), *retrieval.values()]
            ),
            "budget",
        )
        rows.append(
            dict(
                source=root,
                attribute=k,
                question=question,
                aliases=names,
                foil=negative,
                probes=probes,
                admitted=admitted,
                top=top,
                retrieval=retrieval,
                scan_chars=sum(len(pages[p]["content"][:3500]) for p in top),
            )
        )
    check(len({r["source"] for r in rows}) == len(rows), "reused target")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "script", "private", "model", "tokenizer"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    d = args.private
    model = load(args.model)
    pages = load(d / "confirm.json")
    check(sha(model) == MODEL and sha(pages) == CONFIRM, "changed inputs")
    spec = importlib.util.spec_from_file_location("pinned", checked(args.script, SCRIPT))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    df = pq.read_table(checked(args.data / "rare_wiki_pages.parquet", PAGES)).to_pandas()
    index = old.PassageBM25(df.loc[df.id.astype(str).isin(pages)])
    check(index.pages == pages, "retrieval scope")
    tokenizer = Tokenizer.from_file(str(checked(args.tokenizer, TOKENIZER)))
    templates = (d / "authored.txt").read_text(encoding="utf8").splitlines()
    rows = build(index, pages, templates, model, tokenizer)
    path = d / "notes.json"
    if args.verify:
        check(load(path) == rows, "changed retrieval or probes")
    else:
        save(path, rows)
    print(sha(rows))


if __name__ == "__main__":
    main()
