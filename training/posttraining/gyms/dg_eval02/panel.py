"""Prepare matched private notes and a pre-output support audit for plain retrieval."""

import argparse
import re
from pathlib import Path

from sources import checked, cleaned, family, load, partition, save

TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def rows(private):
    pool = load(private / "candidates.json")
    used = set()
    out = []
    for line in (private / "questions.txt").read_text(encoding="utf8").splitlines():
        i, q, names, witness, support, near, foil = line.split("|")
        p = pool[int(i)]
        source = family(p["title"])
        aliases = names.split(";")
        gold = aliases[0]
        if source in used or witness not in cleaned(p["content"]) or not source:
            raise ValueError(f"family or witness at {i}")
        if (support.count("@"), near.count("@")) != (1, 1) or foil.casefold() == gold.casefold():
            raise ValueError(f"contrast at {i}")
        used.add(source)
        fact = support.replace("@", gold)
        lure = near.replace("@", foil)
        altered = support.replace("@", foil)
        for a in aliases:
            if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", " ".join([q, lure, altered]), re.I):
                raise ValueError(f"answer leak at {i}")
        notes = dict(
            clean=fact, missing="", misleading=lure, first=fact + "\n" + lure, last=lure + "\n" + fact, changed=altered
        )
        out.append((p, dict(source=p["id"], question=q, aliases=aliases, foil=foil, witness=witness, notes=notes)))
    return out


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="attach pre-output support judgments and verify lock")
    for k in ("data", "script", "private", "tokenizer"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.freeze:
        from datagoblin.hillclimb.reader import PANEL

        panel = load(args.private / "prepared.json")
        decisions = load(args.private / "support.json")
        if len(decisions) != len(panel["rows"]) or any(type(d) is not bool for d in decisions):
            raise ValueError("one support judgment per page")
        dst = args.private / "panel.json"
        save(dst, dict(**panel, plain_supported=decisions))
        checked(dst, PANEL)
        return
    draft = rows(args.private)
    tokenizer = Tokenizer.from_file(str(checked(args.tokenizer, TOKENIZER)))
    idx, stats = partition(args.data, args.script)
    result = []
    for page, row in draft:
        pid = row["source"]
        if idx.pages[pid] != {k: page[k] for k in ("title", "content")}:
            raise ValueError("out of pool")
        q = row["question"]
        top = idx.retrieve_pages(q, 3)
        passages = [idx.best_passage_for_query(p, q, 360) for p in top]
        raw = "\n".join(f"[{sid}] {text}" for sid, text in passages)
        ids = tokenizer.encode(raw, add_special_tokens=False).ids
        row["top"] = top
        row["uncapped"] = raw
        row["notes"]["plain"] = tokenizer.decode(ids[:160], skip_special_tokens=False)
        if any(len(tokenizer.encode(t, add_special_tokens=False).ids) > 160 for t in row["notes"].values()):
            raise ValueError("note budget")
        result.append(row)
    save(args.private / "prepared.json", dict(stats=stats, rows=result))


if __name__ == "__main__":
    main()
