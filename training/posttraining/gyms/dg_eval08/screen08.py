"""Compute an immutable eligibility screen. Withhold all proposed notes from sampling."""

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

from fit08 import bank
from reserve08 import freeze, key, load, save
from sources import SCRIPT, checked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval04"))
from collect import TOKENIZER, cap

from datagoblin.hillclimb import evidence, passage
from datagoblin.hillclimb.paired import check, sha

SOURCES = "8e64011d63b7e03a24e2c2c5e2a65815bcf6bb5075c4aacd40e56b0f2a476dc9"
FORMS = "01e9646fb30d9e4913ace897ac0b5e6a8669f121970a233c1dbe80c325869f24"
PREVIOUS = "45d129f2f0aa501c77364e337bde9ca05184b0a8c097535d7a8c0fcb485c79cb"
NATURAL = {"director": 10, "film_year": 10, "born_year": 8}
ROUTES = ("plain", "scan", "lead", "selected")


def pattern(t):
    return evidence.words(t.replace("@", " entity ").replace("~", " entity ").replace("%", " value "))


def wording(d):
    f = load(d / "forms.json")
    previous = load(d.parent / "wiki07/stimuli.json")
    check(sha(f) == FORMS and sha(previous) == PREVIOUS, "forms")
    blocked = set(load(d.parent / "wiki07/excluded.json")["forms"])
    blocked.update(r[k] for r in previous for k in ("frame", "swapped_frame", "role_group", "qgroup"))
    blocked.update(map(pattern, bank(0) + bank(1)))
    fresh = {pattern(t) for a in f.values() for lst in a.values() for t in lst}
    check(len(fresh) == 36 and not fresh.intersection(blocked), "form reuse")
    return f, sorted(blocked)


def assign(pool, f):
    # Take the randomized prefix for each relation before exposing retrieval.
    fixed = {}
    used = set()
    for k, n in NATURAL.items():
        ids = [i for i, r in enumerate(pool) if r["kind"] == k and r["pid"] not in used][: n + 4]
        check(len(ids) == n + 4, "short pool")
        fixed.update({i: "natural" if j < n else "missing" for j, i in enumerate(ids)})
        used.update(pool[i]["pid"] for i in ids)
    counter = Counter()
    rows = []
    reserve = sorted(
        (i for i, r in enumerate(pool) if r["pid"] not in used), key=lambda i: pool[i]["kind"] == "born_year"
    )
    for i in [*fixed, *reserve]:
        fact = pool[i]
        k = fact["kind"]
        template = f["questions"][k][counter[k] % 4]
        counter[k] += 1
        rows.append(
            dict(
                index=i,
                cohort=fixed.get(i, "reserve"),
                question=template.replace("@", fact["title"]),
                template=template,
            )
        )
    return rows


def screen(d, script, scan, model, tok, verify):
    import pandas as pd

    pages = freeze(d, True)
    check(
        sha(load(d / "sources.json")) == SOURCES and sha(scan) == evidence.MODEL and sha(model) == passage.MODEL,
        "drift",
    )
    f, _ = wording(d)
    pool = load(d / "pool.json")
    rows = assign(pool, f)
    absent = {pool[r["index"]]["pid"] for r in rows if r["cohort"] == "missing"}
    check(len(absent) == 12, "missing targets")
    spec = importlib.util.spec_from_file_location("frozen", checked(script, SCRIPT))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    index = old.PassageBM25(pd.DataFrame([dict(id=pid, **p) for pid, p in pages.items() if pid not in absent]))
    check(set(index.pages) == set(pages) - absent, "index")
    sealed = []
    for row in rows:
        q = row["question"]
        top = index.retrieve_pages(q, k=3)
        docs = [index.pages[pid] for pid in top]
        pairs = [index.best_passage_for_query(pid, q, 360) for pid in top]
        plain = cap(tok, "\n".join(f"[{sid}] {s}" for sid, s in pairs))
        scanned = cap(tok, evidence.search(scan, q, plain, docs))
        row.update(top=top, plain=plain, scan=scanned)
        # These two notes never enter the enrollment file.
        lead = cap(tok, passage.lead(docs))
        selected = cap(tok, passage.choose(model, q, docs))
        root = pool[row["index"]]["pid"]
        body = pages[root]["content"].split("\n", 1)[1]
        sealed.append(dict(index=row["index"], lead=lead, selected=selected, body_sha256=key(body)))
    for name, data in (("baselines", rows), ("withheld", sealed)):
        path = d / (name + ".json")
        if not verify:
            save(path, data)
        check(load(path) == data, "retrieval replay")
        print(name, len(data), sha(data))


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    for name in ("private", "script", "scan", "model", "tokenizer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    screen(
        args.private,
        args.script,
        load(args.scan),
        load(args.model),
        Tokenizer.from_file(str(checked(args.tokenizer, TOKENIZER))),
        args.verify,
    )
