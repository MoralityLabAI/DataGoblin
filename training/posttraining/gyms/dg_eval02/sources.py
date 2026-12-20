"""Operator-only build from two pinned public parquets. Never open old splits or old answers."""

import argparse
import hashlib
import importlib.util
import json
import re
import secrets
import unicodedata
from pathlib import Path

PAGES = "59fd2771336ad859600a5fb4f51469b830e33b9b54da229df7d4dcd07d6ddbe2"
INDEX = "e58c09f44a673fddfdb33a8287ee14094cb45acba40f537d1e04968f012e7f56"
SCRIPT = "9ae74f50f97a65d4e57f3a0b4c2829013875c781a2f28a514ad2f45c756915c7"


def checked(path, pin):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError(f"wrong artifact {path.name}")
    return path


def family(title):
    key = unicodedata.normalize("NFKD", title.casefold().removesuffix(".md").split("(")[0])
    return "".join(c for c in key if c.isalnum())


def cleaned(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return " ".join(text.replace("*", "").split())


def partition(data, script):
    import pyarrow.parquet as pq

    spec = importlib.util.spec_from_file_location("pinned", checked(script, SCRIPT))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    pages = pq.read_table(checked(data / "rare_wiki_pages.parquet", PAGES)).to_pandas()
    questions = pq.read_table(
        checked(data / "wiki_trivia_v4.parquet", INDEX), columns=["filename", "question"]
    ).to_pylist()
    idx = old.PassageBM25(pages)
    roots = {family(q["filename"].strip()) for q in questions}
    seen = {p for q in questions for p in idx.retrieve_pages(q["question"], 3)}
    keys = {p: family(r["title"]) for p, r in idx.pages.items()}
    targets = {p for p, k in keys.items() if k in roots}
    banned = roots | {keys[p] for p in seen} | {""}
    eligible = {p for p, k in keys.items() if k not in banned}
    if eligible & (seen | targets) or len(idx.pages) != len(pages):
        raise ValueError("source split")
    stats = dict(
        public_pages=len(pages),
        public_questions=len(questions),
        prior_target_family_pages=len(targets),
        prior_top3_pages=len(seen),
        excluded=len(pages) - len(eligible),
        eligible=len(eligible),
        unresolved_filenames=sum(family(q["filename"].strip()) not in set(keys.values()) for q in questions),
    )
    fresh = old.PassageBM25(pages.loc[pages.id.astype(str).isin(eligible)])
    if set(fresh.pages) != eligible:
        raise ValueError("retrieval scope")
    return fresh, stats


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "script", "private"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    idx, stats = partition(args.data, args.script)
    print(stats)
    ids = list(idx.pages)
    secrets.SystemRandom().shuffle(ids)
    save(args.private / "candidates.json", [dict(id=i, **idx.pages[i]) for i in ids])


if __name__ == "__main__":
    main()
