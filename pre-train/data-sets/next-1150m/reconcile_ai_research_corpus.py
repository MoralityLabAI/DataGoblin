"""Merge worker indexes, exact-dedup against prior source manifests, and screen near duplicates."""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from audit_ai_research_corpus import HERE, PLAN, PLAN_PATH, dump, file_digest, need, write_row

HASH_FIELDS = ("text_sha256", "normalized_sha256", "source_sha256", "git_blob_sha1", "prompt_sha256")
ROOT_FIELDS = ("root", "canonical_root")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def keys(row):
    out = set()
    for field in HASH_FIELDS:
        h = row.get(field)
        if isinstance(h, str) and len(h) in {40, 64} and all(c in "0123456789abcdef" for c in h.lower()):
            out.add("hash:" + h.lower())
    for field in ROOT_FIELDS:
        root = row.get(field)
        if isinstance(root, str) and root:
            out.add("root:" + root)
    # Alternate metadata schemas use arXiv IDs for abstracts; those are not
    # equivalent to a full paper. Only explicitly full-text records bind this key.
    if row.get("kind") == "paper" and row.get("arxiv_id"):
        out.add("root:arxiv-fulltext:" + row["arxiv_id"])
    return out


def load_prior(db, indexes):
    ledger = json.loads((HERE / "first-tranche-unified-bundle.json").read_text())
    checks = []
    for pkg in ledger["packages"]:
        path = indexes / pkg["artifact"] / pkg["manifest"]
        need(path.is_file() and file_digest(path) == pkg["manifest_sha256"],
             "prior manifest missing or digest mismatch: " + pkg["id"])
        if path.name.endswith(".json") and not path.name.endswith(".jsonl"):
            checks.append({"id": pkg["id"], "sha256": pkg["manifest_sha256"], "status": "receipt_only"})
            continue
        count = 0
        batch = []
        for row in rows(path):
            count += 1
            batch.extend((k,) for k in keys(row))
            if len(batch) >= 15000:
                db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", batch)
                batch.clear()
        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", batch)
        checks.append({"id": pkg["id"], "rows": count, "sha256": pkg["manifest_sha256"]})
    # Include later exact indices present on this branch. Bind actual file hashes.
    for path in sorted(HERE.rglob("selected-files.jsonl")) + sorted(HERE.rglob("selected-papers.jsonl")):
        count = 0
        for row in rows(path):
            db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in keys(row)])
            count += 1
        checks.append({"path": str(path.relative_to(HERE)), "rows": count, "sha256": file_digest(path)})
    db.commit()
    return checks


class Near:
    """Conservative new-worker bottom-k shingle resemblance, using an inverted index."""
    def __init__(self):
        self.postings = defaultdict(list)
        self.sketches = []

    def duplicate(self, sketch):
        values = set(sketch)
        if len(values) < 16:
            return False
        hits = Counter()
        for h in values:
            hits.update(self.postings.get(h, ()))
        for i, shared in hits.items():
            if shared < 16:
                continue
            previous = self.sketches[i]
            sample = set(sorted(values | previous)[:96])
            numerator = len(sample & values & previous)
            if numerator >= 16 and numerator / len(sample) >= .78:
                return True
        return False

    def add(self, sketch):
        values = set(sketch)
        i = len(self.sketches)
        self.sketches.append(values)
        for h in values:
            self.postings[h].append(i)


def reduce(workers, indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(out / "scratch.sqlite")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE seen (k TEXT PRIMARY KEY) WITHOUT ROWID")
    prior = load_prior(db, indexes)
    counts = Counter()
    groups = Counter()
    receipts = []
    near = Near()
    expected = {f"paper-{i}" for i in range(8)} | {f"repo-{i}" for i in range(PLAN["repo_workers"])} | {"sites"}
    completed = set()
    # Prefer original papers to derived project and blog representations.
    with gzip.open(out / "selected-rows.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as target:
        for folder in sorted(workers.glob("research-worker-*")):
            if not folder.is_dir():
                continue
            receipt = json.loads((folder / "receipt.json").read_text())
            worker = receipt["worker"]
            path = folder / "rows.jsonl.gz"
            need(worker in expected and worker not in completed, "unexpected or duplicate worker")
            need(receipt["plan_sha256"] == file_digest(PLAN_PATH), "worker plan mismatch")
            need(receipt["tokenizer_sha256"] == PLAN["tokenizer_sha256"], "tokenizer mismatch")
            need(receipt["index_sha256"] == file_digest(path), "worker index mismatch")
            completed.add(worker)
            local = Counter()
            for row in rows(path):
                n = row["positions"]
                need(isinstance(n, int) and 96 <= n <= 100000, "invalid token count")
                need(row.get("training_ready") is False, "unexpected admission state")
                local.update({"input_rows": 1, "input_positions": n})
                ks = keys(row)
                need(bool(ks) and row.get("root"), "missing source identity")
                if any(db.execute("SELECT 1 FROM seen WHERE k=?", (k,)).fetchone() for k in ks):
                    local.update({"exact_hold_rows": 1, "exact_hold_positions": n})
                    continue
                if near.duplicate(row["sketch"]):
                    local.update({"near_hold_rows": 1, "near_hold_positions": n})
                    continue
                db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in ks])
                near.add(row["sketch"])
                write_row(target, {**row, "worker": worker})
                local.update({"selected_rows": 1, "selected_positions": n})
                groups[row["kind"]] += n
            need(local["input_rows"] == receipt["counts"].get("rows", 0), "row accounting mismatch")
            need(local["input_positions"] == receipt["counts"].get("positions", 0), "token accounting mismatch")
            receipts.append({"worker": worker, "counts": dict(local), "index_sha256": receipt["index_sha256"]})
            counts.update(local)
            db.commit()
    db.close()
    (out / "scratch.sqlite").unlink()
    dump(out / "receipt.json", {
        "schema": "aleph.ai-research-corpus.reconciled.v1",
        "counts": dict(counts), "positions_by_kind": dict(groups),
        "completed_workers": sorted(completed), "missing_workers": sorted(expected - completed),
        "prior_manifests": prior, "workers": receipts,
        "index_sha256": file_digest(out / "selected-rows.jsonl.gz"),
        "plan_sha256": file_digest(PLAN_PATH), "tokenizer_sha256": PLAN["tokenizer_sha256"],
        "admitted_positions": 0, "training_ready": False,
        "boundary": (
            "Exact digest/root check against available manifests; bottom-k near duplicate screen "
            "among new workers only. Abstract/full-text overlap, prior payload passage matching, "
            "private history/eval, later sibling branches, and source rights review remain admission gates."
        ),
    })


def materialize(workers, selected, out):
    """Join locally retained worker payloads with reducer pointers; fail closed on mismatches."""
    import hashlib

    wanted = {}
    for row in rows(selected):
        k = (row["worker"], row["root"])
        need(k not in wanted, "duplicate selected root")
        wanted[k] = row
    count = 0
    tmp = out.with_suffix(out.suffix + ".tmp")
    need(not out.exists() and not tmp.exists(), "refusing to overwrite payload")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for worker in sorted({k[0] for k in wanted}):
                path = workers / ("research-worker-" + worker) / "private-payload.jsonl.gz"
                for row in rows(path):
                    k = (worker, row["root"])
                    if k not in wanted:
                        continue
                    expected = wanted.pop(k)
                    need(hashlib.sha256(row["text"].encode()).hexdigest() == expected["text_sha256"],
                         "payload digest mismatch")
                    need(row["positions"] == expected["positions"], "payload position mismatch")
                    write_row(f, {**expected, "text": row["text"]})
                    count += 1
            need(not wanted, "missing selected payloads")
        tmp.rename(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(json.dumps({"materialized_rows": count, "sha256": file_digest(out), "training_ready": False}))


def self_test():
    near = Near()
    near.add([f"{i:016x}" for i in range(96)])
    assert near.duplicate([f"{i:016x}" for i in range(5, 101)])
    assert not near.duplicate([f"{i:016x}" for i in range(100, 196)])
    assert keys({"root": "arxiv:1", "text_sha256": "f" * 64}) == {
        "root:arxiv:1", "hash:" + "f" * 64,
    }
    print("PASS: exact identity and near-duplicate controls")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=Path)
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--materialize", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    need(a.workers and a.out, "worker and output paths required")
    if a.materialize:
        materialize(a.workers, a.materialize, a.out)
    else:
        need(a.indexes, "prior bundle indexes required")
        reduce(a.workers, a.indexes, a.out)


if __name__ == "__main__":
    main()
