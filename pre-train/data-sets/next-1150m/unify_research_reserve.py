"""Reconcile four immutable research indexes and replay selected source bytes locally."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import audit_ai_research_corpus as bulk
import audit_recent_arxiv as recent
import audit_verse_intake as verse
from huggingface_hub import hf_hub_download
from prune_indexed_sources import normalize
from reconcile_ai_research_corpus import Near, keys, load_prior, rows
from replay_ai_research_corpus import other_text, paper_texts, restore_index

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "research-reserve-plan.json"
PLAN = json.loads(PLAN_PATH.read_text())
BASE = "pre-train/data-sets/next-1150m/"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def extract_index(spec, root):
    commit = spec["commit"]
    try:
        git("cat-file", "-e", commit + "^{commit}")
    except subprocess.CalledProcessError:
        git("fetch", "--depth=1", "origin", commit)
    path = BASE + spec["directory"] + "/"
    directory = root / spec["id"]
    directory.mkdir()
    for name in ("SHARDS.json", "receipt.json"):
        (directory / name).write_bytes(git("show", commit + ":" + path + name))
    shards = json.loads((directory / "SHARDS.json").read_text())
    bulk.need(shards["sha256"] == spec["sha256"], "index pin mismatch")
    for item in shards["parts"]:
        name = item["path"]
        bulk.need(Path(name).name == name, "invalid part name")
        (directory / name).write_bytes(git("show", commit + ":" + path + name))
    restored = root / (spec["id"] + ".jsonl.gz")
    receipt = restore_index(directory, restored)
    bulk.need(receipt["tokenizer_sha256"] == PLAN["tokenizer_sha256"], "tokenizer mismatch")
    bulk.need(receipt["counts"]["selected_rows"] == spec["rows"], "receipt row mismatch")
    bulk.need(receipt["counts"]["selected_positions"] == spec["positions"], "receipt position mismatch")
    return restored


def reconcile(indexes, out):
    bulk.need(not out.exists(), "output exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        dest = work / "result"
        dest.mkdir()
        db = sqlite3.connect(work / "seen.sqlite")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE seen (k TEXT PRIMARY KEY) WITHOUT ROWID")
        prior = load_prior(db, indexes)
        near = Near()
        total = Counter()
        lanes = Counter()
        kinds = Counter()
        sources = []
        selected = dest / "selected-rows.jsonl.gz"
        with gzip.open(selected, "wt", encoding="utf-8", compresslevel=3) as f:
            for spec in PLAN["sources"]:
                path = extract_index(spec, work)
                local = Counter()
                for row in rows(path):
                    n = row["positions"]
                    bulk.need(isinstance(n, int) and 96 <= n <= 100000, "position range")
                    bulk.need(row["training_ready"] is False, "unexpected admission")
                    bulk.need(bulk.HEX64.fullmatch(row["text_sha256"]), "text hash")
                    bulk.need(bulk.HEX64.fullmatch(row["normalized_sha256"]), "normalized hash")
                    ks = keys(row)
                    bulk.need(ks and row.get("root"), "missing identity")
                    local.update({"input_rows": 1, "input_positions": n})
                    if any(db.execute("SELECT 1 FROM seen WHERE k=?", (k,)).fetchone() for k in ks):
                        local.update({"exact_hold_rows": 1, "exact_hold_positions": n})
                        continue
                    if near.duplicate(row["sketch"]):
                        local.update({"near_hold_rows": 1, "near_hold_positions": n})
                        continue
                    db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in ks])
                    near.add(row["sketch"])
                    bulk.write_row(f, {**row, "reserve_source": spec["id"]})
                    local.update({"selected_rows": 1, "selected_positions": n})
                    lanes[row["lane"]] += n
                    kinds[row["kind"]] += n
                bulk.need(local["input_rows"] == spec["rows"], "index row mismatch")
                bulk.need(local["input_positions"] == spec["positions"], "index position mismatch")
                sources.append({**spec, "counts": dict(local)})
                total.update(local)
                db.commit()
        db.close()
        bulk.need(total["input_positions"] == PLAN["pre_reconciliation_positions"], "input ledger mismatch")
        bulk.need(total["input_rows"] == PLAN["pre_reconciliation_rows"], "input row ledger mismatch")
        bulk.need(
            total["input_positions"] == total["selected_positions"]
            + total["exact_hold_positions"] + total["near_hold_positions"], "position conservation",
        )
        bulk.dump(dest / "receipt.json", {
            "schema": "aleph.research-reserve.unified.receipt.v1", "counts": dict(total),
            "positions_by_lane": dict(lanes), "positions_by_kind": dict(kinds),
            "sources": sources, "prior_manifests": prior, "index_sha256": bulk.file_digest(selected),
            "plan_sha256": bulk.file_digest(PLAN_PATH), "tokenizer_sha256": PLAN["tokenizer_sha256"],
            "admitted_positions": 0, "training_ready": False,
            "boundary": "Public candidate index; approximate document similarity only. "
                        "Private history, evaluation passage, abstract overlap and source rights review pending.",
        })
        shutil.move(str(dest), str(out))


def restore_unified(directory, path):
    if (directory / "SHARDS.json").exists():
        receipt = restore_index(directory, path)
    else:
        shutil.copyfile(directory / "selected-rows.jsonl.gz", path)
        receipt = json.loads((directory / "receipt.json").read_text())
        bulk.need(bulk.file_digest(path) == receipt["index_sha256"], "index digest mismatch")
    bulk.need(receipt["plan_sha256"] == bulk.file_digest(PLAN_PATH), "unified plan mismatch")
    bulk.need(receipt["tokenizer_sha256"] == PLAN["tokenizer_sha256"], "tokenizer mismatch")
    return receipt


def source_path(group):
    first = group[0]
    bulk.need(
        all(r["member_sha256"] == first["member_sha256"] for r in group), "inconsistent source member",
    )
    path = Path(hf_hub_download(
        first["source"], first["member"], repo_type="dataset",
        revision=first["revision"], token=False,
    ))
    bulk.need(bulk.file_digest(path) == first["member_sha256"], "source member hash mismatch")
    return path


def recent_texts(group):
    path = source_path(group)
    kind = group[0]["text_source"]
    bulk.need(all(r["text_source"] == kind for r in group), "inconsistent text representation")
    wanted = {r["row"]: r for r in group}
    bulk.need(len(wanted) == len(group), "duplicate source ordinal")
    for ordinal, row in recent.iter_member(path, kind):
        rec = wanted.pop(ordinal, None)
        if rec is None:
            continue
        bulk.need(recent.aid(row["paper_id"]) == rec["arxiv_id"], "arXiv identity mismatch")
        bulk.need(bulk.digest(row["text"].encode()) == rec["source_sha256"], "raw text mismatch")
        text, reason = recent.clean_text(row, rec, kind)
        bulk.need(not reason, "source projection rejected")
        yield rec, text
        if not wanted:
            break
    bulk.need(not wanted, "missing selected paper rows")


def nous_module():
    # Exact project-owned projection code, recovered from the pinned intake commit.
    # Never import arbitrary code from upstream dataset or repository sources.
    import audit_nous_intake as nous

    return nous


def conversation_texts(group):
    nous = nous_module()
    path = source_path(group)
    wanted = {r["row"]: r for r in group}
    bulk.need(len(wanted) == len(group), "duplicate conversation ordinal")
    for ordinal, row in nous.iter_dataset(path):
        rec = wanted.pop(ordinal, None)
        if rec is None:
            continue
        text, prompt = nous.conversation(row, rec["projection"])
        bulk.need(text and prompt == rec["prompt_sha256"], "conversation projection mismatch")
        yield rec, text
        if not wanted:
            break
    bulk.need(not wanted, "missing selected conversation rows")


def single_text(rec):
    if rec.get("projection") == "verse_paper_text_v1":
        license_html = verse.get(rec["license_evidence_url"], 2_000_000, pause=3)
        bulk.need(bulk.digest(license_html) == rec["license_evidence_sha256"], "license evidence changed")
        html = verse.get(rec["source_url"], 20_000_000, pause=3)
        bulk.need(bulk.digest(html) == rec["html_sha256"], "paper source changed")
        return verse.paper_text(html)
    return other_text(rec)


def source_documents(selected):
    groups = defaultdict(list)
    singles = []
    for rec in selected:
        if rec["kind"] == "conversation":
            mode = "conversation"
        elif rec.get("projection") == "recent_arxiv_body_v1":
            mode = "recent"
        elif rec["kind"] == "paper" and rec.get("member"):
            mode = "historical"
        else:
            singles.append(rec)
            continue
        groups[(mode, rec["source"], rec["revision"], rec["member"])].append(rec)
    for key in sorted(groups):
        mode = key[0]
        group = groups[key]
        if mode == "conversation":
            yield from conversation_texts(group)
        elif mode == "recent":
            yield from recent_texts(group)
        else:
            yield from paper_texts(group)
    for rec in singles:
        yield rec, single_text(rec)


def replay(directory, out, lane, reserve_source, shard_positions):
    bulk.need(not out.exists(), "output exists")
    bulk.need(shard_positions >= 100000, "invalid shard budget")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        index = work / "index.jsonl.gz"
        receipt = restore_unified(directory, index)
        selected = [
            r for r in rows(index)
            if (not lane or r["lane"] == lane)
            and (not reserve_source or r["reserve_source"] == reserve_source)
        ]
        bulk.need(selected, "empty selection")
        expected = sum(r["positions"] for r in selected)
        tok = bulk.tokenizer()
        dest = work / "payload"
        dest.mkdir()
        total = count = current = 0
        shards = []
        stream = None
        try:
            for rec, text in source_documents(selected):
                bulk.need(isinstance(text, str), "missing source text")
                bulk.need(bulk.digest(text.encode()) == rec["text_sha256"], "text digest mismatch")
                bulk.need(bulk.digest(normalize(text).encode()) == rec["normalized_sha256"], "normalized mismatch")
                n = len(tok.encode(text, add_special_tokens=False).ids)
                bulk.need(n == rec["positions"], "frozen token count mismatch")
                if stream is None or current + n > shard_positions:
                    if stream is not None:
                        stream.close()
                        shards[-1]["positions"] = current
                    current = 0
                    path = dest / f"research-{len(shards):04d}.jsonl.gz"
                    stream = gzip.open(path, "wt", encoding="utf-8", compresslevel=3)  # noqa: SIM115
                    shards.append({"path": path.name})
                bulk.write_row(stream, {**rec, "text": text})
                current += n
                total += n
                count += 1
        finally:
            if stream is not None:
                stream.close()
                shards[-1]["positions"] = current
        bulk.need(total == expected and count == len(selected), "replay accounting mismatch")
        for shard in shards:
            shard["sha256"] = bulk.file_digest(dest / shard["path"])
        bulk.dump(dest / "receipt.json", {
            "positions": total, "rows": count, "source_index_sha256": receipt["index_sha256"],
            "lane_filter": lane, "reserve_source_filter": reserve_source, "shards": shards,
            "admitted_positions": 0, "training_ready": False,
        })
        shutil.move(str(dest), str(out))


def self_test():
    bulk.need(sum(s["positions"] for s in PLAN["sources"]) == 460532605, "position ledger")
    bulk.need(sum(s["rows"] for s in PLAN["sources"]) == 54617, "row ledger")
    bulk.need(PLAN["tokenizer_sha256"] == bulk.PLAN["tokenizer_sha256"], "tokenizer binding")
    print("PASS: unified source ledger and tokenizer fixtures")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indexes", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--lane")
    p.add_argument("--reserve-source", choices=[s["id"] for s in PLAN["sources"]])
    p.add_argument("--shard-positions", type=int, default=20_000_000)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.replay:
        bulk.need(a.out, "output required")
        replay(a.replay, a.out, a.lane, a.reserve_source, a.shard_positions)
    else:
        bulk.need(a.indexes and a.out, "prior bundle and output required")
        reconcile(a.indexes, a.out)


if __name__ == "__main__":
    main()
