"""Version-aware recent arXiv intake; public outputs contain pointers and receipts only."""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from audit_ai_research_corpus import (
    ARXIV,
    HEX40,
    HEX64,
    TOPIC,
    Sink,
    digest,
    dump,
    file_digest,
    need,
    paper_license,
    tokenizer,
    write_row,
)
from huggingface_hub import HfApi, hf_hub_download
from prune_indexed_sources import normalize
from reconcile_ai_research_corpus import Near, keys, load_prior, rows
from replay_ai_research_corpus import restore_index

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "recent-arxiv-plan.json"
PLAN = json.loads(PLAN_PATH.read_text())
# Preserve original plan bytes: successful workers bind this exact plan digest.
# The original declared digest omitted one character; the actual tokenizer was
# checked by Sink through harvest_public_code.tokenizer on every worker.
from harvest_public_code import TOKENIZER_SHA  # noqa: E402

DECLARED_TOKENIZER_SHA = PLAN["tokenizer_sha256"]
need(DECLARED_TOKENIZER_SHA in {
    "9ca9acddb6525a194ec8ac7a87f24ba7232a9a15ffa1af0c1224fcd888e47c",
    TOKENIZER_SHA,
}, "unexpected tokenizer declaration")
PLAN["tokenizer_sha256"] = TOKENIZER_SHA
META_COLUMNS = [
    "paper_id", "title", "authors", "abstract", "categories", "primary_category",
    "license", "comments", "n_versions", "first_version_date",
]
WITHDRAWN = re.compile(r"\b(?:withdrawn|withdrawal|retracted|removed by arxiv)\b", re.I)
REFS = re.compile(r"(?im)^\s*(?:\\begin\{thebibliography\}|\\bibliography\{|references\s*$)")
DIRECT = set(PLAN["direct_categories"])
ADJACENT = set(PLAN["adjacent_categories"])


def aid(value):
    match = ARXIV.fullmatch(str(value))
    return match.group(1).lower() if match else None


def version(value):
    match = re.fullmatch(r"v?([1-9]\d*)", str(value))
    return int(match.group(1)) if match else None


def metadata_record(row):
    ident = aid(row.get("paper_id"))
    date = str(row.get("first_version_date"))[:10]
    license_id = paper_license(row.get("license"))
    title, abstract = row.get("title"), row.get("abstract")
    authors = row.get("authors")
    categories = set(str(row.get("categories") or "").split())
    categories.add(str(row.get("primary_category") or ""))
    if not ident or not license_id or not authors or not isinstance(title, str):
        return None, "identity_or_license_hold"
    if not PLAN["dates"][0] <= date <= PLAN["dates"][1]:
        return None, "date_hold"
    if WITHDRAWN.search(title + " " + str(row.get("comments") or "")):
        return None, "withdrawal_hold"
    if not categories & DIRECT and (
        not categories & ADJACENT or not TOPIC.search(title + " " + str(abstract or ""))
    ):
        return None, "topic_hold"
    n = version(row.get("n_versions"))
    if not n:
        return None, "version_hold"
    return {
        "arxiv_id": ident, "title": title, "authors": str(authors),
        "abstract": str(abstract or ""), "primary_category": row.get("primary_category"),
        "categories": sorted(categories - {""}), "first_version_date": date,
        "n_versions": n, "license": license_id, "license_evidence": row["license"],
    }, None


def download(revision, member):
    name = member["name"]
    path = Path(hf_hub_download(
        PLAN["dataset"], name, repo_type="dataset", revision=revision, token=False,
    ))
    need(path.stat().st_size == member["bytes"], "source size mismatch")
    need(file_digest(path) == member["sha256"], "source digest mismatch")
    return path


def pin(out):
    out.mkdir(parents=True, exist_ok=False)
    info = HfApi().dataset_info(PLAN["dataset"], files_metadata=True, token=False)
    need(bool(HEX40.fullmatch(info.sha)), "no immutable upstream revision")
    groups = defaultdict(list)
    for s in info.siblings:
        name = s.rfilename
        if re.fullmatch(r"metadata/[^/]+\.parquet", name):
            kind = "metadata"
        elif re.fullmatch(r"paper_text/backfill[^/]*\.parquet", name):
            kind = "tex"
        elif re.fullmatch(r"pdf_text/part-[^/]+\.parquet", name):
            kind = "pdf"
        else:
            continue
        lfs = s.lfs
        need(lfs is not None, "missing LFS pin")
        h = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
        need(bool(HEX64.fullmatch(h)) and s.size > 0, "invalid LFS pin")
        groups[kind].append({"name": name, "kind": kind, "bytes": s.size, "sha256": h})
    need(len(groups["metadata"]) == 1 and groups["tex"] and groups["pdf"], "unexpected upstream layout")
    need(all(x["bytes"] <= PLAN["member_bytes_limit"] for v in groups.values() for x in v), "member too large")
    assignments = [[] for _ in range(PLAN["worker_count"])]
    loads = [0] * len(assignments)
    # Largest-first bin packing; process recent TeX backfill first within each worker.
    for m in sorted(groups["tex"] + groups["pdf"], key=lambda x: (-x["bytes"], x["name"])):
        i = min(range(len(loads)), key=lambda n: (loads[n], n))
        loads[i] += m["bytes"]
        assignments[i].append(m)
    need(max(loads) <= PLAN["per_worker_bytes_limit"], "worker byte cap exceeded")
    for members in assignments:
        members.sort(key=lambda m: (m["kind"] != "tex", m["name"]))
    data = {
        "dataset": PLAN["dataset"], "revision": info.sha,
        "metadata": groups["metadata"][0], "assignments": assignments,
        "plan_sha256": file_digest(PLAN_PATH), "assigned_bytes": loads,
    }
    dump(out / "pins.json", data)
    with tempfile.TemporaryDirectory() as tmp:
        previous = Path(tmp) / "prior.jsonl.gz"
        restore_index(HERE / "ai-research-corpus-index", previous)
        need(file_digest(previous) == PLAN["prior_index_sha256"], "prior corpus pin mismatch")
        prior_ids = {r["arxiv_id"] for r in rows(previous) if r.get("arxiv_id")}
    counts = Counter()
    by_category = Counter()
    selected = out / "metadata.jsonl.gz"
    path = download(info.sha, data["metadata"])
    pf = pq.ParquetFile(path)
    seen = set()
    with gzip.open(selected, "wt", encoding="utf-8", compresslevel=3) as f:
        for batch in pf.iter_batches(columns=META_COLUMNS, batch_size=4096):
            for row in batch.to_pylist():
                counts["metadata_rows"] += 1
                ident = aid(row["paper_id"])
                if ident in prior_ids:
                    counts["previous_fulltext_ids_found"] += 1
                    continue
                rec, reason = metadata_record(row)
                if reason:
                    counts[reason] += 1
                    continue
                need(rec["arxiv_id"] not in seen, "duplicate eligible metadata identity")
                seen.add(rec["arxiv_id"])
                write_row(f, rec)
                counts["eligible_metadata"] += 1
                by_category[str(rec["primary_category"])] += 1
    dump(out / "metadata-receipt.json", {
        "counts": dict(counts), "by_primary_category": dict(by_category),
        "metadata_index_sha256": file_digest(selected), "source_metadata": data["metadata"],
        "revision": info.sha, "pins_sha256": file_digest(out / "pins.json"),
        "prior_index_sha256": PLAN["prior_index_sha256"],
    })


def load_pins(directory):
    data = json.loads((directory / "pins.json").read_text())
    receipt = json.loads((directory / "metadata-receipt.json").read_text())
    need(data["dataset"] == PLAN["dataset"] and HEX40.fullmatch(data["revision"]), "bad upstream pin")
    need(data["plan_sha256"] == file_digest(PLAN_PATH), "plan mismatch")
    need(receipt["pins_sha256"] == file_digest(directory / "pins.json"), "pins digest mismatch")
    path = directory / "metadata.jsonl.gz"
    need(file_digest(path) == receipt["metadata_index_sha256"], "metadata digest mismatch")
    return data, {r["arxiv_id"]: r for r in rows(path)}


def clean_text(row, meta, kind):
    text = row.get("text")
    if not isinstance(text, str) or len(text) < 1500 or len(text) > 2_000_000:
        return None, "length_hold"
    if kind == "pdf":
        if row.get("status") != "ok" or version(row.get("version")) != meta["n_versions"]:
            return None, "pdf_version_or_status_hold"
        pages = row.get("n_pages")
        if not isinstance(pages, int) or pages < 1 or len(text) / pages < 200:
            return None, "pdf_density_hold"
        if text.count("\ufffd") / len(text) > .005:
            return None, "pdf_encoding_hold"
        title_key = re.sub(r"\W+", "", meta["title"].casefold())[:30]
        head = re.sub(r"\W+", "", text[:8000].casefold())
        if len(title_key) >= 20 and title_key not in head:
            return None, "pdf_title_hold"
        text = text.replace("\f", "\n")
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    else:
        if meta["n_versions"] != 1 or paper_license(row.get("license")) != meta["license"]:
            return None, "tex_version_or_license_hold"
        if row.get("resolution") not in {"single", "resolved"}:
            return None, "tex_resolution_hold"
        if row.get("text_sha256") and digest(text.encode()) != row["text_sha256"]:
            return None, "tex_digest_hold"
        if r"\begin{document}" not in text:
            return None, "tex_body_hold"
        text = text.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
        text = re.sub(r"(?m)(?<!\\)%[^\n]*", "", text)
    # Remove the bibliography tail and standalone TeX abstract environment.
    text = re.split(r"(?s)\\begin\{abstract\}.*?\\end\{abstract\}", text, maxsplit=1)
    text = "".join(text)
    match = REFS.search(text)
    if match and match.start() > len(text) * .55:
        text = text[:match.start()]
    return text.strip(), None


def iter_member(path, kind):
    cols = ["paper_id", "text"]
    if kind == "pdf":
        cols += ["version", "status", "n_pages", "pdf_sha256"]
    else:
        cols += ["license", "resolution", "text_sha256"]
    ordinal = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=64):
        for row in batch.to_pylist():
            yield ordinal, row
            ordinal += 1


def acquire(number, pin_dir, out):
    data, meta = load_pins(pin_dir)
    sink = Sink(out, PLAN["per_worker_positions"])
    for member in data["assignments"][number]:
        if sink.counts["positions"] >= sink.cap - 96:
            break
        kind = member["kind"]
        path = download(data["revision"], member)
        sink.sources.append({**member, "revision": data["revision"]})
        for ordinal, row in iter_member(path, kind):
            sink.counts["source_rows"] += 1
            if sink.counts["positions"] >= sink.cap - 96:
                break
            ident = aid(row["paper_id"])
            m = meta.get(ident)
            if m is None:
                sink.counts["metadata_excluded"] += 1
                continue
            text, reason = clean_text(row, m, kind)
            if reason:
                sink.counts[reason] += 1
                continue
            sink.add(text, {
                **{k: v for k, v in m.items() if k != "abstract"},
                "root": "arxiv-fulltext:" + ident, "kind": "paper",
                "lane": "research_taste", "source": PLAN["dataset"],
                "revision": data["revision"], "member": member["name"],
                "member_sha256": member["sha256"], "member_bytes": member["bytes"],
                "row": ordinal, "upstream_id": row["paper_id"], "text_source": kind,
                "source_url": f"https://arxiv.org/abs/{ident}v{m['n_versions']}",
                "source_sha256": digest(row["text"].encode()),
                "metadata_source_sha256": data["metadata"]["sha256"],
                "projection": "recent_arxiv_body_v1",
                "abstract_overlap_review_required": True,
            })
        # The cache is per-worker, no need to retain a large downloaded file.
        path.unlink()
    sink.close(f"recent-{number}")
    receipt = json.loads((out / "receipt.json").read_text())
    receipt["recent_plan_sha256"] = file_digest(PLAN_PATH)
    receipt["pins_sha256"] = file_digest(pin_dir / "pins.json")
    dump(out / "receipt.json", receipt)


def reconcile(worker_dir, indexes, pin_dir, out, nous_index=None):
    out.mkdir(parents=True, exist_ok=False)
    data, _ = load_pins(pin_dir)
    prior_file = out / "parent.jsonl.gz"
    restore_index(HERE / "ai-research-corpus-index", prior_file)
    need(file_digest(prior_file) == PLAN["prior_index_sha256"], "parent index digest mismatch")
    db = sqlite3.connect(out / "scratch.sqlite")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE seen (k TEXT PRIMARY KEY) WITHOUT ROWID")
    checks = load_prior(db, indexes)
    near = Near()
    previous_rows = 0
    for row in rows(prior_file):
        previous_rows += 1
        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in keys(row)])
        near.add(row["sketch"])
    db.commit()
    prior_file.unlink()
    extra_rows = 0
    extra_digest = None
    if nous_index is not None:
        extra_digest = file_digest(nous_index)
        need(extra_digest == "cf35b2eabe4c2c127c02dd2f7c8683d6d9dd6d2ac567ebb7464a0927713416a2",
             "Nous index digest mismatch")
        for row in rows(nous_index):
            extra_rows += 1
            db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in keys(row)])
            near.add(row["sketch"])
        need(extra_rows == 22817, "Nous index row mismatch")
        db.commit()
    counts = Counter()
    by_cat = Counter()
    by_kind = Counter()
    completed = set()
    receipts = []
    expected = {f"recent-{i}" for i in range(PLAN["worker_count"])}
    selected = out / "selected-rows.jsonl.gz"
    with gzip.open(selected, "wt", encoding="utf-8", compresslevel=3) as f:
        for folder in sorted(worker_dir.glob("recent-worker-*")):
            r = json.loads((folder / "receipt.json").read_text())
            worker = r["worker"]
            path = folder / "rows.jsonl.gz"
            need(worker in expected - completed, "unexpected worker")
            need(r["recent_plan_sha256"] == file_digest(PLAN_PATH), "worker plan mismatch")
            need(r["pins_sha256"] == file_digest(pin_dir / "pins.json"), "worker pin mismatch")
            need(r["index_sha256"] == file_digest(path), "worker index mismatch")
            need(r["tokenizer_sha256"] == PLAN["tokenizer_sha256"], "tokenizer mismatch")
            completed.add(worker)
            local = Counter()
            for row in rows(path):
                n = row["positions"]
                need(96 <= n <= 100000 and row["revision"] == data["revision"], "invalid row")
                need(row["training_ready"] is False, "unexpected training admission")
                local.update({"input_rows": 1, "input_positions": n})
                ks = keys(row)
                if any(db.execute("SELECT 1 FROM seen WHERE k=?", (k,)).fetchone() for k in ks):
                    local.update({"exact_hold_rows": 1, "exact_hold_positions": n})
                    continue
                if near.duplicate(row["sketch"]):
                    local.update({"near_hold_rows": 1, "near_hold_positions": n})
                    continue
                db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in ks])
                near.add(row["sketch"])
                write_row(f, {**row, "worker": worker})
                local.update({"selected_rows": 1, "selected_positions": n})
                by_cat[str(row["primary_category"])] += n
                by_kind[row["text_source"]] += n
            need(local["input_rows"] == r["counts"].get("rows", 0), "row accounting mismatch")
            need(local["input_positions"] == r["counts"].get("positions", 0), "position accounting mismatch")
            receipts.append({"worker": worker, "counts": dict(local), "index_sha256": r["index_sha256"]})
            counts.update(local)
            db.commit()
    db.close()
    (out / "scratch.sqlite").unlink()
    dump(out / "receipt.json", {
        "schema": "aleph.recent-arxiv.reconciled.v1", "counts": dict(counts),
        "positions_by_category": dict(by_cat), "positions_by_representation": dict(by_kind),
        "prior_index_sha256": PLAN["prior_index_sha256"], "prior_index_rows": previous_rows,
        "nous_index_sha256": extra_digest, "nous_index_rows": extra_rows,
        "original_declared_tokenizer_sha256": DECLARED_TOKENIZER_SHA,
        "tokenizer_correction": "Actual worker digests match the verified frozen tokenizer.",
        "prior_manifests": checks, "completed_workers": sorted(completed),
        "missing_workers": sorted(expected - completed), "workers": receipts,
        "index_sha256": file_digest(selected), "pins_sha256": file_digest(pin_dir / "pins.json"),
        "plan_sha256": file_digest(PLAN_PATH), "tokenizer_sha256": PLAN["tokenizer_sha256"],
        "admitted_positions": 0, "training_ready": False,
        "boundary": "Candidate only. Prior abstract passage, private/eval and sibling-branch screening pending.",
    })


def replay(index_dir, out):
    need(not out.exists(), "output exists")
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "selected.jsonl.gz"
        receipt = restore_index(index_dir, index)
        pins = json.loads((index_dir / "pins.json").read_text())
        need(file_digest(index_dir / "pins.json") == receipt["pins_sha256"], "pins mismatch")
        member_map = {m["name"]: m for group in pins["assignments"] for m in group}
        wanted = defaultdict(dict)
        for rec in rows(index):
            need(rec["row"] not in wanted[rec["member"]], "duplicate ordinal")
            wanted[rec["member"]][rec["row"]] = rec
        tok = tokenizer()
        total = count = 0
        staging = Path(tmp) / "payload"
        staging.mkdir()
        shard_number = 0
        for name in sorted(wanted):
            member = member_map[name]
            path = download(pins["revision"], member)
            with gzip.open(staging / f"research-{shard_number:04d}.jsonl.gz", "wt", encoding="utf-8") as f:
                for ordinal, row in iter_member(path, member["kind"]):
                    rec = wanted[name].pop(ordinal, None)
                    if rec is None:
                        continue
                    need(digest(row["text"].encode()) == rec["source_sha256"], "source text mismatch")
                    need(aid(row["paper_id"]) == rec["arxiv_id"], "paper id mismatch")
                    text, reason = clean_text(row, rec, member["kind"])
                    need(not reason, "replay text rejected")
                    need(digest(text.encode()) == rec["text_sha256"], "projected text mismatch")
                    need(digest(normalize(text).encode()) == rec["normalized_sha256"], "normalized text mismatch")
                    n = len(tok.encode(text, add_special_tokens=False).ids)
                    need(n == rec["positions"], "frozen token count mismatch")
                    write_row(f, {**rec, "text": text})
                    count += 1
                    total += n
                    if not wanted[name]:
                        break
            need(not wanted[name], "missing replay rows")
            shard_number += 1
            path.unlink()
        need(total == receipt["counts"].get("selected_positions", 0), "replay positions mismatch")
        need(count == receipt["counts"].get("selected_rows", 0), "replay rows mismatch")
        dump(staging / "receipt.json", {
            "positions": total, "rows": count, "source_index_sha256": receipt["index_sha256"],
            "shards": [
                {"path": p.name, "sha256": file_digest(p)} for p in sorted(staging.glob("*.jsonl.gz"))
            ], "admitted_positions": 0, "training_ready": False,
        })
        import shutil

        shutil.move(str(staging), str(out))


def self_test():
    meta = {
        "paper_id": "2604.00965", "title": "Transformer mathematics and attention",
        "authors": "A. Researcher", "abstract": "Machine learning", "categories": "cs.LG",
        "primary_category": "cs.LG", "license": "https://creativecommons.org/licenses/by/4.0/",
        "comments": "", "n_versions": 1, "first_version_date": "2026-04-01",
    }
    accepted, reason = metadata_record(meta)
    assert accepted and not reason
    assert metadata_record({**meta, "license": "https://creativecommons.org/licenses/by-sa/4.0/"})[0] is None
    assert metadata_record({**meta, "comments": "Withdrawn by author"})[0] is None
    assert metadata_record({**meta, "categories": "astro-ph", "primary_category": "astro-ph"})[0] is None
    text = meta["title"] + "\n" + "A valid mathematical discussion. " * 100
    pdf = {"text": text, "n_pages": 4, "version": 1, "status": "ok"}
    assert clean_text(pdf, accepted, "pdf")[0]
    assert clean_text({**pdf, "version": 2}, accepted, "pdf")[0] is None
    tex = {
        "text": r"\begin{document}" + text + r"\end{document}",
        "resolution": "resolved", "license": meta["license"],
    }
    assert clean_text(tex, accepted, "tex")[0]
    assert clean_text(tex, {**accepted, "n_versions": 2}, "tex")[0] is None
    print("PASS: metadata, category, version, license and projection fixtures")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pin", type=Path)
    p.add_argument("--pins", type=Path)
    p.add_argument("--worker", type=int)
    p.add_argument("--workers", type=Path)
    p.add_argument("--indexes", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--nous-index", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.pin:
        pin(a.pin)
    elif a.worker is not None:
        need(a.pins and a.out and 0 <= a.worker < PLAN["worker_count"], "invalid worker")
        acquire(a.worker, a.pins, a.out)
    elif a.replay:
        need(a.out, "output required")
        replay(a.replay, a.out)
    else:
        need(a.workers and a.indexes and a.pins and a.out, "reconcile paths required")
        reconcile(a.workers, a.indexes, a.pins, a.out, a.nous_index)


if __name__ == "__main__":
    main()
