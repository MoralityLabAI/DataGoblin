"""Replay selected research documents from exact source pointers into local review shards."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import urllib.parse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from audit_ai_research_corpus import (
    digest,
    doc_text,
    fetch,
    file_digest,
    need,
    solmaz_documents,
    tokenizer,
    write_row,
)
from prune_indexed_sources import normalize
from reconcile_ai_research_corpus import rows


def restore_index(index_dir, out):
    spec = json.loads((index_dir / "SHARDS.json").read_text())
    h = hashlib.sha256()
    with out.open("wb") as dst:
        for entry in spec["parts"]:
            path = index_dir / entry["path"]
            need(path.stat().st_size == entry["bytes"], "index part length mismatch")
            need(file_digest(path) == entry["sha256"], "index part digest mismatch")
            with path.open("rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    h.update(block)
                    dst.write(block)
    need(h.hexdigest() == spec["sha256"], "index digest mismatch")
    receipt = json.loads((index_dir / "receipt.json").read_text())
    need(receipt["index_sha256"] == h.hexdigest(), "index receipt mismatch")
    return receipt


def paper_texts(group):
    from huggingface_hub import hf_hub_download

    first = group[0]
    path = Path(hf_hub_download(first["source"], first["member"], repo_type="dataset",
                                revision=first["revision"], token=False))
    need(file_digest(path) == first["member_sha256"], "source member digest mismatch")
    wanted = {r["row"]: r for r in group}
    need(len(wanted) == len(group), "duplicate paper ordinal")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in wanted:
                rec = wanted.pop(i)
                source = json.loads(line)
                need(str(source["id"]) == rec["upstream_id"], "paper identity mismatch")
                yield rec, source["text"]
            if not wanted:
                break
    need(not wanted, "missing selected paper rows")


@lru_cache(maxsize=2)
def solmaz_archive(url, sha, policy_url, policy_sha):
    policy = fetch(policy_url, 4_000_000, {"solmaz.io"})
    need(digest(policy) == policy_sha, "site policy changed")
    archive = fetch(url, 24_000_000, {"solmaz.io"})
    need(digest(archive) == sha, "site archive changed")
    return {i: (u, t, h) for i, u, t, h in solmaz_documents(archive)}


def other_text(rec):
    if rec.get("projection") == "solmaz_markdown_v1":
        docs = solmaz_archive(rec["archive_url"], rec["archive_sha256"],
                              rec["license_evidence_url"], rec["license_evidence_sha256"])
        url, text, sha = docs[rec["row"]]
        need(url == rec["source_url"] and sha == rec["source_sha256"], "site document changed")
        return text

    if rec["kind"] == "repo_doc":
        path = urllib.parse.quote(rec["path"], safe="/")
        base = f"https://raw.githubusercontent.com/{rec['repo']}/{rec['commit']}/"
        notice = fetch(base + urllib.parse.quote(rec["license_notice_path"], safe="/"),
                       100_000, {"raw.githubusercontent.com"})
        need(digest(notice) == rec["license_notice_sha256"], "license notice changed")
        raw = fetch(base + path, 2_000_000, {"raw.githubusercontent.com"})
        need(digest(raw) == rec["source_sha256"], "repository source digest mismatch")
        return doc_text(raw.decode("utf-8"))
    if rec["kind"] == "site":
        from bs4 import BeautifulSoup
        host = urllib.parse.urlparse(rec["source_url"]).hostname
        policy = fetch(rec["license_evidence_url"], 4_000_000, {host})
        need(digest(policy) == rec["license_evidence_sha256"], "site policy changed")
        raw = fetch(rec["source_url"], 5_000_000, {host})
        need(digest(raw) == rec["source_sha256"], "site source changed")
        soup = BeautifulSoup(raw, "html.parser")
        article = soup.find("d-article") or soup.find("article") or soup.find("main")
        need(article is not None, "article missing")
        for node in article.select("script, style, nav, footer, blockquote, pre, figure, d-bibliography, .footnotes"):
            node.decompose()
        return article.get_text("\n", strip=True)
    raise ValueError("unknown source kind")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard-positions", type=int, default=20_000_000)
    a = p.parse_args()
    need(a.shard_positions >= 100_000 and not a.out.exists(), "invalid output path or shard limit")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        work = Path(temp)
        index = work / "selected.jsonl.gz"
        receipt = restore_index(a.index_dir, index)
        tok = tokenizer()
        papers = defaultdict(list)
        other = []
        for rec in rows(index):
            if rec["kind"] == "paper":
                papers[(rec["source"], rec["revision"], rec["member"])].append(rec)
            else:
                other.append(rec)
        def source_documents():
            for key in sorted(papers):
                yield from paper_texts(papers[key])
            for rec in other:
                yield rec, other_text(rec)
        dest = work / "payload"
        dest.mkdir()
        total = nrows = current = 0
        shards = []
        stream = None
        try:
            for rec, text in source_documents():
                need(digest(text.encode()) == rec["text_sha256"], "text digest mismatch")
                need(digest(normalize(text).encode()) == rec["normalized_sha256"], "normalized digest mismatch")
                n = len(tok.encode(text, add_special_tokens=False).ids)
                need(n == rec["positions"], "token count mismatch")
                if stream is None or current + n > a.shard_positions:
                    if stream is not None:
                        stream.close()
                        shards[-1]["positions"] = current
                    current = 0
                    path = dest / f"research-{len(shards):04d}.jsonl.gz"
                    stream = gzip.open(path, "wt", encoding="utf-8", compresslevel=3)  # noqa: SIM115
                    shards.append({"path": path.name})
                write_row(stream, {**rec, "text": text, "training_ready": False})
                current += n
                total += n
                nrows += 1
        finally:
            if stream is not None:
                stream.close()
                shards[-1]["positions"] = current
        need(total == receipt["counts"].get("selected_positions", 0), "replayed position count mismatch")
        need(nrows == receipt["counts"].get("selected_rows", 0), "replayed row count mismatch")
        for item in shards:
            item["sha256"] = file_digest(dest / item["path"])
        (dest / "receipt.json").write_text(json.dumps({
            "positions": total, "rows": nrows, "shards": shards, "admitted_positions": 0,
            "training_ready": False, "source_index_sha256": receipt["index_sha256"],
        }, indent=2) + "\n")
        shutil.move(str(dest), str(a.out))


if __name__ == "__main__":
    main()
