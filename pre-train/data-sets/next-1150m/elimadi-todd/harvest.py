#!/usr/bin/env python3
"""Materialize pinned Elimadi/Todd sources into private review staging.

This is a candidate harvester, not the production admission tool.
Never writes third-party source payloads inside the Git checkout.
No imported notebook/code is executed.
"""
import argparse
import base64
import contextlib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LIB = ROOT / "papers" / "2026" / "elimadi-todd-intake"
TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
MAX_BLOB = 8 * 1024 * 1024
MAX_PDF = 80 * 1024 * 1024
SECRET = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|"
    r"(?:ghp_|github_pat_|hf_|sk-(?:proj-|ant-)?)[A-Za-z0-9_-]{20,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[0-9A-Za-z-]{10,}"
)
PERSONAL = re.compile(r"(?:[A-Z]:[\\/]Users[\\/][^\\/\s]+|/home/[^/\s]+|/Users/[^/\s]+)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EXCLUDE = re.compile(
    r"(?i)(?:^|/)(?:vendor|node_modules|generated|dist|build|checkpoints?|datasets?|data|dataset_files|"
    r"tasks?|test[^/]*|eval[^/]*|fixtures?|heldout|sealed|golden|answers?|solutions?|outputs?|logs?)"
    r"(?:[._/-]|$)"
)
SITE = {
    "brokttv/adam", "brokttv/brokttv", "brokttv/majority", "brokttv/blog-2",
    "brokttv/blog-consciousness-", "ericwtodd/ericwtodd.github.io", "ericwtodd/functionsweb",
    "ericwtodd/algebra-web",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_sha(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()


def fetch(url, cap, *, github=False):
    headers = {"User-Agent": "DataGoblin-reviewed-research-intake/1"}
    if github:
        if not url.startswith("https://api.github.com/repos/"):
            raise ValueError("unexpected GitHub URL")
        headers["Accept"] = "application/vnd.github+json"
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
    elif not url.startswith("https://arxiv.org/pdf/"):
        raise ValueError("unexpected paper URL")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
        raw = r.read(cap + 1)
    if len(raw) > cap:
        raise ValueError("download exceeds limit")
    return raw


def blob_url(repo, oid):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(r"[a-f0-9]{40}", oid):
        raise ValueError("invalid immutable blob locator")
    return "https://api.github.com/repos/" + repo + "/git/blobs/" + oid


def read_blob(repo, row, git_dir=None):
    if not isinstance(row.get("bytes"), int) or not 0 <= row["bytes"] <= MAX_BLOB:
        raise ValueError("blob exceeds limit")
    if git_dir is not None:
        raw = subprocess.run(["git", "-C", str(git_dir), "cat-file", "blob", row["sha"]],
                             capture_output=True, check=True, timeout=90).stdout
    else:
        result = json.loads(fetch(blob_url(repo, row["sha"]), MAX_BLOB * 2, github=True))
        if result.get("encoding") != "base64":
            raise ValueError("unexpected blob encoding")
        raw = base64.b64decode(result["content"])
    if len(raw) != row["bytes"] or git_sha(raw) != row["sha"]:
        raise ValueError("blob size or SHA1 mismatch")
    return raw


def checkout_tree(repo, tree, dest):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(r"[a-f0-9]{40}", tree):
        raise ValueError("invalid pinned repository")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull}
    # No checkout, no source execution, no submodules; only inspect Git objects.
    subprocess.run(["git", "-c", "credential.helper=", "clone", "--quiet",
                    "--no-checkout", "--depth=1", "--filter=blob:none",
                    "https://github.com/" + repo + ".git", str(dest)],
                   check=True, capture_output=True, timeout=120, env=env)
    actual = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD^{tree}"],
                            check=True, capture_output=True, timeout=10, env=env).stdout.decode().strip()
    if actual != tree:
        raise ValueError("default tree moved; use pinned blob API")
    return dest


def clean(text):
    if SECRET.search(text) or PERSONAL.search(text):
        raise ValueError("secret or private-path pattern")
    text = EMAIL.sub("[email removed]", text)
    text = "".join(c for c in text if c in "\n\t" or ord(c) >= 32)
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if len(text) < 100 or "\ufffd" in text:
        raise ValueError("short or invalid extraction")
    return text


def decode_source(raw, path):
    text = raw.decode("utf-8", errors="strict")
    if path.endswith(".ipynb"):
        nb = json.loads(text)
        cells = []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") not in {"code", "markdown"}:
                continue
            source = cell.get("source", "")
            source = "".join(source) if isinstance(source, list) else source
            if source.strip():
                cells.append(source)
        text = "\n\n".join(cells)
    return clean(text)


def private_directory(out):
    if out == ROOT or ROOT in out.parents:
        raise ValueError("choose a private staging directory outside DataGoblin")
    out.mkdir(parents=True, exist_ok=True)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True, help="exact frozen Aleph tokenizer JSON")
    ap.add_argument("--prior-text-sha256", type=Path, help="optional normalized text SHA256 exclusion ledger")
    ap.add_argument("--prior-review-shards", type=Path)
    ap.add_argument("--prior-blob-sha1", type=Path)
    ap.add_argument("--no-papers", action="store_true")
    ap.add_argument("--no-repos", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    private_directory(out)
    if sha(args.tokenizer.read_bytes()) != TOKENIZER_SHA256:
        raise SystemExit("frozen tokenizer SHA256 mismatch")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.encode_special_tokens = True
    fixture = tok.encode("∀ x, x = x", add_special_tokens=False).ids
    if tok.get_vocab_size() != 49152 or fixture != [22052, 218, 1792, 28, 1792, 446, 1792]:
        raise ValueError("tokenizer fixture mismatch")
    seen_text = set(args.prior_text_sha256.read_text().split()) if args.prior_text_sha256 else set()
    prior_blobs = set(args.prior_blob_sha1.read_text().split()) if args.prior_blob_sha1 else set()
    seen_blobs = set(prior_blobs)
    baseline_tokens = 0
    baseline_docs = 0
    if args.prior_review_shards:
        counted = set()
        for part in sorted(args.prior_review_shards.glob("*.jsonl")):
            for line in part.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                oid = r["git_blob_sha1"]
                text = r["text"]
                key = sha("\n".join(x.rstrip() for x in text.splitlines()).strip().encode())
                if oid in counted or oid in prior_blobs or key in seen_text:
                    continue
                counted.add(oid)
                seen_blobs.add(oid)
                seen_text.add(key)
                baseline_docs += 1
                baseline_tokens += len(tok.encode(text, add_special_tokens=False).ids)
    receipts = []
    candidates = []
    papers = json.loads((LIB / "paper_manifest.json").read_text())["papers"]

    def accept(text, raw, metadata):
        text_sha = sha(text.encode("utf-8"))
        normalized = sha("\n".join(x.rstrip() for x in text.splitlines()).strip().encode())
        if normalized in seen_text:
            raise ValueError("exact normalized-text duplicate")
        seen_text.add(normalized)
        count = len(tok.encode(text, add_special_tokens=False).ids)
        if not count:
            raise ValueError("zero tokens")
        row = {**metadata, "source_sha256": sha(raw), "text_sha256": text_sha, "normalized_text_sha256": normalized,
               "token_count": count, "custody": "review",
               "rights_status": "review", "verification": "source_hash_verified",
               "text": text}
        candidates.append(row)
        receipts.append({k: v for k, v in row.items() if k != "text"})

    if not args.no_repos:
        for manifest in sorted(LIB.glob("*_inventory.json")):
            for repo in json.loads(manifest.read_text()):
                name = repo["repo"]
                if repo.get("fork") or repo.get("license") != "MIT" or name.lower() in SITE:
                    receipts.append({"repo": name, "status": "held_for_rights_or_upstream_diff"})
                    continue
                files = repo.get("paths", [])
                # Use Git transport first to avoid the public REST API rate limit.
                scratch = tempfile.TemporaryDirectory(prefix="dg-et-")
                git_dir = None
                with contextlib.suppress(Exception):
                    git_dir = checkout_tree(name, repo["tree"], Path(scratch.name) / "repo")
                license_rows = [
                    r for r in files if "/" not in r["path"]
                    and re.fullmatch(r"(?i)(LICEN[CS]E|COPYING)(\.[a-z0-9]+)?", r["path"])
                ]
                try:
                    if not license_rows:
                        raise ValueError("root license missing")
                    licenses = [read_blob(name, row, git_dir).decode("utf-8") for row in license_rows]
                    if not all("MIT License" in s and "Permission is hereby granted" in s for s in licenses):
                        raise ValueError("root license unverified")
                except Exception as exc:
                    receipts.append({"repo": name, "status": "license_hold", "reason": str(exc)})
                    scratch.cleanup()
                    continue
                for row in files:
                    p = row["path"]
                    ext = Path(p).suffix.lower()
                    if EXCLUDE.search(p) or ext not in {".md", ".rst", ".tex", ".py", ".ipynb"}:
                        continue
                    if row["sha"] in seen_blobs:
                        continue
                    try:
                        raw = read_blob(name, row, git_dir)
                        text = decode_source(raw, p)
                        if (re.search(r"(?i)copyright|all rights reserved", text)
                                and not p.lower().endswith("readme.md")):
                            raise ValueError("file-level rights review")
                        lane = "research_taste" if ext in {".md", ".rst", ".tex"} else "code"
                        accept(text, raw, {"repo": name, "source_revision": repo["tree"],
                            "source_path": p, "source_uri": blob_url(name, row["sha"]),
                            "git_blob_sha1": row["sha"], "lane": lane,
                            "rights": "MIT; file-level and split review pending",
                            "license_text": "\n\n".join(licenses),
                            "changes": "notebook outputs removed where applicable; contact/whitespace scrubbed",
                            "root": "git-blob:" + row["sha"]})
                        seen_blobs.add(row["sha"])
                    except Exception as exc:
                        receipts.append({"repo": name, "path": p, "status": "held", "reason": str(exc)})
                scratch.cleanup()

    if not args.no_papers:
        archive = out / "papers"
        archive.mkdir(exist_ok=True)
        for p in papers:
            if p["disposition"] != "full_text_candidate" or p["license"] != "CC-BY-4.0":
                receipts.append({"paper": p["id"], "status": "reference_only_pending_rights"})
                continue
            try:
                raw = fetch(p["pdf_url"], MAX_PDF)
                if not raw.startswith(b"%PDF-"):
                    raise ValueError("not a PDF")
                stem = p["id"].replace(":", "-") + p["version"]
                pdf = archive / (stem + ".pdf")
                pdf.write_bytes(raw)
                from pypdf import PdfReader
                reader = PdfReader(str(pdf))
                if reader.is_encrypted or not 1 <= len(reader.pages) <= 300:
                    raise ValueError("encrypted or oversized PDF")
                pages = [page.extract_text() or "" for page in reader.pages]
                if sum(bool(page.strip()) for page in pages) < 0.8 * len(pages):
                    raise ValueError("incomplete PDF text extraction")
                extracted = "\n\n".join(pages)
                extracted, secret_redactions = SECRET.subn("[credential redacted]", extracted)
                extracted, path_redactions = PERSONAL.subn("[local path redacted]", extracted)
                text = clean(extracted)
                accept(text, raw, {"title": p["title"], "authors": p["authors"],
                    "source_revision": p["version"], "source_path": pdf.name,
                    "source_uri": p["pdf_url"], "license_url": p["license_url"],
                    "rights": "CC-BY-4.0; third-party figures and split review pending",
                    "attribution_url": p["url"], "lane": p["lane"], "root": p["id"],
                    "changes": "PDF text extraction and contact/whitespace scrub; sensitive span redaction",
                    "secret_pattern_redactions": secret_redactions,
                    "private_path_redactions": path_redactions})
            except Exception as exc:
                receipts.append({"paper": p["id"], "status": "held", "reason": str(exc)})

    with (out / "review-candidates.jsonl").open("w", encoding="utf-8") as f:
        for row in candidates:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out / "receipts.json", receipts)
    totals = {lane: sum(r["token_count"] for r in candidates if r["lane"] == lane)
              for lane in sorted({r["lane"] for r in candidates})}
    summary = {"documents": len(candidates), "candidate_tokens_by_lane": totals,
               "candidate_tokens": sum(totals.values()), "admitted_positions": 0,
               "tokenizer_sha256": TOKENIZER_SHA256,
               "prior_text_ledger_supplied": bool(args.prior_text_sha256),
               "production_custody_required": True,
               "baseline_review_tokens": baseline_tokens, "baseline_review_docs": baseline_docs,
               "combined_review_tokens": baseline_tokens + sum(totals.values()),
               "prior_blob_exclusions": len(prior_blobs),
               "paper_documents": sum(r["root"].startswith("arxiv:") for r in candidates),
               "paper_tokens": sum(r["token_count"] for r in candidates if r["root"].startswith("arxiv:")),
               "status_counts": dict(__import__("collections").Counter(r.get("status", "candidate") for r in receipts)),
               "payload_sha256": sha((out / "review-candidates.jsonl").read_bytes())}
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
