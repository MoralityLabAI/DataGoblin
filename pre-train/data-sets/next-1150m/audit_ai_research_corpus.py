"""Bounded public research prose acquisition. No source code execution or eval ingestion."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath

from harvest_public_code import (
    GENERATED,
    LICENSE,
    PERMISSIVE,
    PRIVATE_PATH,
    SECRET,
    root_license,
    tokenizer,
)
from prune_indexed_sources import normalize, repetitive

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "ai-research-corpus-plan.json"
PLAN = json.loads(PLAN_PATH.read_text())
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ARXIV = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z][a-z0-9.-]*/\d{7})(?:v\d+)?$", re.I)
TOPIC = re.compile(
    r"\b(?:machine learning|deep learning|neural networks?|transformers?|"
    r"language models?|reinforcement learning|gradient descent|backpropagation|"
    r"attention mechanisms?|representation learning|mechanistic interpretability|"
    r"artificial intelligence|in-context learning|neural architecture|"
    r"generative models?|diffusion models?|learning theory|multi-agent learning|"
    r"optimization algorithms?|sample complexity|statistical learning|"
    r"policy gradient|model predictive control|self-supervised|"
    r"belief propagation|computational learning theory|neural tangent kernel)\b", re.I
)
HOLD = re.compile(
    r"(?:^|/|[-_.])(?:vendor|third[-_]party|external|assets|weights|checkpoints|"
    r"testdata|tests?|fixtures?|evals?|heldout|sealed|gold(?:en)?|answers?|"
    r"solutions?|prompts?|datasets?|data|logs?|sessions?|transcripts?|"
    r"outputs?|runs?|benchmarks?|generated|node_modules|build|dist|"
    r"private|credentials?|changelog|release[-_]notes)(?:$|/|[-_.])", re.I
)
SPDX = re.compile(r"SPDX-License-Identifier:\s*([^\r\n*]+)", re.I)
DOC = {".md", ".rst", ".txt", ".adoc", ".markdown", ".tex"}
UA = "Aleph-Public-Research-Index/1.0"
MAX_DOC = 2_000_000


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(path, row):
    path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_row(stream, row):
    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, cap, hosts, dest=None):
    parsed = urllib.parse.urlparse(url)
    need(parsed.scheme == "https" and parsed.hostname in hosts, "unapproved source")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=35) as r:
        final = urllib.parse.urlparse(r.geturl())
        need(final.scheme == "https" and final.hostname in hosts, "unexpected redirect")
        if dest is None:
            raw = r.read(cap + 1)
            need(len(raw) <= cap, "byte limit")
            return raw
        with dest.open("wb") as f:
            n = 0
            for block in iter(lambda: r.read(1 << 20), b""):
                n += len(block)
                need(n <= cap, "archive byte limit")
                f.write(block)
    return None


def paper_license(value):
    if not isinstance(value, str):
        return None
    s = value.strip().lower()
    if s == "public domain" or re.search(r"creativecommons\.org/publicdomain/zero/1\.0/?$", s):
        return "CC0-1.0"
    m = re.search(r"creativecommons\.org/licenses/by/(3\.0|4\.0)/?$", s)
    excluded = ("share-alike", "sharealike", "noncommercial", "non-commercial", "no derivatives")
    if m and not any(x in s for x in excluded):
        return "CC-BY-" + m.group(1)
    return None


@lru_cache(maxsize=65536)
def anchor(word):
    return int.from_bytes(hashlib.blake2b(word.encode(), digest_size=2).digest(), "big") % 16 == 0


def sketch(text):
    """Bottom-96 content-defined 13-word shingles; no raw excerpts in public indexes."""
    words = re.findall(r"\w+", text.casefold())
    values = set()
    for i in range(max(0, len(words) - 12)):
        if anchor(words[i]):
            v = hashlib.blake2b(" ".join(words[i:i + 13]).encode(), digest_size=8).hexdigest()
            values.add(v)
    return sorted(values)[:96]


def doc_text(text):
    # Keep prose, including equations; discard embedded code fences and obvious navigation.
    text = re.sub(r"(?ms)^ *(\x60{3,}|~{3,})[^\n]*\n.*?^ *\1[ \t]*$", "", text)
    return text.strip()


class Sink:
    def __init__(self, out, cap, payload=False):
        self.out = out
        self.cap = cap
        self.counts = Counter()
        self.sources = []
        self.seen = set()
        self.tok = tokenizer()
        out.mkdir(parents=True, exist_ok=False)
        self.index = gzip.open(out / "rows.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)  # noqa: SIM115
        self.payload = (
            gzip.open(out / "private-payload.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)  # noqa: SIM115
            if payload else None
        )

    def add(self, text, record, cap=None):
        self.counts["scanned"] += 1
        if not isinstance(text, str):
            self.counts["bad_text"] += 1
            return 0
        if not 256 <= len(text) <= MAX_DOC or "\x00" in text or SECRET.search(text) or PRIVATE_PATH.search(text):
            self.counts["quality_hold"] += 1
            return 0
        norm = normalize(text)
        if not norm or repetitive(text):
            self.counts["quality_hold"] += 1
            return 0
        raw_sha = digest(text.encode())
        normalized_sha = digest(norm.encode())
        keys = {record["root"], raw_sha, normalized_sha}
        if keys & self.seen:
            self.counts["local_exact_hold"] += 1
            return 0
        n = len(self.tok.encode(text, add_special_tokens=False).ids)
        remaining = self.cap - self.counts["positions"]
        if not 96 <= n <= min(100_000, remaining, cap if cap is not None else remaining):
            self.counts["length_or_budget_hold"] += 1
            return 0
        row = {
            **record, "text_sha256": raw_sha, "normalized_sha256": normalized_sha,
            "positions": n, "sketch": sketch(text), "training_ready": False,
            "rights_status": "candidate_review_pending",
        }
        write_row(self.index, row)
        if self.payload:
            write_row(self.payload, {**row, "text": text})
        self.seen.update(keys)
        self.counts.update({"positions": n, "rows": 1})
        return n

    def close(self, worker):
        self.index.close()
        if self.payload:
            self.payload.close()
        dump(self.out / "receipt.json", {
            "schema": "aleph.ai-research-corpus.worker.v1",
            "worker": worker, "counts": dict(self.counts), "sources": self.sources,
            "plan_sha256": file_digest(PLAN_PATH), "index_sha256": file_digest(self.out / "rows.jsonl.gz"),
            "tokenizer_sha256": PLAN["tokenizer_sha256"], "admitted_positions": 0,
            "training_ready": False,
        })


def pins(out):
    from huggingface_hub import HfApi

    spec = PLAN["paper_source"]
    info = HfApi().dataset_info(spec["repo"], files_metadata=True, token=False)
    need(bool(HEX40.fullmatch(info.sha)), "missing immutable dataset revision")
    members = {}
    for s in info.siblings:
        if s.rfilename in spec["members"]:
            lfs = s.lfs
            need(lfs is not None, "missing LFS identity")
            h = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
            need(bool(HEX64.fullmatch(h)) and 0 < s.size < 1_200_000_000, "invalid member pin")
            members[s.rfilename] = {"sha256": h, "bytes": s.size}
    need(set(members) == set(spec["members"]), "paper member list changed")
    dump(out, {"repo": spec["repo"], "revision": info.sha, "members": members})


def papers(number, pinfile, sink):
    from huggingface_hub import hf_hub_download

    p = json.loads(pinfile.read_text())
    spec = PLAN["paper_source"]
    need(p["repo"] == spec["repo"] and bool(HEX40.fullmatch(p["revision"])), "invalid pin")
    name = spec["members"][number]
    pin = p["members"][name]
    path = Path(hf_hub_download(p["repo"], name, repo_type="dataset", revision=p["revision"], token=False))
    need(path.stat().st_size == pin["bytes"] and file_digest(path) == pin["sha256"], "member digest mismatch")
    sink.sources.append({"repo": p["repo"], "revision": p["revision"], "member": name, **pin})
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ordinal, line in enumerate(f):
            sink.counts["source_rows"] += 1
            if sink.counts["positions"] >= sink.cap - 96:
                break
            row = json.loads(line)
            meta = row.get("metadata")
            if isinstance(meta, str):
                meta = json.loads(meta)
            meta = meta if isinstance(meta, dict) else {}
            ident = str(row.get("id", ""))
            aid = ARXIV.fullmatch(ident)
            text = row.get("text")
            license_id = paper_license(meta.get("license"))
            if not aid or not license_id or not meta.get("authors"):
                sink.counts["identity_or_license_hold"] += 1
                continue
            if not isinstance(text, str) or len(TOPIC.findall(text[:18000])) < 2:
                sink.counts["topic_hold"] += 1
                continue
            root = "arxiv-fulltext:" + aid.group(1).lower()
            sink.add(text, {
                "root": root, "kind": "paper", "lane": "research_taste",
                "arxiv_id": aid.group(1).lower(), "upstream_id": ident,
                "source_url": "https://arxiv.org/abs/" + ident,
                "authors": meta["authors"], "license": license_id,
                "license_evidence": meta["license"], "source": p["repo"],
                "revision": p["revision"], "member": name, "member_sha256": pin["sha256"],
                "row": ordinal, "projection": "common_pile_filtered_text",
                "abstract_overlap_review_required": True,
            })


def repo_entries(number):
    # Earlier registry names may be revisited for prose. Exact prior roots/blobs are
    # eliminated by the global reducer; these are not credited as new repositories.
    entries = list(PLAN["repositories"])
    for filename in ("code-repos-20261129.json", "expansion-seeds-20261130.json"):
        doc = json.loads((HERE / filename).read_text())
        entries.extend({"repo": x["repo"], "group": "earlier_registry"} for x in doc["repositories"])
    unique = {}
    for entry in entries:
        unique.setdefault(entry["repo"].casefold(), entry)
    return [
        v for k, v in unique.items()
        if int(digest(k.encode())[:8], 16) % PLAN["repo_workers"] == number
    ]


def repo_docs(number, sink):
    for source in repo_entries(number):
        if sink.counts["positions"] >= sink.cap - 96:
            break
        name = source["repo"]
        report = {"repo": name, "group": source["group"]}
        sink.sources.append(report)
        try:
            need(bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name)), "invalid repo")
            proc = subprocess.run(
                ["git", "-c", "credential.helper=", "ls-remote", "--exit-code",
                 "https://github.com/" + name + ".git", "HEAD"],
                check=True, capture_output=True, text=True, timeout=35,
                env={**__import__("os").environ, "GIT_TERMINAL_PROMPT": "0"},
            )
            revision = proc.stdout.split()[0]
            need(bool(HEX40.fullmatch(revision)), "invalid Git revision")
            report["commit"] = revision
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "repo.tgz"
                url = f"https://codeload.github.com/{name}/tar.gz/{revision}"
                fetch(url, 96_000_000, {"codeload.github.com"}, path)
                report["archive_sha256"] = file_digest(path)
                # Never extract to filesystem; read only bounded regular members.
                with tarfile.open(path, "r:gz") as tar:
                    members = {}
                    total = 0
                    for m in tar:
                        total += m.size
                        need(total <= 500_000_000 and len(members) < 150_000, "inflated archive limit")
                        parts = PurePosixPath(m.name).parts
                        if m.isfile() and len(parts) >= 2 and ".." not in parts:
                            members["/".join(parts[1:])] = m
                    notices = [k for k in members if "/" not in k and LICENSE.fullmatch(k)]
                    need(len(notices) == 1, "ambiguous root license")
                    lp = notices[0]
                    need(0 < members[lp].size < 100_000, "license size")
                    notice = tar.extractfile(members[lp]).read()
                    license_id = root_license(notice.decode("utf-8"))
                    need(license_id in PERMISSIVE, "nonpermissive or unknown root license")
                    nested = [
                        k.rsplit("/", 1)[0] + "/" for k in members
                        if "/" in k and LICENSE.fullmatch(k.split("/")[-1])
                    ]
                    options = [
                        k for k, m in members.items()
                        if 256 <= m.size <= MAX_DOC and PurePosixPath(k).suffix.lower() in DOC
                        and not HOLD.search(k) and not any(k.startswith(n) for n in nested)
                    ]
                    # Tar random access in compressed archives is expensive; use archive order.
                    options.sort(key=lambda k: members[k].offset)
                    total_positions = 0
                    for k in options[:3000]:
                        if total_positions >= PLAN["per_repo_positions"] - 96:
                            break
                        raw = tar.extractfile(members[k]).read()
                        try:
                            text = raw.decode("utf-8")
                        except UnicodeDecodeError:
                            sink.counts["decode_hold"] += 1
                            continue
                        spdx = SPDX.search(text)
                        if (spdx and spdx.group(1).strip() != license_id) or GENERATED.search(text):
                            sink.counts["embedded_notice_or_generated_hold"] += 1
                            continue
                        # Root software license is evidence only, not a grant for every embedded quotation.
                        if not TOPIC.search(text) and source["group"] not in {"gyms", "learning"}:
                            sink.counts["topic_hold"] += 1
                            continue
                        total_positions += sink.add(doc_text(text), {
                            "root": "git:" + name.casefold() + ":" + k, "kind": "repo_doc",
                            "lane": "research_taste", "repo": name, "commit": revision, "path": k,
                            "source_url": f"https://github.com/{name}/blob/{revision}/{k}",
                            "source_sha256": digest(raw),
                            "git_blob_sha1": hashlib.sha1(
                                f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False
                            ).hexdigest(),
                            "license": license_id, "license_notice_path": lp,
                            "license_notice_sha256": digest(notice), "projection": "strip_fenced_code_v1",
                            "group": source["group"],
                        }, cap=PLAN["per_repo_positions"] - total_positions)
                    report.update({
                        "status": "candidate_only", "positions": total_positions,
                        "eligible_paths": len(options),
                    })
        except (ValueError, OSError, KeyError, IndexError, UnicodeError,
                subprocess.SubprocessError, tarfile.TarError) as exc:
            report.update({"status": "source_hold", "error": type(exc).__name__, "reason": str(exc)[:160]})
        print(json.dumps(report), flush=True)


def solmaz_documents(raw):
    for ordinal, segment in enumerate(re.split(r"(?m)^==========\s*$", raw.decode("utf-8"))):
        match = re.match(r"\s*---\s*\n(.*?)\n---\s*\n(.*)", segment, re.S)
        if not match:
            continue
        header, body = match.groups()
        canon = re.search(r"(?m)^canonical:\s*(https://solmaz\.io/[^\s]+)", header)
        license_line = re.search(r"(?m)^license:\s*(.+)$", header)
        if not canon or not license_line or "creativecommons.org/licenses/by/4.0/" not in license_line.group(1):
            continue
        url = canon.group(1)
        if "/x/" in url or re.search(
            r"(?im)^.*(?:AI-assisted|written with Claude|written by ChatGPT|generated by AI)", body[:1800]
        ):
            continue
        text = doc_text(re.sub(r"(?m)^>.*$", "", body))
        if len(TOPIC.findall(text[:16000])) < 2:
            continue
        yield ordinal, url, text, digest(segment.encode())


def solmaz_bulk(source, sink, report):
    host = "solmaz.io"
    policy = fetch(source["license_url"], 4_000_000, {host})
    need(b"Creative Commons Attribution 4.0" in policy, "license policy absent")
    archive = fetch(source["url"], 24_000_000, {host})
    report.update({"status": "candidate_only", "archive_sha256": digest(archive),
                   "license_evidence_sha256": digest(policy)})
    for ordinal, url, text, raw_sha in solmaz_documents(archive):
        sink.add(text, {
            "root": "web:" + url.rstrip("/"), "kind": "site", "lane": "research_taste",
            "source_url": url, "authors": source["author"], "license": source["license"],
            "license_evidence_url": source["license_url"], "license_evidence_sha256": digest(policy),
            "source_sha256": raw_sha, "archive_url": source["url"],
            "archive_sha256": digest(archive), "row": ordinal, "projection": "solmaz_markdown_v1",
        })


def site_docs(sink):
    from bs4 import BeautifulSoup

    for source in PLAN["sites"]:
        report = {"url": source["url"], "status": "discovery_only"}
        sink.sources.append(report)
        kind = source["kind"]
        if kind == "discovery_only":
            continue
        host = urllib.parse.urlparse(source["url"]).hostname
        try:
            if kind == "solmaz_bulk":
                solmaz_bulk(source, sink, report)
                continue
            policy = fetch(source["license_url"], 4_000_000, {host})
            policy_text = BeautifulSoup(policy, "html.parser").get_text(" ", strip=True)
            if kind == "distill_archive":
                need("Creative Commons Attribution license" in policy_text, "license policy absent")
                archive = fetch(source["url"], 4_000_000, {host})
                soup = BeautifulSoup(archive, "html.parser")
                urls = set()
                for a in soup.find_all("a", href=True):
                    u = urllib.parse.urljoin(source["url"], a["href"]).split("#")[0]
                    p = urllib.parse.urlparse(u)
                    if p.hostname == host and re.fullmatch(r"/20\d\d/[^/?#]+(?:/[^/?#]+)*/?", p.path):
                        urls.add(u.rstrip("/") + "/")
                pages = sorted(urls)[:source["max_pages"]]
            else:
                need("public domain (CC-0) license" in policy_text or "public domain (CC0) license" in policy_text,
                     "CC0 site grant absent")
                pages = source["pages"]
            report["license_evidence_sha256"] = digest(policy)
            report["discovered_pages"] = len(pages)
            report["status"] = "candidate_only"
            for url in pages:
                time.sleep(1)
                try:
                    raw = fetch(url, 5_000_000, {host})
                    soup = BeautifulSoup(raw, "html.parser")
                    article = soup.find("d-article") or soup.find("article") or soup.find("main")
                    if article is None:
                        sink.counts["article_hold"] += 1
                        continue
                    # Hold pages without explicit authorship metadata; remove quotes and scripts.
                    meta = soup.find("meta", attrs={"name": "author"})
                    byline = soup.find("d-byline")
                    author = meta.get("content", "") if meta else (
                        byline.get_text(" ", strip=True) if byline else ""
                    )
                    if not author or (kind == "gwern_curated" and "gwern" not in author.casefold()):
                        sink.counts["author_hold"] += 1
                        continue
                    for node in article.select(
                        "script, style, nav, footer, blockquote, pre, figure, d-bibliography, .footnotes"
                    ):
                        node.decompose()
                    text = article.get_text("\n", strip=True)
                    if not TOPIC.search(text):
                        sink.counts["topic_hold"] += 1
                        continue
                    sink.add(text, {
                        "root": "web:" + url.rstrip("/"), "kind": "site", "lane": "research_taste",
                        "source_url": url, "authors": author, "license": source["license"],
                        "license_evidence_url": source["license_url"], "license_evidence_sha256": digest(policy),
                        "source_sha256": digest(raw), "projection": "article_without_quotes_v1",
                    })
                except (ValueError, OSError, UnicodeError) as exc:
                    sink.counts["site_page_hold"] += 1
                    if isinstance(exc, urllib.error.HTTPError) and exc.code in {403, 429}:
                        report["provider_hold"] = exc.code
                        break
        except (ValueError, OSError) as exc:
            report.update({"status": "source_hold", "reason": str(exc)[:160]})
        print(json.dumps(report), flush=True)


def self_test():
    assert paper_license("Public Domain") == "CC0-1.0"
    assert paper_license("Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/") == "CC-BY-4.0"
    assert paper_license("https://creativecommons.org/licenses/by-sa/4.0/") is None
    assert paper_license("http://arxiv.org/licenses/nonexclusive-distrib/1.0/") is None
    assert ARXIV.fullmatch("2604.00965v1").group(1) == "2604.00965"
    assert HOLD.search("gym/eval/README.md") and not HOLD.search("gym/README.md")
    text = " ".join("a" + str(i) for i in range(1000))
    assert sketch(text) == sketch(text.upper()) and 10 < len(sketch(text)) <= 96
    print("PASS: licenses, path filtering, arXiv identity and shingle fixtures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--private-payload", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.pin:
        pins(args.pin)
        return
    need(args.worker and args.out, "worker and output required")
    worker = args.worker
    if worker.startswith("paper-"):
        sink = Sink(args.out, PLAN["paper_source"]["per_member_positions"], args.private_payload)
        papers(int(worker.split("-")[1]), args.pins, sink)
    elif worker.startswith("repo-"):
        sink = Sink(args.out, PLAN["repo_positions_per_worker"], args.private_payload)
        repo_docs(int(worker.split("-")[1]), sink)
    elif worker == "sites":
        sink = Sink(args.out, PLAN["sites_positions"], args.private_payload)
        site_docs(sink)
    else:
        raise ValueError("unknown worker")
    sink.close(worker)


if __name__ == "__main__":
    main()
