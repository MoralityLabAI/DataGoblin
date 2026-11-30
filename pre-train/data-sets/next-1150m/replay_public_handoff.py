"""Replay the six measured public-source manifests into local candidate parts.

Default is review-only staging outside the admission tree. A source review
receipt, bound to the exact selected manifest, is required to create train
candidate parts. No private corpus access, model training, or public upload.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_arxiv_reserve import SOURCE as ARXIV_SOURCE
from audit_arxiv_reserve import canonical_id
from audit_wholesale_sources import (
    coq_origin,
    digest,
    fetch,
    get_source,
    license_bucket,
    lines,
    metadata,
    sha,
    stack_evidence,
)
from collect_candidates import PartWriter
from harvest_public_code import (
    HEX40,
    PRIVATE_PATH,
    SECRET,
    Blobs,
    git,
    tokenizer,
    tree_entries,
)
from prune_indexed_sources import select_license

HERE = Path(__file__).resolve().parent
HANDOFF = json.loads((HERE / "public-source-handoff.json").read_text(encoding="utf-8"))
PACKAGES = {p["id"]: p for p in HANDOFF["packages"]}
EVAL_PATH = re.compile(
    r"(?i)(?:^|[/_.-])(?:mini[fF]2[fF]|proofnet|coqgym|coqhammer[-_]eval|"
    r"heldout|sealed|ground[-_]truth|reference[-_]answers|gold[-_]labels|"
    r"benchmark[-_]data|eval[-_]data|scoring[-_]keys)(?:$|[/_.-])"
)
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_manifest(root, package):
    path = root / package["artifact"] / package["manifest"]
    if digest(path) != package["manifest_sha256"]:
        raise ValueError("handoff manifest digest mismatch: " + package["artifact"])
    return path


def fetch_indexes(root, ids):
    root.mkdir(parents=True, exist_ok=True)
    for source in ids:
        package = PACKAGES[source]
        members = [package]
        if package.get("evidence"):
            members.append(package["evidence"])
        for member in members:
            target = root / member["artifact"]
            if not (target / member["manifest"]).is_file():
                target.mkdir(exist_ok=True)
                subprocess.run([
                    "gh", "run", "download", str(member["run"]), "--repo", HANDOFF["github_repository"],
                    "--name", member["artifact"], "--dir", str(target),
                ], check=True)
            checked_manifest(root, member)
        print(json.dumps({"source": source, "status": "manifest_verified"}), flush=True)


def row_stream(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def row_iter(path):
    with row_stream(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def approval_for(path, source, package):
    if path is None:
        return None, None
    approved = read_json(path)
    if (approved.get("schema") != "aleph.public-source.review.v1"
            or approved.get("source") != source
            or approved.get("manifest_sha256") != package["manifest_sha256"]
            or approved.get("rights_status") != "cleared" or approved.get("custody") != "train"
            or not approved.get("reviewer") or not approved.get("review_date")
            or not approved.get("approved_rights")):
        raise ValueError("source review receipt does not bind this manifest")
    if (package.get("evidence")
            and approved.get("evidence_sha256") != package["evidence"]["manifest_sha256"]):
        raise ValueError("Coq review receipt must bind historical rights evidence")
    return approved, digest(path)


def cleared(approval, row):
    if approval is None:
        return False
    if row["rights"].casefold() not in {s.casefold() for s in approval["approved_rights"]}:
        return False
    if row.get("method_review") and approval.get("allow_method_review") is not True:
        return False
    if row.get("git_source"):
        approved_repos = {s.casefold() for s in approval.get("approved_git_repositories", [])}
        approved_hashes = set(approval.get("approved_source_sha256s", []))
        return (row["source_repo"].casefold() in approved_repos
                or row["source_sha256"] in approved_hashes)
    return True


def source_row(package, root, family, source_repo, source_uri, revision, path, text, rights, **extra):
    return {
        "doc_id": root, "root": root, "canonical_root": root, "family": family,
        "lane": package["lane"], "parent_lane": extra.pop("parent_lane"),
        "objective": "next_token", "view": "document", "verification": "none", "text": text,
        "source_repo": source_repo, "source_uri": source_uri,
        "source_revision": revision, "source_path": path, "source_sha256": sha(text), "rights": rights,
        **extra,
    }


def wholesale_rows(source_id, package, indexes):
    spec = get_source(source_id)
    path = checked_manifest(indexes, package)
    evidence = {}
    if source_id == "coq":
        evidence_path = checked_manifest(indexes, package["evidence"])
        evidence = {
            (row["file"], row["row"]): row for row in row_iter(evidence_path)
            if row["decision"] == "permissive_notice_candidate"
            and row["evidence_type"] == "historical_commit"
        }
    selected = defaultdict(dict)
    for rec in row_iter(path):
        key = (rec["file"], rec["row"])
        if source_id == "coq":
            if key in evidence:
                selected[key[0]][key[1]] = rec
        elif rec["decision"] == "metadata_candidate":
            selected[key[0]][key[1]] = rec
    for member in spec["files"]:
        rows = selected[member["path"]]
        if not rows:
            continue
        with lines(fetch(spec, member), spec["format"]) as stream:
            for ordinal, line in enumerate(stream):
                rec = rows.pop(ordinal, None)
                if rec is None:
                    continue
                original = json.loads(line)
                text = original["text"]
                if sha(text) != rec["text_sha256"]:
                    raise ValueError("upstream text mismatch")
                meta = metadata(original)
                source_path = f"{member['path']}#row={ordinal}"
                uri = f"https://huggingface.co/datasets/{spec['repo']}"
                origin_repo = spec["repo"]
                origin_rev = spec["revision"]
                family = source_id
                root = f"{source_id}:{rec['text_sha256']}"
                extra = {"parent_lane": spec["parent_lane"], "upstream_pointer": source_path}
                if source_id == "coq":
                    ev = evidence[(member["path"], ordinal)]
                    origin = coq_origin(meta, text)
                    if (not origin or ev["text_sha256"] != rec["text_sha256"]
                            or origin["computed_blob_sha1"] != ev["computed_blob_sha1"]
                            or origin["repo"] != ev["repo"] or origin["path"] != ev["path"]
                            or origin["source_sha1"] != ev["evidence_commit"]):
                        raise ValueError("Coq historical identity mismatch")
                    origin_repo, origin_rev, source_path = ev["repo"], ev["evidence_commit"], ev["path"]
                    uri = f"https://github.com/{origin_repo}/blob/{origin_rev}/{source_path}"
                    family = origin_repo.casefold()
                    root = f"git:{family}:{source_path}"
                    rights = ev["license_label"]
                    extra.update({"git_source": True, "license_evidence": ev["license_sha256"]})
                else:
                    rights = license_bucket(original, meta)
                    if rights != rec["rights_bucket"]:
                        raise ValueError("upstream license metadata mismatch")
                    if source_id == "haskell":
                        stack = stack_evidence(meta)
                        if not stack or stack != rec["stack_license_evidence"]:
                            raise ValueError("Stack origin evidence mismatch")
                        chosen = stack[0]
                        origin_repo, origin_rev, source_path = (
                            chosen["repo"], chosen["revision"], chosen["path"]
                        )
                        uri = f"https://github.com/{origin_repo}/blob/{origin_rev}/{source_path}"
                        family = origin_repo.casefold()
                        root = f"git:{family}:{source_path}"
                        extra.update({"git_source": True, "stack_license_evidence": stack})
                    else:
                        # Preserve upstream attribution; chapter URL and book family
                        # remain available locally without publishing them in Git.
                        chapter = meta.get("url")
                        book = meta.get("book_url")
                        if isinstance(chapter, str) and chapter.startswith(("https://", "http://")):
                            root = "pressbooks:" + chapter
                        if isinstance(book, str) and book.startswith(("https://", "http://")):
                            family = "pressbooks:" + book
                        extra["attribution"] = {
                            k: meta[k] for k in ("author", "title", "book_url", "url", "license", "provenance")
                            if k in meta
                        }
                yield source_row(
                    package, root, family, origin_repo, uri, origin_rev, source_path, text, rights, **extra
                ), rec["positions"]
        if rows:
            raise ValueError("selected source row missing from upstream object")


def arxiv_rows(package, indexes):
    path = checked_manifest(indexes, package)
    with row_stream(path) as idx:
        rec = json.loads(next(idx))
        for i, member in enumerate(ARXIV_SOURCE["files"]):
            if rec is None:
                break
            if rec["member_no"] != i:
                continue
            with lines(fetch(ARXIV_SOURCE, member), ARXIV_SOURCE["format"]) as stream:
                for ordinal, line in enumerate(stream):
                    if rec is None or rec["member_no"] != i:
                        break
                    if ordinal != rec["row"]:
                        continue
                    row = json.loads(line)
                    text = row["text"]
                    aid = canonical_id(row)
                    if sha(text) != rec["text_sha256"] or aid != rec["arxiv_id"]:
                        raise ValueError("arXiv source pointer mismatch")
                    root = "arxiv:" + aid
                    yield source_row(
                        package, root, "arxiv-abstract", ARXIV_SOURCE["repo"],
                        "https://arxiv.org/abs/" + aid, ARXIV_SOURCE["revision"],
                        f"{member['path']}#row={ordinal}", text, "CC0-1.0",
                        parent_lane=ARXIV_SOURCE["parent_lane"],
                    ), rec["positions"]
                    line = next(idx, None)
                    rec = json.loads(line) if line is not None else None
        if rec is not None:
            raise ValueError("arXiv index was not fully consumed")


def code_rows(source_id, package, indexes):
    path = checked_manifest(indexes, package)
    grouped = defaultdict(list)
    for row in row_iter(path):
        if source_id == "original_code":
            name = row["source_repo"]
            rev = row["source_revision"]
        else:
            name = row["repo"]
            rev = row["commit"]
        if not REPO.fullmatch(name) or not HEX40.fullmatch(rev):
            raise ValueError("invalid code source identity")
        grouped[(name, rev)].append(row)
    for (name, rev), rows in sorted(grouped.items()):
        with tempfile.TemporaryDirectory(prefix="aleph-replay-git-") as td:
            repo = Path(td)
            git(repo, "init", "--bare")
            git(repo, "fetch", "--no-tags", "--depth=1", "https://github.com/" + name + ".git", rev, timeout=300)
            if git(repo, "rev-parse", "FETCH_HEAD").decode().strip() != rev:
                raise ValueError("code source commit mismatch")
            actual_tree = git(repo, "rev-parse", "FETCH_HEAD^{tree}").decode().strip()
            entries = {
                p: (oid, size) for p, oid, size in tree_entries(git(repo, "ls-tree", "-r", "-l", "-z", rev))
            }
            blobs = Blobs(repo)
            try:
                for rec in sorted(rows, key=lambda row: row.get("source_path") or row["path"]):
                    source_path = rec.get("source_path") or rec["path"]
                    if rec.get("tree_sha") and rec["tree_sha"] != actual_tree:
                        raise ValueError("code source tree mismatch")
                    oid, size = entries[source_path]
                    if oid != rec["git_blob_sha1"]:
                        raise ValueError("code blob mismatch")
                    text = blobs.read(oid, size).decode("utf-8")
                    if sha(text) != rec["source_sha256"]:
                        raise ValueError("code source text mismatch")
                    rights = rec.get("rights") or rec["license_spdx"]
                    notice = select_license(blobs, entries, rights)
                    if notice is None or hashlib.sha256(notice[1]).hexdigest() != rec["license_notice_sha256"]:
                        raise ValueError("code source license notice mismatch")
                    root = f"git:{name.casefold()}:{source_path}"
                    yield source_row(
                        package, root, name.casefold(), name, f"https://github.com/{name}/blob/{rev}/{source_path}",
                        rev, source_path, text, rights, parent_lane="code_tests", git_source=True,
                        license_evidence=rec["license_notice_sha256"],
                        method_review=rec.get("selection") == "method_review",
                    ), rec["frozen_tokenizer_positions"]
            finally:
                blobs.close()


def replay(source, indexes, work, approval_path, max_positions, max_documents, verify_tokens):
    package = PACKAGES[source]
    approved, review_sha = approval_for(approval_path, source, package)
    mode = "train_candidate" if approved else "review_candidate"
    slug = f"{source}-{review_sha[:12] if review_sha else 'review'}"
    # Distinct capped smoke batches must not masquerade as a complete source replay.
    if max_positions is not None or max_documents is not None:
        slug += f"-p{max_positions or 'all'}-d{max_documents or 'all'}"
    base = work / ("candidates" if approved else "review_candidates") / package["lane"] / slug
    if base.exists() and (base / "COMPLETE.json").exists():
        raise FileExistsError("completed staging batch already exists")
    writer = PartWriter(base)
    tok = tokenizer() if verify_tokens else None
    counts = Counter()
    if source == "arxiv":
        stream = arxiv_rows(package, indexes)
    elif source in {"original_code", "expansion_code"}:
        stream = code_rows(source, package, indexes)
    else:
        stream = wholesale_rows(source, package, indexes)
    try:
        for row, n in stream:
            counts["scanned_positions"] += n
            counts["scanned_rows"] += 1
            if (EVAL_PATH.search(row["source_repo"]) or EVAL_PATH.search(row["source_path"])
                    or SECRET.search(row["text"]) or PRIVATE_PATH.search(row["text"]) or "\x00" in row["text"]):
                counts["screen_hold_positions"] += n
                continue
            if approved and not cleared(approved, row):
                counts["review_hold_positions"] += n
                continue
            if max_positions is not None and counts["positions"] + n > max_positions:
                counts["limit_hold_positions"] += n
                continue
            if tok is not None and len(tok.encode(row["text"], add_special_tokens=False).ids) != n:
                raise ValueError("frozen token count mismatch")
            row["custody"] = "train" if approved else "candidate"
            row["rights_status"] = "cleared" if approved else "pending_review"
            row["review_receipt_sha256"] = review_sha
            row["frozen_tokenizer_positions"] = n
            writer.write(row)
            counts["positions"] += n
            counts["rows"] += 1
            if ((max_documents is not None and counts["rows"] >= max_documents)
                    or (max_positions is not None and counts["positions"] >= max_positions)):
                break
    finally:
        stream.close()
    writer.close()
    if not counts["rows"]:
        raise ValueError("no selected rows survived staging")
    rec = {
        "schema": "aleph.public-source.replay.v1", "source": source, "mode": mode,
        "manifest_sha256": package["manifest_sha256"], "review_receipt_sha256": review_sha,
        "counts": dict(counts), "token_counts_rechecked": verify_tokens,
        "max_positions": max_positions, "max_documents": max_documents, "admitted_positions": 0,
        "training_ready": False, "boundary": "Candidate parts only; full private custody dedup and packing pending.",
    }
    (base / "COMPLETE.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec), flush=True)


def self_test():
    assert EVAL_PATH.search("princeton-vl/CoqGym")
    assert EVAL_PATH.search("lukaszcz/coqhammer-eval")
    assert EVAL_PATH.search("src/heldout/examples.v")
    assert not EVAL_PATH.search("src/optimizer.py")
    assert not cleared(None, {"rights": "MIT"})
    assert cleared({"approved_rights": ["mit"]}, {"rights": "MIT"})
    assert not cleared({"approved_rights": ["mit"]}, {"rights": "MIT", "method_review": True})
    row = {"rights": "MIT", "git_source": True, "source_repo": "a/b", "source_sha256": "a" * 64}
    assert not cleared({"approved_rights": ["mit"]}, row)
    assert cleared({"approved_rights": ["mit"], "approved_git_repositories": ["A/B"]}, row)
    print("PASS: 9 handoff screening and approval checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch-indexes", "replay", "self-test"))
    parser.add_argument("--source", choices=PACKAGES, action="append")
    parser.add_argument("--indexes", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--max-positions", type=int)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--verify-tokens", action="store_true")
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.action == "fetch-indexes":
        fetch_indexes(args.indexes, args.source or list(PACKAGES))
    else:
        if not args.source or len(args.source) != 1 or not args.indexes or not args.work:
            parser.error("replay requires exactly one source, --indexes and --work")
        replay(args.source[0], args.indexes, args.work, args.approval,
               args.max_positions, args.max_documents, args.verify_tokens)
