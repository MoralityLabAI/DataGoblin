"""Audit whole pinned public train partitions using the frozen Aleph tokenizer.

The upstream objects are the payload store. The audit retains row pointers,
content hashes, counts and rights buckets without publishing source text.
The optional materializer writes candidate parts on an authenticated local
corpus host after explicit source-level rights review; final custody checks
and training admission remain the responsibility of intake.py.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from collect_candidates import PartWriter
from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "wholesale-source-pins.json").read_text(encoding="utf-8"))
PERMISSIVE = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "zlib",
    "0bsd", "unlicense", "cc0-1.0", "psf-2.0",
}
OPEN_CC = re.compile(r"^cc[- ]by(?:[- ]sa)?[- ](?:[1-4]\.0|2\.1|2\.5)$", re.I)
CC_URL = re.compile(r"^https?://creativecommons\.org/licenses/(by|by-sa)/([1-4]\.0|2\.1|2\.5)/?$", re.I)
COMMON_PILE_CC = re.compile(
    r"^creative commons - attribution( share-alike)? - "
    r"https?://creativecommons\.org/licenses/(by|by-sa)/([1-4]\.0|2\.1|2\.5)/?$",
    re.I,
)
STACK_PREFIXES = ("max_stars_repo", "max_issues_repo", "max_forks_repo")
REPO_NAME = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
GIT_SHA = re.compile(r"^[a-fA-F0-9]{40}$")



def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_source(source_id):
    return next(s for s in PINS["sources"] if s["id"] == source_id)


def fetch(source, member):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(
        source["repo"], member["path"], repo_type="dataset", revision=source["revision"], token=False,
    ))
    if digest(path) != member["sha256"]:
        raise ValueError("compressed file hash differs from pinned upstream object")
    return path


@contextmanager
def lines(path, fmt):
    if fmt == "jsonl_gzip":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield f
    elif fmt == "jsonl_zstd":
        import zstandard

        with (path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader,
              io.TextIOWrapper(reader, encoding="utf-8") as f):
            yield f
    else:
        raise ValueError("unsupported format")


def metadata(row):
    obj = row.get("metadata", row.get("meta", {}))
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError:
            obj = {}
    return obj if isinstance(obj, dict) else {}


def license_values(value):
    if isinstance(value, str):
        return [value.strip()]
    if isinstance(value, list):
        return [x.strip() for x in value if isinstance(x, str)]
    if isinstance(value, dict):
        for key in ("spdx_id", "id", "name", "license", "url"):
            if isinstance(value.get(key), str):
                return [value[key].strip()]
    return []


def normalize_license(val):
    low = val.lower().strip().replace("_", "-")
    if m := COMMON_PILE_CC.fullmatch(low):
        if bool(m.group(1)) != (m.group(2) == "by-sa"):
            return None
        return "cc-" + m.group(2) + "-" + m.group(3)
    if m := CC_URL.fullmatch(low):
        return "cc-" + m.group(1) + "-" + m.group(2)
    if OPEN_CC.fullmatch(low):
        return low.replace(" ", "-")
    if low in PERMISSIVE:
        return low
    if low in {"public domain", "public-domain", "pd",
               "https://creativecommons.org/publicdomain/mark/1.0/",
               "creative commons public domain mark - https://creativecommons.org/publicdomain/mark/1.0/"}:
        return "public-domain"
    if low in {"cc0", "cc0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/",
               "creative commons zero - public domain - https://creativecommons.org/publicdomain/zero/1.0/"}:
        return "cc0-1.0"
    return None


def unique_license(values):
    if not values:
        return "missing"
    labels = {normalize_license(v) for v in values}
    if len(labels) != 1 or None in labels:
        return "other_or_ambiguous"
    return next(iter(labels))


def safe_source_path(path):
    return (isinstance(path, str) and bool(path) and not path.startswith(("/", "\\")) and "\\" not in path
            and "\x00" not in path and all(p not in ("", ".", "..") for p in path.split("/")))


def stack_evidence(meta):
    """Only associate a license with its own repo/path/revision triple."""
    evidence = []
    for prefix in STACK_PREFIXES:
        repo = meta.get(prefix + "_name")
        path = meta.get(prefix + "_path")
        rev = meta.get(prefix + "_head_hexsha")
        values = license_values(meta.get(prefix + "_licenses"))
        if not isinstance(repo, str) or not REPO_NAME.fullmatch(repo):
            continue
        if not safe_source_path(path) or not isinstance(rev, str) or not GIT_SHA.fullmatch(rev):
            continue
        if values:
            evidence.append({"repo": repo, "path": path, "revision": rev, "license": unique_license(values)})
    return evidence


def license_bucket(row, meta):
    # Dataset license must never be substituted for the originating file's license.
    values = []
    for obj in (row, meta):
        for k, value in obj.items():
            if k.casefold() in {"license", "licenses", "license_spdx", "spdx_license"}:
                values.extend(license_values(value))
    if values:
        return unique_license(values)
    stack = stack_evidence(meta)
    labels = {e["license"] for e in stack}
    if len(labels) > 1 or "other_or_ambiguous" in labels or "missing" in labels:
        return "other_or_ambiguous"
    if labels:
        return next(iter(labels))
    return "missing"


def provenance(row, meta):
    repo = next((meta.get(k) for k in ("repo_name", "repository", "repo", "repo_id")
                 if isinstance(meta.get(k), str) and meta[k]), None)
    path = next((meta.get(k) for k in ("path", "file_path", "filename")
                 if isinstance(meta.get(k), str) and meta[k]), None)
    uri = next((obj.get(k) for obj in (row, meta) for k in ("url", "source_url", "uri")
                if isinstance(obj.get(k), str) and obj[k]), None)
    return bool((repo and path) or uri or stack_evidence(meta))


def coq_origin(meta, text):
    """Map upstream archive-local paths to a historical Git owner/repo/path.

    Upstream process_github.py writes author, repo (basename), SHA, save_path,
    and a path from the extracted <repo>-<commit> directory.
    Never interpret arbitrary archived paths as local filesystem paths.
    """
    repo, owner, path, rev = (meta.get(k) for k in ("repo", "author", "path", "sha"))
    if isinstance(repo, str) and "/" not in repo and isinstance(owner, str):
        name = owner + "/" + repo
    else:
        name = repo
    if (not isinstance(name, str) or not REPO_NAME.fullmatch(name)
            or not isinstance(rev, str) or not GIT_SHA.fullmatch(rev) or not isinstance(path, str)):
        return None
    basename = name.split("/")[-1]
    archive = basename + "-" + rev
    # The save_path is metadata, not a local path to open. Strip the prefix
    # only if the next component matches the exact Git archive directory.
    prefix = meta.get("save_path")
    if isinstance(prefix, str) and prefix:
        prefix = prefix.rstrip("/") + "/"
        if path.startswith(prefix):
            remainder = path[len(prefix):]
            if not remainder.startswith(archive + "/"):
                return None
            path = remainder[len(archive) + 1:]
        elif path.startswith(archive + "/"):
            path = path[len(archive) + 1:]
        else:
            return None
    elif path.startswith(archive + "/"):
        path = path[len(archive) + 1:]
    if not safe_source_path(path):
        return None
    raw = text.encode("utf-8")
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw, usedforsecurity=False).hexdigest()
    return {
        "repo": name, "path": path, "source_sha1": rev.lower(), "computed_blob_sha1": blob,
        "sha_matches_blob": rev.lower() == blob,
    }


def audit(source, out):
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    counts = Counter()
    buckets = Counter()
    keys = Counter()
    files = []
    coq_repos = Counter()
    coq_sha_kinds = Counter()
    db = sqlite3.connect(out / ".seen.sqlite")
    db.execute("CREATE TABLE seen(sha TEXT PRIMARY KEY)")
    try:
        with (out / "rows.jsonl").open("w", encoding="utf-8") as index:
            for member in source["files"]:
                path = fetch(source, member)
                local = Counter()
                batch = []
                chars = 0

                def flush(batch, local=local, member=member):
                    if not batch:
                        return
                    encs = tok.encode_batch([v[2] for v in batch], add_special_tokens=False)
                    for (number, row, text), enc in zip(batch, encs, strict=True):
                        n = len(enc.ids)
                        meta = metadata(row)
                        keys.update(meta.keys())
                        rights = license_bucket(row, meta)
                        prov = provenance(row, meta)
                        content_sha = sha(text)
                        unique = db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (content_sha,)).rowcount == 1
                        decision = "metadata_candidate"
                        if n < 32:
                            decision = "too_short"
                        elif not unique:
                            decision = "duplicate"
                        elif SECRET.search(text) or PRIVATE_PATH.search(text) or "\x00" in text:
                            decision = "sensitive_or_binary"
                        elif rights in {"missing", "other_or_ambiguous"}:
                            decision = "rights_hold"
                        elif not prov:
                            decision = "provenance_hold"
                        local["tokenized_rows"] += 1
                        local["gross_positions"] += n
                        local[decision + "_rows"] += 1
                        local[decision + "_positions"] += n
                        buckets[rights + "_rows"] += 1
                        buckets[rights + "_positions"] += n
                        rec = {
                            "source": source["id"], "file": member["path"], "row": number,
                            "text_sha256": content_sha, "positions": n, "rights_bucket": rights,
                            "provenance_present": prov, "decision": decision,
                            "training_ready": False,
                        }
                        if source["id"] == "coq":
                            origin = coq_origin(meta, text)
                            if origin:
                                rec["coq_origin"] = origin
                                coq_repos[origin["repo"]] += n
                                coq_sha_kinds["blob_match" if origin["sha_matches_blob"] else "other_sha"] += 1
                            else:
                                coq_sha_kinds["missing_or_unrecognized_origin"] += 1
                        if source["id"] == "haskell":
                            rec["stack_license_evidence"] = stack_evidence(meta)
                        index.write(json.dumps(rec, sort_keys=True) + "\n")
                    db.commit()

                with lines(path, source["format"]) as stream:
                    for number, line in enumerate(stream):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        text = row.get("text")
                        local["rows"] += 1
                        if not isinstance(text, str) or not text.strip():
                            local["empty_or_invalid_rows"] += 1
                            continue
                        if batch and chars + len(text) > 2_000_000:
                            flush(batch)
                            batch, chars = [], 0
                        batch.append((number, row, text))
                        chars += len(text)
                        if len(batch) >= 512:
                            flush(batch)
                            batch, chars = [], 0
                    flush(batch)
                counts.update(local)
                files.append({
                    "path": member["path"], "sha256": member["sha256"],
                    "compressed_bytes": path.stat().st_size, "counts": dict(local),
                })
                print(json.dumps({"source": source["id"], "file": member["path"], **local}), flush=True)
    finally:
        db.close()
        (out / ".seen.sqlite").unlink(missing_ok=True)
    receipt = {
        "schema": "aleph.wholesale.audit.v1", "source": source["id"], "repo": source["repo"],
        "revision": source["revision"], "counts": dict(counts), "rights_buckets": dict(buckets),
        "metadata_fields": dict(keys), "files": files, "row_index_sha256": digest(out / "rows.jsonl"),
        "coq_sha_kinds": dict(coq_sha_kinds), "coq_repo_count": len(coq_repos),
        "coq_top_repos": dict(coq_repos.most_common(20)),
        "tokenizer_sha256": PINS["tokenizer_sha256"], "pins_sha256": digest(HERE / "wholesale-source-pins.json"),
        "training_ready": False, "admitted_positions": 0,
        "boundary": "Whole train partition scanned. Metadata candidates still need source approval and custody dedup.",
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


def materialize(source, audited, approval, work):
    receipt = json.loads((audited / "receipt.json").read_text())
    if (receipt["source"] != source["id"] or receipt["revision"] != source["revision"]
            or receipt["pins_sha256"] != digest(HERE / "wholesale-source-pins.json")
            or receipt["row_index_sha256"] != digest(audited / "rows.jsonl")):
        raise ValueError("audit receipt mismatch")
    approved = json.loads(approval.read_text())
    if (approved.get("schema") != "aleph.wholesale.source-approval.v1"
            or approved.get("source") != source["id"] or approved.get("revision") != source["revision"]
            or approved.get("audit_sha256") != digest(audited / "receipt.json")
            or approved.get("rights_status") != "cleared" or approved.get("custody") != "train"
            or not approved.get("reviewer") or not approved.get("review_date")):
        raise ValueError("explicit source review receipt required")
    allowed = set(approved.get("approved_rights_buckets", []))
    if not allowed or allowed.intersection({"missing", "other_or_ambiguous"}):
        raise ValueError("no unlicensed or ambiguous rights bucket may be cleared in bulk")
    if receipt["tokenizer_sha256"] != PINS["tokenizer_sha256"]:
        raise ValueError("tokenizer mismatch")
    writer = PartWriter(work / "candidates" / source["lane"] / source["id"])
    with (audited / "rows.jsonl").open(encoding="utf-8") as f:
        selected = {}
        for line in f:
            rec = json.loads(line)
            if rec["decision"] == "metadata_candidate" and rec["rights_bucket"] in allowed:
                selected[(rec["file"], rec["row"])] = rec
    approval_sha = digest(approval)
    for member in source["files"]:
        path = fetch(source, member)
        with lines(path, source["format"]) as stream:
            for i, line in enumerate(stream):
                rec = selected.get((member["path"], i))
                if rec is None:
                    continue
                row = json.loads(line)
                text = row["text"]
                meta = metadata(row)
                if sha(text) != rec["text_sha256"] or license_bucket(row, meta) != rec["rights_bucket"]:
                    raise ValueError("row identity or rights mismatch")
                # The pinned upstream row remains the authoritative attribution record.
                # Exact document text is preserved; no synthetic proof verification claim.
                root = f"wholesale:{source['id']}:{rec['text_sha256']}"
                writer.write({
                    "doc_id": root, "root": root, "canonical_root": root, "family": source["id"],
                    "lane": source["lane"], "parent_lane": source["parent_lane"], "objective": "next_token",
                    "view": "document", "verification": "none", "text": text,
                    "source_repo": source["repo"], "source_uri": f"https://huggingface.co/datasets/{source['repo']}",
                    "source_revision": source["revision"], "source_path": f"{member['path']}#row={i}",
                    "source_sha256": rec["text_sha256"], "rights": rec["rights_bucket"],
                    "rights_status": "cleared", "review_receipt_sha256": approval_sha, "custody": "train",
                })
    writer.close()
    print(json.dumps({"source": source["id"], "candidate_rows": writer.total, "admitted_positions": 0}))


def self_test():
    assert license_bucket({}, {"license": "MIT"}) == "mit"
    assert license_bucket({}, {"license": "GPL-3.0"}) == "other_or_ambiguous"
    assert license_bucket({}, {"license": "https://creativecommons.org/licenses/by-sa/4.0/"}) == "cc-by-sa-4.0"
    assert license_bucket({}, {}) == "missing"
    assert license_bucket({}, {"licenses": ["MIT", "Apache-2.0"]}) == "other_or_ambiguous"
    assert provenance({}, {"repo_name": "example/repo", "path": "proof.v"})
    assert not provenance({}, {"license": "MIT"})
    assert normalize_license(
        "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"
    ) == "cc-by-4.0"
    assert normalize_license(
        "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/"
    ) == "cc-by-sa-3.0"
    assert normalize_license("Creative Commons - Attribution Non-Commercial") is None
    assert normalize_license("Creative Commons - Attribution - https://creativecommons.org/licenses/by-sa/4.0/") is None
    stack = {
        "max_stars_repo_name": "example/repo", "max_stars_repo_path": "src/A.hs",
        "max_stars_repo_head_hexsha": "a" * 40, "max_stars_repo_licenses": ["MIT"],
    }
    assert license_bucket({}, stack) == "mit" and provenance({}, stack)
    stack["max_stars_repo_head_hexsha"] = ""
    assert license_bucket({}, stack) == "missing"
    assert coq_origin({"repo": "example/repo", "path": "A.v", "sha": "a" * 40}, "Proof.") is not None
    rev = "a" * 40
    origin = coq_origin({
        "author": "example", "repo": "CoqLib", "sha": rev,
        "save_path": "./data/coq/example-CoqLib",
        "path": f"./data/coq/example-CoqLib/CoqLib-{rev}/theories/A.v",
    }, "Proof.")
    assert origin and origin["repo"] == "example/CoqLib" and origin["path"] == "theories/A.v"
    assert coq_origin({
        "author": "example", "repo": "CoqLib", "sha": rev,
        "save_path": "archive", "path": f"archive/CoqLib-{rev}/../A.v",
    }, "Proof.") is None
    print("PASS: 16 bulk corpus policy checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "materialize", "self-test"))
    parser.add_argument("--source", choices=("pressbooks", "coq", "haskell"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audited", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.action == "audit":
        audit(get_source(args.source), args.out)
    else:
        materialize(get_source(args.source), args.audited, args.approval, args.work)
