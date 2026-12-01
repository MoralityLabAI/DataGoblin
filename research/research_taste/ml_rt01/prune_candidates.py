#!/usr/bin/env python3
"""ML-RT-01: read pinned public Git objects; emit review metadata, never corpus text."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_BYTES = 1_000_000
SHA = re.compile(r"^[0-9a-f]{40}$")
BLOCK_DIR = re.compile(
    r"(^|/)(raw|upstream|vendor|third_party|third-party|node_modules|checkpoints?|secrets?|"
    r"credentials?|transcripts?|logs?|exports?|test_data|test-data|heldout|holdout|sealed|"
    r"answers?|fixtures?|prompts?|training_data|datasets?)(/|$)",
    re.I,
)
BLOCK_NAME = re.compile(
    r"(secret|credential|api[-_]?key|test[-_]?cases|answer[-_]?key|hidden[-_]?seed)|(^|/)(AGENTS|"
    r"CLAUDE|GEMINI)\.md$",
    re.I,
)
SENSITIVE = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:sk-|ghp_|github_pat_|"
    r"xox[baprs]-)[A-Za-z0-9_-]{16,}|(?:api[_-]?key|access[_-]?token|password|"
    r"secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]",
    re.I,
)
SIGNALS = (
    "negative result", "claim boundary", "preregister", "ablation", "limitation", "matched control",
    "next experiment", "falsifier", "independent verifier", "noninferiority", "compute budget",
    "retrospective", "counterfactual",
)

def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def git(folder, *args):
    result = subprocess.run(["git", "-C", str(folder), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, check=True, timeout=30)
    return result.stdout

def canonical_origin(remote):
    remote = remote.strip().removesuffix(".git").rstrip("/")
    for prefix in ("https://github.com/", "git@github.com:", "ssh://git@github.com/"):
        if remote.startswith(prefix):
            return remote[len(prefix):].lower()
    return ""

def admissible_path(path):
    return (bool(path) and not path.startswith(("/", "-")) and "\\" not in path
            and not any(c in path for c in "\r\n\0:")
            and all(p not in ("", ".", "..") for p in path.split("/"))
            and Path(path).suffix.lower() in {".md", ".rst", ".tex", ".txt"}
            and not BLOCK_DIR.search(path) and not BLOCK_NAME.search(path))

def normalize(text):
    return " ".join(text.casefold().split())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def inspect(row, folder, expected_repo, seen):
    result = {k: row[k] for k in ("repository", "source_commit", "path")}
    result.update(training_admission=False, license_status="review_required")
    commit, path = row["source_commit"], row["path"]
    if not SHA.fullmatch(commit) or not admissible_path(path):
        return dict(result, status="excluded_path_or_ref")
    if row.get("status") == "upstream_provenance_review_only":
        return dict(result, status="upstream_provenance_review_only")
    try:
        remote = git(folder, "config", "--get", "remote.origin.url").decode("utf-8")
        if canonical_origin(remote) != expected_repo.lower():
            return dict(result, status="origin_mismatch")
        obj = commit + ":" + path
        if git(folder, "cat-file", "-t", obj).strip() != b"blob":
            return dict(result, status="not_blob")
        blob_sha = git(folder, "rev-parse", obj).decode().strip()
        if row.get("blob_sha") and row["blob_sha"] != blob_sha:
            return dict(result, status="pinned_blob_mismatch")
        if int(git(folder, "cat-file", "-s", obj)) > MAX_BYTES:
            return dict(result, status="size_quarantine")
        raw = git(folder, "cat-file", "blob", obj)
        if len(raw) > MAX_BYTES or b"\0" in raw:
            return dict(result, status="binary_or_size_quarantine")
        text = raw.decode("utf-8", errors="strict")
        if text.startswith("version https://git-lfs.github.com/spec/"):
            return dict(result, status="lfs_pointer_quarantine")
        if SENSITIVE.search(text):
            return dict(result, status="sensitive_pattern_quarantine")
    except (OSError, ValueError, subprocess.SubprocessError):
        return dict(result, status="missing_clone_ref_or_unreadable")
    fingerprint = digest(normalize(text).encode("utf-8"))
    result.update(blob_sha=blob_sha,
                  raw_sha256=digest(raw), normalized_sha256=fingerprint,
                  characters=len(text), bytes=len(raw),
                  matched_signals=[s for s in SIGNALS if s in text.casefold()])
    if fingerprint in seen:
        return dict(result, status="normalized_exact_duplicate", duplicate_of=seen[fingerprint])
    seen[fingerprint] = expected_repo + "/" + path
    return dict(result, status="metadata_screened_review_required")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="Directory containing existing repo clones")
    ap.add_argument("--out", required=True, type=Path, help="Metadata JSONL output; must not already exist")
    ap.add_argument("--seed-hashes", type=Path, help="Optional JSONL with normalized_sha256 from earlier corpus passes")
    args = ap.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    allowed = {r["repository"]: r for r in manifest["inventory"]}
    seen = {}
    if args.seed_hashes:
        for item in rows(args.seed_hashes):
            h = item.get("normalized_sha256")
            if h:
                seen[h] = "prior_corpus"
    counts = {}
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for shard in manifest["candidate_queues"]:
            for row in rows(HERE / shard):
                repo = row["repository"]
                if repo not in allowed:
                    result = {"status": "nonpublic_or_unlisted_excluded", "training_admission": False}
                elif allowed[repo].get("source_disposition") == "exclude_ai_ml_dataset_restriction":
                    result = {"repository": repo, "status": "license_restriction_excluded", "training_admission": False}
                elif allowed[repo].get("source_disposition") == "upstream_provenance_review_only":
                    result = {
                        "repository": repo, "status": "upstream_provenance_review_only", "training_admission": False,
                    }
                else:
                    result = inspect(row, args.root / repo.split("/")[-1], repo, seen)
                status = result["status"]
                counts[status] = counts.get(status, 0) + 1
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(counts, sort_keys=True))

if __name__ == "__main__":
    main()
