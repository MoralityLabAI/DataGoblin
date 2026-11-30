"""Pinned native research and AFP source-only census, with immutable provenance.

No upstream code is executed, and no upstream text is exported. AFP entries
are not recompiled here; their source and entry-license evidence are indexed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from audit_metta_native import blocked, eligible, report_score
from harvest_public_code import GENERATED, PRIVATE_PATH, SECRET, SPDX, Blobs, git, sha, tokenizer, tree_entries
from prune_indexed_sources import normalize, repetitive

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "afp-native-sweep-plan.json").read_text())
EXTRA_HOLD = re.compile(
    r"(?i)(?:^|[/_.-])(?:benchmark[s]?|evals?|session[s]?|transcripts?|logs?|runs?|"
    r"fixtures?|testdata|heldout|sealed|golden|results?|outputs?|generated|archives?|"
    r"datasets?|corpus|payload|prompts?|third[-_]party|vendor|secrets?|credentials?)(?:$|[/_.-])"
)
PROOF_HOLD = re.compile(r"(?i)\b(?:sorry|oops|skip_proof|admit)\b")
ENTRY_LICENSE = re.compile(r'(?m)^license\s*=\s*"([a-z]+)"\s*$')
THEORY = re.compile(r"(?m)^\s*theory\s+\S")
MATH = re.compile(r"\b(?:lemma|theorem|corollary|proposition|definition|proof|locale|inductive)\b")
AMBIGUOUS = re.compile(r"(?i)\b(?:all rights reserved|proprietary|confidential)\b")


def clean(text):
    return not (
        "\x00" in text or SECRET.search(text) or PRIVATE_PATH.search(text)
        or GENERATED.search(text[:4096]) or AMBIGUOUS.search(text[:2048])
    )


def rank(path):
    return hashlib.sha256(path.encode()).digest()


def open_repo(source, path):
    git(path, "init", "--bare")
    git(path, "fetch", "--no-tags", "--depth=1", "https://github.com/" + source["repo"] + ".git",
        source["commit"], timeout=900)
    commit = git(path, "rev-parse", "FETCH_HEAD").decode().strip()
    tree = git(path, "rev-parse", "FETCH_HEAD^{tree}").decode().strip()
    if commit != source["commit"] or tree != source["tree_sha"]:
        raise ValueError("source commit/tree mismatch")
    return {p: (oid, size) for p, oid, size in tree_entries(
        git(path, "ls-tree", "-r", "-l", "-z", commit)
    )}


def prior_native(bundle):
    roots, norms, hashes = set(), set(), set()
    for spec in PLAN["native"]["prior"]:
        path = (bundle if spec["base"] == "bundle" else HERE) / spec["path"]
        raw = path.read_bytes()
        if sha(raw) != spec["sha256"]:
            raise ValueError("prior native index digest mismatch")
        rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
        if len(rows) != spec["files"] or sum(x["positions"] for x in rows) != spec["positions"]:
            raise ValueError("prior native count mismatch")
        roots.update(x["root"] for x in rows)
        norms.update(x["normalized_sha256"] for x in rows)
        hashes.update(x["source_sha256"] for x in rows)
    return roots, norms, hashes


def native_ok(path, size):
    return eligible(path, size, "native") and not EXTRA_HOLD.search(path)


def native_source(source, tok, seen, budget):
    roots, norms, hashes = seen
    rows, counts = [], Counter()
    with tempfile.TemporaryDirectory(prefix="aleph-native-sweep-") as tmp:
        repo = Path(tmp)
        entries = open_repo(source, repo)
        blobs = Blobs(repo)
        try:
            paths = sorted((p for p, (_, n) in entries.items() if native_ok(p, n)), key=rank)
            counts["eligible_paths"] = len(paths)
            for path in paths:
                if budget - counts["positions"] < 32:
                    break
                root = "git:" + source["repo"].casefold() + ":" + path
                if root in roots:
                    counts["root_hold"] += 1
                    continue
                oid, size = entries[path]
                raw = blobs.read(oid, size)
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    counts["invalid_utf8"] += 1
                    continue
                if not clean(text) or report_score(path, text) < 7 or repetitive(text):
                    counts["content_hold"] += 1
                    continue
                h, norm = sha(raw), sha(normalize(text).encode())
                if h in hashes or norm in norms:
                    counts["duplicate"] += 1
                    continue
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if not 32 <= n <= min(32_000, budget - counts["positions"]):
                    counts["length_or_budget_hold"] += 1
                    continue
                rows.append({
                    **source, "root": root, "path": path, "git_blob_sha1": oid,
                    "source_sha256": h, "normalized_sha256": norm, "positions": n,
                    "lane": "native_research", "rights": "owned_repository_review_pending",
                    "verification": "none", "training_ready": False,
                })
                counts["positions"] += n
                counts["files"] += 1
                roots.add(root)
                norms.add(norm)
                hashes.add(h)
        finally:
            blobs.close()
    return rows, dict(counts)


def native(bundle, out, tok):
    seen = prior_native(bundle)
    prior_counts = [len(x) for x in seen]
    counts, reports = Counter(), []
    with (out / "selected-files.jsonl").open("w", encoding="utf-8") as dest:
        for source in PLAN["native"]["repositories"]:
            budget = min(PLAN["native"]["per_repo_positions"], PLAN["native"]["max_positions"] - counts["positions"])
            if budget < 32:
                break
            # Failed sources must not poison dedup state for successful sources.
            local_seen = tuple(set(x) for x in seen)
            try:
                rows, result = native_source(source, tok, local_seen, budget)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                reports.append({"repo": source["repo"], "status": "source_hold", "reason": type(exc).__name__})
                continue
            seen = local_seen
            for row in rows:
                dest.write(json.dumps(row, sort_keys=True) + "\n")
            counts.update(result)
            reports.append({"repo": source["repo"], "status": "candidate_only", **result})
    return {"counts": dict(counts), "repositories": reports, "prior_identity_counts": prior_counts,
            "max_positions": PLAN["native"]["max_positions"],
            "boundary": "Additional report pointers only; no rights approval or private historical dedup."}


def afp_ok(path, size, text):
    return (
        path.startswith("thys/") and path.endswith(".thy") and 128 <= size <= 400_000
        and not blocked(path) and not EXTRA_HOLD.search(path)
        and clean(text) and bool(THEORY.search(text)) and bool(MATH.search(text))
        and not PROOF_HOLD.search(text)
        and all(m.strip().rstrip("*/ ") in {"BSD-2-Clause", "BSD-3-Clause"} for m in SPDX.findall(text[:8192]))
    )


def afp(out, tok):
    source = PLAN["afp"]
    counts, by_entry, seen = Counter(), Counter(), set()
    with tempfile.TemporaryDirectory(prefix="aleph-afp-") as tmp:
        repo = Path(tmp)
        entries = open_repo(source, repo)
        blobs = Blobs(repo)
        try:
            registry = source["license_registry_path"]
            oid, size = entries[registry]
            if oid != source["license_registry_blob"] or b"[bsd]" not in blobs.read(oid, size):
                raise ValueError("AFP license registry mismatch")
            licenses = {}
            for path, (oid, size) in entries.items():
                if not path.startswith("metadata/entries/") or not path.endswith(".toml") or size > 100_000:
                    continue
                raw = blobs.read(oid, size)
                match = ENTRY_LICENSE.search(raw.decode("utf-8"))
                if match and match.group(1) == source["entry_license"]:
                    licenses[Path(path).stem] = (path, oid, sha(raw))
            counts["bsd_metadata_entries"] = len(licenses)
            candidates = []
            for path, (oid, size) in entries.items():
                parts = path.split("/")
                if len(parts) < 3 or parts[0] != "thys" or not path.endswith(".thy"):
                    continue
                if parts[1] not in licenses:
                    counts["entry_license_hold"] += 1
                    continue
                if not 128 <= size <= 400_000 or blocked(path) or EXTRA_HOLD.search(path):
                    counts["path_or_size_hold"] += 1
                    continue
                candidates.append((parts[1], path, oid, size))
            # Interleave entries deterministically, preventing a single development dominating.
            slots = Counter()
            ranked = []
            for entry, path, oid, size in sorted(candidates, key=lambda x: rank(x[1])):
                ranked.append((slots[entry], rank(entry), entry, path, oid, size))
                slots[entry] += 1
            with (out / "selected-files.jsonl").open("w", encoding="utf-8") as dest:
                for _, _, entry, path, oid, size in sorted(ranked):
                    if counts["positions"] >= source["max_positions"] - 32:
                        break
                    raw = blobs.read(oid, size)
                    try:
                        text = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        counts["invalid_utf8"] += 1
                        continue
                    if not afp_ok(path, size, text):
                        counts["content_hold"] += 1
                        continue
                    h = sha(raw)
                    norm = sha(normalize(text).encode())
                    if h in seen or norm in seen:
                        counts["duplicate"] += 1
                        continue
                    n = len(tok.encode(text, add_special_tokens=False).ids)
                    if not 32 <= n <= min(100_000, source["max_positions"] - counts["positions"],
                                         source["per_entry_positions"] - by_entry[entry]):
                        counts["length_or_budget_hold"] += 1
                        continue
                    meta, meta_oid, meta_sha = licenses[entry]
                    row = {
                        "repo": source["repo"], "commit": source["commit"], "tree_sha": source["tree_sha"],
                        "path": path, "entry": entry, "root": "git:" + source["repo"].casefold() + ":" + path,
                        "git_blob_sha1": oid, "source_sha256": h, "normalized_sha256": norm,
                        "positions": n, "lane": "formal_math", "rights": "AFP-BSD-entry",
                        "rights_status": "pending_review", "entry_metadata_path": meta,
                        "entry_metadata_git_blob": meta_oid, "entry_metadata_sha256": meta_sha,
                        "license_registry_git_blob": source["license_registry_blob"],
                        "verification": "upstream_afp_entry_source_not_rebuilt", "training_ready": False,
                    }
                    dest.write(json.dumps(row, sort_keys=True) + "\n")
                    counts["positions"] += n
                    counts["files"] += 1
                    by_entry[entry] += n
                    seen.update((h, norm))
        finally:
            blobs.close()
    return {"counts": dict(counts), "selected_entries": len(by_entry), "entry_positions": dict(by_entry),
            "max_positions": source["max_positions"], "source": source,
            "boundary": "Pinned BSD-entry source; local Isabelle rebuild, rights review and historical dedup pending."}


def self_test():
    assert native_ok("research/architecture.md", 2000)
    assert not native_ok("research/session-logs/architecture.md", 2000)
    assert not native_ok("benchmarks/report.md", 2000)
    assert not native_ok("reports/generated/notes.md", 2000)
    assert not native_ok("reports/eval-results.md", 2000)
    assert afp_ok("thys/Entry/Proof.thy", 200, "theory Proof imports Main begin\nlemma x: True by simp\nend")
    assert not afp_ok("thys/Entry/Proof.thy", 200, "theory Proof imports Main begin\nlemma x: True sorry\nend")
    assert not afp_ok("thys/Entry/Proof.thy", 200, "theory Proof imports Main begin\nlemma x: True oops\nend")
    assert ENTRY_LICENSE.search('license = "bsd"\n').group(1) == "bsd"
    print("PASS: native and formal source admission-candidate gates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("native", "afp"))
    parser.add_argument("--indexes", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.source or not args.out or (args.source == "native" and args.indexes is None):
        parser.error("source, out and native indexes are required")
    args.out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    result = native(args.indexes, args.out, tok) if args.source == "native" else afp(args.out, tok)
    dest = args.out / "selected-files.jsonl"
    receipt = {
        "schema": "aleph.afp-native-sweep.receipt.v1", "source_kind": args.source,
        "tokenizer_sha256": PLAN["tokenizer_sha256"], "selected_index_sha256": sha(dest.read_bytes()),
        "plan_sha256": sha((HERE / "afp-native-sweep-plan.json").read_bytes()),
        "admitted_positions": 0, "training_ready": False, **result,
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "entry_positions"}), flush=True)


if __name__ == "__main__":
    main()
