"""Immutable public research-repository census; no training admission.

Resolve repository identities and commits, exclude the baseline registries,
then screen tree metadata and de-duplicate exact Git blobs. Source text is
never downloaded by this indexer. Review-only rows are not trainable data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
HEX = re.compile(r"^[0-9a-f]{40}$")
CODE = {
    ".py", ".pyi", ".rs", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", 
    ".cu", ".cuh", ".go", ".ts", ".tsx", ".js", ".jsx", ".java", ".kt", ".swift", 
    ".lean", ".v", ".ml", ".mli", ".hs", ".jl", ".lua", ".sh", ".f", ".f90", 
    ".r", ".m", ".triton", ".metal", ".cl", ".s", ".asm", ".wgsl", ".zig",
}
DOCS = {".md", ".rst", ".tex", ".org", ".adoc"}
TEXTLIKE = CODE | DOCS | {".ipynb", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".toml"}
PERMISSIVE = {
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC",
    "Zlib", "0BSD", "Unlicense", "CC0-1.0", "PSF-2.0",
}
BULK = re.compile(
    r"(?i)(^|/)(vendor|vendored|third[-_]party|external|node_modules|dist|build|"
    r"generated|weights|checkpoints?|outputs?|results?|logs?|snapshots?|"
    r"fixtures?|testdata|heldout|sealed|golden|corpus|assets|__pycache__|"
    r"site-packages|\.github|\.git|\.idea|\.vscode)(/|$)"
)
ARTIFACT = re.compile(
    r"(?i)(^|/)(LICENSE|LICENCE|COPYING|NOTICE|CHANGELOG|CONTRIBUTING|"
    r"CODE_OF_CONDUCT|AUTHORS|SECURITY|CITATION)(\.|$)|"
    r"(?:\.min|_pb2|\.generated)\."
)
EVAL_DATA = re.compile(
    r"(?i)(^|/)(answers?|ground_truth|gold_labels?|test_cases?|"
    r"eval_data|benchmark_data|reference_answers?|predictions?|"
    r"heldout|sealed|scoring_keys?)(?:[._/-]|$)"
)
REVIEW_EVAL = re.compile(
    r"(?i)(^|/)(tests?|benchmarks?|evals?|evaluation|prompts?|tasks?|"
    r"questions?|solutions?)(/|$)|(^|/)test_|_test\."
)
REVIEW_DATA = re.compile(r"(?i)(^|/)(datasets?|data|examples_data)(/|$)")
LICENSE_FILE = re.compile(r"(?i)^(?:license|licence|copying)(?:\.[a-z0-9_-]+)?$")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def api(repo: str, suffix: str = ""):
    if not REPO.fullmatch(repo):
        raise ValueError("invalid repository name")
    url = "https://api.github.com/repos/" + quote(repo, safe="/") + suffix
    token = os.environ.get("GITHUB_TOKEN", "")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "aleph-public-research-census",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            if (exc.code not in (429, 500, 502, 503, 504)
                    and (exc.code != 403 or exc.headers.get("Retry-After") is None)):
                raise
            if attempt == 2:
                raise
            wait = min(30, max(2, int(exc.headers.get("Retry-After", "2"))))
            time.sleep(wait)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def error_kind(exc):
    if isinstance(exc, HTTPError):
        return f"http_{exc.code}"
    return type(exc).__name__


def read_tree(repo, ref):
    if not HEX.fullmatch(ref):
        raise ValueError("invalid Git ref")
    result = api(repo, "/git/trees/" + ref + "?recursive=1")
    if result.get("truncated") or not isinstance(result.get("tree"), list):
        raise ValueError("truncated_or_missing_tree")
    return result["sha"], result["tree"]


def baseline_source(entry):
    name, ref, kind = entry
    info = {"requested_repo": name, "registry": kind, "ref": ref}
    try:
        meta = api(name)
        canonical = meta["full_name"]
        info.update({"repo": canonical, "repo_id": meta["id"], "identity_status": "resolved"})
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
        info.update({"identity_status": "unresolved", "identity_error": error_kind(exc)})
        canonical = name
    if kind != "original_49":
        return info, set()
    try:
        tree_sha, rows = read_tree(canonical, ref)
        blobs = {
            row["sha"] for row in rows
            if row.get("type") == "blob" and HEX.fullmatch(row.get("sha", ""))
        }
        info.update({"tree_sha": tree_sha, "tree_status": "complete", "blob_count": len(blobs)})
        return info, blobs
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
        info.update({"tree_status": "unresolved", "tree_error": error_kind(exc)})
        return info, set()


def resolve_seed(seed):
    result = dict(seed)
    result["requested_repo"] = seed["repo"]
    try:
        meta = api(seed["repo"])
        result.update({
            "repo": meta["full_name"], "repo_id": meta["id"], "fork": bool(meta.get("fork")),
            "archived": bool(meta.get("archived")), "private": bool(meta.get("private")),
            "license_spdx": (meta.get("license") or {}).get("spdx_id", "UNKNOWN"),
            "description": meta.get("description") or "", "default_branch": meta["default_branch"],
            "repo_size_kib": meta.get("size"), "source_uri": meta["html_url"],
        })
        if result["private"] or result["fork"]:
            result["status"] = "excluded_private_or_fork"
            return result, []
        commit = api(result["repo"], "/commits/" + quote(result["default_branch"], safe=""))
        result["commit"] = commit["sha"]
        result["tree_sha"] = commit["commit"]["tree"]["sha"]
        if not HEX.fullmatch(result["commit"]) or not HEX.fullmatch(result["tree_sha"]):
            raise ValueError("invalid pin")
        tree_sha, rows = read_tree(result["repo"], result["tree_sha"])
        if tree_sha != result["tree_sha"]:
            raise ValueError("tree pin mismatch")
        result["status"] = "tree_metadata_indexed"
        return result, rows
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
        result.update({"status": "unresolved", "error": error_kind(exc)})
        return result, []


def classify(path, size, mode, nested=(), scope=()):
    p = PurePosixPath(path)
    ext = p.suffix.lower()
    if ext not in TEXTLIKE:
        return "non_text"
    if mode not in {"100644", "100755"} or size < 64 or size > 200_000:
        return "size_or_mode"
    if BULK.search(path) or ARTIFACT.search(path) or EVAL_DATA.search(path):
        return "bulk_generated_or_eval_payload"
    if scope and not any(key.casefold() in path.casefold() for key in scope):
        return "out_of_scope"
    if any(path.startswith(prefix) for prefix in nested):
        return "nested_license_review"
    if ext == ".ipynb":
        return "review_notebook"
    if ext not in CODE | DOCS:
        return "structured_payload_or_config"
    if REVIEW_EVAL.search(path):
        return "review_tests_eval"
    if REVIEW_DATA.search(path):
        return "review_data_pipeline"
    return "core_code" if ext in CODE else "research_docs"


def ordered_batches(pool, func, items, size=8):
    for i in range(0, len(items), size):
        yield from pool.map(func, items[i:i + size])


def index(out, prior_dir):
    out.mkdir(parents=True, exist_ok=False)
    seeds = load_json(HERE / "expansion-seeds-20261130.json")
    old = load_json(HERE / seeds["baseline_code_registry"])["repositories"]
    metta = load_json(HERE / seeds["baseline_metta_registry"])["sources"]
    prior_names = {row["repo"].casefold() for row in old}
    prior_names.update(row["repository"].casefold() for row in metta)
    baseline = [(row["repo"], row["tree_sha"], "original_49") for row in old]
    baseline += [(row["repository"], row["commit"], "metta") for row in metta]
    prior_blobs, baseline_ids, baseline_rows = set(), set(), []
    prior_artifact = {"available": False, "verified": False, "blob_count": 0}
    if prior_dir:
        summary_path, inventory_path = prior_dir / "summary.json", prior_dir / "inventory.jsonl"
        if summary_path.is_file() and inventory_path.is_file():
            prior_artifact["available"] = True
            summary = load_json(summary_path)
            if sha256(inventory_path) == summary["inventory_sha256"]:
                count = 0
                with inventory_path.open(encoding="utf-8") as f:
                    for line in f:
                        blob = json.loads(line).get("git_blob_sha1", "")
                        if HEX.fullmatch(blob):
                            prior_blobs.add(blob)
                            count += 1
                prior_artifact.update({"verified": True, "blob_count": count})
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, blobs in ordered_batches(pool, baseline_source, baseline):
            baseline_rows.append(row)
            prior_blobs.update(blobs)
            if row.get("identity_status") == "resolved":
                prior_names.add(row["repo"].casefold())
                baseline_ids.add(row["repo_id"])
    baseline_complete = sum(
        row.get("tree_status") == "complete" for row in baseline_rows
        if row["registry"] == "original_49"
    )
    print(json.dumps({
        "event": "baseline", "original_tree_coverage": baseline_complete,
        "original_tree_total": len(old), "identity_coverage": len(baseline_ids),
        "prior_unique_blobs": len(prior_blobs), "previous_harvest": prior_artifact,
    }), flush=True)
    (out / "baseline.json").write_text(json.dumps({
        "repositories": baseline_rows, "old_49_tree_coverage": baseline_complete,
        "prior_artifact": prior_artifact, "prior_unique_blobs": len(prior_blobs),
    }, indent=2) + "\n")
    with (out / "prior-blob-sha1.txt").open("w", encoding="utf-8") as f:
        for blob in sorted(prior_blobs):
            f.write(blob + "\n")

    rows = sorted(seeds["repositories"], key=lambda x: (x["priority"], x["group"], x["repo"].casefold()))
    seen_repos, seen_core, seen_review = set(), set(), set()
    reports, groups = [], {}
    indexed, pinned, exclusions = 0, 0, Counter()
    with (
        (out / "file-index.jsonl").open("w", encoding="utf-8") as inventory,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        for report, files in ordered_batches(pool, resolve_seed, rows):
            canonical = report["repo"].casefold()
            rid = report.get("repo_id")
            status = report["status"]
            if canonical in prior_names or (rid is not None and rid in baseline_ids):
                report["status"] = "excluded_prior_identity"
                exclusions["prior_identity"] += 1
            elif canonical.startswith("moralitylabai/"):
                report["status"] = "excluded_owned_native_lane"
                exclusions["owned_native_lane"] += 1
            elif rid is not None and rid in seen_repos:
                report["status"] = "excluded_duplicate_identity"
                exclusions["duplicate_identity"] += 1
            elif status == "tree_metadata_indexed":
                seen_repos.add(rid)
                indexed += 1
                pinned += 1
                nested = tuple(
                    row["path"].rsplit("/", 1)[0] + "/" for row in files
                    if row.get("type") == "blob" and "/" in row["path"]
                    and LICENSE_FILE.fullmatch(PurePosixPath(row["path"]).name)
                )
                license_ok = report["license_spdx"] in PERMISSIVE
                counts = Counter()
                byte_counts = Counter()
                local_seen = set()
                eligible = []
                for item in files:
                    if item.get("type") != "blob" or not isinstance(item.get("size"), int):
                        continue
                    size, path = item["size"], item["path"]
                    if PurePosixPath(path).suffix.lower() in TEXTLIKE:
                        counts["raw_textlike"] += 1
                        byte_counts["raw_textlike"] += size
                    tier = classify(path, size, item["mode"], nested, report.get("scope_keywords", ()))
                    if tier in {"core_code", "research_docs"} or tier.startswith("review_"):
                        eligible.append((tier, path, item))
                    else:
                        counts[tier] += 1
                        byte_counts[tier] += size
                # Core files win over alternate review copies of the same object.
                eligible.sort(key=lambda item: (item[0].startswith("review_"), item[1]))
                for tier, path, item in eligible:
                    blob, size = item["sha"], item["size"]
                    if not HEX.fullmatch(blob):
                        final = "invalid_blob"
                    elif blob in prior_blobs:
                        final = "duplicate_prior_blob"
                    elif blob in local_seen:
                        final = "duplicate_within_repo"
                    elif blob in seen_core or (tier.startswith("review_") and blob in seen_review):
                        final = "duplicate_new_blob"
                    elif not license_ok:
                        final = "rights_quarantine"
                    else:
                        final = tier
                    counts[final] += 1
                    byte_counts[final] += size
                    local_seen.add(blob)
                    if final in {"core_code", "research_docs"}:
                        seen_core.add(blob)
                    elif final.startswith("review_"):
                        seen_review.add(blob)
                    if final in {"core_code", "research_docs", "rights_quarantine"} or final.startswith("review_"):
                        value = {
                            "repo": report["repo"], "repo_id": rid, "group": report["group"],
                            "priority": report["priority"], "commit": report["commit"],
                            "tree_sha": report["tree_sha"], "path": path, "git_blob_sha1": blob,
                            "bytes": size, "tier": final, "original_tier": tier,
                            "license_spdx": report["license_spdx"],
                            "status": "candidate_metadata_only", "admitted_positions": 0,
                        }
                        inventory.write(json.dumps(value, sort_keys=True) + "\n")
                core = byte_counts["core_code"] + byte_counts["research_docs"]
                review = sum(v for k, v in byte_counts.items() if k.startswith("review_"))
                report.update({
                    "file_counts": dict(counts), "byte_counts": dict(byte_counts),
                    "core_candidate_bytes": core, "core_candidate_tokens_est": round(core / 3.5),
                    "review_only_bytes": review, "license_candidate": license_ok,
                    "admitted_positions": 0, "token_count_method": "bytes/3.5, not tokenizer",
                })
                group = groups.setdefault(report["group"], Counter())
                group["indexed_repositories"] += 1
                group["permissive_metadata_repositories"] += int(license_ok)
                group["core_candidate_bytes"] += core
                group["review_only_bytes"] += review
                group.update(byte_counts)
            else:
                if report.get("commit") and report.get("tree_sha"):
                    pinned += 1
                exclusions[status] += 1
            reports.append(report)
            print(json.dumps({
                "repo": report["repo"], "status": report["status"],
                "core_candidate_bytes": report.get("core_candidate_bytes", 0),
                "license": report.get("license_spdx"),
            }), flush=True)
    group_summary = {}
    for name, counts in sorted(groups.items()):
        group_summary[name] = dict(counts)
        group_summary[name]["core_candidate_tokens_est"] = round(counts["core_candidate_bytes"] / 3.5)
    core_bytes = sum(c["core_candidate_bytes"] for c in groups.values())
    summary = {
        "schema": "aleph.research-repo-expansion.index.v1",
        "seed_count": len(rows), "indexed_repositories": indexed, "pinned_repositories": pinned,
        "baseline_original_repo_count": len(old), "baseline_metta_repo_count": len(metta),
        "baseline_original_trees_complete": baseline_complete,
        "baseline_identity_count": len(baseline_ids),
        "baseline_exclusion_complete": baseline_complete == len(old) and len(baseline_ids) == len(baseline),
        "previous_harvest_artifact": prior_artifact, "exclusions": dict(exclusions),
        "core_candidate_bytes": core_bytes, "core_candidate_tokens_est": round(core_bytes / 3.5),
        "by_group": group_summary, "file_index_sha256": sha256(out / "file-index.jsonl"),
        "training_ready": False, "admitted_positions": 0,
        "boundary": "Exact Git object dedup only; path-only screening and license metadata."
                    " Review source content, provenance, normalized duplicates and 850M corpus before admission.",
        "repositories": reports,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "ranked-repos.json").write_text(json.dumps({
        "repositories": sorted(
            (row for row in reports if row["status"] == "tree_metadata_indexed"),
            key=lambda row: (row["priority"], -row["core_candidate_bytes"], row["repo"].casefold()),
        ),
        "training_ready": False,
    }, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "repositories"}), flush=True)


def self_test():
    examples = {
        "src/attention.py": "core_code",
        "Theory/Generalization.lean": "core_code",
        "notes/learning.tex": "research_docs",
        "docs/tutorial.ipynb": "review_notebook",
        "evaluation/scorer.py": "review_tests_eval",
        "tests/test_optimizer.py": "review_tests_eval",
        "data/loader.py": "review_data_pipeline",
        "evals/reference_answers.json": "bulk_generated_or_eval_payload",
        "vendor/attention.py": "bulk_generated_or_eval_payload",
        "results/traces.jsonl": "bulk_generated_or_eval_payload",
        "LICENSE.md": "bulk_generated_or_eval_payload",
    }
    for path, expected in examples.items():
        assert classify(path, 1000, "100644") == expected, path
    assert classify("lib/kernel.cu", 1000, "120000") == "size_or_mode"
    assert classify("lib/kernel.cu", 300000, "100644") == "size_or_mode"
    assert classify("nested/file.py", 1000, "100644", ("nested/",)) == "nested_license_review"
    assert classify("other/file.py", 1000, "100644", scope=("attention",)) == "out_of_scope"
    print(f"PASS: {len(examples) + 4} synthetic pruning checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prior-harvest", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.out is None:
            parser.error("--out required")
        index(args.out, args.prior_harvest)
