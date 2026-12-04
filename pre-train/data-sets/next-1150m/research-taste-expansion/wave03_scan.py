"""Wave 03: complete pinned-tree alias audit and bounded public development scan."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from content_scan import TOKENIZER_REV, TOKENIZER_SHA, get_blob, load_tokenizer
from taste_content import RECIPE, duplicate_candidates, normalized_key, scrub, sha

HERE = Path(__file__).resolve().parent
V4_SHA = "5027bb4d49de94cf96bea9931f66bb0b737cf319fdcf27c391126f1d7923438c"
W2_SHA = "c2c74fa6371b0504c9baba2c8701f5e15b867585d2e62f6993e732aff0b4c752"
EXT = {".md", ".rst", ".txt", ".mdx", ".qmd", ".tex"}
EVAL = re.compile(
    r"(?:^|/)(?:tests?|evals?|benchmarks?|held.?out|sealed|fixtures?|answers?|"
    r"solutions?|datasets?|testdata|golden|snapshots?|e2e)(?:[._/-]|$)", re.I,
)
TRACE = re.compile(
    r"(?:^|/)(?:fewshot_examples|prompts?|templates?|agents?|commands?|rules|system_prompts?|"
    r"data|results?|runs?|outputs?|experiments?|logs?|artifacts?|drafts?|reviews?|examples?|demos?)"
    r"(?:[._/-]|$)", re.I,
)
OPS = re.compile(
    r"^\.github/|(?:^|/)(?:license|copying|notice|changelog|requirements|contributing|contributors|"
    r"code_of_conduct|security|setup|install|installation|config|configuration|deploy|deployment|"
    r"docker|api|apis|vendor|third.party|node_modules|dist|build|generated|autogen|archive|"
    r"translations?|localized|i18n)(?:[._/-]|$)|(?:^|/)(?:ACCESS|AGENTS|CLAUDE)\.md$", re.I,
)
TRANS = re.compile(r"(?:^|/)readme[-_.][a-z][a-z-]+\.md$", re.I)
LOG = re.compile(r"(?:^|/)(?:logbooks|research_notes|research-notes|experiment-records)(?:[._/-]|$)", re.I)
METHOD = re.compile(
    r"research|science|hypothes|literature|evidence|interpret|learning|experiment|method|"
    r"audit|ablation|replic|reproduc|scal|design|analysis|architecture|statistic|workflow|protocol", re.I,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def gh_json(endpoint):
    # Fixed GitHub API URLs only; subprocess receives no shell-expanded source data.
    return json.loads(subprocess.check_output(["gh", "api", endpoint], timeout=120))


def tree(pin):
    repo, rev, oid = pin["repo"], pin["revision"], pin["tree"]
    require(bool(re.fullmatch(r"[\w.-]+/[\w.-]+", repo)), "invalid repo")
    require(bool(re.fullmatch(r"[0-9a-f]{40}", rev)), "invalid revision")
    require(bool(re.fullmatch(r"[0-9a-f]{40}", oid)), "invalid tree")
    obj = gh_json(f"repos/{repo}/git/trees/{oid}?recursive=1")
    require(obj.get("sha") == oid and obj.get("truncated") is False, "incomplete pinned tree")
    out = []
    for x in obj["tree"]:
        if x["type"] != "blob" or x["mode"] not in {"100644", "100755"}:
            continue
        require(bool(re.fullmatch(r"[0-9a-f]{40}", x["sha"])) and x["size"] >= 0, "bad blob")
        out.append({"repo": repo, "revision": rev, "path": x["path"],
                    "bytes": x["size"], "git_blob_sha1": x["sha"]})
    return out


def prose(row):
    return Path(row["path"]).suffix.lower() in EXT and row["bytes"] <= 500000


def prior_content(path, expected):
    require(sha(path.read_bytes()) == expected, "prior archive checksum mismatch")
    with ZipFile(path) as z:
        summary = json.loads(z.read("SUMMARY.json"))
        for name, digest in summary["members"].items():
            require(sha(z.read(name)) == digest, "prior member mismatch")
        return [json.loads(line) for line in z.read("content-index.jsonl").splitlines()]


def route(aliases, new_prose, previous, license_map):
    rep = new_prose[0]
    paths = [a["path"] for a in aliases]
    if rep["bytes"] < 128:
        return "short_exclude"
    if any(a["repo"] in previous for a in aliases):
        return "prior_tree_alias_hold"
    if any(EVAL.search(p) for p in paths):
        return "eval_hold"
    if any(license_map.get(a["repo"]) is None for a in aliases):
        return "unknown_rights_hold"
    if len({a["repo"] for a in aliases}) > 1:
        return "cross_repo_alias_hold"
    if any(OPS.search(p) or TRANS.search(p) for p in paths):
        return "operational_or_translation_review"
    if any(TRACE.search(p) for p in paths):
        return "trace_prompt_hold"
    if any(LOG.search(p) for p in paths):
        return "research_log_review"
    if Path(rep["path"]).suffix.lower() in {".tex", ".mdx", ".qmd"}:
        return "format_review"
    return "method_review" if any(METHOD.search(p) for p in paths) else "manual_review"


def write_parts(out, name, rows, limit=100):
    for i in range(0, len(rows), limit):
        part = rows[i:i + limit]
        p = out / f"{name}-{i//limit:03}.jsonl"
        with p.open("x", encoding="utf-8") as f:
            for row in part:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        require(len(p.read_bytes().splitlines()) == len(part), "shard row mismatch")


def run(out, v4, wave02):
    registry_raw = (HERE / "wave-03" / "PINS.json").read_bytes()
    registry = json.loads(registry_raw)
    pins = registry["prior_tree_pins"] + registry["sources"]
    previous = {p["repo"] for p in registry["prior_tree_pins"]}
    license_map = {p["repo"]: p["root_license_evidence"] for p in registry["sources"]}
    by_sha, per_source = defaultdict(list), {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pin, rows in zip(pins, pool.map(tree, pins), strict=True):
            per_source[pin["repo"]] = len(rows)
            for r in rows:
                by_sha[r["git_blob_sha1"]].append(r)
            if pin["repo"] not in previous:
                observed = [r for r in rows if prose(r)]
                require(len(observed) == pin["prose_paths"], "prose population drift")
                require(sum(r["bytes"] for r in observed) == pin["prose_bytes"], "prose bytes drift")
                lic = pin["root_license_evidence"]
                if lic:
                    item = next((r for r in rows if r["path"] == lic["path"]), None)
                    require(item is not None and item["git_blob_sha1"] == lic["blob_sha1"], "license drift")
                    text = get_blob(item, lic["blob_sha1"]).decode()
                    require(("MIT License" in text) if lic["license"] == "MIT" else
                            ("Apache License" in text and "Version 2.0" in text), "license text drift")
    inventory, counts = [], defaultdict(Counter)
    for h, aliases in sorted(by_sha.items()):
        aliases = sorted(aliases, key=lambda r: (r["repo"], r["path"]))
        candidates = [a for a in aliases if a["repo"] not in previous and prose(a)]
        if not candidates:
            continue
        rep = candidates[0]
        require(all(r["bytes"] == rep["bytes"] for r in aliases), "alias size mismatch")
        tier = route(aliases, candidates, previous, license_map)
        row = {"git_blob_sha1": h, "representative": rep, "aliases": aliases,
               "new_prose_paths": len(candidates), "tier": tier, "rights_cleared": False,
               "custody": "public_development_only", "admitted": False}
        inventory.append(row)
        counts[tier].update(blobs=1, prose_paths=len(candidates), unique_bytes=rep["bytes"],
                            raw_path_bytes=rep["bytes"]*len(candidates))
    require(sum(c["prose_paths"] for c in counts.values()) == registry["counts"]["prose_paths"],
            "path conservation")
    require(sum(c["raw_path_bytes"] for c in counts.values()) == registry["counts"]["prose_bytes"],
            "byte conservation")
    old = prior_content(v4, V4_SHA) + prior_content(wave02, W2_SHA)
    old_exact, old_norm = defaultdict(set), defaultdict(set)
    for r in old:
        if r.get("scrubbed_sha256"):
            old_exact[r["scrubbed_sha256"]].add(r["git_blob_sha1"])
            old_norm[r["normalized_sha256"]].add(r["git_blob_sha1"])
    eligible = {"method_review", "manual_review", "research_log_review"}
    selected = [r for r in inventory if r["tier"] in eligible]
    require(sum(r["representative"]["bytes"] for r in selected) <= 20_000_000, "scan budget exceeded")
    tokenizer = load_tokenizer()
    ledger, comparison = [], []
    sources = defaultdict(Counter)

    def fetch(row):
        return get_blob(row["representative"], row["git_blob_sha1"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        for r, raw in zip(selected, pool.map(fetch, selected), strict=True):
            rep = r["representative"]
            c = sources[rep["repo"]]
            c.update(documents_fetched=1, raw_bytes=len(raw))
            rec = {"source": rep, "git_blob_sha1": r["git_blob_sha1"], "source_sha256": sha(raw),
                   "tier": r["tier"], "root_hint": "document:"+rep["repo"].lower()+":"+rep["path"].lower(),
                   "rights_cleared": False, "admitted": False}
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                rec["disposition"] = "invalid_utf8"
                c["invalid_utf8"] += 1
                ledger.append(rec)
                continue
            rec["raw_tokens"] = len(tokenizer.encode(text, add_special_tokens=False).ids)
            c["raw_tokens"] += rec["raw_tokens"]
            clean, reason, metrics = scrub(text, Path(rep["path"]).suffix)
            rec["scrub_metrics"] = metrics
            if reason:
                rec["disposition"] = reason
                c["scrub_rejected_documents"] += 1
            else:
                h, nkey = sha(clean.encode()), normalized_key(clean)
                matches = sorted(old_exact[h] | old_norm[nkey])
                n = len(tokenizer.encode(clean, add_special_tokens=False).ids)
                rec.update(scrubbed_sha256=h, normalized_sha256=nkey, scrubbed_tokens=n,
                           prior_comparison_matches=matches,
                           disposition="prior_overlap_hold" if matches else "prose_review_required")
                c.update(scrubbed_documents=1, scrubbed_tokens=n)
                comparison.append((r["git_blob_sha1"], clean))
            ledger.append(rec)
    dup = duplicate_candidates(comparison)
    by_id = {r["git_blob_sha1"]: r for r in ledger}
    held = {r["git_blob_sha1"] for r in ledger if r.get("prior_comparison_matches")}
    omitted = set()
    for group in dup["normalized_exact_groups"]:
        if set(group) & held:
            held.update(group)
        else:
            omitted.update(sorted(group)[1:])
    unique = sum(r.get("scrubbed_tokens", 0) for h, r in by_id.items() if h not in held | omitted)
    require(len(ledger) == len(selected) == len(by_id), "scan row conservation")
    out.mkdir(parents=True, exist_ok=False)
    for tier in sorted(counts):
        write_parts(out, "tree-"+tier, [r for r in inventory if r["tier"] == tier])
    # Keep a single index for simple subsequent cross-wave verification.
    (out / "content-index.jsonl").write_text("".join(json.dumps(r, sort_keys=True)+"\n" for r in ledger))
    (out / "duplicate-review.json").write_text(json.dumps(dup, indent=2, sort_keys=True)+"\n")
    summary = {
        "schema": "dg.taste01.wave03-content.v1", "scope": "public_development_only",
        "registry_sha256": sha(registry_raw), "prior_v4_sha256": V4_SHA, "prior_wave02_sha256": W2_SHA,
        "tree_paths_by_repo": per_source, "distinct_observed_blobs": len(by_sha),
        "inventory_counts": {k: dict(v) for k, v in sorted(counts.items())},
        "scan_counts_by_repo": {k: dict(v) for k, v in sorted(sources.items())},
        "scan_counts": dict(sum(sources.values(), Counter())),
        "normalized_unique_tokens_after_observed_prior_holds": unique,
        "normalized_duplicate_documents": len(omitted), "prior_held_documents": len(held),
        "within_wave_semantic_edges": len(dup["review_edges"]),
        "cross_wave_semantic_overlap_checked": False, "prior_training_overlap_checked": False,
        "recipe": RECIPE, "tokenizer_revision": TOKENIZER_REV, "tokenizer_sha256": TOKENIZER_SHA,
        "rights_cleared": False, "admitted_positions": 0,
        "members": {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())},
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--v4", type=Path, required=True)
    p.add_argument("--wave02", type=Path, required=True)
    a = p.parse_args()
    run(a.out, a.v4, a.wave02)
