"""Pinned Marin task-branch notebook census; public development metadata only."""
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
REPO = "marin-community/marin-logbooks"
KNOWN_LICENSE = "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"
ARCHIVES = {
    "v4": "5027bb4d49de94cf96bea9931f66bb0b737cf319fdcf27c391126f1d7923438c",
    "wave02": "c2c74fa6371b0504c9baba2c8701f5e15b867585d2e62f6993e732aff0b4c752",
    "wave03": "60df9e2089bed1f5f2cf6de07280e54137576555cefcfd3ae976d7b665289c45",
}
HEX = re.compile(r"^[a-f0-9]{40}$")
LICENSE = re.compile(r"^(?:licen[cs]e|copying|notice)(?:[._-].*)?$", re.I)
EVAL = re.compile(
    r"(?:^|/)(?:tests?|evals?|benchmarks?|held.?out|sealed|fixtures?|answers?|"
    r"solutions?|datasets?|testdata|golden|snapshots?)(?:[._/-]|$)", re.I,
)
OPS = re.compile(
    r"(?:^|/)(?:agents?|claude|prompts?|templates?|commands?|rules|secrets?|credentials?|"
    r"setup|install|config|deployment|vendor|generated|autogen|archive|translations?)"
    r"(?:[._/-]|$)", re.I,
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def gh(endpoint):
    # Explicit public GitHub API paths; no shell and no source-code execution.
    return json.loads(subprocess.check_output(["gh", "api", endpoint], timeout=120))


def get_tree(repo, oid, recursive=False):
    require(bool(HEX.fullmatch(oid)), "malformed tree ID")
    suffix = "?recursive=1" if recursive else ""
    obj = gh(f"repos/{repo}/git/trees/{oid}{suffix}")
    require(obj["sha"] == oid and obj.get("truncated") is False, "tree incomplete")
    return obj["tree"]


def commit_root(pin):
    rev = pin["revision"]
    require(bool(HEX.fullmatch(rev)), "bad revision")
    obj = gh(f"repos/{REPO}/git/commits/{rev}")
    require(obj["sha"] == rev, "commit drift")
    root_oid = obj["tree"]["sha"]
    root = get_tree(REPO, root_oid)
    scope = next((r["sha"] for r in root if r["path"] == "logbooks" and r["type"] == "tree"), None)
    licenses = [r for r in root if r["type"] == "blob" and LICENSE.fullmatch(r["path"])]
    lic = next((r for r in licenses if r["path"] == "LICENSE"), None)
    known = bool(lic and lic["sha"] == KNOWN_LICENSE and len(licenses) == 1)
    return dict(pin, root_tree=root_oid, logbooks_tree=scope,
                root_license_blob_sha1=lic["sha"] if lic else None,
                root_license_evidence="known_apache_root" if known else "scope_review_required",
                root_notice_or_license_paths=[r["path"] for r in licenses],
                has_legacy_marin_dir=any(r["path"] == "marin" and r["type"] == "tree" for r in root))


def task_root(path):
    parts = path.split("/")
    folder = parts[1] if len(parts) >= 3 else "unresolved"
    m = re.match(r"^(\d+)(?:-|$)", folder)
    return f"marin-logbook:issue:{m[1]}" if m else f"marin-logbook:folder:{folder.lower()}"


def prior_indexes(artifacts, main_blobs):
    old_blobs = set(main_blobs)
    old_exact, old_norm = defaultdict(set), defaultdict(set)
    for name, path in artifacts.items():
        require(sha(path.read_bytes()) == ARCHIVES[name], f"{name} archive hash mismatch")
        with ZipFile(path) as z:
            summary = json.loads(z.read("SUMMARY.json"))
            for member, digest in summary["members"].items():
                require(sha(z.read(member)) == digest, "prior member mismatch")
            for line in z.read("content-index.jsonl").splitlines():
                r = json.loads(line)
                h = r["git_blob_sha1"]
                old_blobs.add(h)
                if r.get("scrubbed_sha256"):
                    old_exact[r["scrubbed_sha256"]].add(h)
                    old_norm[r["normalized_sha256"]].add(h)
            if name == "wave03":
                for member in summary["members"]:
                    if member.startswith("tree-") and member.endswith(".jsonl"):
                        for line in z.read(member).splitlines():
                            old_blobs.add(json.loads(line)["git_blob_sha1"])
    return old_blobs, old_exact, old_norm


def classify(aliases, old_blobs):
    a = aliases[0]
    if a["git_blob_sha1"] in old_blobs:
        return "prior_blob_hold"
    if a["bytes"] < 128 or a["bytes"] > 500000:
        return "size_hold"
    if any(x["rights_evidence"] != "known_apache_root_file_scope_pending" for x in aliases):
        return "rights_scope_hold"
    if any(EVAL.search(x["path"]) for x in aliases):
        return "eval_hold"
    if any(OPS.search(x["path"]) or LICENSE.fullmatch(Path(x["path"]).name) for x in aliases):
        return "operational_hold"
    if len({x["root_hint"] for x in aliases}) != 1:
        return "cross_task_lineage_hold"
    if any(Path(x["path"]).suffix.lower() not in {".md", ".rst"} for x in aliases):
        return "mixed_format_hold"
    return "notebook_review" if any(Path(x["path"]).name.lower() == "notebook.md" for x in aliases) else "prose_review"


def write_parts(out, name, entries):
    seen = []
    for i in range(0, len(entries), 100):
        part = entries[i:i+100]
        path = out / f"{name}-{i//100:04}.jsonl"
        with path.open("x", encoding="utf-8") as f:
            for row in part:
                f.write(json.dumps(row, sort_keys=True)+"\n")
        seen.extend(json.loads(line) for line in path.read_bytes().splitlines())
    require(seen == entries, "partition readback mismatch")


def run(out, artifacts):
    pins_raw = (HERE / "marin-logbooks" / "PINS.json").read_bytes()
    registry = json.loads(pins_raw)
    pins = registry["branches"]
    require(len(pins) == len({r["branch"] for r in pins}) == 145, "branch population")
    main = get_tree("marin-community/marin", registry["prior_marin_tree"], recursive=True)
    main_blobs = {r["sha"] for r in main if r["type"] == "blob"}
    license_ref = registry["known_marin_license"]
    lic = next(r for r in main if r["path"] == "LICENSE")
    require(lic["sha"] == KNOWN_LICENSE, "reference license drift")
    license_text = get_blob({
        "repo": license_ref["source_repo"], "revision": license_ref["source_revision"],
        "path": "LICENSE", "bytes": lic["size"],
    }, KNOWN_LICENSE).decode()
    require("Apache License" in license_text and "Version 2.0" in license_text, "bad license text")
    old_blobs, old_exact, old_norm = prior_indexes(artifacts, main_blobs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        branches = list(pool.map(commit_root, pins))
    require(len(branches) == len(pins), "branch resolution failed")
    scoped = sorted({b["logbooks_tree"] for b in branches if b["logbooks_tree"]})
    with ThreadPoolExecutor(max_workers=4) as pool:
        subtrees = dict(zip(scoped, pool.map(lambda t: get_tree(REPO, t, True), scoped), strict=True))
    aliases_by_sha = defaultdict(list)
    occurrence_count = 0
    for b in branches:
        rows = subtrees.get(b["logbooks_tree"], [])
        # Nested license/notice files create a separate scope review.
        nested = [Path(x["path"]).parent for x in rows
                  if x["type"] == "blob" and LICENSE.fullmatch(Path(x["path"]).name)]
        for x in rows:
            if x["type"] != "blob" or x["mode"] not in {"100644", "100755"}:
                continue
            require(bool(HEX.fullmatch(x["sha"])) and x["size"] >= 0, "invalid blob")
            path = "logbooks/"+x["path"]
            local_path = Path(x["path"])
            override = any(parent in local_path.parents for parent in nested)
            evidence = ("known_apache_root_file_scope_pending"
                        if b["root_license_evidence"] == "known_apache_root" and not override
                        else "scope_review_required")
            aliases_by_sha[x["sha"]].append({
                "repo": REPO, "branch": b["branch"], "revision": b["revision"],
                "path": path, "bytes": x["size"], "git_blob_sha1": x["sha"],
                "root_hint": task_root(path), "rights_evidence": evidence,
                "root_license_blob_sha1": b["root_license_blob_sha1"],
            })
            occurrence_count += 1
    inventory, counts = [], defaultdict(Counter)
    for h, aliases in sorted(aliases_by_sha.items()):
        prose = [a for a in aliases if Path(a["path"]).suffix.lower() in {".md", ".rst", ".txt"}]
        if not prose:
            continue
        aliases.sort(key=lambda a: (a["branch"], a["path"], a["revision"]))
        rep = min(prose, key=lambda a: (
            not a["branch"].endswith("/"+a["path"].split("/")[1]), a["branch"], a["path"],
        ))
        require(all(a["bytes"] == rep["bytes"] for a in aliases), "blob alias length mismatch")
        tier = classify(aliases, old_blobs)
        inventory.append({"git_blob_sha1": h, "representative": rep, "aliases": aliases,
                          "tier": tier, "prose_occurrences": len(prose), "rights_cleared": False,
                          "admitted": False})
        counts[tier].update(unique_blobs=1, branch_path_occurrences=len(prose),
                            unique_bytes=rep["bytes"], occurrence_bytes=len(prose)*rep["bytes"])
    require(len(inventory) == sum(c["unique_blobs"] for c in counts.values()), "inventory count")
    selected, deferred = [], []
    selected_bytes = 0
    candidates = sorted((r for r in inventory if r["tier"] in {"notebook_review", "prose_review"}),
                        key=lambda r: (r["tier"] != "notebook_review",
                                       r["representative"]["root_hint"], r["git_blob_sha1"]))
    # A bounded development pass, not a silent truncation.
    for r in candidates:
        n = r["representative"]["bytes"]
        if len(selected) < 1000 and selected_bytes+n <= 40_000_000:
            selected.append(r)
            selected_bytes += n
        else:
            deferred.append(r)
    require(len(selected)+len(deferred) == len(candidates), "scan selection conservation")
    tok = load_tokenizer()
    ledger, comparison = [], []
    by_source = Counter()

    def fetch(r):
        return get_blob(r["representative"], r["git_blob_sha1"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, raw in zip(selected, pool.map(fetch, selected), strict=True):
            rep = row["representative"]
            by_source.update(documents_fetched=1, raw_bytes=len(raw))
            rec = {"source": rep, "git_blob_sha1": row["git_blob_sha1"],
                   "source_sha256": sha(raw), "root_hint": rep["root_hint"],
                   "tier": row["tier"], "rights_cleared": False, "admitted": False}
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                rec["disposition"] = "invalid_utf8"
                by_source["invalid_utf8"] += 1
                ledger.append(rec)
                continue
            rec["raw_tokens"] = len(tok.encode(text, add_special_tokens=False).ids)
            by_source["raw_tokens"] += rec["raw_tokens"]
            clean, reason, metrics = scrub(text, Path(rep["path"]).suffix)
            rec["scrub_metrics"] = metrics
            if reason:
                rec["disposition"] = reason
                by_source["scrub_rejected_documents"] += 1
            else:
                h, nk = sha(clean.encode()), normalized_key(clean)
                matches = sorted(old_exact[h] | old_norm[nk])
                n = len(tok.encode(clean, add_special_tokens=False).ids)
                rec.update(scrubbed_sha256=h, normalized_sha256=nk, scrubbed_tokens=n,
                           prior_comparison_matches=matches,
                           disposition="prior_overlap_hold" if matches else "prose_review_required")
                by_source.update(scrubbed_documents=1, scrubbed_tokens=n)
                comparison.append((row["git_blob_sha1"], clean))
            ledger.append(rec)
    dup = duplicate_candidates(comparison)
    index = {r["git_blob_sha1"]: r for r in ledger}
    require(len(index) == len(ledger) == len(selected), "scan identity conservation")
    held = {h for h, r in index.items() if r.get("prior_comparison_matches")}
    omitted = set()
    for group in dup["normalized_exact_groups"]:
        if set(group) & held:
            held.update(group)
        elif len({index[h]["root_hint"] for h in group}) == 1 and len({
            index[h]["scrubbed_sha256"] for h in group
        }) == 1:
            omitted.update(sorted(group)[1:])
        else:
            held.update(group)
    roots = defaultdict(list)
    path_versions = defaultdict(list)
    for h, r in index.items():
        if h not in held | omitted and r.get("scrubbed_tokens"):
            roots[r["root_hint"]].append(r)
            path_versions[(r["root_hint"], r["source"]["path"])].append(h)
    unique = sum(r["scrubbed_tokens"] for v in roots.values() for r in v)
    version_groups = [{"root_hint": k[0], "path": k[1], "members": sorted(v),
                       "disposition": "version_lineage_review"}
                      for k, v in sorted(path_versions.items()) if len(v) > 1]
    root_caps = [{"views": cap, "tokens": sum(sum(sorted(
        (r["scrubbed_tokens"] for r in v), reverse=True)[:cap]) for v in roots.values())}
        for cap in (1, 2, 4, 8)]
    out.mkdir(parents=True, exist_ok=False)
    write_parts(out, "branch-inventory", branches)
    for tier in sorted(counts):
        write_parts(out, "tree-"+tier, [r for r in inventory if r["tier"] == tier])
    write_parts(out, "deferred", deferred)
    write_parts(out, "version-groups", version_groups)
    (out / "content-index.jsonl").write_text("".join(json.dumps(r, sort_keys=True)+"\n" for r in ledger))
    (out / "duplicate-review.json").write_text(json.dumps(dup, indent=2, sort_keys=True)+"\n")
    receipt = {
        "schema": "dg.taste01.marin-logbooks.census.v1", "scope": "public_development_only",
        "pins_sha256": sha(pins_raw), "prior_archives": ARCHIVES, "recipe": RECIPE,
        "tokenizer_sha256": TOKENIZER_SHA, "tokenizer_revision": TOKENIZER_REV,
        "pinned_branches": len(branches), "branches_with_logbooks": sum(bool(b["logbooks_tree"]) for b in branches),
        "unique_scoped_trees": len(scoped), "scoped_blob_occurrences": occurrence_count,
        "distinct_scoped_blobs": len(aliases_by_sha), "prose_unique_blobs": len(inventory),
        "root_license_evidence_counts": dict(Counter(b["root_license_evidence"] for b in branches)),
        "inventory_counts": {k: dict(v) for k, v in sorted(counts.items())},
        "scan_counts": dict(by_source), "deferred_documents": len(deferred),
        "deferred_bytes": sum(r["representative"]["bytes"] for r in deferred),
        "normalized_same_root_byte_duplicates": len(omitted), "prior_or_normalized_held": len(held),
        "normalized_review_token_ceiling": unique, "provisional_root_groups": len(roots),
        "version_groups": len(version_groups), "within_wave_semantic_edges": len(dup["review_edges"]),
        "conditional_root_cap_envelope": root_caps,
        "cross_wave_semantic_overlap_checked": False, "prior_training_overlap_checked": False,
        "rights_cleared": False, "admitted_positions": 0,
        "members": {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())},
    }
    (out / "SUMMARY.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    for name in ARCHIVES:
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    run(a.out, {name: getattr(a, name) for name in ARCHIVES})
