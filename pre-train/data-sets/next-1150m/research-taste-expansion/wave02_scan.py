"""Development-only byte/token census for the four MIT-root wave-02 sources."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from content_scan import TOKENIZER_REV, TOKENIZER_SHA, get_blob, load_tokenizer
from taste_content import RECIPE, duplicate_candidates, normalized_key, scrub, sha

HERE = Path(__file__).resolve().parent
OLD_SHA = "5027bb4d49de94cf96bea9931f66bb0b737cf319fdcf27c391126f1d7923438c"
ELIGIBLE = {"method_review", "manual_review"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_wave(directory):
    receipt_raw = (directory / "RECEIPT.json").read_bytes()
    receipt = json.loads(receipt_raw)
    pins = {x["repo"]: x["revision"] for x in receipt["new_pins"]}
    counts = defaultdict(Counter)
    seen, selected = set(), []
    members = {}
    # Review annotations are separate from tree inventory shards.
    paths = [p for tier in sorted(receipt["counts"])
             for p in sorted(directory.glob(tier + "-[0-9][0-9][0-9].jsonl"))]
    require(len(paths) == len(set(paths)), "duplicate inventory shard")
    for path in paths:
        raw = path.read_bytes()
        members[path.name] = sha(raw)
        for line in raw.splitlines():
            row = json.loads(line)
            h, rep, tier = row["git_blob_sha1"], row["representative"], row["tier"]
            require(h not in seen, "duplicate wave blob")
            seen.add(h)
            require(path.name.startswith(tier + "-"), "wrong tier")
            require(rep in row["aliases"] and pins.get(rep["repo"]) == rep["revision"], "bad representative")
            require(row["admitted"] is False and row["file_rights_status"] == "unreviewed", "wrong custody")
            require(all(a["bytes"] == row["bytes"] for a in row["aliases"]), "alias size mismatch")
            c = counts[tier]
            c.update(unique_blobs=1, prose_paths=row["new_prose_paths"], unique_bytes=row["bytes"],
                     raw_path_bytes=row["bytes"]*row["new_prose_paths"])
            if tier in ELIGIBLE:
                require(not set(row["flags"]) & {
                    "prior_four_tree_alias", "eval_alias", "trace_prompt_or_data_alias",
                    "cross_repository_alias", "operational_alias",
                }, "held alias entered review")
                require(rep["bytes"] >= 128 and len(row["root_hints"]) == 1, "invalid review row")
                selected.append(row)
    require({k: dict(v) for k, v in counts.items()} == receipt["counts"], "wave accounting mismatch")
    require(len(seen) == receipt["new_distinct_prose_blobs"], "wave blob count")
    require(sum(c["prose_paths"] for c in counts.values()) == receipt["new_prose_paths"], "wave path count")
    binding = sha(json.dumps([sha(receipt_raw), members], sort_keys=True).encode())
    return selected, binding


def load_prior(artifact):
    require(sha(artifact.read_bytes()) == OLD_SHA, "prior artifact hash mismatch")
    with ZipFile(artifact) as z:
        summary = json.loads(z.read("SUMMARY.json"))
        for name, digest in summary["members"].items():
            require(sha(z.read(name)) == digest, "prior artifact member mismatch")
        old = [json.loads(line) for line in z.read("content-index.jsonl").splitlines()]
    exact, normalized = defaultdict(list), defaultdict(list)
    for row in old:
        if row.get("scrubbed_sha256"):
            exact[row["scrubbed_sha256"]].append(row["git_blob_sha1"])
            normalized[row["normalized_sha256"]].append(row["git_blob_sha1"])
    return exact, normalized


def run(out, prior):
    selected, binding = load_wave(HERE / "wave-02")
    old_exact, old_normalized = load_prior(prior)
    tok = load_tokenizer()

    def fetch(row):
        return get_blob(row["representative"], row["git_blob_sha1"])

    ledger, comparison = [], []
    counts = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, raw in zip(selected, pool.map(fetch, selected), strict=True):
            rep = row["representative"]
            c = counts[rep["repo"]]
            c.update(documents_fetched=1, raw_bytes=len(raw))
            rec = {"source": rep, "git_blob_sha1": row["git_blob_sha1"],
                   "source_sha256": sha(raw), "root_hints": row["root_hints"], "tier": row["tier"],
                   "rights_status": "file_review_pending", "admitted": False}
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                rec["disposition"] = "invalid_utf8"
                c["invalid_utf8"] += 1
                ledger.append(rec)
                continue
            rec["raw_tokens"] = len(tok.encode(text, add_special_tokens=False).ids)
            c["raw_tokens"] += rec["raw_tokens"]
            clean, reason, metrics = scrub(text, Path(rep["path"]).suffix)
            rec["scrub_metrics"] = metrics
            if reason:
                rec["disposition"] = reason
                c["scrub_rejected_documents"] += 1
            else:
                clean_sha, norm = sha(clean.encode()), normalized_key(clean)
                n = len(tok.encode(clean, add_special_tokens=False).ids)
                matches = sorted(set(old_exact.get(clean_sha, [])) | set(old_normalized.get(norm, [])))
                rec.update(scrubbed_sha256=clean_sha, normalized_sha256=norm, scrubbed_tokens=n,
                           prior_v4_comparison_matches=matches,
                           disposition="prior_v4_overlap_hold" if matches else "prose_review_required")
                c.update(scrubbed_documents=1, scrubbed_tokens=n)
                if matches:
                    c.update(prior_overlap_documents=1, prior_overlap_tokens=n)
                comparison.append((row["git_blob_sha1"], clean))
            ledger.append(rec)
    dup = duplicate_candidates(comparison)
    by_id = {r["git_blob_sha1"]: r for r in ledger}
    # Exact normalized groups require lineage review; calculate an illustrative
    # retained-token ceiling only after excluding all observed prior matches.
    held = {r["git_blob_sha1"] for r in ledger if r.get("prior_v4_comparison_matches")}
    dropped = set()
    for group in dup["normalized_exact_groups"]:
        available = sorted(set(group) - held)
        if any(h in held for h in group):
            held.update(group)
        else:
            dropped.update(available[1:])
    unique = sum(r.get("scrubbed_tokens", 0) for h, r in by_id.items() if h not in held | dropped)
    require(len(ledger) == len(selected), "document conservation")
    out.mkdir(parents=True, exist_ok=False)
    (out / "content-index.jsonl").write_text("".join(json.dumps(r, sort_keys=True)+"\n" for r in ledger))
    (out / "duplicate-review.json").write_text(json.dumps(dup, indent=2, sort_keys=True)+"\n")
    summary = {
        "schema": "dg.taste01.wave02-content.v1", "scope": "public_development_only",
        "routing_sha256": binding, "prior_v4_artifact_sha256": OLD_SHA,
        "recipe": RECIPE, "tokenizer_sha256": TOKENIZER_SHA, "tokenizer_revision": TOKENIZER_REV,
        "counts_by_source": {k: dict(v) for k, v in counts.items()},
        "counts": dict(sum(counts.values(), Counter())),
        "normalized_unique_tokens_after_observed_prior_holds": unique,
        "normalized_duplicate_documents": len(dropped), "prior_held_documents": len(held),
        "semantic_review_edges_within_wave": len(dup["review_edges"]),
        "cross_wave_semantic_overlap_checked": False, "prior_training_corpus_checked": False,
        "rights_cleared": False, "admitted_positions": 0,
        "members": {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())},
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    args = p.parse_args()
    run(args.out, args.prior)
