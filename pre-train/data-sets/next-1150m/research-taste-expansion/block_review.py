"""Review already-exposed v4 prose at block and source-root level.

Re-fetch pinned source bytes, verify raw/scrub hashes and frozen token counts.
Emit only review metadata. No scientific/rights adjudication or admission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from content_scan import get_blob, load_tokenizer
from taste_content import RECIPE, scrub

ARTIFACT_SHA = "5027bb4d49de94cf96bea9931f66bb0b737cf319fdcf27c391126f1d7923438c"
FACETS = {
    "hypothesis_rivals": r"\bhypothes[ei]s\b|\brival explanations?\b|\bfalsif(?:y|iable|ication)\b",
    "experimental_design": r"\brandomi[sz]\w*\b|\bablations?\b|\bexperimental units?\b|\bfactorial\b",
    "statistical_validity": r"\bconfound\w*\b|\bmultiplicity\b|\bconfidence intervals?\b|\btype i error\b",
    "evidence_fidelity": r"\bprovenance\b|\bprimary sources?\b|\bclaim.to.source\b|\bevidence ledger\b",
    "identifiability": r"\bidentifiab\w*\b|\baliased\b|\bnonidentifiab\w*\b|\bobservational equivalen\w*\b",
    "negative_results": r"\bfailed replication\b|\bnegative results?\b|\bnull results?\b|\bfailure modes?\b",
    "resource_tradeoffs": r"\bcompute budget\b|\bcost trade.off\b|\bsample efficiency\b|\bpower analysis\b",
    "reproducibility": r"\bpreregister\w*\b|\bpre.register\w*\b|\bheld.out\b|\breproducib\w*\b",
    "adaptive_evaluation": r"\bsequential (?:test|design|analysis)\b|\binterim analyses?\b|\bpost.selection\b",
}
PATTERNS = {name: re.compile(expr, re.I) for name, expr in FACETS.items()}
OPS = re.compile(
    r"\b(?:installation|configure|setup|authentication|deployment|api endpoint|"
    r"environment variable|command.line|tool invocation|pip install|docker|api key)\b", re.I,
)
DOMAIN = re.compile(
    r"\b(?:clinical|patient|genom\w*|protein|chemical|molecular|bioinformatics|"
    r"medical|pathogen|pharma\w*|metabolic|oncology|therapeutic)\b", re.I,
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def analyze_blocks(text, tokenizer):
    # Preserve exact block bytes (except split delimiter); never conflate signs.
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", text) if b.strip()]
    records = []
    for i, b in enumerate(blocks):
        words = len(WORD.findall(b))
        if words < 24:
            continue
        facets = sorted(k for k, pattern in PATTERNS.items() if pattern.search(b))
        records.append({
            "ordinal": i, "sha256": sha(b.encode()), "words": words,
            "standalone_tokens": len(tokenizer.encode(b, add_special_tokens=False).ids),
            "facets": facets, "operational_cue": bool(OPS.search(b)),
            "domain_cue": bool(DOMAIN.search(b)),
        })
    return records


def route(blocks):
    facets = Counter(f for b in blocks for f in b["facets"])
    n = len(blocks)
    evidence = sum(bool(b["facets"]) for b in blocks)
    ops = sum(b["operational_cue"] for b in blocks)
    domain = sum(b["domain_cue"] for b in blocks)
    if n == 0:
        tag = "short_block_review"
    elif ops * 2 >= n:
        tag = "operational_review"
    elif domain * 2 >= n:
        tag = "domain_transfer_review"
    elif len(facets) >= 3 and evidence >= 3:
        tag = "general_method_priority"
    elif facets:
        tag = "mixed_method_review"
    else:
        tag = "other_content_review"
    return tag, dict(sorted(facets.items())), evidence, ops, domain


def write_shards(out, name, entries, identity_key, limit=100):
    require(limit > 0, "invalid shard limit")
    identities = [json.dumps(r[identity_key], sort_keys=True) for r in entries]
    require(len(set(identities)) == len(identities), "duplicate row identities")
    paths = []
    for i in range(0, len(entries), limit):
        path = out / f"{name}-{i//limit:03}.jsonl"
        payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in entries[i:i+limit])
        with path.open("x", encoding="utf-8") as f:
            f.write(payload)
        paths.append(path)
    recovered = []
    for path in paths:
        chunk = [json.loads(line) for line in path.read_bytes().splitlines()]
        require(0 < len(chunk) <= limit, "shard row limit violated")
        recovered.extend(chunk)
    require(recovered == entries, "shard readback conservation failure")
    require(len({sha(path.read_bytes()) for path in paths}) == len(paths), "repeated shard payload")
    return {"rows": len(entries), "shards": len(paths), "max_rows_per_shard": limit,
            "identity_key": identity_key}


def run(artifact: Path, out: Path):
    require(sha(artifact.read_bytes()) == ARTIFACT_SHA, "artifact hash mismatch")
    with ZipFile(artifact) as z:
        summary_raw = z.read("SUMMARY.json")
        summary = json.loads(summary_raw)
        for name, digest in summary["members"].items():
            require(sha(z.read(name)) == digest, "member hash mismatch")
        records = [json.loads(line) for line in z.read("content-index.jsonl").splitlines()]
        dup = json.loads(z.read("duplicate-review.json"))
    require(summary["recipe"] == RECIPE and summary["scope"] == "public_provisional_nonheld_priority",
            "wrong source census or recipe")
    by_id = {r["git_blob_sha1"]: r for r in records}
    require(len(by_id) == len(records) == summary["counts"]["documents_fetched"], "source population")
    # Exact cleaned bytes and one root hint are necessary for queue consolidation.
    omit = set()
    for group in dup["normalized_exact_groups"]:
        require(len({by_id[h]["scrubbed_sha256"] for h in group}) == 1, "nonexact normalized group")
        require(len({tuple(by_id[h]["root_hints"]) for h in group}) == 1, "cross-root normalized group")
        omit.update(sorted(group)[1:])
    selected = [r for r in records if r.get("scrubbed_sha256") and r["git_blob_sha1"] not in omit]
    require(sum(r["scrubbed_tokens"] for r in selected) == summary["counts"]["normalized_unique_tokens"],
            "token conservation")
    tok = load_tokenizer()

    def fetch(row):
        raw = get_blob(row["source"], row["git_blob_sha1"])
        require(sha(raw) == row["source_sha256"], "raw source digest")
        return raw

    result = []
    groups = defaultdict(list)
    totals = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, raw in zip(selected, pool.map(fetch, selected), strict=True):
            clean, reason, _ = scrub(raw.decode("utf-8"), Path(row["source"]["path"]).suffix)
            require(reason is None and clean is not None, "scrub result drift")
            require(sha(clean.encode()) == row["scrubbed_sha256"], "scrub digest drift")
            require(len(tok.encode(clean, add_special_tokens=False).ids) == row["scrubbed_tokens"],
                    "scrub token count drift")
            blocks = analyze_blocks(clean, tok)
            tag, facets, evidence, ops, domain = route(blocks)
            doc = {
                "source": row["source"], "git_blob_sha1": row["git_blob_sha1"],
                "source_sha256": row["source_sha256"], "scrubbed_sha256": row["scrubbed_sha256"],
                "root_hints": row["root_hints"], "scrubbed_tokens": row["scrubbed_tokens"],
                "routing_tier": row["routing_tier"], "review_route": tag,
                "facets": facets, "long_blocks": len(blocks), "evidence_blocks": evidence,
                "operational_cue_blocks": ops, "domain_cue_blocks": domain,
                "blocks": blocks, "review_status": "heuristic_content_metadata",
                "rights_cleared": False, "admitted": False,
            }
            result.append(doc)
            totals[tag].update(documents=1, tokens=row["scrubbed_tokens"], long_blocks=len(blocks))
            for b in blocks:
                groups[b["sha256"]].append({
                    "blob": row["git_blob_sha1"], "root_hints": row["root_hints"],
                    "repo": row["source"]["repo"], "ordinal": b["ordinal"],
                    "standalone_tokens": b["standalone_tokens"],
                })
    repeated = []
    for h, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        require(len({m["standalone_tokens"] for m in members}) == 1, "block token drift")
        roots = {tuple(m["root_hints"]) for m in members}
        repos = {m["repo"] for m in members}
        repeated.append({
            "block_sha256": h, "members": members, "cross_root_hint": len(roots) > 1,
            "cross_repo": len(repos) > 1, "review_only": True,
            "repeated_standalone_tokens": (len(members)-1)*members[0]["standalone_tokens"],
        })
    # Per-root review coverage; prioritize diverse evidence within a root, no
    # automatic root merging or deletion based on a cue score.
    roots = defaultdict(list)
    for r in result:
        roots[tuple(r["root_hints"])].append(r)
    root_queue = []
    for hint, docs in sorted(roots.items()):
        ordered = sorted(docs, key=lambda r: (
            r["review_route"] != "general_method_priority", -len(r["facets"]),
            -r["evidence_blocks"], r["scrubbed_tokens"], r["git_blob_sha1"],
        ))
        root_queue.append({
            "root_hints": hint, "documents": len(docs),
            "tokens": sum(r["scrubbed_tokens"] for r in docs),
            "ranked_blob_ids": [r["git_blob_sha1"] for r in ordered],
            "facet_union": sorted({f for r in docs for f in r["facets"]}),
            "lineage_verified": False,
        })
    require(sum(x["tokens"] for x in totals.values()) == summary["counts"]["normalized_unique_tokens"],
            "route token conservation")
    out.mkdir(parents=True, exist_ok=False)
    # Convert root hint tuples to lists before exact JSON readback comparison.
    for row in root_queue:
        row["root_hints"] = list(row["root_hints"])
    partitions = {
        "content-annotations": write_shards(out, "content-annotations", result, "git_blob_sha1"),
        "repeated-blocks": write_shards(out, "repeated-blocks", repeated, "block_sha256"),
        "root-queue": write_shards(out, "root-queue", root_queue, "root_hints"),
    }
    receipt = {
        "schema": "dg.taste01.block-review.v2", "source_artifact_sha256": ARTIFACT_SHA,
        "shard_partitions": partitions,
        "census_summary_sha256": sha(summary_raw), "recipe": RECIPE,
        "documents_reverified": len(result), "root_hint_groups": len(root_queue),
        "counts_by_review_route": {k: dict(v) for k, v in sorted(totals.items())},
        "long_blocks": sum(len(r["blocks"]) for r in result),
        "repeated_block_groups": len(repeated),
        "cross_root_repeated_groups": sum(r["cross_root_hint"] for r in repeated),
        "cross_repo_repeated_groups": sum(r["cross_repo"] for r in repeated),
        "repeated_standalone_tokens": sum(r["repeated_standalone_tokens"] for r in repeated),
        "token_boundary_warning": "Standalone block counts are not additive document-token savings.",
        "semantic_equivalence_certified": False, "rights_cleared": False, "admitted_positions": 0,
        "members": {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())},
    }
    (out / "SUMMARY.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    run(args.artifact, args.out)
