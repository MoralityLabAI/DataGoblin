"""Replay four measured waves jointly; export review metadata only."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_archive(path, expected):
    require(digest(path.read_bytes()) == expected["sha256"], "archive checksum mismatch")
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate archive members")
        summary = json.loads(archive.read("SUMMARY.json"))
        require(set(names) == set(summary["members"]) | {"SUMMARY.json"}, "member set mismatch")
        for name, value in summary["members"].items():
            require(digest(archive.read(name)) == value, "member checksum mismatch")
        rows = [json.loads(line) for line in archive.read("content-index.jsonl").splitlines()]
        dup = json.loads(archive.read("duplicate-review.json"))
    require(len(rows) == expected["documents"], "document count mismatch")
    require(len({r["git_blob_sha1"] for r in rows}) == len(rows), "duplicate document identity")
    require(all(r.get("admitted") is False for r in rows), "unexpected admission state")
    require(sum(r.get("raw_tokens", 0) for r in rows) == expected["raw_tokens"], "raw count mismatch")
    kept = {r["git_blob_sha1"]: r for r in rows if r.get("scrubbed_tokens", 0) > 0}
    require(len(kept) == expected["survivors"], "survivor count mismatch")
    require(sum(r["scrubbed_tokens"] for r in kept.values()) == expected["scrubbed_tokens"], "token count mismatch")
    require(len(dup["review_edges"]) == expected["within_wave_edges"], "edge count mismatch")
    for edge in dup["review_edges"]:
        require(edge["a"] in kept and edge["b"] in kept and edge["a"] != edge["b"], "invalid edge")
    return kept, dup["review_edges"]


def priority(edge):
    if (edge["tfidf_cosine"] >= .86 or edge["shingle_containment"] >= .80
            or edge["shingle_jaccard"] >= .65):
        return "lexical_first"
    return "latent_review"


def replay(records):
    from content_scan import get_blob, load_tokenizer
    from taste_content import duplicate_candidates, normalized_key, scrub

    tok = load_tokenizer()
    def fetch(item):
        _, row = item
        return get_blob(row["source"], row["git_blob_sha1"])

    texts = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (ident, row), raw in zip(records, pool.map(fetch, records), strict=True):
            require(digest(raw) == row["source_sha256"], "source digest drift: " + ident)
            text = raw.decode("utf-8")
            require(len(tok.encode(text, add_special_tokens=False).ids) == row["raw_tokens"], "raw token drift")
            clean, reason, _ = scrub(text, Path(row["source"]["path"]).suffix)
            require(clean is not None and reason is None, "scrub disposition drift: " + ident)
            require(digest(clean.encode()) == row["scrubbed_sha256"], "scrubbed digest drift: " + ident)
            require(normalized_key(clean) == row["normalized_sha256"], "normalized digest drift: " + ident)
            require(len(tok.encode(clean, add_special_tokens=False).ids) == row["scrubbed_tokens"], "token drift")
            texts.append((ident, clean))
    return duplicate_candidates(texts)


def run(manifest, archives, out, metadata_only=False):
    census = json.loads(manifest.read_bytes())
    records, within, counts = {}, [], {}
    for expected in census["archives"]:
        wave = expected["wave"]
        kept, edges = load_archive(archives[wave], expected)
        records.update({wave + ":" + ident: row for ident, row in kept.items()})
        counts[wave] = len(kept)
        within.extend(dict(edge, wave=wave, review_priority=priority(edge)) for edge in edges)
    require(len(records) == census["survivors"], "combined document count mismatch")
    within.sort(key=lambda e: (e["review_priority"] != "lexical_first", e["wave"], e["a"], e["b"]))
    strong_ids = {e["wave"] + ":" + e[k] for e in within if priority(e) == "lexical_first" for k in ("a", "b")}
    pairs = (sum(counts.values()) ** 2 - sum(n ** 2 for n in counts.values())) // 2
    cross, exact = [], []
    if not metadata_only:
        joint = replay(sorted(records.items()))
        cross = [dict(e, review_priority=priority(e)) for e in joint["review_edges"]
                 if e["a"].split(":", 1)[0] != e["b"].split(":", 1)[0]]
        exact = [g for g in joint["normalized_exact_groups"] if len({i.split(":", 1)[0] for i in g}) > 1]
    result = {
        "schema": "dg.taste01.cross-wave-review.v1", "census_sha256": digest(manifest.read_bytes()),
        "documents_by_wave": counts, "within_wave_priority": dict(Counter(e["review_priority"] for e in within)),
        "lexical_endpoint_documents": len(strong_ids),
        "lexical_endpoint_tokens": sum(records[i]["scrubbed_tokens"] for i in strong_ids),
        "cross_wave_pair_universe": pairs, "cross_wave_semantic_overlap_checked": not metadata_only,
        "cross_wave_review_edges": None if metadata_only else len(cross),
        "cross_wave_normalized_groups": None if metadata_only else len(exact),
        "cross_wave_priority": None if metadata_only else dict(Counter(e["review_priority"] for e in cross)),
        "semantic_equivalence_certified": False, "prior_training_overlap_checked": False,
        "rights_cleared": False, "admitted_positions": 0,
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("within-wave-priority.jsonl", within), ("cross-wave-review.jsonl", cross),
                       ("cross-wave-normalized-groups.jsonl", exact)):
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    result["members"] = {p.name: digest(p.read_bytes()) for p in sorted(out.iterdir())}
    (out / "SUMMARY.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    for name in ("v4", "wave02", "wave03", "marin"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, {n: getattr(args, n) for n in ("v4", "wave02", "wave03", "marin")},
                         args.out, args.metadata_only), indent=2))
