"""Measure pinned public Git prose without executing or exporting source text."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

from taste_content import RECIPE, duplicate_candidates, normalized_key, scrub, sha

HERE = Path(__file__).resolve().parent
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TOKENIZER_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def get_blob(rep, oid):
    url = ("https://raw.githubusercontent.com/" + rep["repo"] + "/" + rep["revision"]
           + "/" + urllib.parse.quote(rep["path"], safe="/"))
    with urllib.request.urlopen(url, timeout=45) as response:
        raw = response.read(500001)
    if len(raw) != rep["bytes"] or len(raw) > 500000:
        raise ValueError("source byte length mismatch")
    git = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if git != oid:
        raise ValueError("Git blob hash mismatch")
    return raw


def load_tokenizer():
    import tokenizers
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download("HuggingFaceTB/SmolLM2-135M", "tokenizer.json",
                             revision=TOKENIZER_REV, token=False))
    if tokenizers.__version__ != "0.22.2" or sha(p.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("frozen tokenizer mismatch")
    return tokenizers.Tokenizer.from_file(str(p))


def run(out: Path, root_custody: Path | None):
    from evalmath_gate import load_custody, load_routing
    route = HERE / "evalmath-review" / "v2"
    _, binding = load_routing(route)
    samples = {(r["repo"], r["revision"], r["path"])
               for r in rows(HERE / "annotated" / "content-sample-01.jsonl")}
    if root_custody is not None:
        held, canonical, custody_sha = load_custody(root_custody, binding)
        # Requires an explicit exhaustive map, not merely an exclusion list.
        custody = json.loads(root_custody.read_bytes())
        root_map = custody.get("canonical_root_by_hint", {})
        all_hints = {r["root_hint"] for r in rows(route / "root-hints.jsonl")}
        if set(root_map) != all_hints or not all(isinstance(v, str) and v for v in root_map.values()):
            raise ValueError("private custody needs exhaustive canonical root map")
        held |= {h for h, c in root_map.items() if c in canonical}
    else:
        held, custody_sha = set(), None
    tok = load_tokenizer()
    ledger = []
    compare = []
    counts = Counter()
    selected = []
    for path in sorted(route.glob("*.jsonl")):
        if path.name == "root-hints.jsonl":
            continue
        for row in rows(path):
            if root_custody is not None:
                if row["tier"] not in {"p0_general_method", "p1_method"} or set(row["root_hints"]) & held:
                    continue
                rep = row["representative"]
            else:
                # Only already inspected files and previously exposed priority
                # roots. No public inspection of provisional confirmation roots.
                hits = [a for a in row["aliases"] if (a["repo"], a["revision"], a["path"]) in samples]
                if hits:
                    rep = hits[0]
                elif row["tier"] in {"p0_general_method", "p1_method"} and row["development_exposed"]:
                    rep = row["representative"]
                else:
                    continue
            selected.append((row, rep))
    if not selected:
        raise ValueError("empty scan population")
    for row, rep in selected:
        raw = get_blob(rep, row["git_blob_sha1"])
        counts["documents_fetched"] += 1
        counts["raw_utf8_bytes"] += len(raw)
        rec = {"source": rep, "git_blob_sha1": row["git_blob_sha1"],
               "source_sha256": sha(raw), "root_hints": row["root_hints"],
               "routing_tier": row["tier"], "admitted": False}
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            rec["disposition"] = "invalid_utf8"
            counts["invalid_utf8"] += 1
            ledger.append(rec)
            continue
        n_raw = len(tok.encode(text, add_special_tokens=False).ids)
        counts["raw_tokens"] += n_raw
        rec["raw_tokens"] = n_raw
        rec["source_lines"] = len(text.splitlines())
        clean, reason, metrics = scrub(text, Path(rep["path"]).suffix)
        rec.update(scrub_metrics=metrics, scrub_disposition=reason or "prose_review_required")
        if clean is None:
            counts["scrub_rejected_documents"] += 1
            counts["scrub_rejected_raw_tokens"] += n_raw
        else:
            n = len(tok.encode(clean, add_special_tokens=False).ids)
            rec.update(scrubbed_sha256=sha(clean.encode()), normalized_sha256=normalized_key(clean),
                       scrubbed_tokens=n, scrubbed_utf8_bytes=len(clean.encode()))
            counts["scrubbed_documents"] += 1
            counts["scrubbed_tokens"] += n
            # Held and custom-licensed sources remain review-only. Include their
            # fingerprints in discovery, never treat similarity as permission.
            compare.append((row["git_blob_sha1"], clean))
        ledger.append(rec)
    dup = duplicate_candidates(compare)
    # Exact-normalized token accounting uses one deterministic representative,
    # without promoting it. Semantic edges require adjudication.
    drop = {x for g in dup["normalized_exact_groups"] for x in g[1:]}
    counts["normalized_duplicate_documents"] = len(drop)
    counts["normalized_unique_tokens"] = sum(r.get("scrubbed_tokens", 0) for r in ledger
                                             if r["git_blob_sha1"] not in drop)
    counts["semantic_review_edges"] = len(dup["review_edges"])
    counts["scrubbed_priority_tokens"] = sum(r.get("scrubbed_tokens", 0) for r in ledger
        if r["routing_tier"] in {"p0_general_method", "p1_method"})
    counts["scrubbed_held_tokens"] = counts["scrubbed_tokens"] - counts["scrubbed_priority_tokens"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "content-index.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in ledger))
    (out / "duplicate-review.json").write_text(json.dumps(dup, indent=2, sort_keys=True) + "\n")
    summary = {"schema": "dg.taste01.content-census.v3", "recipe": RECIPE,
               "scope": "private_nonheld_priority" if root_custody else "public_development_exposed_only",
               "routing_sha256": binding, "root_custody_sha256": custody_sha,
               "tokenizer_sha256": TOKENIZER_SHA, "tokenizer_revision": TOKENIZER_REV,
               "counts": dict(counts), "semantic_equivalence_certified": False,
               "rights_cleared": False, "admitted_positions": 0,
               "members": {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())}}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root-custody", type=Path)
    args = p.parse_args()
    run(args.out, args.root_custody)
