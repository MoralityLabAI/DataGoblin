"""Private reviewed-source candidate staging; no training or network publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collect_candidates import PartWriter, collect_git, reviewed_manifest
from content_authorization import authorize_content, load_private_content
from evalmath_gate import authorize_spec, load_custody, load_routing
from taste_content import RECIPE, normalized_key, scrub

TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
CAP = 16 * 1024 * 1024
PROSE = {".md", ".rst", ".txt"}
BLOCK = re.compile(
    r"(?i)(?:^|/)(?:tests?|evals?|benchmarks?|heldout|sealed|fixtures?|answers?|"
    r"solutions?|prompts?|datasets?|vendor|generated)(?:[._/-]|$)"
)
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class ScrubWriter:
    def __init__(self, out, tok, seen, kind, reviewed):
        self.inner = PartWriter(out, limit=CAP)
        self.tok, self.seen, self.kind = tok, seen, kind
        self.stats = Counter()
        self.reviewed = reviewed

    def write(self, row):
        self.stats["scanned"] += 1
        if not row:
            self.stats["empty"] += 1
            return
        if self.kind == "git" and (Path(row["source_path"]).suffix.lower() not in PROSE
                                   or BLOCK.search(row["source_path"])):
            self.stats["nonprose_or_eval_path"] += 1
            return
        reviewed = self.reviewed.get((row["source_repo"], row["source_revision"], row["source_path"]))
        if reviewed is None or reviewed["source_sha256"] != row["source_sha256"]:
            raise ValueError("candidate differs from reviewed source")
        self.stats["raw_tokens"] += len(self.tok.encode(row["text"], add_special_tokens=False).ids)
        text, reason, _ = scrub(row["text"], Path(row["source_path"]).suffix)
        if reason:
            raise ValueError("reviewed source unexpectedly rejected: " + reason)
        clean_sha = digest(text.encode("utf-8"))
        if clean_sha != reviewed["scrubbed_sha256"]:
            raise ValueError("candidate differs from reviewed scrub")
        key = normalized_key(text)
        n = len(self.tok.encode(text, add_special_tokens=False).ids)
        if n < 32:
            self.stats["too_few_tokens"] += 1
            return
        if n != reviewed["scrubbed_tokens"]:
            raise ValueError("candidate token count differs from census")
        self.stats["scrubbed_tokens"] += n
        row = dict(row, text=text, scrubbed_sha256=clean_sha, scrub_recipe=RECIPE)
        line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
        if len(line) > CAP:
            self.stats["oversize_row"] += 1
            return
        if not self.seen.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount:
            self.stats["duplicate_clean_text"] += 1
            return
        self.inner.write(row)
        self.stats["retained_rows"] += 1
        self.stats["retained_utf8_bytes"] += len(text.encode())
        self.stats["candidate_tokens"] += n


def run(a):
    from tokenizers import Tokenizer

    if digest(a.tokenizer.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("wrong frozen tokenizer")
    tok = Tokenizer.from_file(str(a.tokenizer))
    reviews = sorted(a.reviews.glob("*.json"))
    if not reviews:
        raise ValueError("no reviewed manifests")
    specs = [reviewed_manifest(p) for p in reviews]
    slugs = [s["slug"] for s, _ in specs]
    if len(set(slugs)) != len(slugs):
        raise ValueError("duplicate reviewed slug")
    if any(s["lane"] != "research_taste" or not HEX40.fullmatch(s["revision"]) for s, _ in specs):
        raise ValueError("wrong lane/revision")
    eligible, routing_sha = load_routing(a.routing)
    held_hints, held_roots, custody_sha = load_custody(a.root_custody, routing_sha)
    root_map = json.loads(a.root_custody.read_bytes()).get("canonical_root_by_hint", {})
    if set(root_map) != set(eligible.values()) or not all(isinstance(x, str) and x for x in root_map.values()):
        raise ValueError("missing exhaustive reconciled canonical root map")
    held_hints |= {h for h, root in root_map.items() if root in held_roots}
    for spec, _ in specs:
        authorize_spec(spec, eligible, held_hints, held_roots)
    index, duplicates, summary_sha = load_private_content(a.content_census, routing_sha, custody_sha)
    expected = {key[3] for key, hint in eligible.items() if hint not in held_hints}
    if set(index) != expected:
        raise ValueError("private census must cover every nonheld eligible blob")
    reviewed, semantic_sha = authorize_content(specs, index, duplicates, a.semantic_review, summary_sha, root_map)
    batch = digest("\n".join([routing_sha, custody_sha, summary_sha, semantic_sha,
                              *(d for _, d in specs)]).encode())[:24]
    a.work.mkdir(parents=True, exist_ok=True)
    dest = a.work / "candidates" / "research_taste" / ("taste01-" + batch)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise ValueError("batch already exists; inspect existing receipt, never overwrite")
    stats = []
    with tempfile.TemporaryDirectory(prefix=".taste01-", dir=dest.parent) as td:
        tmp = Path(td)
        payload = tmp / "payload"
        seen = sqlite3.connect(tmp / "seen.sqlite")
        seen.execute("CREATE TABLE seen (sha TEXT PRIMARY KEY)")
        try:
            for spec, receipt in specs:
                slug = spec["slug"]
                kind = spec["kind"]
                # Each source gets a separate temporary writer; rename parts into
                # one globally numbered batch only after all sources complete.
                w = ScrubWriter(tmp / ("source-" + slug), tok, seen, kind, reviewed)
                if kind == "git":
                    collect_git(spec, receipt, a.checkouts / slug, w)
                else:
                    raise ValueError("unsupported source kind; use reviewed custom adapter")
                w.inner.close()
                seen.commit()
                payload.mkdir(exist_ok=True)
                offset = len(list(payload.glob("part-*.jsonl")))
                source_parts = []
                for i, part in enumerate(sorted(w.inner.directory.glob("part-*.jsonl"))):
                    name = f"part-{offset+i:06d}.jsonl"
                    part.rename(payload / name)
                    Path(str(part) + ".done").rename(payload / (name + ".done"))
                    source_parts.append({"path": name, "sha256": digest((payload / name).read_bytes())})
                stats.append({"source": spec["repo"], "revision": spec["revision"],
                              "review_sha256": receipt, "counts": dict(w.stats), "parts": source_parts})
            result = {"schema": "dg.taste01.candidate-census.v1", "batch": batch,
                      "tokenizer_sha256": TOKENIZER_SHA, "sources": stats,
                      "routing_sha256": routing_sha, "root_custody_sha256": custody_sha,
                      "content_summary_sha256": summary_sha, "semantic_review_sha256": semantic_sha,
                      "candidate_tokens": sum(s["counts"].get("candidate_tokens", 0) for s in stats),
                      "admitted_positions": 0, "cross_corpus_overlap_checked": False}
            (payload / "CENSUS.json").write_text(json.dumps(result, indent=2) + "\n")
            # Move within one filesystem. Existing admission reads only .done parts.
            payload.rename(dest)
        finally:
            seen.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reviews", "checkouts", "work", "tokenizer"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--routing", type=Path, default=Path(__file__).parent / "evalmath-review" / "v2")
    p.add_argument("--root-custody", type=Path, required=True)
    p.add_argument("--content-census", type=Path, required=True)
    p.add_argument("--semantic-review", type=Path, required=True)
    run(p.parse_args())
