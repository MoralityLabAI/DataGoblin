"""Matched-parent comparison of two audited DG-TASTE representations.

This produces a selection ledger, not admission-ready training data.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from taste_candidates import CONTEXT, SCHEMA, VIEW_CAP, require

from datagoblin.training_gym import taste_corpus as corpus

VERSION = "aleph.dg-taste-representation-comparison.v1"
INTERACTIVE = {5, 6, 7, 8}


def read_audit(path):
    raw = (path/"manifest.json").read_bytes()
    report = json.loads(raw)
    require(report["schema"] == SCHEMA and report["admitted_positions"] == 0, "expected pre-admission audit")
    require(report["context"] == CONTEXT and report["max_views_per_parent"] == VIEW_CAP, "geometry differs")
    inventory = path/"inventory.jsonl"
    require(corpus.file_summary(inventory) == report["inventory"], "inventory digest differs")
    with inventory.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    require(len({r["sha256"] for r in rows}) == len(rows), "duplicate inventory document")
    require(len(rows) == report["full_retokenized"]["documents"], "inventory document count differs")
    require(sum(r["aleph_tokens"] for r in rows) == report["full_retokenized"]["aleph_tokens"],
            "inventory token count differs")
    selected = [r for r in rows if r["strict_selected"]]
    expected = report["strict_context"]["selected"]
    require(len(selected) == expected["documents"] and sum(r["aleph_tokens"] for r in selected) == (
        expected["aleph_tokens"]), "strict selection totals differ")
    return report, rows, corpus.digest(raw)


def parents(rows):
    out = {}
    for row in rows:
        if row["lane"] != "research_trace":
            continue
        key = row["root"]
        require(key == f'dg-taste:{row["stage"]:02d}:{row["source_id"]}', "root identity differs")
        identity = (row["stage"], row["level"], row["source_sha256"])
        require(out.setdefault(key, identity) == identity, "parent identity differs")
    return out


def selection(rows):
    groups = defaultdict(list)
    tokens = set()
    for row in rows:
        if not row["strict_selected"]:
            continue
        require(row["lane"] == "research_trace" and row["disposition"] == "candidate", "wrong selected lane")
        require(32 <= row["aleph_tokens"] <= CONTEXT, "selected context violation")
        require(row["token_sha256"] not in tokens, "duplicate selected token sequence")
        tokens.add(row["token_sha256"])
        groups[row["root"]].append(row)
    require(all(len(items) <= VIEW_CAP for items in groups.values()), "root cap violation")
    return groups


def tally(groups):
    rows = [row for items in groups.values() for row in items]
    stages = defaultdict(Counter)
    for row in rows:
        stages[row["stage"]].update(documents=1, aleph_tokens=row["aleph_tokens"])
    for items in groups.values():
        stages[items[0]["stage"]]["roots"] += 1
    return {"roots": len(groups), "documents": len(rows), "aleph_tokens": sum(r["aleph_tokens"] for r in rows),
            "by_stage": {str(k): dict(v) for k, v in sorted(stages.items())}}


def compare(original, compact):
    universe = parents(original)
    alternative = parents(compact)
    interactive = {k for k, v in universe.items() if v[0] in INTERACTIVE}
    require(bool(interactive), "no original interactive roots")
    require(all(k in interactive and v == universe[k] for k, v in alternative.items()), "foreign compact parent")
    a, b = selection(original), selection(compact)
    original_interactive = {k: v for k, v in a.items() if k in interactive}
    require(set(b) <= interactive, "foreign compact selection")
    base = {k: v for k, v in a.items() if k not in interactive}
    # Prefer compact representation for interactive parents, keeping original
    # views only for parents where compact has no fitting selection.
    ledger, kept, seen = [], defaultdict(list), set()
    choices = Counter()
    for root in sorted(set(a) | set(b)):
        use_compact = root in b
        origin = "compact" if use_compact else "original"
        chosen = b[root] if use_compact else a[root]
        for row in chosen:
            if row["token_sha256"] in seen:
                choices["cross_representation_exact_duplicates"] += 1
                continue
            seen.add(row["token_sha256"])
            kept[root].append(row)
            ledger.append({"root": root, "representation": origin, "sha256": row["sha256"],
                           "token_sha256": row["token_sha256"], "aleph_tokens": row["aleph_tokens"],
                           "stage": row["stage"], "level": row["level"]})
        if root in kept:
            choices[origin+"_roots"] += 1
    result = {
        "source_interactive_roots": len(interactive), "compact_roots_with_any_projection": len(alternative),
        "original_interactive_strict": tally(original_interactive), "compact_interactive_strict": tally(b),
        "newly_covered_interactive_roots": len(set(b)-set(original_interactive)),
        "original_only_interactive_roots": len(set(original_interactive)-set(b)),
        "uncovered_by_either": len(interactive-set(original_interactive)-set(b)),
        "noninteractive_original_strict": tally(base), "original_full_strict": tally(a),
        "compact_first_with_original_fallback": tally(kept), "selection_accounting": dict(choices),
        "admitted_positions": 0, "training_ready": False,
        "status": "audit_selection_ledger_only",
        "note": "Coverage and token counts describe the audited representations, not measured learning utility.",
    }
    return result, ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    a, original, ah = read_audit(args.original)
    b, compact, bh = read_audit(args.compact)
    require(a["source_commit"] == b["source_commit"], "source generation differs")
    require(a["aleph_tokenizer"] == b["aleph_tokenizer"], "tokenizer differs")
    report, ledger = compare(original, compact)
    dest = args.output.resolve()
    require(not dest.exists(), "comparison exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".taste-compare-", dir=dest.parent) as tmp:
        out = Path(tmp)/"package"
        out.mkdir()
        with (out/"selection.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for row in ledger:
                f.write(corpus.canonical(row)+"\n")
        report.update(schema=VERSION, source_commit=a["source_commit"], original_audit_sha256=ah,
                      compact_audit_sha256=bh, selection=corpus.file_summary(out/"selection.jsonl"))
        (out/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        require(not dest.exists(), "destination appeared")
        out.rename(dest)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
