"""Replay the expanded frontier index from regular Git files.

The source index and selected rows are immutable. Full or bounded replay
checks upstream compressed bytes, source task roots, text and token counts.
Unverified reasoning traces remain unverified. Review-only by default.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_frontier_scale import complete
from audit_openthoughts3_reserve import project, sha
from audit_wholesale_sources import digest
from collect_candidates import PartWriter
from harvest_public_code import tokenizer
from replay_public_handoff import approval_for, cleared, source_row
from replay_remaining_lanes import public_file
from stage_first_tranche import review_path, validate_parts

HERE = Path(__file__).resolve().parent
ROOT = HERE / "frontier-scale-index"
COMPRESSED_SHA = "7344793a794e92ac028e351452736ce8723ed67f6af9ce959a726dcf0d7281b6"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def load_index():
    receipt = json.loads((ROOT / "receipt.json").read_text())
    pins = json.loads((ROOT / "source-pins.json").read_text())
    path = ROOT / "selected-rows.jsonl.gz"
    if (digest(path) != COMPRESSED_SHA or digest(ROOT / "source-pins.json") != receipt["source_pins_sha256"]
            or receipt["tokenizer_sha256"] != TOKENIZER_SHA
            or digest(HERE / "frontier-scale-plan.json") != receipt["plan_sha256"]):
        raise ValueError("frontier source index mismatch")
    roots, hashes = set(), set()
    rows = []
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for line in f:
            h.update(line)
            row = json.loads(line)
            if row["root"] in roots or row["text_sha256"] in hashes:
                raise ValueError("duplicate root or text in globally deduplicated index")
            roots.add(row["root"])
            hashes.add(row["text_sha256"])
            rows.append(row)
    if (h.hexdigest() != receipt["selected_index_sha256"]
            or sum(row["positions"] for row in rows) != receipt["counts"]["selected_positions"]
            or len(rows) != receipt["counts"]["selected_rows"]):
        raise ValueError("frontier index accounting mismatch")
    return receipt, pins, rows


def replay(work, approval, max_positions, max_documents, domain):
    import pyarrow.parquet as pq

    receipt, pins, rows = load_index()
    package = {
        "id": "frontier_scale", "lane": "frontier_reasoning",
        "manifest_sha256": receipt["selected_index_sha256"],
    }
    approved, review_sha = approval_for(approval, "frontier_scale", package)
    if approved:
        if approved.get("source_pins_sha256") != receipt["source_pins_sha256"]:
            raise ValueError("approval does not bind immutable source pins")
        if not approved.get("approved_source_labels"):
            raise ValueError("explicit source label approvals required")
        if max_documents is not None:
            raise ValueError("document-capped smoke is review-only")
    selected, chosen = defaultdict(dict), Counter()
    for row in sorted(rows, key=lambda x: sha("frontier-scale-replay:" + x["root"])):
        if domain and row["domain"] != domain:
            continue
        if approved and row["source_label"] not in approved["approved_source_labels"]:
            continue
        if max_positions is not None and chosen["positions"] + row["positions"] > max_positions:
            continue
        selected[row["member"]][row["row"]] = row
        chosen["positions"] += row["positions"]
        chosen["rows"] += 1
        if max_documents is not None and chosen["rows"] >= max_documents:
            break
    if not chosen["rows"]:
        raise ValueError("empty selected source")
    work.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix=".frontier-scale-", dir=work) as td:
        stage = Path(td) / "stage"
        writer = PartWriter(stage)
        for member in pins["members"]:
            expected = selected.pop(member["path"], {})
            if not expected:
                continue
            path = public_file(pins["repo"], pins["revision"], member["path"], member["sha256"], member["bytes"])
            ordinal = 0
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=128, columns=["domain", "source", "difficulty", "conversations"],
            ):
                for original in batch.to_pylist():
                    rec = expected.pop(ordinal, None)
                    current = ordinal
                    ordinal += 1
                    if rec is None:
                        continue
                    data, reason = project(original)
                    if (reason or data["root"] != rec["root"] or data["text_sha256"] != rec["text_sha256"]
                            or data["source_label"] != rec["source_label"] or data["domain"] != rec["domain"]
                            or not complete(data["text"])):
                        raise ValueError("frontier row identity mismatch")
                    n = len(tok.encode(data["text"], add_special_tokens=False).ids)
                    if n != rec["positions"]:
                        raise ValueError("frozen token count mismatch")
                    counts["scanned_positions"] += n
                    counts["scanned_rows"] += 1
                    row = source_row(
                        package, data["root"], "ot3-" + data["domain"], pins["repo"],
                        f"https://huggingface.co/datasets/{pins['repo']}", pins["revision"],
                        f"{member['path']}#row={current}", data["text"], "Apache-2.0",
                        parent_lane="frontier_reasoning", verification="unverified_public_trace",
                        source_label=data["source_label"],
                    )
                    if approved and not cleared(approved, row):
                        counts["review_hold_positions"] += n
                        continue
                    row.update({
                        "custody": "train" if approved else "candidate",
                        "rights_status": "cleared" if approved else "pending_review",
                        "review_receipt_sha256": review_sha, "frozen_tokenizer_positions": n,
                    })
                    writer.write(row)
                    counts["positions"] += n
                    counts["rows"] += 1
                if not expected:
                    break
            if expected:
                raise ValueError("selected rows missing from original parquet")
        if selected or counts["scanned_rows"] != chosen["rows"] or counts["scanned_positions"] != chosen["positions"]:
            raise ValueError("incomplete source replay")
        if not counts["rows"]:
            raise ValueError("all selected rows held")
        writer.close()
        result = {
            "schema": "aleph.frontier-scale.replay.v1", "source": "frontier_scale",
            "mode": "train_candidate" if approved else "review_candidate", "counts": dict(counts),
            "manifest_sha256": package["manifest_sha256"], "source_pins_sha256": receipt["source_pins_sha256"],
            "review_receipt_sha256": review_sha, "max_positions": max_positions,
            "max_documents": max_documents, "domain": domain, "token_counts_rechecked": True,
            "admitted_positions": 0, "training_ready": False,
        }
        validate_parts(stage, result)
        (stage / "COMPLETE.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        slug = "frontier-scale-" + (review_sha[:12] if approved else "review")
        slug += f"-{domain or 'all'}-p{max_positions or 'all'}-d{max_documents or 'all'}"
        target = work / ("candidates" if approved else "review_candidates") / package["lane"] / slug
        if target.exists():
            if digest(target / "COMPLETE.json") != digest(stage / "COMPLETE.json"):
                raise FileExistsError("completed stage differs")
            validate_parts(target, result)
        else:
            if approved:
                review_path(work, approval, review_sha)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(stage, target)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--approval", type=Path)
    p.add_argument("--max-positions", type=int)
    p.add_argument("--max-documents", type=int)
    p.add_argument("--domain", choices=("math", "science"))
    a = p.parse_args()
    replay(a.work, a.approval, a.max_positions, a.max_documents, a.domain)
