"""Release replacement, quarantine, hash and coverage accounting."""
import json

import pytest

from datagoblin.training_gym import taste_corpus as c
from datagoblin.training_gym import taste_release as r
from datagoblin.training_gym import taste_segments as s

INFO = {"kind": "fixture"}


def write(path, rows, stage, level, group):
    file = path/"data.jsonl"
    file.write_text("".join(c.canonical(x)+"\n" for x in rows), encoding="utf-8")
    return {"file": file.name, "stage": stage, "level": level, "group": group,
            "documents": len(rows), "tokens": sum(x["text_tokens"] for x in rows),
            "text_bytes": sum(len(x["text"].encode()) for x in rows), **c.file_summary(file)}


def source_fixture(path):
    path.mkdir()
    rows = []
    for i in range(12):
        text = c.canonical({"observation": {"id": str(i), "difficulty": 13},
                            "transcript": [{"request": {"kind": "finish"}}]})
        rows.append({"schema": c.VERSION, "split": "train", "stage": 7, "level": 13,
                     "source_id": str(i), "lane": "research_trace", "disposition": "oversized",
                     "sha256": c.digest(text.encode()), "text": text, "text_tokens": len(text)})
    group = "research_trace-oversized"
    shard = write(path, rows, 7, 13, group)
    meta = {"schema": c.VERSION, "split": "train", "tokenizer": INFO, "source_commit": "abc",
            "plan": [[7, 13]], "count_per_context_level": 1, "transfer_stream_length": 24,
            "totals": {"source_rows": 12, **{group+"_"+k: shard[k] for k in ("documents", "tokens", "text_bytes")}},
            "shards": [shard]}
    (path/"manifest.json").write_text(c.canonical(meta), encoding="utf-8")
    return rows


def segment_fixture(source, path, originals, drop=False, oversize=False):
    path.mkdir()
    rows = []
    for i, parent in enumerate(originals):
        if drop and i == 0:
            continue
        text = c.canonical({"input": str(i), "target": "x"*(200 if oversize and i == 0 else 1)})
        rows.append({"schema": s.VERSION, "split": "train", "stage": 7, "level": 13,
                     "source_id": parent["source_id"], "source_sha256": parent["sha256"], "turn": 0,
                     "part": 0, "parts": 1, "kind": "complete_request", "disposition": "candidate",
                     "sha256": c.digest(text.encode()), "text": text, "text_tokens": len(text)})
    shard = write(path, rows, 7, 13, "candidate")
    meta = {"schema": s.VERSION, "split": "train", "tokenizer": INFO, "source_commit": "abc",
            "source_manifest_sha256": c.digest((source/"manifest.json").read_bytes()),
            "source_policy": "all_interactive",
            "verification": "public_receipt_replay_and_exact_request_reconstruction",
            "totals": {"source_documents": len(rows), "verified_public_requests": len(rows)}, "shards": [shard]}
    (path/"manifest.json").write_text(c.canonical(meta), encoding="utf-8")


def test_replace_and_no_double_count(tmp_path):
    source, seg, out = (tmp_path/x for x in ("source", "segments", "out"))
    originals = source_fixture(source)
    segment_fixture(source, seg, originals)
    report = r.assemble([(source, seg)], out, len, INFO, 100)
    t = report["totals"]
    assert t["source_rows"] == t["replaced_parents"] == t["research_trace-candidate_documents"] == 12
    assert t["replaced_parent_tokens"] == t["source_tokens"]
    rows = [json.loads(line) for f in out.glob("*.jsonl") for line in f.read_text().splitlines()]
    assert all(x["origin"] == "segment" and x["text_tokens"] <= 100 for x in rows)
    assert {x["source_sha256"] for x in rows} == {x["sha256"] for x in originals}


def test_oversized_parent_quarantine(tmp_path):
    source, seg, out = (tmp_path/x for x in ("source", "segments", "out"))
    segment_fixture(source, seg, source_fixture(source), oversize=True)
    t = r.assemble([(source, seg)], out, len, INFO, 100)["totals"]
    assert t["replaced_parents"] == 11
    assert t["incomplete_replacements"] == t["research_trace-quarantine_documents"] == 1


def test_missing_or_corrupted_segment(tmp_path):
    source, seg = tmp_path/"source", tmp_path/"segments"
    segment_fixture(source, seg, source_fixture(source), drop=True)
    with pytest.raises(ValueError, match="missing segmented parent"):
        r.assemble([(source, seg)], tmp_path/"bad", len, INFO, 100)
    assert not (tmp_path/"bad").exists()
    (seg/"data.jsonl").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        r.assemble([(source, seg)], tmp_path/"bad2", len, INFO, 100)


def test_part_integrity():
    row = {"turn": 0, "part": 0, "parts": 2, "kind": "action"}
    with pytest.raises(ValueError, match="missing"):
        r.complete_parts([row])
    parts = [row, {**row, "part": 1, "kind": "certificate"}]
    r.complete_parts(parts, 1)
    with pytest.raises(ValueError, match="missing source request"):
        r.complete_parts(parts, 2)
