"""CPU-only adapter fixtures; real tokenizer and release are tested in CI."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from datagoblin.training_gym import taste_corpus as c
from datagoblin.training_gym import taste_recover as q

MODULE_DIR = Path(__file__).resolve().parents[2] / "pre-train" / "data-sets" / "next-1150m"


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_DIR))
    return importlib.import_module("taste_candidates")


class FixtureTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(ch)+1 for ch in text])


def make_release(path):
    path.mkdir()
    rows = []
    for i in range(7):
        text = str(i)*40 if i < 6 else "long"*600
        rows.append({"schema": q.VERSION, "split": "train", "stage": 7, "level": 13,
                     "lane": "research_trace", "disposition": "candidate", "source_id": "a"*32,
                     "source_sha256": "b"*64, "sha256": c.digest(text.encode()), "text_tokens": len(text),
                     "text": text, "kind": "certificate" if i < 5 else "action", "turn": i,
                     "origin": "segment"})
    group = "research_trace-candidate"
    file = path/"taste07-l13-research_trace-candidate.jsonl"
    file.write_text("".join(c.canonical(r)+"\n" for r in rows), encoding="utf-8")
    stats = {"documents": len(rows), "tokens": sum(r["text_tokens"] for r in rows),
             "text_bytes": sum(len(r["text"].encode()) for r in rows)}
    meta = {"schema": q.VERSION, "split": "train", "source_commit": "c"*40, "admission": "candidate_only",
            "tokenizer": {"kind": "fixture"}, "totals": {group+"_"+k: v for k, v in stats.items()},
            "shards": [{"file": file.name, **stats, **c.file_summary(file)}]}
    (path/"manifest.json").write_text(c.canonical(meta), encoding="utf-8")
    return rows, meta


def test_audit_and_review(adapter, tmp_path):
    source = tmp_path/"source"
    rows, meta = make_release(source)
    audit = tmp_path/"audit"
    report = adapter.export(source, audit, FixtureTokenizer(), len, meta["tokenizer"], "fixture", "c"*40)
    assert report["full_retokenized"]["documents"] == 7
    assert report["strict_context"]["selected"]["documents"] == 4
    assert report["strict_context"]["eligible_documents"] == 6
    assert report["strict_context"]["view_cap_excluded_documents"] == 2
    assert report["stream_sensitivity_only"]["eligible_documents"] == 7
    assert report["admitted_positions"] == 0
    assert not (audit/"candidates").exists()
    inventory = [json.loads(line) for line in (audit/"inventory.jsonl").read_text().splitlines()]
    selected = [r["sha256"] for r in inventory if r["strict_selected"]]
    assert rows[5]["sha256"] in selected
    assert rows[6]["sha256"] not in selected
    approval = {"schema": adapter.REVIEW_SCHEMA, "release_manifest_sha256": report["source_manifest_sha256"],
                "source_uri": "fixture", "source_revision": "c"*40, "rights_status": "cleared", "custody": "train",
                "semantic_lineage_reviewed": True, "benchmark_exclusions_reviewed": True, "rights": "test only",
                "reviewer": "fixture", "review_date": "fixture", "approved_text_sha256": selected}
    review = tmp_path/"review.json"
    review.write_text(c.canonical(approval), encoding="utf-8")
    out = tmp_path/"approved"
    result = adapter.export(source, out, FixtureTokenizer(), len, meta["tokenizer"], "fixture", "c"*40, review)
    assert result["emitted_review_cleared_candidates"]["documents"] == 4
    parts = list((out/"candidates").rglob("*.jsonl"))
    assert len(parts) == 1
    emitted = [json.loads(x) for x in parts[0].read_text().splitlines()]
    assert {x["root"] for x in emitted} == {"dg-taste:07:"+"a"*32}
    assert all(x["root"] == x["canonical_root"] == x["lineage"] for x in emitted)
    assert all(x["lane"] == "research_taste" and x["rights_status"] == "cleared" for x in emitted)
    done = json.loads(Path(str(parts[0])+".done").read_text())
    assert done["sha256"] == c.file_summary(parts[0])["sha256"] and done["records"] == 4
    approval["approved_text_sha256"] = [rows[6]["sha256"]]
    review.write_text(c.canonical(approval), encoding="utf-8")
    with pytest.raises(ValueError, match="outside strict"):
        adapter.export(source, tmp_path/"bad", FixtureTokenizer(), len, meta["tokenizer"],
                       "fixture", "c"*40, review)


def test_corruption_and_commit(adapter, tmp_path):
    source = tmp_path/"source"
    _, meta = make_release(source)
    with pytest.raises(ValueError, match="source commit"):
        adapter.export(source, tmp_path/"bad", FixtureTokenizer(), len, meta["tokenizer"], "fixture", "d"*40)
    shard = source/meta["shards"][0]["file"]
    shard.write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="shard hash"):
        adapter.export(source, tmp_path/"bad", FixtureTokenizer(), len, meta["tokenizer"], "fixture", "c"*40)
    assert not (tmp_path/"bad").exists()


def test_exact_dedup_and_lane(adapter):
    a = {"lane": "research_trace", "disposition": "candidate", "aleph_tokens": 40,
         "root": "one", "sha256": "a", "token_sha256": "same", "turn": 0, "kind": "action"}
    b = {**a, "root": "two", "sha256": "b"}
    decision = {**a, "lane": "decision_supervision", "sha256": "c", "token_sha256": "other"}
    selected, stats = adapter.select_views([a, b, decision], 2048)
    assert selected == [a]
    assert stats["exact_duplicate_documents"] == 1
