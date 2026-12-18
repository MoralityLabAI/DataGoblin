"""Public-only replay, causal segmentation and exact fragment accounting."""
from copy import deepcopy

import pytest

from datagoblin.training_gym import taste_acquisition as acq
from datagoblin.training_gym import taste_corpus as corpus
from datagoblin.training_gym import taste_criticism as criticism
from datagoblin.training_gym import taste_prospective as prior
from datagoblin.training_gym import taste_robust as robust
from datagoblin.training_gym import taste_segments as s


@pytest.mark.parametrize(("stage", "module", "level", "arm"), [
    (5, prior, 13, "expanded"), (6, acq, 13, "target"),
    (7, robust, 13, "robust"), (8, criticism, 16, "gated"),
])
def test_public_replay(stage, module, level, arm):
    ep = module.generate("public-segment-fixture", "train", 1, 0, level)
    rec, grade = module.trial(ep, arm)
    assert grade["work_verified"]
    turns = list(s.turns(stage, rec))
    assert len(turns) == len(rec["transcript"])
    for i, obs, req in turns:
        assert req == rec["transcript"][i]["request"]
        if req["kind"] == "query":
            assert req["row"] not in {r for r, _ in obs["history"]}
            assert req["row"] not in obs["queried"]
        assert not {"labels", "target", "category", "true_class"} & obs.keys()
    corrupted = deepcopy(rec)
    corrupted["transcript"][-1]["request"]["receipt"] = {}
    with pytest.raises(ValueError):
        list(s.turns(stage, corrupted))


def test_fragment_reconstruction_and_cap():
    obs = {"history": [[1, 0]]}
    req = {"kind": "query", "row": 2, "receipt": {"frontier": [{"v": "x"*80} for _ in range(10)]}}
    parts = s.split_turn(obs, req, len, 400)
    assert len(parts) > 2
    assert all(p["text_tokens"] == len(p["text"]) for p in parts)
    assert all(p["text_tokens"] <= 400 for p in parts if p["disposition"] == "candidate")
    assert any(p["kind"] == "action" for p in parts)
    assert all('"locked_action"' in p["text"] for p in parts if p["kind"] == "certificate")
    assert not any('"label"' in p["text"] for p in parts)
    big = s.split_turn(obs, {"kind": "finish", "receipt": {"v": "z"*2000}}, len, 400)
    assert any(p["disposition"] == "oversized" for p in big)


def test_manifest_export(tmp_path):
    source, dest = tmp_path/"source", tmp_path/"dest"
    source.mkdir()
    ep = prior.generate("public-segment-export", "train", 1, 0, 13)
    rec, _ = prior.trial(ep)
    payload = corpus.canonical(rec)
    row = {"split": "train", "stage": 5, "level": 13, "lane": "research_trace", "disposition": "oversized",
           "source_id": ep.public["id"], "sha256": corpus.digest(payload.encode()),
           "text_tokens": len(payload), "text": payload}
    path = source/"shard.jsonl"
    path.write_text(corpus.canonical(row)+"\n", encoding="utf-8")
    tokenizer = {"kind": "test-only"}
    manifest = {"schema": corpus.VERSION, "source_commit": "fixture", "split": "train", "tokenizer": tokenizer,
                "shards": [{"file": path.name, "stage": 5, "level": 13, "group": "research_trace-oversized",
                            "documents": 1, "tokens": len(payload), "text_bytes": len(payload.encode()),
                            **corpus.file_summary(path)}]}
    (source/"manifest.json").write_text(corpus.canonical(manifest), encoding="utf-8")
    report = s.export(source, dest, len, 20000, tokenizer)
    assert report["totals"]["source_documents"] == 1
    assert report["totals"]["verified_public_requests"] == len(rec["transcript"])
    assert report["totals"]["sources_all_parts_fit"] == 1
    assert report["totals"]["candidate_documents"] >= len(rec["transcript"])
    path.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError):
        s.export(source, tmp_path/"bad", len, 20000, tokenizer)
    assert not (tmp_path/"bad").exists()
