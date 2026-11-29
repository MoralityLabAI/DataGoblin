import json
from types import SimpleNamespace

import pytest

from datagoblin.training_gym import lsa_candidate_prune as prune
from datagoblin.training_gym import lsa_candidate_release as c
from datagoblin.training_gym import lsa_compact_documents as d
from datagoblin.training_gym import lsa_compositional_corpus as v2
from datagoblin.training_gym import lsa_research_corpus as v1


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=text.split())


def test_render_preserves_payload_explanation_and_answer():
    import random

    pairs = [v1.make("accounting", "train", v1.draw("accounting", "train", random.Random(i)))
             for i in range(2)]
    text, spans = d.render(pairs)
    assert text.count(d.prefix_for(pairs[0][0])) == 1
    for (row, gold), span in zip(pairs, spans):
        assert v1.canonical(row["payload"]) in text[span["input_start"]:span["input_end"]]
        target = text[span["target_start"]:span["target_end"]]
        assert gold["explanation"] in target
        assert v1.canonical(gold["answer"]) in target
        assert span["root"] == row["id"]
    bad = v1.make("accounting", "ood", pairs[0][0]["payload"])
    with pytest.raises(ValueError, match="split"):
        d.render([bad])


def test_grouped_build_and_replay(tmp_path):
    sources = {"v1": tmp_path/"v1", "v2": tmp_path/"v2"}
    v1.generate(sources["v1"], train=8, dev=2, ood=2)
    v2.generate(sources["v2"], train=8, dev=2, ood=2)
    tok = FakeTokenizer()
    original = tmp_path/"candidate"
    manifest = c.assemble(sources, original, tok, quotas=dict.fromkeys(c.FAMILIES, 1000),
                          max_rows=32, max_misses=32)
    selected = tmp_path/"pruned"
    source = prune.build(original, selected, tok, source_pin=v1.sha(manifest), per_label=4)
    assert prune.verify(original, selected, tok) == source
    out = tmp_path/"documents"
    result = d.build(selected, out, tok)
    assert d.verify(selected, out, tok) == result
    docs = [json.loads(line) for line in (out/"train_documents.jsonl").read_text().splitlines()]
    roots = [root for doc in docs for root in doc["roots"]]
    assert len(roots) == len(set(roots)) == source["train_records"]
    assert all(doc["split"] == "train" and doc["tokens"] <= d.MAX_DOCUMENT_TOKENS for doc in docs)
    assert all(len(doc["roots"]) <= d.MAX_ROOTS_PER_DOCUMENT for doc in docs)
    assert sum(doc["tokens"] for doc in docs) == result["grouped_train_tokens"]
    assert result["original_train_tokens"] == source["train_tokens"]
    assert result["view_policy"] == "replacement_for_ungrouped_train_view_never_combine"
    with (out/"train_documents.jsonl").open("a", encoding="utf-8") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="document file mismatch"):
        d.verify(selected, out, tok)
