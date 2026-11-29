from types import SimpleNamespace

from datagoblin.training_gym import lsa_candidate_quality as q
from datagoblin.training_gym import lsa_candidate_release as c
from datagoblin.training_gym import lsa_compositional_corpus as v2
from datagoblin.training_gym import lsa_research_corpus as v1


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=text.split())


def test_audit_train_only_review_and_token_ledger(tmp_path):
    paths = {"v1": tmp_path/"v1", "v2": tmp_path/"v2"}
    v1.generate(paths["v1"], train=8, dev=3, ood=3)
    v2.generate(paths["v2"], train=8, dev=3, ood=3)
    tokenizer = FakeTokenizer()
    candidate = tmp_path/"candidate"
    manifest = c.assemble(paths, candidate, tokenizer,
                          quotas=dict.fromkeys(c.FAMILIES, 1500),
                          max_rows=24, max_misses=32)
    out = tmp_path/"audit"
    report = q.audit(candidate, out, tokenizer)
    assert report["candidate_manifest_sha256"] == v1.sha(manifest)
    assert report["training_admission"] == "pending_independent_review"
    train_ids = {row["id"] for row, _ in c.pairs(candidate, "train")}
    for line in (out/"train_review_samples.jsonl").read_text().splitlines():
        import json
        row = json.loads(line)
        assert row["split"] == "train" and row["id"] in train_ids
    for split, families in report["splits"].items():
        for family, stats in families.items():
            assert stats["record_tokens"] == manifest["splits"][split]["families"][family]["tokens"]
            assert stats["distinct_instruction_prefixes"] <= 1
            acc = stats["full_answer_train_mode_accuracy"]
            assert acc is None or 0 <= acc <= 1
            for field in stats["discrete_shortcuts"].values():
                assert sum(field["counts"].values()) == stats["records"]


def test_mode_tie_break():
    assert q.mode({"b": 3, "a": 3, "c": 2}) == "a"
    assert q.mode({}) is None
