from types import SimpleNamespace

import pytest

from datagoblin.training_gym import lsa_candidate_release as c
from datagoblin.training_gym import lsa_compositional_corpus as v2
from datagoblin.training_gym import lsa_research_corpus as v1


class FakeTokenizer:
    """Test accounting plumbing without network or tokenizer dependency."""
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=text.split())


def test_known_equivalences():
    a = {"width": 32, "modules": 2, "word": [0, 1, 0, 1],
         "last_k": 3, "batch": 8, "batches": 10}
    b = {**a, "word": [1, 0, 1, 0]}
    assert c.equivalent_payload("accounting", a) == c.equivalent_payload("accounting", b)
    assert c.equivalent_payload("accounting", a) != c.equivalent_payload("accounting", {**b, "batch": 9})

    a = {"bin_counts": [1, 2, 3], "observed_bin": 1, "benefit_probability": "1/2", "benefit": 1}
    b = {**a, "bin_counts": [2, 4, 6]}
    assert c.equivalent_payload("calibration", a) == c.equivalent_payload("calibration", b)

    a = {"seed_block_deltas": [4, -2, 0, 8], "other_p": ["1/2", "1/4"]}
    b = {"seed_block_deltas": [0, 1, 2, -8], "other_p": ["1/4", "1/2"]}
    assert c.equivalent_payload("sign_test", a) == c.equivalent_payload("sign_test", b)

    a = {"panel_effects": [[1, 3, 2], [8, 9, 7]], "min_panel_mean": "1",
         "minimum_positive_blocks": 2, "alpha": "1/20", "other_p": ["1/2", "1/4"]}
    b = {**a, "panel_effects": [[7, 8, 9], [2, 1, 3]]}
    assert c.equivalent_payload("decision", a) == c.equivalent_payload("decision", b)


def test_quota_total():
    assert c.TOKEN_GOAL == 20_000_000
    assert sum(c.QUOTAS[f] for f in v1.FAMILIES) == 6_000_000
    assert sum(c.QUOTAS[f] for f in v2.FAMILIES) == 14_000_000


def test_build_replay_and_tamper(tmp_path):
    paths = {"v1": tmp_path/"v1", "v2": tmp_path/"v2"}
    v1.generate(paths["v1"], train=4, dev=2, ood=2)
    v2.generate(paths["v2"], train=4, dev=2, ood=2)
    tokenizer = FakeTokenizer()
    quotas = dict.fromkeys(c.FAMILIES, 1000)
    out = tmp_path/"release"
    report = c.assemble(paths, out, tokenizer, quotas=quotas, max_rows=32, max_misses=32)
    assert c.verify(out, tokenizer) == report
    assert 0 < report["train_tokens"] <= 12000
    assert report["remaining"] == 12000-report["train_tokens"]
    assert report["unique_roots"] == report["known_equivalence_classes"]
    assert sum(s["extension_records"] for s in report["splits"]["train"]["families"].values()) > 0
    assert all(s["tokens"] <= quotas[f] for f, s in report["splits"]["train"]["families"].items())
    gold = out/"train"/"gold.jsonl"
    with gold.open("a", encoding="utf-8") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        c.verify(out, tokenizer)
