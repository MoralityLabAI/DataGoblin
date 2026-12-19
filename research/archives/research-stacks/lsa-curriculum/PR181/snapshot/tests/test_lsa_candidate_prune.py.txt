import random
from collections import Counter
from types import SimpleNamespace

import pytest

from datagoblin.training_gym import lsa_candidate_prune as p
from datagoblin.training_gym import lsa_candidate_release as c
from datagoblin.training_gym import lsa_research_corpus as v1
from datagoblin.training_gym import lsa_compositional_corpus as v2


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=text.split())


def test_train_only_selection():
    pairs = []
    for f in ("optimizer_guard", "sign_test", "accounting"):
        for i in range(20):
            pairs.append(({"id": f+str(i), "family": f, "split": "train"}, {"answer": {"a": 1}}))
    for i in range(20):
        gates = {"joint": i < 2, "architecture": i < 2 or i % 2 == 0}
        pairs.append(({"id": "factorial"+str(i), "family": "factorial", "split": "train"},
                      {"answer": {"passes": all(gates.values()), "gates": gates}}))
    selected, before = p.select(pairs)
    assert selected == p.select(reversed(pairs))[0]
    retained = Counter(row["family"] for row, _ in pairs if row["id"] in selected)
    assert retained == {"optimizer_guard": 16, "sign_test": 8, "accounting": 20, "factorial": 6}
    assert before["factorial"] == 20
    with pytest.raises(ValueError, match="train-only"):
        p.select([({"id": "x", "family": "accounting", "split": "ood"}, {"answer": {}})])


@pytest.mark.parametrize("split", ("dev", "ood"))
@pytest.mark.parametrize("gates", ((True, True), (True, False), (False, True), (False, False)))
def test_challenge_constructive_gate(split, gates):
    rng = random.Random(13)
    for _ in range(16):
        payload = p.challenge_payload(rng, split, gates)
        answer, _ = v2.solve("factorial", payload)
        assert (answer["gates"]["joint"], answer["gates"]["architecture"]) == gates
        assert answer["passes"] == all(gates)


def test_build_and_replay(tmp_path):
    sources = {"v1": tmp_path/"v1", "v2": tmp_path/"v2"}
    v1.generate(sources["v1"], train=4, dev=2, ood=2)
    v2.generate(sources["v2"], train=4, dev=2, ood=2)
    tok = FakeTokenizer()
    original = tmp_path/"candidate"
    manifest = c.assemble(sources, original, tok, quotas=dict.fromkeys(c.FAMILIES, 1000),
                          max_rows=32, max_misses=32)
    out = tmp_path/"pruned"
    report = p.build(original, out, tok, source_pin=v1.sha(manifest), per_label=4)
    assert p.verify(original, out, tok) == report
    assert report["train_tokens"] <= manifest["train_tokens"]
    assert report["factorial_challenge"]["ood"]["labels"] == {"true": 4, "false": 4}
    for split in ("dev", "ood"):
        assert c.hashes(original/split) == c.hashes(out/split)
    with (out/"train"/"gold.jsonl").open("a", encoding="utf-8") as f:
        f.write("{}\n")
    with pytest.raises(ValueError):
        p.verify(original, out, tok)
