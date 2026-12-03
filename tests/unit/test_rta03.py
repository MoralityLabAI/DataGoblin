from fractions import Fraction

from datagoblin.training_gym.rlt_gym.rta03 import (
    ABSTAIN,
    CLAIM_1,
    Experiment,
    Model,
    Row,
    State,
    bellman,
    certified_stop,
    compress,
    factor_valid,
    generate,
    options,
    pair_scores,
    purchase,
    run_operator,
    select,
    terminal,
)
from datagoblin.training_gym.rlt_gym.rta03_miner import Episode, Miner
from datagoblin.training_gym.rlt_gym.rta03_verify import fractional_reference, parity_counts, verified_actions


def test_correlated_replication_reverses_claim() -> None:
    experiments = (Experiment("assay", "acquisition", 1), Experiment("again", "replication", 1))
    model = Model(tuple(Row(c, (p, p), (p, p)) for c, p in ((0, 0), (0, 20), (1, 0), (1, 20))), experiments, 150)
    state = State((68, 17, 3, 12), 2)
    naive = Model((Row(0, (4, 4), (4, 4)), Row(1, (16, 16), (16, 16))), experiments, 150)
    naive_state = State((85, 15), 2)
    for i in range(2):
        state = purchase(model, state, i, 1)
        naive_state = purchase(naive, naive_state, i, 1)
    assert terminal(model, state.weights)[1] == ABSTAIN
    assert terminal(naive, naive_state.weights)[1] == CLAIM_1


def test_pair_oracle_and_compression_preserve_exact_action_scores() -> None:
    for i in range(8):
        model, root, _ = generate("dev", i, namespace="verification-tests")
        assert pair_scores(model, root) == bellman(model, root, 2)
        reduced, compressed = compress(model, root)
        assert bellman(model, root) == bellman(reduced, compressed)
        scores, receipt = verified_actions(model, root)
        assert receipt["passed"]
        value = Fraction(max(scores.values()), receipt["denominator"])
        assert value >= fractional_reference(model, root, 2)


def test_search_unlock_null_and_factor_rejection() -> None:
    model, state, _ = generate("train", 4, "null")
    assert certified_stop(model, state)
    assert select(bellman(model, state)) == ABSTAIN
    assert "followup" not in {model.experiments[i].name for i in options(model, state)}
    search = next(i for i in options(model, state) if model.experiments[i].kind == "search")
    after = purchase(model, state, search, 1)
    assert "followup" in {model.experiments[i].name for i in options(model, after)}
    assert not factor_valid(model, state)
    assert not run_operator("factor", model, state)[1]


def test_below_order_parity_matches_null() -> None:
    for order in range(2, 6):
        for length in range(order):
            parity, null = parity_counts(order, (1,) * length, 1)
            assert parity == null
    assert parity_counts(3, (1, 0, 0), 1) == (2, 1)


def test_miner_records_provenance_and_rejected_matches() -> None:
    pre = ("available_at_decision", "assumption", "finite")
    result = ("subsequently_verified", "verification", "bound")
    corpus = [Episode(str(i), (pre, result), True) for i in range(24)]
    corpus.append(Episode("fail", (pre,)))
    predicate = Miner(corpus).promote("stop", result, lambda e: e.source != "fail")
    assert predicate is not None
    assert predicate.terms == (pre,)
    assert len(predicate.provenance) == 24
    assert predicate.counterexamples == ("fail",)


def test_matched_bytes_keep_identical_paired_documents() -> None:
    from collections import Counter

    from datagoblin.training_gym.rlt_gym.rta03_pretrain import Lesson, build

    lessons = [
        Lesson("31001", str(i), f"trial {i}", i % 4, bool(i % 2), .4, bool(i % 3), 3,
               bool(i % 5), "Inspect a trace.")
        for i in range(128)
    ]
    arms = build(lessons, 2000, 17)
    assert all(len(payload) == 2000 for payload in arms.values())
    assert Counter(arms["P3"]) == Counter(arms["P5"])
    assert arms["P3"] != arms["P5"]


def test_rollout_export_binds_public_prompt_to_receipt(tmp_path) -> None:
    import gzip
    import json

    from datagoblin.hashing import sha256_json
    from datagoblin.training_gym.rlt_gym.rta03_export import export
    from datagoblin.training_gym.rlt_gym.rta03_verify import unpack_public

    result = export(tmp_path / "train", 3)
    assert result["states"] == 3
    with gzip.open(tmp_path / "train" / "sft.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            prompt = json.loads(row["messages"][0]["content"])
            target = json.loads(row["messages"][1]["content"])
            assert row["state_id"] == sha256_json(prompt) == row["verification"]["state_digest"]
            assert select(bellman(*unpack_public(prompt))) == target["action"]


def test_tinker_capture_uses_train_root_and_exact_verifier(tmp_path, monkeypatch) -> None:
    import json

    import pytest

    from datagoblin.training_gym.rlt_gym import rta03_inkling as inkling
    from datagoblin.training_gym.rlt_gym.rta03_export import export
    from datagoblin.training_gym.rlt_gym.rta03_verify import unpack_public

    export(tmp_path / "train", 3)
    dataset = tmp_path / "train" / "sft.jsonl.gz"
    monkeypatch.setenv("TINKER_API_KEY", "fixture-token")

    def sample(payload, key, timeout):
        assert key == "fixture-token" and 0 < timeout <= 45
        assert payload["max_completion_tokens"] == 256
        packet = json.loads(payload["messages"][0]["content"])["state"]
        assert packet["history"] == []
        model, state = unpack_public(packet)
        candidate = {
            "action": select(bellman(model, state)),
            "factor_valid": factor_valid(model, state),
            "certified_stop": certified_stop(model, state),
        }
        reply = {"model": inkling.TINKER_MODEL, "usage": {"prompt_tokens": 4, "completion_tokens": 8},
                 "choices": [{"message": {"content": json.dumps({"candidate": candidate})}}]}
        return 200, json.dumps(reply).encode()

    monkeypatch.setattr(inkling, "tinker_request", sample)
    with pytest.raises(ValueError, match="documented free"):
        inkling.capture(dataset, tmp_path / "unexpected", inkling.LOCAL_BASE, inkling.TINKER_MODEL, provider="tinker")
    result = inkling.capture(dataset, tmp_path / "tinker", inkling.TINKER_BASE, inkling.TINKER_MODEL,
                             provider="tinker", root_only=True, requests=3)
    assert result["network_calls"] == 1
    assert result["counts"] == {"passed": 1}
    assert result["token_usage"] == {"input_tokens": 4, "output_tokens": 8}
    assert result["verified_criteria"] == {"optimal_action": 1, "factor_valid": 1, "certified_stop": 1}
    assert "fixture-token" not in (tmp_path / "tinker" / "rollouts.jsonl").read_text()
