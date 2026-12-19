"""Exact research critic, causal quotient scope and custody tests."""

import json
from collections import Counter
from fractions import Fraction

import pytest

from datagoblin.training_gym.rlt_gym.posttrain_critic import (
    PRESENTATIONS,
    audit_game,
    collect,
    digest,
    export,
    native_values,
    quotient_key,
)
from datagoblin.training_gym.rlt_gym.research_campaign import case
from datagoblin.training_gym.rlt_gym.research_world import Game


def test_exact_oracle_and_all_action_quotient():
    task, _ = case("train", 0, 0, 612, None)
    public = task["public"]
    public["T"] = 4
    public["credits"] = 4
    game = Game(public)
    rows, report = audit_game(game)
    assert report["raw_states"] >= report["quotient_classes"] > 0
    assert report["merged_states"] > 0
    assert report["action_checks"] == sum(len(q) for _, _, q in rows)
    assert all(isinstance(v, Fraction) for _, _, q in rows for v in q.values())
    with pytest.raises(ValueError, match="congruence"):
        audit_game(game, key=lambda _game, _state: ("collapsed",))


def test_commuting_history_preserves_value_not_raw_state():
    task, _ = case("train", 0, 0, 612, None)
    public = task["public"]
    public["T"] = 4
    public["credits"] = 4
    game = Game(public)
    a = game.after(game.after(game.initial, "pilot", 0), "replicate", 1)
    b = game.after(game.after(game.initial, "replicate", 1), "pilot", 0)
    assert a != b
    assert quotient_key(game, a) == quotient_key(game, b)
    assert native_values(game, a) == native_values(game, b)


def test_split_safe_public_and_referee_exports(tmp_path):
    outputs, manifest = collect((3, 2, 3))
    seen = set()
    for split, (public, referee) in outputs.items():
        roots = {row["root_id"] for row in public}
        assert not seen & roots
        seen |= roots
        assert max(Counter(row["root_id"] for row in public).values()) <= PRESENTATIONS
        for x, y in zip(public, referee, strict=True):
            assert x["split"] == split and x["state_id"] == y["state_id"]
            assert y["public_sha256"] == digest(x)
            assert set(x["actions"]) == set(y["q_star"]) == set(y["regret"])
            assert max(map(Fraction, y["q_star"].values())) == Fraction(y["v_star"])
            assert min(map(Fraction, y["regret"].values())) == 0
            assert not {"q_star", "v_star", "regret", "optimal_actions", "truth", "experiment_tape"} & x.keys()
            assert y["training_admission"] is False
    assert len(seen) == 8
    out = tmp_path / "fresh"
    actual = export(out, (3, 2, 3))
    assert manifest == actual == json.loads((out / "manifest.json").read_text())
    with pytest.raises(ValueError, match="exists"):
        export(out, (3, 2, 3))
