"""Synthetic controller checks, independent of the external tokenizer and the PR checkout."""

from types import SimpleNamespace

import pytest

from papers.pretraining.bet_lsa.replay import checked, simulate


def replay(target, arm, guesses, rows=False, width=7):
    prefixes = []

    def suggest(prefix, cap):
        prefixes.append(tuple(prefix))
        return guesses[:cap]

    planner = SimpleNamespace(predict=lambda answer, tok, cap: suggest(answer, cap) if rows else [])
    module = SimpleNamespace(table=lambda _: rows, Transfer=lambda _: planner, suffix=lambda *_: [], lookup=suggest)
    return simulate(module, None, "", [], target, arm, width=width), prefixes


def test_rejection_never_exposes_rejected_suffix():
    metrics, seen = replay([1, 2, 3, 4, 5], "transfer", [2, 9, 4], rows=True)
    assert seen == [(1,), (1, 2, 3)]
    assert metrics["calls"] == 4
    assert metrics["positions"] == 8
    assert metrics["transfer_accepted"] == 1


def test_bonus_and_first_token():
    m, _ = replay([1, 2, 3, 4], "transfer", [2, 3, 4], rows=True)
    assert m["calls"] == 2 and m["accepted"] == 2 and m["positions"] == 4
    assert replay([3], "lookup", [4])[0]["calls"] == 1


def test_gating_and_separate_fallback_width():
    seq = [1, 2, 3, 4, 5]
    assert replay(seq, "gate", seq[1:]) == replay(seq, "lookup", seq[1:])
    assert replay(seq, "gate", seq[1:], True) == replay(seq, "transfer", seq[1:], True)
    assert replay(seq, "hybrid1", seq[1:], True)[0]["transfer_accepted"] == 3
    assert replay(seq, "hybrid1", seq[1:])[0]["accepted"] == 1
    assert replay(seq, "hybrid7", seq[1:])[0]["accepted"] == 3
    assert replay(seq, "lookup", seq[1:], width=0)[0]["calls"] == len(seq)


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        replay([], "transfer", [])
    with pytest.raises(ValueError):
        replay([5], "lookup", [], width=8)
    with pytest.raises(ValueError):
        replay([5], "unknown", [])
    path = tmp_path / "test"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        checked(path, "0" * 64)
