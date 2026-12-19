"""Known-answer, adversarial parsing and split-custody checks."""

from __future__ import annotations

import json

import pytest

from datagoblin.training_gym.basil_dg01.tasks import (
    FAMILIES,
    generate_suite,
    load_suite,
    parse_answer,
    read_jsonl,
    root_id,
    solve,
    verify_answer,
)


@pytest.mark.parametrize(("family", "spec", "expected"), [
    ("modular", {"a": 17, "b": 13, "modulus": 7}, 4),
    ("arithmetic", {"start": 10, "operations": [["add", 3], ["subtract", 6]]}, 7),
    ("pointer", {"mapping": [2, 0, 1], "start": 0, "steps": 4}, 2),
    ("bitwise", {"start": 13, "operations": [["XOR", 6], ["AND", 7], ["OR", 8]]}, 11),
    ("graph", {"nodes": 4, "edges": [[0, 1], [1, 2]], "start": 0, "target": 2}, 2),
    ("graph", {"nodes": 4, "edges": [[0, 1], [1, 2]], "start": 0, "target": 3}, 99),
    ("recurrence", {"start": 2, "a": 3, "b": 1, "modulus": 7, "steps": 3}, 4),
])
def test_independent_known_answers(family, spec, expected):
    assert solve(family, spec) == expected
    assert verify_answer(family, spec, str(expected))
    assert not verify_answer(family, spec, str(expected + 1))


@pytest.mark.parametrize("text", ["1 and 13", "13 or 14", "13\nFinal answer: 2", "013", "13e0", "13.0",
                                  "NaN", "inf", "", "A correct answer is 13", "13 ...", "13\x00"])
def test_answer_substrings_and_conflicts_rejected(text):
    assert parse_answer(text) is None


def test_strict_complete_integer_and_sign():
    assert parse_answer("The answer is 13.") == 13
    assert parse_answer(" -2 ") == -2
    assert not verify_answer("modular", {"a": 2, "b": 7, "modulus": 13}, "13")


def test_canonical_root_is_content_based():
    assert root_id("modular", {"a": 3, "b": 5, "modulus": 7}) == root_id(
        "modular", {"a": 5, "b": 3, "modulus": 7})
    a = {"nodes": 3, "edges": [[0, 1], [2, 1]], "start": 0, "target": 2}
    b = {"nodes": 3, "edges": [[1, 2], [1, 0]], "start": 2, "target": 0}
    assert root_id("graph", a) == root_id("graph", b)


def test_root_disjoint_suite_and_gold_free_teacher_requests(tmp_path):
    out = tmp_path / "suite"
    manifest = generate_suite(out, train=120, dev=60, transfer=60)
    _, roots = load_suite(out)
    assert len(roots) == 240 == manifest["unique_roots"]
    assert set(row["family"] for row in roots.values()) == set(FAMILIES)
    prompts = read_jsonl(out / "teacher_requests.jsonl")
    assert all("answer_text" not in row and "spec" not in row for row in prompts)
    assert all(row["split"] in {"train", "dev"} for row in prompts)
    assert all(verify_answer(row["family"], row["spec"], row["answer_text"]) for row in roots.values())


def test_replay_is_identical_and_tamper_fails(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate_suite(a, train=60, dev=30, transfer=30)
    generate_suite(b, train=60, dev=30, transfer=30)
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()
    rows = read_jsonl(a / "oracle.jsonl")
    rows[0]["answer_text"] = "99999"
    (a / "oracle.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_suite(a)
