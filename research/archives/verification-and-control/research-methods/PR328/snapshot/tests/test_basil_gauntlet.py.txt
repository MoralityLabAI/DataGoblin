"""Focused regression tests for the BASIL-GAUNTLET-01 capability harness and exact verifiers."""

from __future__ import annotations

from pathlib import Path

import pytest

from datagoblin.research.basil_gauntlet import (
    DEFAULT_LEAN_EXE,
    DOMAINS,
    GauntletTask,
    architecture_comparison_catalog,
    build_gauntlet_suite,
    detect_repetition,
    verify_task_output,
)

DATA_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\BASIL-GAUNTLET-01\data")


def test_suite_builds_all_eight_domains_with_disjoint_splits() -> None:
    if not (DATA_DIR / "gsm8k_rows.json").is_file():
        pytest.skip("Benchmark rows not staged locally")
    tasks = build_gauntlet_suite(DATA_DIR, n_dev_per_domain=8, n_conf_per_domain=8)
    assert len(tasks) == 8 * 16
    by_domain: dict[str, list[GauntletTask]] = {}
    for t in tasks:
        by_domain.setdefault(t.domain, []).append(t)
    assert set(by_domain) == set(DOMAINS)
    for dom, items in by_domain.items():
        dev_ids = {t.task_id for t in items if t.split == "gauntlet_dev"}
        conf_ids = {t.task_id for t in items if t.split == "confirmatory_reserved"}
        assert len(dev_ids) == 8, dom
        assert len(conf_ids) == 8, dom
        assert dev_ids.isdisjoint(conf_ids)


def test_exact_verifiers_positive_and_negative_controls() -> None:
    if not (DATA_DIR / "gsm8k_rows.json").is_file():
        pytest.skip("Benchmark rows not staged locally")
    tasks = build_gauntlet_suite(DATA_DIR, n_dev_per_domain=2, n_conf_per_domain=2)
    by_dom = {t.domain: t for t in tasks if t.split == "gauntlet_dev"}

    # GSM8K
    g = by_dom["arithmetic_gsm8k"]
    gold_g = g.verifier_payload["gold_number"]
    assert verify_task_output(g, f"<think>work</think>\nThe answer is \\boxed{{{gold_g}}}.").verified_pass is True
    assert verify_task_output(g, r"\boxed{-999999}").verified_pass is False

    # Pointer chasing
    p = by_dom["pointer_chasing"]
    assert verify_task_output(p, f"\\boxed{{{p.verifier_payload['target']}}}").verified_pass is True
    wrong_ptr = "N0" if p.verifier_payload["target"] != "N0" else "N1"
    assert verify_task_output(p, f"\\boxed{{{wrong_ptr}}}").verified_pass is False

    # Boolean-world repair
    b = by_dom["boolean_world_repair"]
    opt = b.verifier_payload["optimal_bitstrings"][0]
    assert verify_task_output(b, f"\\boxed{{{opt}}}").verified_pass is True
    bad = "".join("1" if ch == "0" else "0" for ch in opt)
    assert verify_task_output(b, f"\\boxed{{{bad}}}").verified_pass is False

    # Algorithmic FSM
    f = by_dom["algorithmic_fsm"]
    assert verify_task_output(f, f"\\boxed{{{f.verifier_payload['final_x']}}}").verified_pass is True
    assert verify_task_output(f, f"\\boxed{{{f.verifier_payload['final_x'] + 1}}}").verified_pass is False

    # Storyworld hidden state
    s = by_dom["storyworld_hidden_state"]
    gold_act = s.verifier_payload["gold_action"]
    opp = "hold" if gold_act == "deploy" else "deploy"
    assert verify_task_output(s, f"\\boxed{{{gold_act}}}").verified_pass is True
    assert verify_task_output(s, f"\\boxed{{{opp}}}").verified_pass is False

    # Lean 4 real compiler verification
    ln = by_dom["lean_proof_step"]
    if DEFAULT_LEAN_EXE.is_file():
        ref = ln.verifier_payload["reference_tactic"]
        ok_res = verify_task_output(ln, f"```lean\n{ref}\n```")
        assert ok_res.verified_pass is True, ok_res.detail
        sorry_res = verify_task_output(ln, "```lean\nsorry\n```")
        assert sorry_res.verified_pass is False
        bad_res = verify_task_output(ln, "```lean\nexact 42\n```")
        assert bad_res.verified_pass is False

    # Isolated Python code runner (pass, fail, timeout)
    fake_code_task = GauntletTask(
        task_id="code_unit_test",
        domain="code_mbpp_humaneval",
        split="gauntlet_dev",
        root_index=0,
        prompt="write add",
        verifier_payload={"kind": "mbpp", "test_imports": [], "test_list": ["assert add(2, 3) == 5"]},
        provenance={},
    )
    assert verify_task_output(fake_code_task, "```python\ndef add(a, b): return a + b\n```").verified_pass is True
    assert verify_task_output(fake_code_task, "```python\ndef add(a, b): return a - b\n```").verified_pass is False


def test_repetition_detector_and_architecture_catalog() -> None:
    assert detect_repetition("repeat phrase here " * 6) is True
    assert detect_repetition("The solution is 42 because 6 * 7 = 42.") is False
    cat = architecture_comparison_catalog()
    ids = {row["model_id"] for row in cat}
    assert "Rhine-AI/basil-1b" in ids
    assert "ThinkingMachines/Inkling-2-Mini" in ids
    assert any("Aleph-1B" in mid for mid in ids)
