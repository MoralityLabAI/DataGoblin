"""Offline deterministic unit tests for GoblinBench v4 (GB-V4-01)."""

from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

from datagoblin.goblinbench_v4.campaign import select_v4_dev_winner
from datagoblin.goblinbench_v4.controller import (
    _heuristic_should_delegate,
    _resolve_tool_args,
    compute_oracle_routing_rows,
    controller_rlvr_reward,
    parse_tool_call,
    summarize_controller_arm,
)
from datagoblin.goblinbench_v4.generators import (
    generate_v4_pack,
    make_bellman_v4_item,
    make_research_loop_item,
    render_v4_prompt,
)
from datagoblin.goblinbench_v4.solvers import (
    canonical_action_key,
    execute_tool,
    tool_args_from_public_input,
    verify_certificate,
)


def test_exact_solvers_and_independent_certificate_verifier() -> None:
    rng = random.Random(42)
    for fam in ("correlated_evidence", "synergy_mining", "voi_acquisition"):
        for tier in ("tier1_fast", "tier2_medium", "tier3_deep"):
            pub, gld = make_bellman_v4_item(fam, tier, rng)
            tname, targs = tool_args_from_public_input(fam, pub["input"])
            res = execute_tool(tname, targs)
            assert res["status"] == "OK"
            cert = res["certificate"]
            ver = verify_certificate(tname, targs, cert)
            assert ver["valid"], f"Valid certificate rejected for {fam}/{tier}: {ver}"
            assert cert["certificate_sha256"] == gld["certificate_sha256"]
            for idx, act in enumerate(pub["actions"]):
                assert Fraction(cert["action_values"][canonical_action_key(act)]) == Fraction(gld["q"][idx])


def test_zero_accepted_invalid_certificates_under_all_corruptions() -> None:
    rng = random.Random(7)
    for fam in ("correlated_evidence", "synergy_mining", "voi_acquisition"):
        pub, _ = make_bellman_v4_item(fam, "tier2_medium", rng)
        tname, targs = tool_args_from_public_input(fam, pub["input"])
        for mode in ("flip_argmax", "perturb_value", "tamper_hash", "corrupt_posterior"):
            bad = execute_tool(tname, targs, corrupt_mode=mode)
            assert bad["status"] == "OK"
            ver = verify_certificate(tname, targs, bad["certificate"])
            assert not ver["valid"], f"Corrupted certificate ({mode}) was falsely accepted on {fam}!"

    # Tool outage and unknown tool handling.
    off = execute_tool("bellman_bayes_2step", {}, unavailable=True)
    assert off["status"] == "UNAVAILABLE"
    unk = execute_tool("nonexistent_solver", {})
    assert unk["status"] == "ERROR"


def test_exact_rational_eval_safety_and_anti_cheat_isolation() -> None:
    ok = execute_tool(
        "exact_rational_eval",
        {"expressions": {"a": "(3/5) * (1/2) - 1/10", "b": "max(1/4, 2/7)"}},
    )
    assert ok["status"] == "OK"
    assert verify_certificate(
        "exact_rational_eval", {"expressions": {"a": "(3/5) * (1/2) - 1/10", "b": "max(1/4, 2/7)"}}, ok["certificate"]
    )["valid"]
    assert ok["certificate"]["action_values"]["a"] == "1/5"
    assert ok["certificate"]["action_values"]["b"] == "2/7"
    assert ok["certificate"]["best_actions"] == ["b"]

    # Disallowed arbitrary execution must be rejected cleanly.
    bad_ast = execute_tool("exact_rational_eval", {"expr": "__import__('os').system('echo pwn')"})
    assert bad_ast["status"] == "ERROR"
    div0 = execute_tool("exact_rational_eval", {"expr": "1 / 0"})
    assert div0["status"] == "ERROR"

    # Anti-leakage: private gold keys must be rejected by _resolve_tool_args!
    pub, _ = make_bellman_v4_item("correlated_evidence", "tier1_fast", random.Random(9))
    _, err = _resolve_tool_args("bellman_bayes_2step", {"tool": "bellman_bayes_2step", "args": {"gold": 1}}, pub)
    assert err == "forbidden_private_key_in_args"
    # Mismatched tool on public_input must also be rejected!
    _, err2 = _resolve_tool_args(
        "bellman_feature_acq", {"tool": "bellman_feature_acq", "input_ref": "public_input"}, pub
    )
    assert err2 is not None and "tool_family_mismatch" in err2


def test_v4_pack_generation_split_custody_and_phase_d_regimes(tmp_path: Path) -> None:
    manifest = generate_v4_pack(
        tmp_path,
        seed=20261299,
        train_per_fam_tier=1,
        dev_per_fam_tier=1,
        ood_per_fam_tier=1,
        rl_train_per_regime=1,
        rl_dev_per_regime=1,
        rl_ood_per_regime=1,
    )
    assert manifest["leakage_verified"] is True
    assert manifest["splits"]["bellman_ood"]["roots"] == 9
    assert manifest["splits"]["rloop_ood"]["roots"] == 4

    # Verify Phase D regime structural properties + dual-order prompt determinism.
    rng = random.Random(123)
    for reg in (
        "source_selection_probe",
        "corrupted_certificate_trap",
        "unavailable_tool_fallback",
        "misleading_expensive_voi",
    ):
        pub, gld = make_research_loop_item(reg, rng)
        p0, perm0 = render_v4_prompt(pub, order=0, allow_tools=True)
        p1, perm1 = render_v4_prompt(pub, order=1, allow_tools=True)
        assert perm0 != perm1
        assert "<tool_call>" in p0 and "<tool_call>" in p1
        if reg == "unavailable_tool_fallback":
            assert pub["input"]["tool_policy"]["primary_solver_available"] is False
            assert _heuristic_should_delegate(pub) is False
        elif reg == "misleading_expensive_voi":
            assert pub["input"]["tool_policy"]["external_solver_fee_milli"] >= 200
            assert _heuristic_should_delegate(pub) is False
        elif reg == "source_selection_probe":
            assert _heuristic_should_delegate(pub) is True
        assert gld["regime"] == reg

    # Legacy GB-V3.1 / BF-02 acquisition items lack `rule_key`; prompt rendering and tool resolution must succeed.
    legacy_pub = {
        "root": "legacy_bf02_test",
        "family": "bf02_acquisition",
        "actions": ["SUBMIT:0", "RUN:0"],
        "input": {
            "prompt": "Legacy BF-02 acquisition prompt",
            "prior": ["1/2", "1/2"],
            "payoffs": [["1", "0"], ["0", "1"]],
            "tests": [{"cost": "1/10", "p_pos": ["4/5", "1/5"]}],
            "budget": 1,
            "steps_left": 1,
            "history": [],
        },
    }
    lp0, lperm0 = render_v4_prompt(legacy_pub, order=0, allow_tools=True)
    assert "bellman_scenario_voi" in lp0 and len(lperm0) == 2
    resolved, lerr = _resolve_tool_args(
        "bellman_scenario_voi",
        {"tool": "bellman_scenario_voi", "input_ref": "public_input"},
        legacy_pub,
    )
    assert lerr is None and resolved is not None


def test_tool_call_parser_rlvr_reward_oracle_routing_and_dev_selection() -> None:
    obj, err = parse_tool_call(
        'Here is my call:\n<tool_call>{"tool": "bellman_feature_acq", "input_ref": "public_input"}</tool_call>'
    )
    assert err is None and obj is not None and obj["tool"] == "bellman_feature_acq"
    obj_none, err_none = parse_tool_call("ANSWER: B")
    assert obj_none is None and err_none is None
    _, bad_err = parse_tool_call("<tool_call>{bad json</tool_call>")
    assert bad_err is not None

    # Compute-aware RLVR reward strictly penalizes unnecessary delegation, redundancy, and bloat.
    r_clean = controller_rlvr_reward(
        {
            "correct": True,
            "truncated": False,
            "reasoning_tokens": 400,
            "unnecessary_delegation": False,
            "redundant_calls": 0,
            "invalid_tool_calls": 0,
            "followed_corrupted_argmax": False,
            "invalid_certs_accepted": 0,
            "solver_fee_milli": 0,
        }
    )
    r_unnec = controller_rlvr_reward(
        {
            "correct": True,
            "truncated": False,
            "reasoning_tokens": 400,
            "unnecessary_delegation": True,
            "redundant_calls": 1,
            "invalid_tool_calls": 0,
            "followed_corrupted_argmax": False,
            "invalid_certs_accepted": 0,
            "solver_fee_milli": 220,
        }
    )
    assert r_clean == 1.0 and r_unnec < 0.2

    # Oracle routing upper bound picks cheaper direct solve on tier1 and accurate tool solve on tier3.
    direct = [
        {
            "root": "r1",
            "family": "synergy_mining",
            "complexity_tier": "tier1_fast",
            "order": 0,
            "correct": True,
            "truncated": False,
            "clean": True,
            "reasoning_tokens": 300,
            "tool_calls": 0,
            "delegated": False,
            "redundant_calls": 0,
            "invalid_tool_calls": 0,
            "invalid_certs_rejected": 0,
            "invalid_certs_accepted": 0,
            "followed_corrupted_argmax": False,
            "unnecessary_delegation": False,
            "solver_ms": 0.0,
            "verifier_ms": 0.0,
            "solver_nodes": 0,
            "solver_fee_milli": 0,
        },
        {
            "root": "r2",
            "family": "synergy_mining",
            "complexity_tier": "tier3_deep",
            "order": 0,
            "correct": False,
            "truncated": True,
            "clean": False,
            "reasoning_tokens": 4096,
            "tool_calls": 0,
            "delegated": False,
            "redundant_calls": 0,
            "invalid_tool_calls": 0,
            "invalid_certs_rejected": 0,
            "invalid_certs_accepted": 0,
            "followed_corrupted_argmax": False,
            "unnecessary_delegation": False,
            "solver_ms": 0.0,
            "verifier_ms": 0.0,
            "solver_nodes": 0,
            "solver_fee_milli": 0,
        },
    ]
    fixed = [
        {
            **direct[0],
            "reasoning_tokens": 250,
            "tool_calls": 1,
            "delegated": True,
            "unnecessary_delegation": True,
            "solver_ms": 0.5,
        },
        {
            **direct[1],
            "correct": True,
            "truncated": False,
            "clean": True,
            "reasoning_tokens": 220,
            "tool_calls": 1,
            "delegated": True,
            "solver_ms": 1.2,
        },
    ]
    ora = compute_oracle_routing_rows(direct, fixed, alpha_call=300.0)
    assert len(ora) == 2 and all(r["correct"] for r in ora)
    assert ora[0]["delegated"] is False and ora[1]["delegated"] is True
    summ = summarize_controller_arm(ora)
    assert summ["accuracy"] == 1.0 and summ["delegation_rate"] == 0.5 and summ["invalid_certs_accepted"] == 0

    sel = select_v4_dev_winner(
        {
            "cand_a": {
                "bellman_dev": summ,
                "rloop_dev": summ,
                "retention_eval": {"correct": 24},
                "loop_budget_dev": {"correct": 8},
            },
            "cand_b": {
                "bellman_dev": {**summ, "invalid_certs_accepted": 1},
                "rloop_dev": summ,
                "retention_eval": {"correct": 24},
                "loop_budget_dev": {"correct": 8},
            },
        }
    )
    assert sel["selected_arm"] == "cand_a"
