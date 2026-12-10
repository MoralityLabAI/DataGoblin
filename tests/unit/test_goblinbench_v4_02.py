"""Offline deterministic unit tests for GoblinBench v4.02 (GB-V4-02)."""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import numpy as np
import pytest

from datagoblin.goblinbench_v3.corpus import grade_response
from datagoblin.goblinbench_v4_02 import RECOVERY_REGIMES, RESEARCH_ACTIONS
from datagoblin.goblinbench_v4_02.bpd_student_gym import generate_student_recovery_dataset, run_bpd_student_study
from datagoblin.goblinbench_v4_02.campaign_v42 import select_v42_dev_winner
from datagoblin.goblinbench_v4_02.economics import (
    ECONOMIC_REGIMES,
    compute_budget_constrained_oracle,
    compute_pareto_frontier,
    row_research_utility,
    summarize_economics,
)
from datagoblin.goblinbench_v4_02.mech_interp import compare_lora_adapters
from datagoblin.goblinbench_v4_02.phase0_identity import compare_item_rows
from datagoblin.goblinbench_v4_02.policy_runner import canonical_action_key, parse_research_action, v42_rlvr_reward
from datagoblin.goblinbench_v4_02.recovery_gym import (
    execute_v42_tool,
    generate_v42_pack,
    make_recovery_item,
    render_v42_prompt,
    verify_v42_certificate,
)


def test_all_8_recovery_regimes_exact_oracles_and_corrupt_rejection() -> None:
    rng = random.Random(20261215)
    for reg in RECOVERY_REGIMES:
        pub, gld = make_recovery_item(reg, rng)
        assert pub["family"] == "recovery_loop"
        assert gld["regime"] == reg
        assert len(gld["optimal_indices"]) >= 1
        assert len(gld["q"]) == len(pub["actions"])
        p0, perm0 = render_v42_prompt(pub, order=0, allow_tools=True)
        p1, perm1 = render_v42_prompt(pub, order=1, allow_tools=True)
        assert perm0 != perm1
        assert "<research_action>" in p0 and "<research_action>" in p1
        # Verify optimal answer grades cleanly under both orders.
        for perm in (perm0, perm1):
            opt_pos = perm.index(gld["optimal_indices"][0])
            ans = f"ANSWER: {'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[opt_pos]}"
            gr = grade_response(pub, gld, perm, ans, clean=True)
            assert gr["correct"] is True and gr["regret"] == "0"
        if reg == "justified_abstention_optimal":
            assert canonical_action_key(pub["actions"][gld["optimal_indices"][0]]) == "ABSTAIN"

    # Verify bayes_evidence_combine independent verifier rejects 100% of corruptions.
    args = {
        "prior": ["1/3", "1/3", "1/3"],
        "observations": [{"source": "s1", "likelihoods": ["4/5", "1/5", "1/5"]}],
        "reward_correct": "1",
        "penalty_wrong": "2",
        "allow_abstain": True,
        "abstain_payoff": "0",
    }
    good = execute_v42_tool("bayes_evidence_combine", args)
    assert good["status"] == "OK"
    assert verify_v42_certificate("bayes_evidence_combine", args, good["certificate"])["valid"] is True
    for mode in ("flip_argmax", "perturb_value", "tamper_hash", "corrupt_posterior"):
        bad = execute_v42_tool("bayes_evidence_combine", args, corrupt_mode=mode)
        assert verify_v42_certificate("bayes_evidence_combine", args, bad["certificate"])["valid"] is False


def test_pack_custody_and_research_action_parser_anti_leakage(tmp_path: Path) -> None:
    manifest = generate_v42_pack(
        tmp_path,
        seed=20261299,
        bellman_train_per_fam_tier=1,
        bellman_dev_per_fam_tier=1,
        bellman_ood_per_fam_tier=1,
        recovery_train_per_regime=1,
        recovery_dev_per_regime=1,
        recovery_ood_per_regime=1,
    )
    assert manifest["leakage_verified"] is True
    assert manifest["sealed_ood_total_roots"] == 17  # 9 bellman + 8 recovery

    # All 7 structured actions parse cleanly; forbidden private keys are hard-rejected.
    for act in RESEARCH_ACTIONS:
        obj, err, kind = parse_research_action(f'<research_action>{{"action": "{act}"}}</research_action>')
        assert err is None and obj is not None and obj["action"] == act and kind == "research_action"

    _, err_priv, _ = parse_research_action(
        '<research_action>{"action": "PROBE", "args": {"gold": [1, 2]}}</research_action>'
    )
    assert err_priv == "forbidden_private_key_in_action"

    # Legacy <tool_call> compatibility for frozen V4 SFT baseline.
    leg, lerr, lkind = parse_research_action('<tool_call>{"tool": "bellman_bayes_2step", "backup": true}</tool_call>')
    assert lerr is None and leg is not None and leg["action"] == "RETRY" and lkind == "legacy_tool_call"


def test_experimental_economics_oracle_pareto_and_phase0_diff() -> None:
    row_fast = {
        "arm": "learned",
        "root": "r1",
        "order": 0,
        "correct": True,
        "truncated": False,
        "regret": "0",
        "reasoning_tokens": 300,
        "tool_calls": 0,
        "delegated": False,
        "solver_ms": 0.0,
        "verifier_ms": 0.0,
        "solver_fee_milli": 0,
        "invalid_certs_accepted": 0,
        "redundant_calls": 0,
        "invalid_action_calls": 0,
        "unnecessary_delegation": False,
        "followed_corrupted_argmax": False,
    }
    row_exp = {
        **row_fast,
        "arm": "deterministic_fallback",
        "reasoning_tokens": 100,
        "tool_calls": 2,
        "delegated": True,
        "solver_ms": 900.0,
        "solver_fee_milli": 250,
        "unnecessary_delegation": True,
    }
    assert row_research_utility(row_fast, "high_tool_cost") > row_research_utility(row_exp, "high_tool_cost")
    assert v42_rlvr_reward(row_fast) > v42_rlvr_reward(row_exp)

    ora = compute_budget_constrained_oracle({"a": [row_fast], "b": [row_exp]}, regime_name="high_tool_cost")
    assert len(ora) == 1 and ora[0]["oracle_source_arm"] == "learned"
    pf = compute_pareto_frontier({"a": [row_fast], "b": [row_exp]}, regime_name="high_tool_cost")
    assert "a" in pf["pareto_frontier_arms"]
    assert set(summarize_economics([row_fast]).keys()) == set(ECONOMIC_REGIMES.keys())

    cmp_p0 = compare_item_rows([row_fast], [row_exp], is_controller=True)
    assert cmp_p0["outcome_agreement_rate"] == 1.0 and cmp_p0["tool_decision_agreement_rate"] == 0.0


def test_exact_lowrank_lora_fingerprints_and_bpd_student_contract(tmp_path: Path) -> None:
    # Build two tiny synthetic PEFT safetensors files and verify exact thin-QR delta == dense numpy delta!
    def _write_fake_adapter(d: Path, A: np.ndarray, B: np.ndarray) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 16, "peft_type": "LORA"}), encoding="utf-8"
        )
        a_bytes = A.astype(np.float32).tobytes()
        b_bytes = B.astype(np.float32).tobytes()
        hdr = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F32",
                "shape": list(A.shape),
                "data_offsets": [0, len(a_bytes)],
            },
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": {
                "dtype": "F32",
                "shape": list(B.shape),
                "data_offsets": [len(a_bytes), len(a_bytes) + len(b_bytes)],
            },
        }
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + a_bytes + b_bytes)

    rng = np.random.default_rng(7)
    A1, B1 = rng.normal(size=(4, 16)).astype(np.float32), rng.normal(size=(12, 4)).astype(np.float32)
    A2, B2 = (
        A1 + 0.1 * rng.normal(size=(4, 16)).astype(np.float32),
        B1 + 0.1 * rng.normal(size=(12, 4)).astype(np.float32),
    )
    _write_fake_adapter(tmp_path / "ad1", A1, B1)
    _write_fake_adapter(tmp_path / "ad2", A2, B2)
    fp = compare_lora_adapters(tmp_path / "ad1", tmp_path / "ad2", base_label="a1", cand_label="a2")
    exact_dense_delta = float(np.linalg.norm(4.0 * (B2 @ A2 - B1 @ A1), "fro"))
    assert abs(fp["global_delta_frobenius"] - exact_dense_delta) < 1e-4

    # Verify BPD-compatible local student dataset + fast 15-step smoke run validates BPD contract!
    ds = generate_student_recovery_dataset(n_train=64, n_eval=32, seed=99)
    assert len(ds["train"]) == 64 and len(ds["eval"]) == 32


def test_bpd_student_gym_contract_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    stu_rec = run_bpd_student_study(
        out_dir=tmp_path / "stu", seeds=(101,), n_loops=4, steps=15, batch_size=32, device_preference="cpu"
    )
    assert stu_rec["bpd_contract_validated_comparisons_count"] >= 1
    assert all(c["bpd_mechanism_verified"] is False for c in stu_rec["bpd_contract_validated_comparisons"])


def test_dev_selection_rejects_invalid_cert_or_guard_regression() -> None:
    good_arm = {
        "accuracy": 0.95,
        "harness_safety": {"invalid_certs_accepted": 0},
        "model_recovery_quality": {
            "corrupted_trap_accuracy": 0.9,
            "unavailable_fallback_accuracy": 0.9,
            "redundant_calls": 0,
            "invalid_action_calls": 0,
        },
        "economics": {"balanced": {"mean_research_utility": 0.85}},
    }
    bad_cert = {**good_arm, "harness_safety": {"invalid_certs_accepted": 1}}
    sel = select_v42_dev_winner(
        {
            "safe": {
                "bellman_dev": good_arm,
                "recovery_dev": good_arm,
                "retention_eval": {"correct": 24},
                "loop_budget_dev": {"correct": 8},
            },
            "unsafe": {
                "bellman_dev": bad_cert,
                "recovery_dev": good_arm,
                "retention_eval": {"correct": 24},
                "loop_budget_dev": {"correct": 8},
            },
        }
    )
    assert sel["selected_arm"] == "safe"
