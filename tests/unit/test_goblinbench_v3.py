"""Offline deterministic unit tests for GoblinBench v3.1 (GB-V3.1)."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path

from datagoblin.goblinbench_v3 import DEFAULT_SEED, FAMILIES
from datagoblin.goblinbench_v3.bf02_bridge import LETTERS, bf02_legacy_panel
from datagoblin.goblinbench_v3.corpus import generate_pack, grade_response, load_panel, render_prompt
from datagoblin.goblinbench_v3.families import _bayes_acc_primary, create_formal_series_task, create_v3_task
from datagoblin.goblinbench_v3.metrics import paired_comparison, summarize_arm
from datagoblin.goblinbench_v3.mining import (
    build_opsd_teacher_prompt,
    greedy_mine_roots,
    select_best_native_trace,
)


def test_bf02_legacy_root_parity() -> None:
    dev_ids = [p["id"][:8] for p, _ in bf02_legacy_panel("dev", family="acquisition", size=8)]
    ood_ids = [p["id"][:8] for p, _ in bf02_legacy_panel("ood", family="acquisition", size=8)]
    assert dev_ids == ["01cb4608", "066a6c5e", "08681262", "0ab9582e", "19c381ac", "1fe00457", "226435e2", "2f64e711"]
    assert ood_ids == ["106e162b", "125f59ea", "17ea7832", "1c2c176b", "1e43f44f", "1e60c2e1", "1ff8876b", "243b2acf"]


def test_all_six_families_dual_oracle_and_structure() -> None:
    for split in ("train", "dev", "ood"):
        for family in FAMILIES:
            for idx in range(6):
                pub, gld = create_v3_task(family, split, idx, seed=DEFAULT_SEED)
                assert pub["id"] == gld["id"]
                assert len(pub["actions"]) == len(gld["q"])
                assert len(gld["optimal_indices"]) >= 1
                for order in (0, 1):
                    prompt, perm = render_prompt(pub, order=order)
                    assert "ANSWER: <option letter>" in prompt
                    opt_pos = perm.index(gld["optimal_indices"][0])
                    res = grade_response(pub, gld, perm, f"ANSWER: {LETTERS[opt_pos]}", clean=True)
                    assert res["correct"] is True
                    assert res["regret"] == "0"
                    assert res["wrong_completed"] is False


def test_synergy_decoy_defeats_one_step_greedy_and_null_stops() -> None:
    pub, gld = create_v3_task("synergy_mining", "dev", 0, seed=DEFAULT_SEED)
    assert gld["regime"] == "synergy_decoy"
    rows = pub["input"]["rows"]
    costs = pub["input"]["costs"]
    opt_act = pub["actions"][gld["optimal_indices"][0]]
    assert opt_act["action"] == "acquire"
    singletons = [(i, _bayes_acc_primary(rows, (i,)) - Fraction(costs[i], 1000)) for i in range(pub["input"]["m"])]
    greedy_first = max(singletons, key=lambda pair: pair[1])[0]
    # 2-step nonmyopic optimum picks one of the XOR features, NOT the noisy 1-step greedy decoy!
    assert opt_act["feature"] != greedy_first

    pub_null, gld_null = create_v3_task("synergy_mining", "dev", 2, seed=DEFAULT_SEED)
    assert gld_null["regime"] == "null_stop"
    opt_acts = [pub_null["actions"][i] for i in gld_null["optimal_indices"]]
    assert opt_acts == [{"action": "stop"}]


def test_correlated_evidence_trap_reverses_naive_claim() -> None:
    pub, gld = create_v3_task("correlated_evidence", "dev", 0, seed=DEFAULT_SEED)
    assert gld["regime"] == "correlated_trap"
    q_by_act = {a["action"]: Fraction(v) for a, v in zip(pub["actions"], gld["q"], strict=True)}
    assert q_by_act["claim_1"] < Fraction(0)
    assert q_by_act["abstain"] == Fraction(0)


def test_molt_memory_cumulative_error_and_cascade_repair() -> None:
    # idx=0 -> cum_error_overflow: clean DAG but cumulative error > tol -> reuse invalid (-1)!
    pub0, gld0 = create_v3_task("molt_memory", "dev", 0, seed=DEFAULT_SEED)
    assert gld0["regime"] == "dag_cum_error_overflow"
    q0 = {a["op"]: Fraction(v) for a, v in zip(pub0["actions"], gld0["q"], strict=True)}
    assert q0["reuse"] == Fraction(-1)

    # idx=2 -> cascade_repair_ok: 2 tainted nodes <= max_repair_hops -> cascade_repair valid & wins!
    pub2, gld2 = create_v3_task("molt_memory", "dev", 2, seed=DEFAULT_SEED)
    assert gld2["regime"] == "dag_cascade_repair_ok"
    assert pub2["actions"][gld2["optimal_indices"][0]]["op"] == "cascade_repair"

    # idx=4 -> cascade_hops_exceeded: 3 tainted nodes > max_repair_hops -> cascade_repair invalid (-1)!
    pub4, gld4 = create_v3_task("molt_memory", "dev", 4, seed=DEFAULT_SEED)
    assert gld4["regime"] == "dag_cascade_hops_exceeded"
    q4 = {a["op"]: Fraction(v) for a, v in zip(pub4["actions"], gld4["q"], strict=True)}
    assert q4["cascade_repair"] == Fraction(-1)


def test_mech_gate_probe_voi_and_calibrated_abstain() -> None:
    pub, gld = create_v3_task("mech_gate", "dev", 0, seed=DEFAULT_SEED)
    assert gld["regime"] == "probe_identifies_pass"
    opt_act = pub["actions"][gld["optimal_indices"][0]]
    assert opt_act == {"op": "probe", "id": "bpd_pass_probe"}

    pub_ab, gld_ab = create_v3_task("mech_gate", "dev", 2, seed=DEFAULT_SEED)
    assert gld_ab["regime"] == "calibrated_abstain"
    assert pub_ab["actions"][gld_ab["optimal_indices"][0]] == {"op": "abstain"}


def test_formal_series_retention_dual_oracle() -> None:
    for idx in range(8):
        pub, gld = create_formal_series_task("retention", idx, seed=DEFAULT_SEED)
        _prompt, perm = render_prompt(pub)
        assert perm == []
        res_ok = grade_response(pub, gld, perm, f"ANSWER: {gld['answer']}", clean=True)
        res_bad = grade_response(pub, gld, perm, f"ANSWER: {int(gld['answer']) + 1}", clean=True)
        assert res_ok["correct"] is True
        assert res_bad["correct"] is False
        assert res_bad["wrong_completed"] is True


def test_pack_zero_cross_split_leakage(tmp_path: Path) -> None:
    manifest = generate_pack(tmp_path / "pack", train_per_family=6, dev_per_family=3, ood_per_family=3)
    assert manifest["leakage_verified"] is True
    train_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "train")}
    dev_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "dev")}
    ood_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "ood")}
    bf02_eval_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "bf02_dev_acq")} | {
        p["id"] for p, _ in load_panel(tmp_path / "pack", "bf02_ood_acq")
    }
    ret_eval_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "retention_eval")}
    ret_train_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "retention_train")}
    bf02_train_ids = {p["id"] for p, _ in load_panel(tmp_path / "pack", "bf02_train_acq")}

    eval_union = dev_ids | ood_ids | bf02_eval_ids | ret_eval_ids
    train_union = train_ids | ret_train_ids | bf02_train_ids
    assert dev_ids.isdisjoint(ood_ids)
    assert train_union.isdisjoint(eval_union)


def test_mining_opsd_and_metrics_invariants() -> None:
    pub_a, gld_a = create_v3_task("voi_acquisition", "train", 0, seed=DEFAULT_SEED)
    pub_b, gld_b = create_v3_task("synergy_mining", "train", 0, seed=DEFAULT_SEED)
    gold_map = {pub_a["id"]: gld_a, pub_b["id"]: gld_b}
    probe_rows = [
        {
            "root": pub_a["id"],
            "family": "voi_acquisition",
            "order": 0,
            "correct": False,
            "clean": True,
            "regret": "1/4",
            "generated_tokens": 2500,
        },
        {
            "root": pub_a["id"],
            "family": "voi_acquisition",
            "order": 1,
            "correct": False,
            "clean": False,
            "regret": None,
            "generated_tokens": 4096,
        },
        {
            "root": pub_b["id"],
            "family": "synergy_mining",
            "order": 0,
            "correct": True,
            "clean": True,
            "regret": "0",
            "generated_tokens": 600,
        },
        {
            "root": pub_b["id"],
            "family": "synergy_mining",
            "order": 1,
            "correct": True,
            "clean": True,
            "regret": "0",
            "generated_tokens": 650,
        },
    ]
    mined = greedy_mine_roots(probe_rows, gold_map, budget=2, min_per_family=0)
    assert mined[0]["root"] == pub_a["id"]
    assert mined[0]["mining_score"] > mined[1]["mining_score"]

    s_prompt, t_prompt, _ = build_opsd_teacher_prompt(pub_a, gld_a, order=0)
    assert "Option values in current letter order" not in s_prompt
    assert "Option values in current letter order" in t_prompt

    from datagoblin.goblinbench_v3.mining import build_clean_native_turn, has_teacher_leak

    assert has_teacher_leak("The oracle note says run 1 is best.") is not None
    assert has_teacher_leak("Posterior weights are w=(4, 36, 27, 27), sum W=94.") is None
    assert build_clean_native_turn("Oracle note confirms A.", "ANSWER: A") is None
    valid_turn = build_clean_native_turn(
        "Compute exact unnormalized weights w=(4,36,27,27), total W=94; compare stop vs run1 and run2; run1 wins.",
        "ANSWER: A",
    )
    assert valid_turn is not None

    best = select_best_native_trace(
        [
            {
                "tier": "clean_opsd_vis2think",
                "clean": True,
                "correct": True,
                "generated_tokens": 500,
                "assistant_content": [
                    {"type": "thinking", "thinking": "The oracle note confirms option A is optimal."},
                    {"type": "text", "text": "ANSWER: A"},
                ],
            },
            {
                "tier": "clean_opsd_vis2think",
                "clean": True,
                "correct": True,
                "generated_tokens": 1100,
                "assistant_content": valid_turn,
            },
            {
                "tier": "unprivileged",
                "clean": True,
                "correct": True,
                "generated_tokens": 1300,
                "assistant_content": valid_turn,
            },
            {
                "tier": "unprivileged",
                "clean": True,
                "correct": False,
                "generated_tokens": 200,
                "assistant_content": valid_turn,
            },
        ]
    )
    # Must reject the 500-token leaked trace and prefer the unprivileged trace within 1800 tok!
    assert best is not None and best["tier"] == "unprivileged" and best["generated_tokens"] == 1300

    cand_rows = [
        {
            "root": "r1",
            "family": "f1",
            "order": 0,
            "correct": True,
            "clean": True,
            "regret": "0",
            "generated_tokens": 800,
            "prompt_tokens": 200,
        },
        {
            "root": "r1",
            "family": "f1",
            "order": 1,
            "correct": True,
            "clean": True,
            "regret": "0",
            "generated_tokens": 900,
            "prompt_tokens": 200,
        },
        {
            "root": "r2",
            "family": "f1",
            "order": 0,
            "correct": True,
            "clean": True,
            "regret": "0",
            "generated_tokens": 1100,
            "prompt_tokens": 200,
        },
        {
            "root": "r2",
            "family": "f1",
            "order": 1,
            "correct": False,
            "clean": True,
            "regret": "1/10",
            "generated_tokens": 1200,
            "prompt_tokens": 200,
        },
    ]
    base_rows = [
        {
            "root": "r1",
            "family": "f1",
            "order": 0,
            "correct": False,
            "clean": False,
            "regret": None,
            "generated_tokens": 4096,
            "prompt_tokens": 200,
        },
        {
            "root": "r1",
            "family": "f1",
            "order": 1,
            "correct": False,
            "clean": False,
            "regret": None,
            "generated_tokens": 4096,
            "prompt_tokens": 200,
        },
        {
            "root": "r2",
            "family": "f1",
            "order": 0,
            "correct": True,
            "clean": True,
            "regret": "0",
            "generated_tokens": 1400,
            "prompt_tokens": 200,
        },
        {
            "root": "r2",
            "family": "f1",
            "order": 1,
            "correct": False,
            "clean": True,
            "regret": "1/10",
            "generated_tokens": 1500,
            "prompt_tokens": 200,
        },
    ]
    summ = summarize_arm(cand_rows)
    assert summ["both_orders_correct"] == 1
    assert summ["order_flips"] == 1
    assert summ["budget_curve_counts"]["le_1024"] == 2
    cmp_res = paired_comparison(cand_rows, base_rows, n_boot=500)
    assert cmp_res["root_both_orders_wins"] == 1
    assert cmp_res["root_both_orders_losses"] == 0
    assert cmp_res["token_savings_pct"] > 50.0
    assert Counter(r["family"] for r in cand_rows)["f1"] == 4
