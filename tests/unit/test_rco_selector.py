"""Unit tests for the pure-NumPy Floodgates / DataGoblin RCO selector."""

from __future__ import annotations

import numpy as np
import pytest

from datagoblin.datasets.rco_selector import (
    CandidateItem,
    ObjectiveConfig,
    QUBOConfig,
    RCOConfig,
    budget_normal,
    project_tangent,
    qualify_rco_exact_feasible,
    retract_block,
    select_greedy,
    select_qubo_sa,
    select_rco,
    select_uniform_stratified,
)


def _mini_pool() -> list[CandidateItem]:
    items: list[CandidateItem] = []
    for i in range(4):
        items.append(
            CandidateItem(
                item_id=f"rep_{i}",
                group_id=f"rep_ep_{i}",
                stratum=f"replay:s{i % 2}",
                is_replay=True,
                cost_tokens=40 + 10 * i,
                value=0.45 + 0.08 * i,
                verified=True,
                text=f"court whisper compact intrigue {i}",
                features=(1.0, float(i) / 4.0, 0.2),
            )
        )
    for i in range(10):
        items.append(
            CandidateItem(
                item_id=f"dip_{i}",
                group_id=f"dip_ep_{i}",
                stratum=f"dip:s{i % 3}",
                is_replay=False,
                cost_tokens=90 + 15 * i,
                value=0.35 + 0.06 * i,
                verified=True,
                text=f"diplomacy orders support fleet army {i % 3} turn {i}",
                features=(0.0, float(i) / 10.0, 0.5 + 0.1 * (i % 3)),
            )
        )
    return items


def test_retraction_and_tangent_orthogonality() -> None:
    rng = np.random.default_rng(7)
    alpha = rng.normal(0.0, 0.6, size=12)
    costs = np.linspace(30.0, 180.0, 12)
    target = 0.5 * float(np.sum(costs))
    a_new, achieved, _ = retract_block(alpha, costs, target)
    assert abs(achieved - target) < 1e-5
    nb = budget_normal(a_new, costs)
    grad = rng.normal(size=12)
    g_proj, _ = project_tangent(grad, nb)
    rel_orth = abs(float(np.dot(g_proj, nb))) / max(1e-12, float(np.linalg.norm(g_proj) * np.linalg.norm(nb)))
    assert rel_orth < 1e-12


def test_rco_matches_exact_feasible_tiny() -> None:
    pool = _mini_pool()
    res = qualify_rco_exact_feasible(pool, sizes=(10, 12), seed=20261228)
    assert res["all_feasible"] is True
    assert res["all_exact_matched"] is True


def test_leak_and_unverified_gates() -> None:
    pool = _mini_pool()
    leaked = [*pool, CandidateItem("leak_1", "g", "dip:s0", False, 100, 0.9, True, split="test")]
    with pytest.raises(ValueError, match="Non-train"):
        select_rco(leaked, target_tokens=800, target_replay_tokens=110)

    unver = [*pool, CandidateItem("bad_1", "g", "dip:s0", False, 100, 0.9, False, split="train")]
    rec = select_rco(
        unver,
        target_tokens=800,
        target_replay_tokens=110,
        cfg=RCOConfig(
            objective=ObjectiveConfig(min_per_stratum=1, budget_tol_frac=0.10, replay_tol_frac=0.20),
            tight_budget_tol_frac=0.05,
            tight_replay_tol_frac=0.15,
            steps=80,
            restarts=3,
        ),
    )
    assert rec["n_rejected_unverified"] == 1
    assert "bad_1" not in rec["selected_item_ids"]
    assert rec["repair_edits"] == 0
    assert rec["final_feasibility"]["feasible"] is True


def test_all_four_selectors_run_matched() -> None:
    pool = _mini_pool()
    obj_cfg = ObjectiveConfig(min_per_stratum=1, budget_tol_frac=0.12, replay_tol_frac=0.25)
    a = select_uniform_stratified(pool, target_tokens=850, target_replay_tokens=110, obj_cfg=obj_cfg)
    b = select_greedy(pool, target_tokens=850, target_replay_tokens=110, obj_cfg=obj_cfg)
    c = select_qubo_sa(
        pool,
        target_tokens=850,
        target_replay_tokens=110,
        cfg=QUBOConfig(objective=obj_cfg, sa_restarts=6, sa_sweeps=25),
    )
    r = select_rco(
        pool,
        target_tokens=850,
        target_replay_tokens=110,
        cfg=RCOConfig(
            objective=obj_cfg, tight_budget_tol_frac=0.06, tight_replay_tol_frac=0.15, steps=80, restarts=3
        ),
    )
    for rec in (a, b, c, r):
        assert rec["zero_test_info_guaranteed"] is True
        assert rec["final_feasibility"]["all_verified"] is True
        assert rec["final_feasibility"]["all_train"] is True
    assert r["repair_edits"] == 0
    assert r["final_feasibility"]["feasible"] is True
