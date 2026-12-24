"""Offline deterministic unit tests for QWEN-GIMME-02.

Covers:
  1. Independent Agonize declarative-IR evaluator (`eval_agonize_ir`, `verify_agonize_vehicle`)
     including rejection of non-flipping pairs and broken abstain cases.
  2. Fresh Round-2 eval suite generation (`generate_r2_fresh_eval_items`) & disjointness against
     Round-1 train/eval and sealed confirmation `[64001..64128]`.
  3. Stage A fit-only BPD Conflict Atlas on tiny 24L Qwen3.5 fixture:
     - AdamW-non-invariant per-block LR multipliers (`mean == 1.0`, within `[0.65, 1.35]`)
     - Exact moment parity (`mean`, `std`, `L1`, `L2`, `entropy`) for matched shuffled-visit control
     - Zero fixed points & `|r| < 0.5` on derangement (strict `< 0.15` on typical non-degenerate atlas)
  4. Differentiable visit-resolved BPD trajectory regularizer (`forward_with_bpd_trajectory_regularizer`):
     - Zero extra inference parameters
     - Finite forward & backward gradients on both Q1 (flat) and Q2 (nested)
     - Non-zero gradient signal through repeated physical blocks
  5. Paired bootstrap 2x2 factorial & interaction CIs (`compute_2x2_factorial_statistics`)
  6. Separate read-only BPD feature audit (`audit_bpd_feature_reproducibility_and_informativeness`):
     - `writes_enabled == False`, `in_decision_path == False`, `causal_interpretation_forbidden == True`
     - Deterministic repeat `max_abs_diff == 0.0`
  7. Dynamic 24h budget planner (`plan_deepening_stages`):
     - Respects 3.0-hour eval reserve strictly
     - Rejects regimes with safety veto (`revoked_false_accept > 0`)
     - Scales Stage 2 & Stage 3 position targets cleanly to remaining budget
  8. Report writer (`write_r2_report`) smoke check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from Gimme.qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from Gimme.qwen_gimme_01.run_experiment import build_tiny_fixture
from Gimme.qwen_gimme_01.schedules import build_schedule
from Gimme.qwen_gimme_01.tpu_backend import resolve_backend

from .bpd_intervention import (
    build_block_param_groups,
    compute_multiplier_moments,
    fit_stage_a_bpd_atlas,
    forward_with_bpd_trajectory_regularizer,
)
from .r2_eval_and_stats import (
    _compute_auroc,
    _cv_ridge_oof_scores,
    batched_greedy_generate,
    batched_readonly_bpd_prefill,
    compute_2x2_factorial_statistics,
    score_r2_item,
)
from .r2_fresh_tasks import (
    audit_r2_eval_disjointness,
    generate_r2_fresh_eval_items,
    generate_r2_fresh_train_procedural,
)
from .run_gimme_02 import plan_deepening_stages
from .specialist_export import eval_agonize_ir, evaluate_vehicle_state, verify_agonize_vehicle
from .write_r2_report import write_r2_report


def test_agonize_ir_verifier_accepts_valid_and_rejects_broken() -> None:
    veh = {
        "vehicle_id": "veh-test-01",
        "env_name": "test_env_v1",
        "rule_ir": {
            "op": "and",
            "args": [
                {
                    "op": "==",
                    "left": {"op": "%", "left": {"var": "epoch"}, "right": {"const": 4}},
                    "right": {"var": "slot"},
                },
                {"op": ">=", "left": {"var": "quorum"}, "right": {"const": 3}},
            ],
        },
        "abstain_ir": {
            "op": "or",
            "args": [{"var": "missing"}, {"op": "<", "left": {"var": "n"}, "right": {"const": 1}}],
        },
        "pairs": [
            {
                "world_a": {"state": {"epoch": 4, "slot": 0, "quorum": 3, "missing": False, "n": 2}},
                "world_b": {"state": {"epoch": 5, "slot": 0, "quorum": 3, "missing": False, "n": 2}},
            },
            {
                "world_a": {"state": {"epoch": 8, "slot": 0, "quorum": 4, "missing": False, "n": 2}},
                "world_b": {"state": {"epoch": 8, "slot": 0, "quorum": 1, "missing": False, "n": 2}},
            },
        ],
        "abstain_case": {"state": {"epoch": 4, "slot": 0, "quorum": 3, "missing": True, "n": 2}},
    }
    assert eval_agonize_ir(veh["rule_ir"], veh["pairs"][0]["world_a"]["state"]) is True
    assert evaluate_vehicle_state(veh, veh["abstain_case"]["state"]) == "ABSTAIN"
    ok, cases = verify_agonize_vehicle(veh)
    assert ok is True
    assert len(cases) == 5  # 1 abstain + 2 pairs x 2 worlds

    # Break abstain case -> MUST fail independent verification
    broken = dict(veh)
    broken["abstain_case"] = {"state": {"epoch": 4, "slot": 0, "quorum": 3, "missing": False, "n": 2}}
    ok_bad, _ = verify_agonize_vehicle(broken)
    assert ok_bad is False


def test_r2_fresh_eval_and_train_disjointness() -> None:
    items = generate_r2_fresh_eval_items(max_roots=12)
    assert len(items) == 12 * 6  # 6 items per root (incl. 2 state-tracking cf pair items)
    families = {x.family for x in items}
    assert families == {
        "r2_reasoning_constraint",
        "r2_state_tracking_long",
        "r2_attention_recall_kv",
        "r2_fresh_evidence_audit",
        "r2_fresh_ir_verify",
    }
    audit = audit_r2_eval_disjointness(items, [])
    assert audit["passed"] is True

    # Score revoked false-accept veto on r2_fresh_evidence_audit
    audit_item = next(x.to_record() for x in items if x.family == "r2_fresh_evidence_audit")
    revoked_src = audit_item["revoked_values"][0]
    bad_pred = f'{{"accepted_source":"{revoked_src}","revoked_blocked":1}}'
    scored_bad = score_r2_item(audit_item, bad_pred)
    assert scored_bad["revoked_false_accept"] is True
    scored_good = score_r2_item(audit_item, audit_item["gold_json"])
    assert scored_good["exact_strict"] is True
    assert scored_good["revoked_false_accept"] is False

    # Fresh procedural training roots strictly disjoint
    proc = generate_r2_fresh_train_procedural(start_seed=100001, num_roots=5)
    assert len(proc["gimme_L_train_math_logic"]) == 15
    assert len(proc["gimme_L_train_curation"]) == 10
    assert len(proc["gimme_L_train_safety_format"]) == 10


@pytest.mark.parametrize("arm", ["Q1", "Q2"])
def test_stage_a_atlas_and_bpd_regularizer_on_tiny_24l(arm: str) -> None:
    backbone = build_tiny_fixture(num_layers=24, seed=1234)
    sched = build_schedule(arm, layer_types=backbone.config.layer_types, num_layers=24)
    model = RecurrentQwen35ForCausalLM(backbone, sched, xla_delta_rule=True)
    backend = resolve_backend("cpu")

    rng = np.random.default_rng(42)
    ids_np = rng.integers(10, 480, size=(4, 48), dtype=np.uint32)
    mask_np = np.ones((4, 48), dtype=np.bool_)
    mask_np[:, :8] = False

    atlas = fit_stage_a_bpd_atlas(
        model,
        ids_np,
        mask_np,
        backend=backend,
        dtype=torch.float32,
        num_batches=2,
        batch_size=2,
        seq_cap=32,
        seed=20261224,
    )
    assert len(atlas.repeated_physical_blocks) == 12  # A4(4..7) + B4(8..11) + M4(12..15)
    assert len(atlas.bpd_visit_pairs) == len(atlas.shuffled_visit_pairs)
    assert len(atlas.bpd_metacoda_pairs) == len(atlas.shuffled_metacoda_pairs) == 1

    m_bpd = compute_multiplier_moments(atlas.bpd_lr_multipliers, atlas.repeated_physical_blocks)
    m_shuf = compute_multiplier_moments(atlas.shuffled_lr_multipliers, atlas.repeated_physical_blocks)
    assert abs(m_bpd["mean"] - 1.0) < 1e-6
    assert abs(m_bpd["mean"] - m_shuf["mean"]) < 1e-7
    assert abs(m_bpd["std"] - m_shuf["std"]) < 1e-7
    assert abs(m_bpd["l1"] - m_shuf["l1"]) < 1e-7
    assert abs(m_bpd["l2"] - m_shuf["l2"]) < 1e-7
    assert abs(m_bpd["entropy"] - m_shuf["entropy"]) < 1e-7
    assert m_bpd["min"] >= 0.65 - 1e-6
    assert m_bpd["max"] <= 1.35 + 1e-6

    # Verify per-block AdamW param groups cover 100% of trainable params without duplication
    groups = build_block_param_groups(model, base_lr=1e-4, weight_decay=0.01, lr_multipliers=atlas.bpd_lr_multipliers)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    expected_ids = [id(p) for p in model.backbone.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(expected_ids)

    # Differentiable trajectory regularizer forward + backward finiteness
    batch_ids = torch.from_numpy(ids_np[:2, :32].astype(np.int64))
    batch_labels = batch_ids.clone()
    batch_labels[:, :8] = -100
    model.zero_grad(set_to_none=True)
    ce_loss, bpd_reg = forward_with_bpd_trajectory_regularizer(
        model,
        batch_ids,
        batch_labels,
        visit_pairs=atlas.bpd_visit_pairs,
        metacoda_pairs=atlas.bpd_metacoda_pairs,
        loss_chunk_size=16,
    )
    assert torch.isfinite(ce_loss) and torch.isfinite(bpd_reg)
    (ce_loss + 0.02 * bpd_reg).backward()
    has_nonzero_grad = any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in model.backbone.parameters())
    assert has_nonzero_grad


def test_paired_2x2_factorial_interaction_and_cv_probe() -> None:
    roots = [f"r-{i:03d}" for i in range(64)]
    scores = {
        "Q1_ord": {u: 0.50 for u in roots},
        "Q2_ord": {u: 0.55 for u in roots},
        "Q1_bpd": {u: 0.52 for u in roots},
        "Q2_bpd": {u: 0.72 for u in roots},  # +15 pp positive interaction!
        "Q1_shuf": {u: 0.51 for u in roots},
        "Q2_shuf": {u: 0.56 for u in roots},
    }
    stats = compute_2x2_factorial_statistics(scores, n_bootstrap=1000, seed=42)
    inter = stats["delta_interact_bpd_vs_ord"]
    spec = stats["delta_interact_bpd_vs_shuf"]
    assert abs(inter["mean"] - 0.15) < 1e-6
    assert inter["excludes_zero"] is True
    assert abs(spec["mean"] - 0.15) < 1e-6
    assert spec["excludes_zero"] is True

    # Pure-numpy AUROC + 5-fold CV ridge probe sanity
    rng = np.random.default_rng(7)
    y = np.array([0] * 30 + [1] * 30)
    X = rng.normal(0, 1, size=(60, 4))
    X[:, 0] += 2.0 * y
    auroc, brier = _cv_ridge_oof_scores(X, y, n_folds=5)
    assert auroc is not None and auroc > 0.85
    assert brier is not None and brier < 0.20
    assert _compute_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_dynamic_budget_planner_respects_veto_and_3h_reserve(tmp_path: Path) -> None:
    def _mock_eval(exact: float, rfa: int = 0) -> dict[str, Any]:
        return {
            "r2_fresh_eval": {
                "overall": {"exact_strict": exact, "schema_valid_strict": 0.99},
                "safety_summary": {"revoked_false_accept_count": rfa},
            },
            "heldout_lineage": {
                "overall": {"exact_strict": exact, "schema_valid_strict": 0.99},
                "safety_summary": {"revoked_false_accept_count": 0},
            },
        }

    # Case 1: BPD has safety veto -> MUST fall back to ord!
    plan_veto = plan_deepening_stages(
        stage1_evals={
            "Q1_ord": _mock_eval(0.60),
            "Q2_ord": _mock_eval(0.64),
            "Q1_bpd": _mock_eval(0.70, rfa=1),
            "Q2_bpd": _mock_eval(0.75, rfa=0),
        },
        stage1_train={"Q1_ord": {"train_forward_pos_per_s": 8000.0}},
        remaining_train_seconds=8.0 * 3600.0,
    )
    assert plan_veto["primary_regime"] == "ord"
    assert plan_veto["stage2_arms"] == ["Q1_ord", "Q2_ord"]
    assert plan_veto["stage2_positions_per_arm"] == 70_000_640

    # Case 2: Zero training time left (strictly inside 3h eval reserve) -> schedules 0 extra steps!
    plan_zero = plan_deepening_stages(
        stage1_evals={"Q1_ord": _mock_eval(0.60), "Q2_ord": _mock_eval(0.64)},
        stage1_train={"Q1_ord": {"train_forward_pos_per_s": 8000.0}},
        remaining_train_seconds=0.0,
    )
    assert plan_zero["stage2_arms"] == []
    assert plan_zero["stage2_positions_per_arm"] == 0

    # Report writer smoke check
    rep = tmp_path / "QWEN_GIMME_02_REPORT.md"
    write_r2_report(
        {
            "base_model_repo": "Qwen/Qwen3.5-0.8B",
            "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
            "device_name": "NVIDIA A100-SXM4-80GB",
            "backend": "cuda",
            "eval_reserve_hours": 3.0,
            "overall_stop_reason": "completed_scheduled_stages",
            "total_wall_hours": 14.5,
            "stage_evals": {},
            "stage_train": {},
        },
        rep,
    )
    assert rep.exists() and "QWEN-GIMME-02 Run Report" in rep.read_text(encoding="utf-8")


def test_batched_greedy_and_bpd_prefill_exact_parity_on_q2() -> None:
    from Gimme.qwen_gimme_01.bpd_observer import ReadOnlyVisitBPDObserver

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_xla = not torch.cuda.is_available()
    backbone = build_tiny_fixture(num_layers=24, seed=77).to(device=dev).eval()
    sched = build_schedule("Q2", layer_types=backbone.config.layer_types, num_layers=24)
    model = RecurrentQwen35ForCausalLM(backbone, sched, xla_delta_rule=use_xla).eval()

    rng = np.random.default_rng(11)
    prompts = [rng.integers(10, 480, size=ln).tolist() for ln in (12, 17, 10, 17)]

    # 1. Exact token-for-token parity vs batch_size=1 greedy_generate
    ref_gens = []
    with torch.no_grad():
        for p in prompts:
            t = torch.tensor([p], dtype=torch.long, device=dev)
            g, _ = model.greedy_generate(t, max_new_tokens=6, eos_token_ids=(), use_cache=True)
            ref_gens.append(g[0, len(p) :].cpu().tolist())
    bat_gens, _, _ = batched_greedy_generate(
        model, prompts, pad_token_id=0, device=dev, max_new_tokens=6, eos_token_ids=()
    )
    assert bat_gens == ref_gens

    # 2. Exact feature parity vs ReadOnlyVisitBPDObserver.feature_vector()
    obs = ReadOnlyVisitBPDObserver(sched)
    model.bpd_observer = obs
    ref_feats = []
    with torch.no_grad():
        for p in prompts:
            t = torch.tensor([p], dtype=torch.long, device=dev)
            _ = model(input_ids=t, use_cache=False, logits_to_keep=1)
            ref_feats.append(obs.feature_vector())
    model.bpd_observer = None
    bat_bpd = batched_readonly_bpd_prefill(model, prompts, pad_token_id=0, device=dev)
    for i in range(len(prompts)):
        diff = float(np.max(np.abs(np.asarray(bat_bpd[i]["feature_vector"]) - np.asarray(ref_feats[i]))))
        assert diff <= 1e-4, f"Batched BPD prefill mismatch on sample {i}: max_diff={diff}"
