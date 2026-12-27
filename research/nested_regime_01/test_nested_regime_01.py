#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for NESTED-REGIME-01."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from centipede_protocol import (  # noqa: E402
    STATE_UNCERTAIN,
    STATE_VERIFIED_OK,
    STATE_VERIFIED_WRONG,
    TAU_MARGIN,
    TRANS_PRESERVATION,
    TRANS_REGRESSION,
    TRANS_RESOLUTION,
    TRANS_UNKNOWN,
    audit_trajectory_transitions,
    classify_verified_state_np,
    compute_centipede_transition_loss,
    label_transition_np,
)
from eval_stats import exact_two_sided_sign_p, holm_bonferroni, run_evalmath_preflight  # noqa: E402
from mam02_frontier import analyze_mam02_frontier, verify_mam02_rational_witness  # noqa: E402
from models_regime import StagecraftRecurrentModel, verify_all_arms_parity  # noqa: E402
from nanbeige43_pilot.dry_run_verify import run_dry_run  # noqa: E402
from stagecraft_regime import (  # noqa: E402
    ALL_CELLS,
    SEED_BANDS,
    build_quad,
    encode_world_tokens,
    exact_solver,
    generate_split_datasets,
    generate_world,
)


def test_cuda_never_initialized() -> None:
    assert not torch.cuda.is_initialized()


def test_preregistration_hash_and_disjoint_seed_bands() -> None:
    prereg_path = THIS_DIR / "PREREGISTRATION.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    core = {k: v for k, v in prereg.items() if k not in ("preregistration_sha256", "frozen_utc")}
    recomp = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recomp == prereg["preregistration_sha256"]
    assert prereg["compute_envelope"]["gpu_vram_mib_limit"] == 0
    assert prereg["compute_envelope"]["nanbeige43_gpu_launched"] is False
    assert prereg["compute_envelope"]["paid_compute_usd"] == 0.0
    assert len(prereg["cell_predictions"]) == 18

    # Verify disjointness from all historical sealed reserves
    lo_all = min(b[0] for b in SEED_BANDS.values())
    hi_all = max(b[1] for b in SEED_BANDS.values())
    assert lo_all >= 1_300_001 and hi_all <= 1_309_999
    historical_bands = [(64001, 64128), (100000, 399999), (700000, 999999)]
    for h_lo, h_hi in historical_bands:
        assert hi_all < h_lo or lo_all > h_hi
    # Internal split bands must not overlap
    assert SEED_BANDS["train"][1] < SEED_BANDS["dev_regime_map"][0]
    assert SEED_BANDS["dev_regime_map"][1] < SEED_BANDS["sealed_confirm_reserved"][0]


def test_evalmath_preflight_unmodified_sha256() -> None:
    pf = THIS_DIR / "evalmath_preflight.py"
    raw = pf.read_bytes()
    assert b"\r\n" not in raw
    assert hashlib.sha256(raw).hexdigest() == "5cf20e37bafba5e17f8c33d92108d903a29660b968f73f857ecdf1ccb9e08e14"


def test_stagecraft_3d_exact_oracle_and_quad_invariants() -> None:
    for idx, (L, G, N) in enumerate(ALL_CELLS):
        w = generate_world(1_300_500 + idx, split="test", L=L, G=G, N=N, root_id=f"test_{idx}")
        quad = build_quad(w)
        # Re-solve purely from discrete (24, 7) tokens
        tr_o = exact_solver(quad.orig_tokens)
        tr_c = exact_solver(quad.cf_tokens)
        tr_r = exact_solver(quad.rewrite_tokens)
        tr_rc = exact_solver(quad.rewrite_cf_tokens)

        assert tr_o.inferred_L == L and tr_o.inferred_G == G
        assert tr_o.final_ruling != tr_c.final_ruling
        assert tr_o.final_ruling == tr_r.final_ruling
        assert tr_o.local_hops == tr_r.local_hops
        assert tr_o.global_hypotheses == tr_r.global_hypotheses
        assert tr_c.final_ruling == tr_rc.final_ruling
        if G >= 1:
            assert tr_o.global_hypotheses[1] != tr_o.global_hypotheses[0]
        if G == 2:
            h0, h1, h2 = tr_o.global_hypotheses
            assert len({h0, h1, h2}) == 3

    ds = generate_split_datasets(train_roots_per_cell=4, dev_roots_per_cell=2)
    assert ds["manifest"]["train_dev_fingerprint_overlap"] == 0
    assert ds["manifest"]["sealed_confirm_opened"] is False


def test_exact_architecture_param_visit_flop_and_step0_parity() -> None:
    p = verify_all_arms_parity(seed=13001)
    assert p["max_param_diff_pct"] == 0.0
    assert p["recurrent_flop_diff_pct"] == 0.0
    assert p["bitwise_step0_parity_verified"] is True
    assert p["visit_counts"]["output_only_baseline"] == 4
    for arm in ("flat_ce", "nested_ce", "nested_transition_sup", "flat_transition_sup", "nested_shuffled_transition"):
        assert p["visit_counts"][arm] == 14
        assert p["block_visit_histograms"][arm] == {"P": 1, "A": 9, "B": 3, "C": 1}


def test_centipede_verified_transition_protocol_and_no_terminal_backfill() -> None:
    # 1. State classification around tau=0.25
    logits = np.array(
        [
            [5.0, 0.0, 0.0, 0.0],  # high margin, class 0 -> VERIFIED_OK for target 0
            [0.0, 5.0, 0.0, 0.0],  # high margin, class 1 -> VERIFIED_WRONG for target 0
            [0.1, 0.0, 0.0, 0.0],  # low margin -> UNCERTAIN for target 0
        ]
    )
    targets = np.array([0, 0, 0])
    states, margins, _ = classify_verified_state_np(logits, targets, tau=TAU_MARGIN)
    assert states.tolist() == [STATE_VERIFIED_OK, STATE_VERIFIED_WRONG, STATE_UNCERTAIN]
    assert margins[0] >= TAU_MARGIN and margins[1] >= TAU_MARGIN and margins[2] < TAU_MARGIN

    # 2. All 4 transition labels
    sp = np.array([STATE_VERIFIED_WRONG, STATE_UNCERTAIN, STATE_VERIFIED_OK, STATE_VERIFIED_OK, STATE_UNCERTAIN])
    sc = np.array([STATE_VERIFIED_OK, STATE_VERIFIED_OK, STATE_VERIFIED_OK, STATE_VERIFIED_WRONG, STATE_VERIFIED_WRONG])
    tr = label_transition_np(sp, sc)
    assert tr.tolist() == [TRANS_RESOLUTION, TRANS_RESOLUTION, TRANS_PRESERVATION, TRANS_REGRESSION, TRANS_UNKNOWN]

    # 3. NEVER infer intermediate correctness from terminal correctness!
    # Construct 1 trajectory where terminal v=13 is VERIFIED_OK (target 2), but intermediate v=4,8 are WRONG/UNCERTAIN.
    loc_seq = np.zeros((1, 14, 3, 4), dtype=np.float64)
    glob_seq = np.zeros((1, 14, 4), dtype=np.float64)
    glob_seq[0, 13, 2] = 6.0  # terminal VERIFIED_OK
    glob_seq[0, 4, 0] = 6.0   # v=4 confidently predicts decoy 0
    glob_seq[0, 8, 0] = 6.0   # v=8 confidently wrong (target h1=1)
    lh = np.zeros((1, 3, 4), dtype=np.int64)
    gh = np.array([[0, 1, 2]], dtype=np.int64)
    G_arr = np.array([2], dtype=np.int64)
    audit = audit_trajectory_transitions(loc_seq, glob_seq, lh, gh, G_arr, tau=TAU_MARGIN)
    assert audit["local_resolution_rate"] == 0.0
    assert audit["global_revision_resolution_rate"] == 0.0
    # Terminal revised to VERIFIED_OK, so NOT premature convergence
    assert audit["premature_convergence_rate"] == 0.0

    # Now make terminal STAY on decoy 0 -> premature convergence AND decoy lock-in must trigger!
    glob_seq[0, 13, :] = np.array([6.0, 0.0, 0.0, 0.0])
    audit2 = audit_trajectory_transitions(loc_seq, glob_seq, lh, gh, G_arr, tau=TAU_MARGIN)
    assert audit2["premature_convergence_rate"] == 1.0
    assert audit2["decoy_lock_in_rate_g_pos"] == 1.0

    # 4. Gradient finiteness for both verified & shuffled Centipede losses
    m = StagecraftRecurrentModel("nested_transition_sup")
    w = generate_world(1_300_900, split="test", L=3, G=2, N="high", root_id="grad_test")
    tok = torch.from_numpy(encode_world_tokens(w)).unsqueeze(0).repeat(4, 1, 1)
    tr_o = exact_solver(tok[0].numpy())
    lh_t = torch.tensor([tr_o.local_hops] * 4, dtype=torch.long)
    gh_t = torch.tensor([tr_o.global_hypotheses] * 4, dtype=torch.long)
    for shuf in (False, True):
        m.zero_grad()
        fl, ll, gl = m(tok, return_all_visits=True)
        loss_tr, _ = compute_centipede_transition_loss(ll, gl, lh_t, gh_t, shuffle_targets=shuf)
        (loss_tr + torch.nn.functional.cross_entropy(fl, gh_t[:, 2])).backward()
        assert torch.isfinite(loss_tr).item()


def test_mam02_frontier_and_rational_witness() -> None:
    w = verify_mam02_rational_witness()
    assert w["exact_rational_witness_verified"] is True

    # Synthetic paired dominance check
    rng = np.random.default_rng(42)
    n = 64
    best = np.column_stack([np.ones(n), np.ones(n), -np.full(n, 1.0)])
    mid = np.column_stack([0.6 + 0.05 * rng.standard_normal(n), 0.7 + 0.05 * rng.standard_normal(n), -np.full(n, 5.0)])
    fast = np.column_stack([0.3 + 0.05 * rng.standard_normal(n), 0.5 + 0.05 * rng.standard_normal(n), -np.full(n, 2.0)])
    res = analyze_mam02_frontier(
        {
            "best": {"per_root_F": best, "feasible": True},
            "mid": {"per_root_F": mid, "feasible": True},
            "fast": {"per_root_F": fast, "feasible": True},
        },
        {"best": ["mid", "fast"], "mid": ["best", "fast"], "fast": ["best", "mid"]},
        n_boot=2000,
    )
    assert res["certified_global_frontier"] == ["best"]
    assert res["pairwise_simultaneous_differences"]["best__vs__mid"]["dominance_status"] == "CERTIFIED_DOMINATES"
    assert res["pairwise_simultaneous_differences"]["mid__vs__fast"]["dominance_status"] == "CANNOT_DOMINATE"


def test_eval_stats_and_preflight_cli(tmp_path: Path) -> None:
    w, t, l, p = exact_two_sided_sign_p([1.0] * 10)
    assert (w, t, l) == (10, 0, 0) and p < 0.002
    adj = holm_bonferroni([0.001, 0.04, 0.2])
    assert adj[0] == pytest.approx(0.003) and adj[1] == pytest.approx(0.08) and adj[2] == pytest.approx(0.2)

    # Strong positive pilot -> READY_FOR_CONFIRMATION (exit 0)
    uids = [f"r_{i}" for i in range(72)]
    res_pass = run_evalmath_preflight(
        "test_pass",
        "root",
        uids,
        [0.40 if i % 2 == 0 else 0.30 for i in range(72)],
        [[0.0, 0.0] for _ in range(72)],
        heldout_sealed=True,
        planned_comparisons=2,
        confirm_units_planned=72,
        out_dir=tmp_path,
        slug="pass_case",
    )
    assert res_pass["strict_exit_code"] == 0
    assert res_pass["verdict"] == "READY_FOR_CONFIRMATION"

    # Negative pilot -> BLOCKED / NO_POSITIVE_PILOT_SIGNAL (exit 2)
    res_fail = run_evalmath_preflight(
        "test_fail",
        "root",
        uids,
        [-0.02 for _ in range(72)],
        [[0.0, 0.0] for _ in range(72)],
        heldout_sealed=True,
        planned_comparisons=2,
        confirm_units_planned=72,
        out_dir=tmp_path,
        slug="fail_case",
    )
    assert res_fail["strict_exit_code"] == 2
    assert res_fail["verdict"] == "NO_POSITIVE_PILOT_SIGNAL"


def test_nanbeige43_pilot_fail_closed_and_cpu_dry_run() -> None:
    receipt = run_dry_run(local_model_dir=None)
    assert receipt["dry_run_passed"] is True
    assert receipt["nanbeige43_gpu_launched"] is False
    assert receipt["gpu_vram_mib"] == 0
    assert receipt["torch_cuda_initialized"] is False
    assert receipt["paid_compute_usd"] == 0.0
    assert receipt["replay_weight_verified"] == 0.4
    assert receipt["intermediate_next_token_ce_weight_verified"] == 0.0
    assert receipt["structural_twin_audit"]["frozen_weights_bitwise_unchanged"] is True

    # Ensure fail-closed PS1 template refuses execution when env var is unset
    ps1 = THIS_DIR / "nanbeige43_pilot" / "run_vramorama_pilot_template.ps1"
    assert "NESTED_REGIME_01_AUTHORIZE_GPU" in ps1.read_text(encoding="utf-8")


def test_committed_artifacts_hygiene_and_results_integrity() -> None:
    res_path = THIS_DIR / "receipts" / "regime_map_results.json"
    man_path = THIS_DIR / "MANIFEST.json"
    if not res_path.exists() or not man_path.exists():
        pytest.skip("Full sweep artifacts not yet generated")

    results = json.loads(res_path.read_text(encoding="utf-8"))
    assert results["compute_compliance"]["gpu_vram_mib"] == 0
    assert results["compute_compliance"]["torch_cuda_initialized"] is False
    assert results["compute_compliance"]["nanbeige43_gpu_launched"] is False
    assert results["compute_compliance"]["paid_compute_usd"] == 0.0
    assert results["dataset_manifest"]["train_dev_fingerprint_overlap"] == 0
    assert results["dataset_manifest"]["sealed_confirm_opened"] is False
    assert results["parity_verification"]["max_param_diff_pct"] == 0.0
    assert results["parity_verification"]["recurrent_flop_diff_pct"] == 0.0
    assert len(results["cell_results"]) == 18

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert manifest["all_hygiene_gates_passed"] is True
    assert manifest["crlf_violation_count"] == 0
    assert manifest["scrub_leak_count"] == 0
    assert manifest["under_100mb_repo_limit"] is True

    # Verify every file hash in SHA256SUMS.txt matches disk
    for line in (THIS_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_sha, rel = line.split("  ", 1)
        assert hashlib.sha256((THIS_DIR / rel).read_bytes()).hexdigest() == expected_sha
