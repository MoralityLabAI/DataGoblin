# ruff: noqa: E402
"""Comprehensive unit & regression tests for BPD-INFER-01 (Agonist adaptive looped inference)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from Agonist.bpd_infer.algebra import (
    ComponentSelectionSpec,
    LoopScheduleAlgebra,
    OptimizationClass,
    StateSpaceSpec,
    StoppingSpec,
)
from Agonist.bpd_infer.backend import AgonistBPDInferenceBackend, build_tiny_native_aleph
from Agonist.bpd_infer.benchmarks import ALL_CAPABILITY_FAMILIES, build_capability_panel
from Agonist.bpd_infer.campaign import qualify_native_model, run_campaign
from Agonist.bpd_infer.fuse_audit import audit_fuse_inference_applicability
from Agonist.bpd_infer.theory import run_phase_d_witnesses
from Agonist.bpd_infer.tournament import run_controlled_competent_tournament, run_native_tournament
from Agonist.bpd_infer.watchdog import RAMWatchdog


def test_aleph_1b_algebra_exact_parameter_and_kv_accounting() -> None:
    spec = StateSpaceSpec.aleph_1b()
    assert spec.physical_parameters() == 999_352_320
    alg = LoopScheduleAlgebra(name="aleph_native", S=spec)
    assert alg.optimization_class() == OptimizationClass.EXACT_EXECUTION
    table = alg.depth_table((1, 2, 3, 4, 6, 8), dtype_bytes=2)
    assert [r["executed_blocks_per_token"] for r in table] == [14, 24, 34, 44, 64, 84]
    # Per-visit KV distinctness: K=2 has 24 visits * 2 * 4 * 128 * 2 B = 49,152 B/token
    assert table[1]["kv_bytes_per_token"] == 49_152
    assert table[1]["kv_mib_at_2048_ctx"] == 96.0
    # Approximate modification tagging
    approx = LoopScheduleAlgebra(
        name="bpd_sel",
        S=spec,
        w=ComponentSelectionSpec(mode="bpd_selective", rank=8, alpha=0.1),
    )
    assert approx.optimization_class() == OptimizationClass.APPROXIMATE_MODIFICATION
    ceil = LoopScheduleAlgebra(name="oracle", S=spec, sigma=StoppingSpec(mode="oracle_ceiling"))
    assert ceil.optimization_class() == OptimizationClass.DIAGNOSTIC_CEILING


def test_fuse_inference_audit_separates_backward_only_and_verifies_math() -> None:
    audit = audit_fuse_inference_applicability(width=128, rank=16, seq_len=8, loops=4)
    assert audit["backward_only_excluded_count"] == 3
    assert audit["exact_inference_admitted_count"] == 3
    ew = audit["executable_witnesses"]
    assert ew["precast_bf16_bitwise_equal"] is True
    assert ew["precast_bf16_vs_autocast_max_abs"] == 0.0
    assert ew["exact_factored_overhead_ratio"] > 1.0
    assert ew["exact_factored_max_abs"] < 1e-5
    assert ew["truncated_bpd_mac_ratio"] < 1.0


def test_native_parity_and_incremental_shared_entry_k1_to_k8() -> None:
    spec = StateSpaceSpec.tiny_aleph(width=64, vocab=256)
    model = build_tiny_native_aleph(width=64, vocab=256, dtype=torch.float32, seed=1401)
    backend = AgonistBPDInferenceBackend(model, spec, dtype=torch.float32, watchdog=RAMWatchdog())
    qa = qualify_native_model(
        backend,
        label="tiny_ci",
        checkpoint_sha256="fixture",
        depths=(1, 2, 3, 4, 6, 8),
        prompt_ids=[5, 11, 23, 37, 41, 53],
        decode_steps=3,
    )
    assert qa["all_incremental_exact_greedy"] is True
    assert qa["all_incremental_zero_error"] is True
    assert qa["all_cached_decode_greedy_exact"] is True
    assert len(qa["depth_rows"]) == 6
    # Verify chunked multi-token append (t=4, kv_cache!=None) matches cold full-prefix exactly!
    prefix = [5, 11, 23, 37, 41, 53]
    suffix = [61, 71, 83, 97]
    _, caches, _ = backend.forward_cold_k(prefix, 2, start_pos=0, caches=None)
    chunk_logits, _, _ = backend.forward_cold_k(suffix, 2, start_pos=len(prefix), caches=caches)
    cold_logits, _, _ = backend.forward_cold_k(prefix + suffix, 2, start_pos=0, caches=None)
    assert float((chunk_logits - cold_logits).abs().max().item()) < 1e-5
    assert int(torch.argmax(chunk_logits).item()) == int(torch.argmax(cold_logits).item())


def test_eight_capability_families_disjoint_splits_and_tournament() -> None:
    cal = build_capability_panel("dev", per_family=2, tokenizer=None)
    ev = build_capability_panel("ood", per_family=2, tokenizer=None)
    assert set(i["family"] for i in cal) == set(ALL_CAPABILITY_FAMILIES)
    assert set(i["family"] for i in ev) == set(ALL_CAPABILITY_FAMILIES)
    assert set(i["id"] for i in cal).isdisjoint(set(i["id"] for i in ev))

    spec = StateSpaceSpec.tiny_aleph(width=64, vocab=256)
    model = build_tiny_native_aleph(width=64, vocab=256, dtype=torch.float32, seed=1402)
    backend = AgonistBPDInferenceBackend(model, spec, dtype=torch.float32)
    tourn = run_native_tournament(backend, cal, ev, depths=(1, 2, 3, 4), rank=4, seed=1402)
    arm_names = {a["arm"] for a in tourn["arms"]}
    for required in (
        "fixed_K1",
        "fixed_K2",
        "confidence_adaptive_stop",
        "bpd_delta_v_adaptive_stop",
        "control_shuffled_depth",
        "oracle_depth_ceiling",
        "bpd_component_selective",
        "control_ordinary_svd",
        "control_random_subspace",
        "bpd_lowrank_steering",
        "control_random_steering",
        "epistemic_gated_updates",
        "control_shuffled_gate",
    ):
        assert required in arm_names, f"Missing tournament arm: {required}"
    assert all(fg["exact_greedy_parity"] for fg in tourn["floodgates_speculative"])


def test_controlled_competent_bpd_delta_v_and_epistemic_gating() -> None:
    res = run_controlled_competent_tournament(n_train=160, n_cal=80, n_eval=120, seed=1409)
    dv = res["delta_v_prospective"]
    # Prospective BPD Delta V_k must achieve positive R^2 and beat shuffled control
    assert dv["bpd_predictor"]["r2"] > 0.15
    assert dv["bpd_predictor"]["r2"] > dv["shuffled_control"]["r2"] + 0.30
    assert dv["bpd_predictor"]["sign_acc"] > dv["shuffled_control"]["sign_acc"] + 0.05
    arms = {a["arm"]: a for a in res["arms"]}
    # Adaptive BPD stopping uses strictly fewer loops than fixed K=6
    assert arms["bpd_delta_v_adaptive_stop"]["mean_k"] < 4.5
    # Epistemic gating at K=6 improves over unconditional K=6 drift
    assert arms["epistemic_gated_K6"]["accuracy"] >= arms["fixed_K6"]["accuracy"]


def test_phase_d_all_five_exact_mathematical_witnesses() -> None:
    res = run_phase_d_witnesses()
    assert res["all_verified"] is True
    assert res["witness_count"] == 5


def test_campaign_ci_fixture_end_to_end(tmp_path: Path) -> None:
    import argparse

    out_dir = tmp_path / "receipts"
    md_path = tmp_path / "BPD_INFER_01_RESULTS.md"
    args = argparse.Namespace(
        mode="ci-fixture",
        out=out_dir,
        report_md=md_path,
        tokenizer=None,
        aleph_10m=None,
        aleph_100m=None,
        cal_per_family=2,
        eval_per_family=2,
        threads=2,
        max_rss_gib=8.0,
        min_free_ram_gib=0.5,
        max_wall_seconds=300.0,
    )
    summary = run_campaign(args)
    assert summary["phase_a_all_exact"] is True
    assert summary["phase_d_all_verified"] is True
    assert md_path.exists()
    for fname in (
        "phase_a_native_qualification.json",
        "phase_b_c_native_tournaments.json",
        "phase_b_c_controlled_competent.json",
        "phase_d_exact_witnesses.json",
        "per_loop_activation_maps.json",
        "pareto_frontier.json",
        "ranked_followup_gyms.json",
    ):
        assert (out_dir / fname).exists()
        json.loads((out_dir / fname).read_text(encoding="utf-8"))
