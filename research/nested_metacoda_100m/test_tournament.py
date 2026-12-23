"""Comprehensive verification suite for the 7-arm Nested Meta-Coda 100M Tournament."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_benchmarks import (  # noqa: E402
    _s3_eval,
    build_text_encoder,
    generate_dev_reasoning_triples,
    generate_minimal_pairs,
    generate_state_tracking_triples,
)
from evalmath_gates import (  # noqa: E402
    PREDECLARED_EFFECT_FLOORS,
    build_confirm_template,
    build_preflight_manifest,
    find_evalmath_scripts,
)
from lsa_schedules import (  # noqa: E402
    ARM_NAMES,
    assert_and_trace,
    depth_shifted_order,
    expected_visit_counts,
    get_arm_order,
    metacoda_visit_indices,
    nested_cycle_boundaries,
    nested_stage_visits,
)
from model_nested import (  # noqa: E402
    METACODA_DIM,
    build_arm_model,
    estimate_active_flops_per_token,
    get_preset,
    init_shared_backbone_state,
)
from supervision_bpd import (  # noqa: E402
    BPDVisitCreditTracker,
    _shuffle_cycle_targets,
    compute_arm_loss,
    wrong_visit_weight_permutation,
)


def test_exact_lsa_orders_and_visit_counts() -> None:
    assert len(ARM_NAMES) == 7
    expected_nested = (0, 1, 2, 1, 2, 3, 4, 5, 6, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
    expected_flat = (0, 1, 2, 1, 2, 1, 2, 1, 2, 3, 4, 5, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13)
    expected_direct = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
    expected_a2 = (0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10, 11, 12, 13)

    assert get_arm_order("direct") == expected_direct
    assert get_arm_order("a2") == expected_a2
    assert get_arm_order("flat_matched") == expected_flat
    for arm in ("nested_ce", "nested_generic_aux", "nested_bpd_metacoda", "nested_shuffled_credit"):
        assert get_arm_order(arm) == expected_nested

    for arm in ARM_NAMES:
        order = get_arm_order(arm)
        assert len(order) == 24
        assert set(order) == set(range(14))

    # Flat matched control and nested have IDENTICAL visit counts at nominal AND all depth shifts!
    for k_out in (1, 2, 3, 4):
        for k_in in (1, 2, 3, 4):
            f_ord = depth_shifted_order("flat_matched", k_outer=k_out, k_inner=k_in)
            n_ord = depth_shifted_order("nested", k_outer=k_out, k_inner=k_in)
            assert len(f_ord) == len(n_ord)
            assert Counter(f_ord) == Counter(n_ord)
            assert expected_visit_counts("flat_matched", k_outer=k_out, k_inner=k_in) == expected_visit_counts(
                "nested", k_outer=k_out, k_inner=k_in
            )

    assert metacoda_visit_indices("nested") == (8, 16)
    assert metacoda_visit_indices("flat_matched") == (15, 16)
    assert metacoda_visit_indices("direct") == ()
    assert nested_stage_visits() == (4, 8, 12, 16)
    cycs = nested_cycle_boundaries()
    assert len(cycs) == 2
    assert cycs[0]["m_visit"] == 8 and cycs[1]["m_visit"] == 16


def test_parameter_parity_and_step0_shared_init_identity() -> None:
    # Check analytic parameter counts on 100m_param and 1b_aleph presets
    f100 = estimate_active_flops_per_token(get_preset("100m_param"))
    f1b = estimate_active_flops_per_token(get_preset("1b_aleph"))
    assert 99_000_000 <= f100["unique_params"] <= 102_000_000
    assert f1b["unique_params"] == 1_018_226_688

    preset = get_preset("tiny_smoke")
    init_state, init_sha = init_shared_backbone_state(preset, seed=20261223)
    _, init_sha_repeat = init_shared_backbone_state(preset, seed=20261223)
    assert init_sha == init_sha_repeat

    probe = torch.arange(16, dtype=torch.long)[None]
    param_counts = set()
    nested_logits: list[torch.Tensor] = []

    for arm in ARM_NAMES:
        model = build_arm_model(preset, arm, init_state, device="cpu", weight_dtype=torch.float32)
        param_counts.add(model.unique_parameter_count())
        visits: list[dict] = []
        with torch.no_grad():
            lg, cap = model(probe, collect_visits={8, 16}, trace_out=visits)
        trace = assert_and_trace(arm, model, visits)
        assert trace["shared_weight_identity_verified"] is True
        assert trace["total_visits"] == 24
        assert trace["unique_physical_blocks"] == 14
        if model.arm_spec.family == "nested":
            nested_logits.append(lg)
            m_sum = model.extract_metacoda_summary(cap[8])
            assert m_sum.shape == (1, 16, METACODA_DIM)

    # Exact identical parameter count across ALL 7 arms!
    assert len(param_counts) == 1
    # Exact bitwise step-0 forward parity across all 4 nested arms!
    for lg in nested_logits[1:]:
        assert float((lg - nested_logits[0]).abs().max().item()) == 0.0


def test_equal_aux_budget_and_shuffled_credit_invariants() -> None:
    # 1. Weight permutation preserves exact multiset, L1, L2, and Shannon entropy while inverting ranks
    w = [0.42, 0.11, 0.31, 0.16]
    ws = wrong_visit_weight_permutation(w)
    assert sorted(w) == sorted(ws)
    assert math.isclose(sum(w), sum(ws), rel_tol=1e-12)
    assert math.isclose(sum(x * x for x in w), sum(x * x for x in ws), rel_tol=1e-12)
    # Highest weight (0.42 at index 0) must move to lowest-credit visit (index 1)!
    assert ws[1] == max(w)
    assert ws[0] == min(w)

    # 2. Target shuffling preserves exact marginal sorted distribution of every channel
    t0 = torch.arange(12 * METACODA_DIM, dtype=torch.float32).reshape(12, METACODA_DIM)
    t1 = t0 + 100.0
    shuf = _shuffle_cycle_targets([t0, t1], step_seed=7)
    assert len(shuf) == 2
    for ch in range(METACODA_DIM):
        orig_sorted = torch.sort(torch.cat([t0[:, ch], t1[:, ch]])).values
        shuf_sorted = torch.sort(torch.cat([shuf[0][:, ch], shuf[1][:, ch]])).values
        assert torch.equal(orig_sorted, shuf_sorted)
    # Must actually break alignment!
    assert not torch.equal(shuf[0], t0)
    assert not torch.equal(shuf[1], t1)

    # 3. Causal BPD tracker + gradient flow across all 7 arms with matched lambda_aux
    preset = get_preset("tiny_smoke")
    init_state, _ = init_shared_backbone_state(preset, seed=101)
    x = torch.randint(0, preset.vocab_size, (2, 24), dtype=torch.long)
    y = torch.randint(0, preset.vocab_size, (2, 24), dtype=torch.long)
    y[:, :4] = -100

    aux_budgets: dict[str, float] = {}
    for arm in ARM_NAMES:
        model = build_arm_model(preset, arm, init_state)
        tracker = BPDVisitCreditTracker() if model.arm_spec.supervision in ("bpd_metacoda", "shuffled_credit") else None
        w_before = tracker.current_weights() if tracker else None
        loss, rec = compute_arm_loss(model, x, y, lambda_aux=0.10, bpd_tracker=tracker, step_idx=1)
        assert torch.isfinite(loss)
        loss.backward()
        grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0
        aux_budgets[arm] = rec["lambda_aux"]
        if tracker is not None:
            # Causal: step 1 used uniform initial weights BEFORE updating for step 2!
            assert rec["visit_weights"] == [0.25, 0.25, 0.25, 0.25]
            assert w_before == [0.25, 0.25, 0.25, 0.25]
            assert tracker.updates == 1

    for arm in ("direct", "a2", "flat_matched", "nested_ce"):
        assert aux_budgets[arm] == 0.0
    for arm in ("nested_generic_aux", "nested_bpd_metacoda", "nested_shuffled_credit"):
        assert aux_budgets[arm] == 0.10


def test_counterfactual_state_tracking_and_seal_enforcement() -> None:
    # Non-abelian S3 check: R then S != S then R from state 0
    assert _s3_eval(0, ["R", "S"]) != _s3_eval(0, ["S", "R"])

    # Sealed split MUST fail closed by default!
    with pytest.raises(PermissionError):
        generate_state_tracking_triples("nmc_confirm_sealed")
    with pytest.raises(PermissionError):
        generate_dev_reasoning_triples("nmc_confirm_sealed")
    with pytest.raises(PermissionError):
        generate_minimal_pairs("nmc_confirm_sealed")

    # Verify every generated counterfactual triple across all families & horizons
    triples = generate_state_tracking_triples("nmc_dev_pilot", max_roots=12, include_beyond_horizon=True)
    dev_tr = generate_dev_reasoning_triples("nmc_dev_pilot", max_roots=12)
    assert len(triples) == 12 * 8  # 4 families * 2 horizons
    assert len(dev_tr) == 12 * 2

    for tr in (*triples, *dev_tr):
        assert tr.gold_clean != tr.gold_flip
        assert tr.gold_noop == tr.gold_clean
        assert tr.gold_clean in tr.candidates
        assert tr.gold_flip in tr.candidates
        assert tr.prompt_clean != tr.prompt_flip
        assert tr.prompt_clean != tr.prompt_noop
        if tr.horizon == "in_horizon":
            assert tr.chain_len in (2, 3)
        elif tr.horizon == "beyond_horizon":
            assert tr.chain_len in (4, 5, 6)


def test_evalmath_templates_and_registration_consistency() -> None:
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    tmpl = json.loads((HERE / "evalmath_confirm_template.json").read_text(encoding="utf-8"))
    built = build_confirm_template()
    assert tmpl == built
    assert reg["evalmath"]["planned_comparisons"] == len(PREDECLARED_EFFECT_FLOORS) == len(tmpl["contrasts"]) == 8
    assert reg["sealed_splits"] == ["nmc_confirm_sealed"]
    assert reg["splits"]["nmc_dev_pilot"] == [62001, 62096]
    assert reg["splits"]["nmc_confirm_sealed"] == [64001, 64128]

    # Verify EvalMath preflight.py accepts our manifest schema cleanly when available
    preflight_py, confirm_py = find_evalmath_scripts()
    if preflight_py is not None:
        pilot_fx = {str(62001 + i): 0.0 for i in range(96)}
        shams_fx = {str(62001 + i): [0.0] for i in range(96)}
        man = build_preflight_manifest("H1_nested_ce_vs_flat_matched_state_tracking", pilot_fx, shams_fx)
        tmp_in = HERE / "_tmp_test_pilot.json"
        tmp_out = HERE / "_tmp_test_report.json"
        try:
            tmp_in.write_text(json.dumps(man), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(preflight_py), "--pilot", str(tmp_in), "--out", str(tmp_out), "--report", "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            # Zero-effect pilot MUST be blocked with exit code 2 and NO_POSITIVE_PILOT_SIGNAL!
            assert proc.returncode == 2
            rep = json.loads(tmp_out.read_text(encoding="utf-8"))
            assert rep["verdict"] == "NO_POSITIVE_PILOT_SIGNAL"
            assert rep["confirmation_authorized"] is False
            assert rep["order_statistic_rank"] == 95  # 96 >= 93 -> strictly below sample max!
        finally:
            tmp_in.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)


def test_end_to_end_smoke_all_seven_arms(tmp_path: Path) -> None:
    import run_tournament

    out_dir = tmp_path / "smoke_out"
    rc = run_tournament.main([
        "--mode", "smoke",
        "--preset", "tiny_smoke",
        "--seeds", "20261223",
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--pretrain-steps", "4",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--seq-len", "48",
        "--sft-roots", "1",
        "--sft-epochs", "1",
        "--eval-split", "nmc_smoke",
        "--eval-roots", "1",
        "--outer-depths", "2,3",
        "--inner-depths", "2",
        "--no-greedy",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "tournament_summary.json").read_text(encoding="utf-8"))
    assert summary["arms"] == list(ARM_NAMES)
    assert summary["sealed_split_untouched"] == "nmc_confirm_sealed"
    assert set(summary["arm_aggregates"].keys()) == set(ARM_NAMES)
    assert (out_dir / "TOURNAMENT_REPORT.md").is_file()
    for arm in ARM_NAMES:
        cell = json.loads((out_dir / f"cell_seed20261223_{arm}.json").read_text(encoding="utf-8"))
        assert cell["schedule_trace"]["shared_weight_identity_verified"] is True
        assert cell["pretrain"]["wall_seconds"] >= 0.0
        assert cell["sft"]["wall_seconds"] >= 0.0
        assert "k_outer_3" in cell["eval_post_sft"]["depth_shift"]["outer_sweep"]
        if cell["family"] == "nested":
            assert cell["step0_nested_parity_max_diff"] == 0.0
            assert cell["eval_post_sft"]["metacoda_observability"]["has_metacoda"] is True


def test_packed_corpus_npz_lossless_roundtrip_and_slicing(tmp_path: Path) -> None:
    import numpy as np
    import run_tournament

    enc = build_text_encoder(None)  # byte-256 encoder for unit test
    n_packs, seq_len = 8, 32
    rng = np.random.default_rng(20261223)
    x_raw = rng.integers(0, 256, size=(n_packs, seq_len), dtype=np.uint16)
    mask_raw = rng.integers(0, 2, size=(n_packs, seq_len), dtype=np.uint8)
    mask_raw[:, 0] = 0
    lt_raw = np.full((n_packs,), 65535, dtype=np.uint16)
    lt_raw[0] = 42
    mask_raw[0, -1] = 1
    mask_bits = np.packbits(mask_raw, axis=1)

    meta = {
        "schema": "NMC-100M-PREREG-01/packed_corpus_npz/v1",
        "tokenizer_sha256": enc.tokenizer_sha256,
        "vocab_size": enc.vocab_size,
        "seq_len": seq_len,
    }
    npz_path = tmp_path / "mini_packed.npz"
    np.savez_compressed(
        npz_path,
        input_ids=x_raw,
        mask_bits=mask_bits,
        last_target=lt_raw,
        meta_json=np.asarray(json.dumps(meta), dtype=np.str_),
    )
    seq, ret, sha1, sinfo = run_tournament._load_packed_corpus_npz(
        npz_path, enc, max_tokens=6 * seq_len, batch_size=2, seq_len=seq_len, reserve_retention=False
    )
    seq2, _, sha2, _ = run_tournament._load_packed_corpus_npz(
        npz_path, enc, max_tokens=6 * seq_len, batch_size=2, seq_len=seq_len, reserve_retention=False
    )
    assert len(seq) == 3
    assert sinfo["start_pack"] == 0 and sinfo["end_pack"] == 6
    assert sha1 == sha2
    assert len(ret) >= 1
    bx, by = seq[0]
    assert bx.shape == (2, seq_len) and by.shape == (2, seq_len)
    assert torch.equal(bx[0], torch.from_numpy(x_raw[0].astype(np.int64)))
    assert int(by[0, -1].item()) == 42
    for t in range(seq_len - 1):
        expected = int(x_raw[0, t + 1]) if mask_raw[0, t] else -100
        assert int(by[0, t].item()) == expected
    sliced = seq[0:2]
    assert len(sliced) == 2


def test_end_to_end_smoke_stage1_to_stage2_resume(tmp_path: Path) -> None:
    """Verify Stage-1 -> Stage-2 seamless pre-SFT checkpoint save + auto-start-pack continuation."""
    import numpy as np
    import run_tournament

    enc = build_text_encoder(None)
    n_packs, seq_len = 8, 32
    rng = np.random.default_rng(20261223)
    x_raw = rng.integers(0, 256, size=(n_packs, seq_len), dtype=np.uint16)
    mask_raw = rng.integers(0, 2, size=(n_packs, seq_len), dtype=np.uint8)
    mask_raw[:, 0] = 0
    lt_raw = np.full((n_packs,), 65535, dtype=np.uint16)
    mask_bits = np.packbits(mask_raw, axis=1)
    meta = {
        "schema": "NMC-100M-PREREG-01/packed_corpus_npz/v1",
        "tokenizer_sha256": enc.tokenizer_sha256,
        "vocab_size": enc.vocab_size,
        "seq_len": seq_len,
    }
    npz_path = tmp_path / "mini_packed.npz"
    np.savez_compressed(
        npz_path,
        input_ids=x_raw,
        mask_bits=mask_bits,
        last_target=lt_raw,
        meta_json=np.asarray(json.dumps(meta), dtype=np.str_),
    )

    st1_dir = tmp_path / "stage1"
    st2_dir = tmp_path / "stage2"
    rc1 = run_tournament.main([
        "--mode", "packed_npz",
        "--packed-corpus-npz", str(npz_path),
        "--preset", "tiny_smoke",
        "--seeds", "20261223",
        "--arms", "nested_bpd_metacoda",
        "--device", "cpu",
        "--pretrain-tokens", str(4 * seq_len),
        "--lr-total-tokens", str(8 * seq_len),
        "--batch-size", "2",
        "--grad-accum", "1",
        "--seq-len", str(seq_len),
        "--sft-roots", "1",
        "--sft-epochs", "1",
        "--eval-split", "nmc_smoke",
        "--eval-roots", "1",
        "--outer-depths", "2",
        "--inner-depths", "2",
        "--no-greedy",
        "--save-pretrain-resume",
        "--worker-only",
        "--out-dir", str(st1_dir),
    ])
    assert rc1 == 0
    ckpt_file = st1_dir / "pretrain_checkpoints" / "seed20261223_nested_bpd_metacoda_pretrain_resume.pt"
    assert ckpt_file.is_file()
    ckpt_meta = torch.load(ckpt_file, map_location="cpu", weights_only=False)["meta"]
    assert ckpt_meta["packs_completed"] == 4
    assert ckpt_meta["opt_steps_completed"] == 2
    assert ckpt_meta["lr_total_steps"] == 4

    rc2 = run_tournament.main([
        "--mode", "packed_npz",
        "--packed-corpus-npz", str(npz_path),
        "--preset", "tiny_smoke",
        "--seeds", "20261223",
        "--arms", "nested_bpd_metacoda",
        "--device", "cpu",
        "--pretrain-start-pack", "-1",
        "--pretrain-tokens", str(8 * seq_len),
        "--lr-total-tokens", str(8 * seq_len),
        "--resume-pretrain-dir", str(st1_dir / "pretrain_checkpoints"),
        "--batch-size", "2",
        "--grad-accum", "1",
        "--seq-len", str(seq_len),
        "--sft-roots", "1",
        "--sft-epochs", "1",
        "--eval-split", "nmc_smoke",
        "--eval-roots", "1",
        "--outer-depths", "2",
        "--inner-depths", "2",
        "--no-greedy",
        "--save-pretrain-resume",
        "--worker-only",
        "--out-dir", str(st2_dir),
    ])
    assert rc2 == 0
    cell2 = json.loads((st2_dir / "cell_seed20261223_nested_bpd_metacoda.json").read_text(encoding="utf-8"))
    assert cell2["pretrain"]["resumed_from"]["packs_completed_before"] == 4
    assert cell2["pretrain"]["pack_slice"]["start_pack"] == 4
    assert cell2["pretrain"]["pack_slice"]["end_pack"] == 8
    assert cell2["pretrain"]["prior_optimizer_steps"] == 2
    assert cell2["pretrain"]["global_steps_completed"] == 4
    assert cell2["pretrain"]["lr_total_steps"] == 4

