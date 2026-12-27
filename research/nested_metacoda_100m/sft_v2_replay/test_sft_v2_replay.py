"""Unit and invariant tests for Replay-Anchored SFT v2 & Calibrated Non-Saturated Benchmarks."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
TOURN_ROOT = HERE.parent
for _p in (str(HERE), str(TOURN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_benchmarks import build_text_encoder  # noqa: E402
from model_nested import build_arm_model, get_preset, init_shared_backbone_state  # noqa: E402
from run_sft_v2_replay import train_replay_anchored_sft_v2  # noqa: E402
from supervision_bpd import BPDVisitCreditTracker, fit_sft_bpd_atlas  # noqa: E402
from v2_benchmarks import (  # noqa: E402
    _S3_EVAL_BUCKETS,
    _S3_TRAIN_BUCKETS,
    build_sft_v2_training_batches,
    generate_dev_decision_v2_triples,
    generate_state_tracking_v2_triples,
    run_depth_shift_v2,
    score_v2_triples_batched,
)


def test_frozen_preregistration_sha256_untouched() -> None:
    manifest = json.loads((TOURN_ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        actual = hashlib.sha256((TOURN_ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Frozen prereg file modified: {rel}"


def test_seal_enforcement_and_zero_train_eval_overlap() -> None:
    with pytest.raises(PermissionError, match="SEALED"):
        generate_dev_decision_v2_triples("nmc_confirm_sealed")
    with pytest.raises(PermissionError, match="SEALED"):
        generate_state_tracking_v2_triples("nmc_confirm_sealed")

    assert len(_S3_TRAIN_BUCKETS) == 12
    assert len(_S3_EVAL_BUCKETS) == 6
    assert set(_S3_TRAIN_BUCKETS).isdisjoint(_S3_EVAL_BUCKETS)

    dec_eval = generate_dev_decision_v2_triples("nmc_dev_pilot", max_roots=96, draws_per_root=1)
    st_eval = generate_state_tracking_v2_triples(
        "nmc_dev_pilot",
        max_roots=96,
        include_atomic_l1=False,
        include_beyond_horizon=True,
        draws_per_root=1,
        s3_partition="eval",
    )
    eval_keys = {t.canonical_key for t in (*dec_eval, *st_eval)}

    # Check label validity, strict flip != clean, noop == clean, and balanced A/B/C/D on dev_decision_v2
    dec_golds = Counter()
    for tr in (*dec_eval, *st_eval):
        assert tr.gold_clean in tr.candidates
        assert tr.gold_flip in tr.candidates
        assert tr.gold_noop == tr.gold_clean
        assert tr.gold_flip != tr.gold_clean
        if tr.axis == "dev_decision_v2":
            dec_golds[tr.gold_clean] += 1
            dec_golds[tr.gold_flip] += 1

    # Ensure all 4 choices A, B, C, D appear meaningfully (not 2-choice degenerate!)
    for ch in (" A", " B", " C", " D"):
        assert dec_golds[ch] >= 35, f"Unbalanced decision label {ch}: {dec_golds}"

    # Verify S3 L=2,3 train vs eval (init_s, first_op) disjointness
    st_train = generate_state_tracking_v2_triples(
        "nmc_fit_atlas",
        max_roots=96,
        include_atomic_l1=True,
        include_beyond_horizon=False,
        draws_per_root=4,
        s3_partition="train",
    )
    train_s3_prompts = {
        t.prompt_clean.split("Start=")[1]
        for t in st_train
        if t.family == "fsm_s3" and t.chain_len >= 2
    } | {
        t.prompt_flip.split("Start=")[1]
        for t in st_train
        if t.family == "fsm_s3" and t.chain_len >= 2
    }
    eval_s3_prompts = {
        t.prompt_clean.split("Start=")[1]
        for t in st_eval
        if t.family == "fsm_s3"
    } | {
        t.prompt_flip.split("Start=")[1]
        for t in st_eval
        if t.family == "fsm_s3"
    }
    assert train_s3_prompts.isdisjoint(eval_s3_prompts), "S3 train/eval leakage detected!"

    enc = build_text_encoder(None)
    batches, train_keys, sha, stats = build_sft_v2_training_batches(
        enc,
        max_roots=16,
        decision_draws_per_root=2,
        state_draws_per_root=2,
        batch_size=8,
        n_microbatches=8,
        exclude_canonical_keys=eval_keys,
    )
    assert len(batches) == 8
    assert len(sha) == 64
    assert train_keys.isdisjoint(eval_keys)
    assert stats["total_examples"] == 64


def test_batched_scoring_exact_equivalence_and_m1_extraction() -> None:
    """Verify right-padded batch_size=8 scoring is mathematically identical to batch_size=1."""
    preset = get_preset("tiny_smoke")
    sd, _ = init_shared_backbone_state(preset, 12345)
    model = build_arm_model(preset, "nested_bpd_metacoda", sd, device="cpu")
    enc = build_text_encoder(None)

    # Use single-byte candidate triples (fsm_s3 / affine_mod5) so byte-256 hits exact 1-token batched path!
    triples = [
        t
        for t in generate_state_tracking_v2_triples(
            "nmc_smoke", max_roots=4, include_beyond_horizon=True, s3_partition="eval"
        )
        if t.family in ("fsm_s3", "affine_mod5")
    ]
    assert len(triples) >= 8

    res_b1 = score_v2_triples_batched(model, enc, triples, torch.device("cpu"), batch_size=1, collect_m1=True)
    res_b8 = score_v2_triples_batched(model, enc, triples, torch.device("cpu"), batch_size=8, collect_m1=True)

    assert res_b1["overall"] == res_b8["overall"]
    assert res_b1["by_family"] == res_b8["by_family"]
    assert res_b1["behavioral_uncertainty"]["softmax_prob"] == res_b8["behavioral_uncertainty"]["softmax_prob"]
    assert res_b1["behavioral_uncertainty"]["metacoda_m1"] == res_b8["behavioral_uncertainty"]["metacoda_m1"]
    assert res_b8["behavioral_uncertainty"]["metacoda_m1"] is not None
    assert res_b8["behavioral_uncertainty"]["metacoda_m1"]["auroc"] is not None


def test_replay_anchored_sft_v2_smoke_and_depth_shift() -> None:
    preset = get_preset("tiny_smoke")
    sd, _ = init_shared_backbone_state(preset, 4242)
    enc = build_text_encoder(None)

    sft_batches, _, _, _ = build_sft_v2_training_batches(
        enc,
        max_roots=4,
        decision_draws_per_root=1,
        state_draws_per_root=1,
        batch_size=4,
        max_seq_len=192,
        n_microbatches=4,
    )
    # Synthetic replay batches
    gen = torch.Generator().manual_seed(99)
    replay_batches = [
        (torch.randint(1, 200, (1, 64), generator=gen), torch.randint(1, 200, (1, 64), generator=gen))
        for _ in range(4)
    ]

    for arm in ("a2", "nested_bpd_metacoda", "nested_shuffled_credit"):
        model = build_arm_model(preset, arm, sd, device="cpu")
        if model.arm_spec.supervision in ("bpd_metacoda", "shuffled_credit"):
            atlas = fit_sft_bpd_atlas(model, sft_batches[:2])
            sft_tr = BPDVisitCreditTracker(frozen_weights=atlas["bpd_visit_weights"])
            rep_tr = BPDVisitCreditTracker(frozen_weights=[0.5, 0.2, 0.2, 0.1])
        else:
            sft_tr, rep_tr = None, None
        rec = train_replay_anchored_sft_v2(
            model,
            sft_batches=sft_batches,
            replay_batches=replay_batches,
            device=torch.device("cpu"),
            n_steps=2,
            sft_micro_per_step=1,
            replay_micro_per_step=1,
            replay_weight=0.5,
            lr=1e-4,
            weight_decay=0.01,
            lambda_aux=0.10,
            alpha_obs=0.50,
            meta_obs_gain=2.0,
            use_bf16_amp=False,
            sft_bpd_tracker=sft_tr,
            replay_bpd_tracker=rep_tr,
        )
        assert rec["optimizer_steps"] == 2
        assert rec["sft_supervised_tokens"] > 0
        assert rec["replay_supervised_tokens"] > 0
        if arm == "a2":
            assert rec["lambda_aux"] == 0.0
        else:
            assert rec["lambda_aux"] == 0.10

        dec_ev = generate_dev_decision_v2_triples("nmc_smoke", max_roots=2)
        st_ev = generate_state_tracking_v2_triples("nmc_smoke", max_roots=2, include_beyond_horizon=True)
        ret_b = [(x, y, int(x.numel())) for x, y in replay_batches[:2]]
        ds = run_depth_shift_v2(
            model, enc, dec_ev, st_ev, ret_b, torch.device("cpu"), outer_depths=(2, 3), inner_depths=(2,), batch_size=4
        )
        assert "k_outer_2" in ds["outer_sweep"] and "k_outer_3" in ds["outer_sweep"]
        assert "retention_nats_per_byte_k3_minus_k2" in ds["depth_extrapolation_deltas"]
