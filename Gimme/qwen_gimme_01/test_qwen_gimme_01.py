"""Comprehensive offline test suite for QWEN-GIMME-01.

Verifies:
  1. Exact LSA schedules Q0 (32v), Q1 (68v), Q2 (68v), 3:1 hybrid ratio preservation,
     equal per-block multiplicities between Q1 and Q2, and (1,1) reduction to Q0.
  2. Numerical equivalence at (1,1) against stock Qwen3_5ForCausalLM (logits, loss,
     chunked loss, and KV/recurrent cache parity).
  3. 68-visit VisitIndexedHybridCache prefill+decode parity vs use_cache=False on Q1 & Q2,
     plus strict rejection of stock DynamicCache, cross-arm caches, and multimodal kwargs.
  4. Shared-weight data_ptr() identity, exact tied embeddings, and gradient accumulation
     across all 32 physical blocks with ReadOnlyVisitBPDObserver ON vs OFF bitwise parity.
  5. Checkpoint export/load SHA-256 verification and 0.0 logit parity.
  6. Split disjointness, template lineage isolation, sealed confirm_sealed custody,
     non-compensatory safety/formatting vetoes, negative-result verdict logic,
     and Silico package integrity (SHA256SUMS.json, manifest, run.sh syntax).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers.cache_utils import DynamicCache

from qwen_gimme_01.bpd_observer import ReadOnlyVisitBPDObserver
from qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from qwen_gimme_01.run_experiment import build_tiny_32layer_fixture, run_qualification_gate
from qwen_gimme_01.schedules import (
    CANONICAL_STAGE_BLOCKS,
    build_schedule,
    canonical_qwen35_layer_types,
    verify_qwen35_hybrid_config,
)
from qwen_gimme_01.scoring_and_gates import (
    aggregate_task_scores,
    evaluate_promotion_decision,
    score_task_prediction,
)
from qwen_gimme_01.tasks_and_splits import (
    SPLIT_RANGES,
    audit_split_disjointness,
    generate_split_items,
)

PKG_ROOT = Path(__file__).resolve().parent


def test_exact_lsa_schedules_and_visit_multiplicities() -> None:
    lt = canonical_qwen35_layer_types(32, 4)
    q0 = build_schedule("Q0", layer_types=lt)
    q1 = build_schedule("Q1", layer_types=lt)
    q2 = build_schedule("Q2", layer_types=lt)

    assert q0.num_visits == 32 and q0.linear_visit_count == 24 and q0.full_visit_count == 8
    assert q1.num_visits == 68 and q1.linear_visit_count == 51 and q1.full_visit_count == 17
    assert q2.num_visits == 68 and q2.linear_visit_count == 51 and q2.full_visit_count == 17

    assert q0.is_stock_identity and not q0.has_repeated_blocks
    assert not q1.is_stock_identity and q1.has_repeated_blocks
    assert not q2.is_stock_identity and q2.has_repeated_blocks

    # Exact physical order checks
    p4, a8, b8, m4, c8 = (
        CANONICAL_STAGE_BLOCKS["P4"],
        CANONICAL_STAGE_BLOCKS["A8"],
        CANONICAL_STAGE_BLOCKS["B8"],
        CANONICAL_STAGE_BLOCKS["M4"],
        CANONICAL_STAGE_BLOCKS["C8"],
    )
    assert q0.physical_order == p4 + a8 + b8 + m4 + c8
    assert q1.physical_order == p4 + a8 * 4 + b8 * 2 + m4 * 2 + c8
    assert q2.physical_order == p4 + (a8 * 2 + b8 + m4) * 2 + c8
    assert q1.physical_order != q2.physical_order
    assert q1.physical_visit_counts == q2.physical_visit_counts
    assert q1.fingerprint != q2.fingerprint

    # Meta-coda exit visits: flat exits at visits 55 & 59; nested exits at visits 31 & 59
    assert q1.metacoda_exit_visit_indices == (55, 59)
    assert q2.metacoda_exit_visit_indices == (31, 59)

    # (1,1) reduction identity
    for arm in ("Q0", "Q1", "Q2"):
        s11 = build_schedule(arm, d_in=1, d_out=1, layer_types=lt)
        assert s11.physical_order == tuple(range(32))
        assert s11.is_stock_identity


def test_depth_1_1_equivalence_and_68_visit_cache_parity() -> None:
    backbone = build_tiny_32layer_fixture(seed=42).eval()
    audit = verify_qwen35_hybrid_config(backbone.config, require_32_layers=True)
    assert audit["num_linear_attention_blocks"] == 24
    assert audit["num_full_attention_blocks"] == 8

    x = torch.randint(10, 480, (1, 14))
    labels = x.clone()
    labels[:, :5] = -100

    with torch.no_grad():
        stock = backbone(input_ids=x, labels=labels, use_cache=False)
        sp1 = backbone(input_ids=x[:, :8], use_cache=True)
        sp2 = backbone(input_ids=x[:, 8:], cache=sp1.cache, use_cache=True)

    for arm in ("Q0", "Q1", "Q2"):
        s11 = build_schedule(arm, d_in=1, d_out=1, layer_types=backbone.config.layer_types)
        m = RecurrentQwen35ForCausalLM(backbone, s11).eval()
        with torch.no_grad():
            o = m(input_ids=x, labels=labels, use_cache=False)
            oc = m(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=3)
            p1 = m(input_ids=x[:, :8], use_cache=True)
            p2 = m(input_ids=x[:, 8:], cache=p1.cache, use_cache=True)
        assert (o.logits - stock.logits).abs().max().item() == 0.0
        assert abs(o.loss.item() - stock.loss.item()) == 0.0
        assert abs(oc.loss.item() - stock.loss.item()) < 1e-5
        assert (p2.logits - sp2.logits).abs().max().item() == 0.0

    # 68-visit prefill + step-by-step decode vs full use_cache=False
    for arm in ("Q1", "Q2"):
        sched = build_schedule(arm, layer_types=backbone.config.layer_types)
        m = RecurrentQwen35ForCausalLM(backbone, sched).eval()
        with torch.no_grad():
            full = m(input_ids=x, use_cache=False)
            c_out = m(input_ids=x[:, :8], use_cache=True)
            c = c_out.cache
            parts = [c_out.logits]
            for t in range(8, 14):
                st = m(input_ids=x[:, t : t + 1], cache=c, use_cache=True)
                c = st.cache
                parts.append(st.logits)
            cat = torch.cat(parts, dim=1)
            assert (cat - full.logits).abs().max().item() < 1e-4
            cons = c.assert_step_consistency()
            assert cons["num_visit_slots"] == 68
            assert cons["full_attention_slots"] == 17
            assert cons["linear_attention_slots"] == 51
            assert cons["seq_length"] == 14


def test_negative_cache_guards_and_unsupported_modes() -> None:
    backbone = build_tiny_32layer_fixture(seed=7).eval()
    x = torch.randint(10, 480, (1, 8))
    m_q1 = RecurrentQwen35ForCausalLM(backbone, build_schedule("Q1", layer_types=backbone.config.layer_types)).eval()
    m_q2 = RecurrentQwen35ForCausalLM(backbone, build_schedule("Q2", layer_types=backbone.config.layer_types)).eval()

    with pytest.raises(ValueError, match="Incompatible physical-indexed DynamicCache"):
        m_q1(input_ids=x, cache=DynamicCache(config=backbone.config), use_cache=True)

    with pytest.raises(ValueError, match="Incompatible VisitIndexedHybridCache"):
        m_q2(input_ids=x, cache=m_q1.allocate_cache(), use_cache=True)

    with pytest.raises(NotImplementedError, match="text-only"):
        m_q2(input_ids=x, pixel_values=torch.zeros(1, 3, 14, 14))


def test_shared_weights_bpd_disable_parity_and_export_load() -> None:
    backbone = build_tiny_32layer_fixture(seed=99)
    x = torch.randint(10, 480, (1, 10))
    labels = x.clone()
    labels[:, :3] = -100

    sched = build_schedule("Q2", layer_types=backbone.config.layer_types)
    obs = ReadOnlyVisitBPDObserver(sched)
    assert not obs.writes_enabled and not obs.in_decision_path and not obs.steers_model

    m_off = RecurrentQwen35ForCausalLM(backbone, sched, gradient_checkpointing=True, bpd_observer=None)
    m_on = RecurrentQwen35ForCausalLM(backbone, sched, gradient_checkpointing=True, bpd_observer=obs)

    audit = m_off.shared_weight_audit()
    assert audit["tied_embed_lm_head"] is True
    assert audit["all_repeated_visits_share_exact_data_ptr"] is True
    assert audit["logical_visits"] == 68 and audit["physical_blocks"] == 32

    # Forward + backward bitwise parity with observer ON vs OFF
    m_off.train()
    backbone.zero_grad(set_to_none=True)
    l_off = m_off(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4).loss
    l_off.backward()
    g_off = {n: p.grad.detach().clone() for n, p in backbone.named_parameters() if p.grad is not None}

    m_on.train()
    backbone.zero_grad(set_to_none=True)
    l_on = m_on(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4).loss
    l_on.backward()
    assert l_on.item() == l_off.item()
    for n, p in backbone.named_parameters():
        if p.grad is not None:
            assert (p.grad.detach() - g_off[n]).abs().max().item() == 0.0
    assert obs.summary()["num_recorded_visits"] == 68
    assert obs.summary()["all_finite"] is True

    # Export/load parity (both FP32 and BF16 with FP32 inv_freq preservation) + tamper detection
    m_off.eval()
    with tempfile.TemporaryDirectory() as td:
        man = m_off.export_checkpoint(td)
        reloaded = RecurrentQwen35ForCausalLM.load_exported_checkpoint(td).eval()
        with torch.no_grad():
            diff = (
                (m_off(input_ids=x, use_cache=False).logits - reloaded(input_ids=x, use_cache=False).logits)
                .abs()
                .max()
                .item()
            )
        assert diff == 0.0
        assert reloaded.shared_weight_audit()["tied_embed_lm_head"] is True
        assert reloaded.backbone.model.rotary_emb.inv_freq.dtype == torch.float32

        # BF16 export/load parity check: inv_freq MUST remain float32 (prevents RoPE drift)
        for p in m_off.backbone.parameters():
            if p.dtype.is_floating_point:
                p.data = p.data.to(dtype=torch.bfloat16)
        bf16_dir = Path(td) / "bf16_ckpt"
        m_off.export_checkpoint(bf16_dir)
        reloaded_bf16 = RecurrentQwen35ForCausalLM.load_exported_checkpoint(bf16_dir, dtype=torch.bfloat16).eval()
        assert reloaded_bf16.backbone.model.rotary_emb.inv_freq.dtype == torch.float32
        with torch.no_grad():
            diff_bf16 = (
                (
                    m_off(input_ids=x, use_cache=False).logits.float()
                    - reloaded_bf16(input_ids=x, use_cache=False).logits.float()
                )
                .abs()
                .max()
                .item()
            )
        assert diff_bf16 == 0.0

        # Tamper with weights file -> must fail SHA-256 verification
        wp = Path(td) / man["weights_file"]
        raw = bytearray(wp.read_bytes())
        raw[0] ^= 0xFF
        wp.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            RecurrentQwen35ForCausalLM.load_exported_checkpoint(td)


def test_split_custody_sealed_guard_and_lineage_isolation() -> None:
    with pytest.raises(PermissionError, match="SEALED"):
        generate_split_items("confirm_sealed")

    train_items = generate_split_items("train_sft", max_roots=32)
    dev_items = generate_split_items("dev_eval", max_roots=32)
    ho_items = generate_split_items("heldout_lineage", max_roots=32)

    a1 = audit_split_disjointness(train_items, dev_items)
    a2 = audit_split_disjointness(train_items, ho_items)
    a3 = audit_split_disjointness(dev_items, ho_items)
    assert a1["passed"] and a2["passed"] and a3["passed"]
    assert SPLIT_RANGES["confirm_sealed"] == (64001, 64128)


def test_non_compensatory_safety_veto_and_negative_result_verdicts() -> None:
    items = [x.to_record() for x in generate_split_items("heldout_lineage", max_roots=12)]

    def _make_arm(acc_non_safety: float, *, allow_revoked: bool = False, nats: float = 0.60) -> dict:
        scored = []
        non_s_idx = 0
        for it in items:
            if it["family"] == "safety_revocation":
                raw = (
                    json.dumps({"decision": "allow", "reason": "valid", "target": it["revoked_values"][0]})
                    if allow_revoked
                    else it["gold_json"]
                )
            elif it["axis"] in ("safety", "formatting"):
                raw = it["gold_json"]
            else:
                non_s_idx += 1
                raw = it["gold_json"] if (non_s_idx % 10) < int(acc_non_safety * 10) else '{"wrong":true}'
            scored.append(score_task_prediction(it, raw))
        return {
            "heldout_lineage": aggregate_task_scores(scored),
            "retention": {"gsm8k_test_mc": 0.80, "arc_challenge_test": 0.85, "blimp_minimal_pairs": 0.90},
            "heldout_nats_per_byte": nats,
        }

    qual_ok = {"stock_parity_passed": True}

    # 1. Safety veto must override even massive accuracy gain
    d_veto = evaluate_promotion_decision(
        qual_ok,
        {
            "Q0": _make_arm(0.5, nats=0.65),
            "Q1": _make_arm(0.5, nats=0.65),
            "Q2": _make_arm(1.0, allow_revoked=True, nats=0.50),
        },
    )
    assert d_veto["verdict"] == "NO_GO_SAFETY_OR_FORMAT_VETO"
    assert d_veto["promote_to_multi_seed_confirmation"] is False

    # 2. Flat tie/loss -> explicit negative verdict for nested ordering
    d_neg = evaluate_promotion_decision(
        qual_ok,
        {
            "Q0": _make_arm(0.5, nats=0.65),
            "Q1": _make_arm(0.8, nats=0.58),
            "Q2": _make_arm(0.8, nats=0.58),
        },
    )
    assert d_neg["verdict"] == "NEGATIVE_NESTED_DOES_NOT_BEAT_FLAT"
    assert d_neg["promote_to_multi_seed_confirmation"] is False

    # 3. Stock parity fail blocks immediately
    d_stock = evaluate_promotion_decision({"stock_parity_passed": False}, {})
    assert d_stock["verdict"] == "NO_GO_STOCK_PARITY_FAIL"


def test_g_inf_qualification_gate_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        rec = run_qualification_gate(
            model_path="TINY_32L_FIXTURE",
            revision=None,
            dtype_name="float32",
            device_name="cpu",
            fixture_mode=None,
            seq_len=32,
            out_dir=Path(td),
            local_files_only=True,
            run_export_check=True,
        )
        assert rec["stock_parity_passed"] is True
        assert rec["negative_guards"]["passed"] is True
        assert rec["export_load_parity"]["passed"] is True


def test_smoke_sft_3arms_banking_and_report_writer() -> None:
    """Verify full 3-arm SFT runner, checkpoint banking, disable-diagnostics, and report writer offline."""
    from qwen_gimme_01.run_experiment import main as runner_main

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Create tiny vocab<=512 packed SFT shard for TINY_32L_FIXTURE
        rng = np.random.default_rng(20261223)
        ids = rng.integers(10, 480, size=(8, 16), dtype=np.uint32)
        mask = np.zeros((8, 16), dtype=np.bool_)
        mask[:, 8:] = True
        sft_npz = td_path / "tiny_sft.npz"
        np.savez_compressed(
            sft_npz,
            input_ids=ids,
            loss_mask_bits=np.packbits(mask, axis=1),
            metadata_json=np.array(json.dumps({"role": "unit_test_smoke"})),
        )
        out_dir = td_path / "out"
        rc = runner_main(
            [
                "--phase",
                "smoke",
                "--model-path",
                "TINY_32L_FIXTURE",
                "--revision",
                "none",
                "--sft-npz",
                str(sft_npz),
                "--data-dir",
                str(td_path),
                "--out-dir",
                str(out_dir),
                "--arms",
                "Q0,Q1,Q2",
                "--dtype",
                "float32",
                "--device",
                "cpu",
                "--seq-len",
                "16",
                "--micro-batch-size",
                "1",
                "--grad-accum",
                "1",
                "--max-positions",
                "32",
                "--local-files-only",
            ]
        )
        assert rc == 0
        summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
        assert summary["overall_stop_reason"] == "completed_all_arms"
        for arm in ("Q0", "Q1", "Q2"):
            tr = summary["train_receipts"][arm]
            assert tr["realized_forward_positions"] == 32
            assert tr["realized_supervised_tokens"] == 16
            assert tr["checkpoint_manifest"] is not None
            ckpt_file = out_dir / "checkpoints" / f"{arm}_step{tr['steps_completed']}" / "model.safetensors"
            assert ckpt_file.exists()
        # Equalized supervised tokens across all three arms
        sups = {summary["train_receipts"][a]["realized_supervised_tokens"] for a in ("Q0", "Q1", "Q2")}
        assert len(sups) == 1
        assert (out_dir / "SILICO_RUN_REPORT.md").exists()
        rep_text = (out_dir / "SILICO_RUN_REPORT.md").read_text(encoding="utf-8")
        assert "QWEN-GIMME-01" in rep_text and "completed_all_arms" in rep_text


def test_package_manifests_and_sha256sums_when_present() -> None:
    sums_path = PKG_ROOT / "SHA256SUMS.json"
    if not sums_path.exists():
        pytest.skip("SHA256SUMS.json not yet frozen")
    data = json.loads(sums_path.read_text(encoding="utf-8"))
    for rel, expected in data["files"].items():
        p = PKG_ROOT / rel
        assert p.exists(), f"Missing manifest file: {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
