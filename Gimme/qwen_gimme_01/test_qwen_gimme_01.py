"""Comprehensive offline test suite for QWEN-GIMME-01 (Colab TPU v5e-1 0.8B + 4B scale-up).

Verifies:
  1. Primary 24-block (`0.8b_24l`: Q0=24v, Q1=44v, Q2=44v) AND 32-block (`4b_32l`: Q0=32v,
     Q1=68v, Q2=68v) LSA schedules, 3:1 hybrid ratio preservation, equal per-block
     multiplicities between Q1 and Q2, exact M4 exit indices, and (1,1) reduction to Q0.
  2. Exact XLA nilpotent matrix-squaring `invert_unit_lower_triangular_nilpotent` &
     `xla_chunk_gated_delta_rule` equivalence vs stock `torch_chunk_gated_delta_rule`.
  3. Numerical equivalence at (1,1) against stock Qwen3_5ForCausalLM (logits, loss,
     static chunked loss, and dynamic + static XLA KV/recurrent cache parity).
  4. 44-visit dynamic `VisitIndexedHybridCache` AND fixed-shape `StaticVisitIndexedHybridCache`
     prefill+decode parity vs use_cache=False on Q1 & Q2, plus greedy_generate exact parity
     and strict rejection of stock DynamicCache, cross-arm caches, and multimodal kwargs.
  5. `KahanBF16AdamW` vs `FP32 AdamW` small-LR (`2e-5`) non-underflow parity + dynamic LR
     tensor update verification.
  6. Shared-weight data_ptr() identity, tied embeddings, gradient accumulation across all
     24 physical blocks with ReadOnlyVisitBPDObserver ON vs OFF bitwise 0.0 parity, and
     FP32 + BF16 export/load SHA-256 + 0.0 logit parity (preserving FP32 rotary inv_freq).
  7. Split disjointness, lineage isolation, sealed confirm_sealed custody, non-compensatory
     safety/formatting vetoes, negative verdicts, 3-arm smoke SFT + `--resume` skipping,
     Colab notebook JSON / `%%bash` line-1 syntax check, and `SHA256SUMS.json` integrity.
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
from transformers.models.qwen3_5 import modeling_qwen3_5

from qwen_gimme_01.bpd_observer import ReadOnlyVisitBPDObserver
from qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from qwen_gimme_01.run_experiment import (
    build_tiny_32layer_fixture,
    build_tiny_fixture,
    run_qualification_gate,
)
from qwen_gimme_01.schedules import (
    STAGE_BLOCKS_24L,
    STAGE_BLOCKS_32L,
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
from qwen_gimme_01.tpu_backend import KahanBF16AdamW
from qwen_gimme_01.xla_delta_rule import (
    invert_unit_lower_triangular_nilpotent,
    xla_chunk_gated_delta_rule,
)

PKG_ROOT = Path(__file__).resolve().parent


def test_exact_lsa_schedules_24l_primary_and_32l_scaleup() -> None:
    # 1. Primary 24-block Qwen3.5-0.8B profile (`0.8b_24l`)
    lt24 = canonical_qwen35_layer_types(24, 4)
    q0 = build_schedule("Q0", layer_types=lt24)
    q1 = build_schedule("Q1", layer_types=lt24)
    q2 = build_schedule("Q2", layer_types=lt24)

    assert q0.profile == "0.8b_24l" and q1.profile == "0.8b_24l" and q2.profile == "0.8b_24l"
    assert q0.num_visits == 24 and q0.linear_visit_count == 18 and q0.full_visit_count == 6
    assert q1.num_visits == 44 and q1.linear_visit_count == 33 and q1.full_visit_count == 11
    assert q2.num_visits == 44 and q2.linear_visit_count == 33 and q2.full_visit_count == 11

    p4, a4, b4, m4, c8 = (
        STAGE_BLOCKS_24L["P4"],
        STAGE_BLOCKS_24L["A4"],
        STAGE_BLOCKS_24L["B4"],
        STAGE_BLOCKS_24L["M4"],
        STAGE_BLOCKS_24L["C8"],
    )
    assert q0.physical_order == p4 + a4 + b4 + m4 + c8
    assert q1.physical_order == p4 + a4 * 4 + b4 * 2 + m4 * 2 + c8
    assert q2.physical_order == p4 + (a4 * 2 + b4 + m4) * 2 + c8
    assert q1.physical_order != q2.physical_order
    assert q1.physical_visit_counts == q2.physical_visit_counts
    assert q1.fingerprint != q2.fingerprint
    assert q0.metacoda_exit_visit_indices == (15,)
    assert q1.metacoda_exit_visit_indices == (31, 35)
    assert q2.metacoda_exit_visit_indices == (19, 35)

    for arm in ("Q0", "Q1", "Q2"):
        s11 = build_schedule(arm, d_in=1, d_out=1, layer_types=lt24)
        assert s11.physical_order == tuple(range(24))
        assert s11.is_stock_identity

    # 2. Secondary 32-block Qwen3.5-4B profile (`4b_32l`)
    lt32 = canonical_qwen35_layer_types(32, 4)
    q0_32 = build_schedule("Q0", layer_types=lt32)
    q1_32 = build_schedule("Q1", layer_types=lt32)
    q2_32 = build_schedule("Q2", layer_types=lt32)
    assert q0_32.profile == "4b_32l" and q0_32.num_visits == 32
    assert q1_32.num_visits == 68 and q1_32.linear_visit_count == 51 and q1_32.full_visit_count == 17
    assert q2_32.num_visits == 68 and q2_32.linear_visit_count == 51 and q2_32.full_visit_count == 17
    assert q1_32.physical_visit_counts == q2_32.physical_visit_counts
    assert q1_32.metacoda_exit_visit_indices == (55, 59)
    assert q2_32.metacoda_exit_visit_indices == (31, 59)
    assert q1_32.physical_order == (
        STAGE_BLOCKS_32L["P4"]
        + STAGE_BLOCKS_32L["A8"] * 4
        + STAGE_BLOCKS_32L["B8"] * 2
        + STAGE_BLOCKS_32L["M4"] * 2
        + STAGE_BLOCKS_32L["C8"]
    )


def test_xla_nilpotent_gated_delta_rule_exact_parity() -> None:
    torch.manual_seed(20261223)
    # 1. Exact block-Schur inversion (I + L)^{-1} vs torch.linalg.solve_triangular on random AND coherent 64x64
    raw = torch.randn((2, 4, 3, 64, 64), dtype=torch.float32) * 0.05
    strict_l = raw.tril(-1)
    eye = torch.eye(64, dtype=torch.float32)
    inv_schur = invert_unit_lower_triangular_nilpotent(strict_l)
    inv_ref = torch.linalg.solve_triangular(eye + strict_l, eye.expand_as(strict_l), upper=False, unitriangular=True)
    assert (inv_schur - inv_ref).abs().max().item() < 1e-5

    # Regression test: coherent all-ones / 0.9 entries where naive L^k matrix squaring overflows FP32
    for coherent_val in (0.5, 0.9, 1.0):
        coh_l = torch.full((2, 3, 64, 64), coherent_val, dtype=torch.float32).tril(-1)
        coh_inv = invert_unit_lower_triangular_nilpotent(coh_l)
        coh_ref = torch.linalg.solve_triangular(eye + coh_l, eye.expand_as(coh_l), upper=False, unitriangular=True)
        assert torch.isfinite(coh_inv).all()
        assert (coh_inv - coh_ref).abs().max().item() < 1e-5

    # 2. Full xla_chunk_gated_delta_rule vs stock modeling_qwen3_5.torch_chunk_gated_delta_rule
    # Include coherent repeated-key sequences AND backward gradient finiteness
    bsz, seq_len, hk, hv, dk, dv = 2, 137, 4, 8, 32, 32
    q = torch.randn((bsz, seq_len, hk, dk), dtype=torch.float32, requires_grad=True)
    k = torch.ones((bsz, seq_len, hk, dk), dtype=torch.float32, requires_grad=True)
    v = torch.randn((bsz, seq_len, hv, dv), dtype=torch.float32, requires_grad=True)
    g = -torch.rand((bsz, seq_len, hv), dtype=torch.float32) * 0.01
    beta = torch.full((bsz, seq_len, hv), 0.95, dtype=torch.float32)
    init_state = torch.randn((bsz, hv, dk, dv), dtype=torch.float32) * 0.1

    out_ref, st_ref = modeling_qwen3_5.torch_chunk_gated_delta_rule(
        q, k, v, g, beta, chunk_size=64, initial_state=init_state, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    out_xla, st_xla = xla_chunk_gated_delta_rule(
        q, k, v, g, beta, chunk_size=64, initial_state=init_state, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    assert torch.isfinite(out_xla).all()
    assert (out_xla - out_ref).abs().max().item() < 1e-4
    assert st_ref is not None and st_xla is not None
    assert (st_xla - st_ref).abs().max().item() < 1e-4
    out_xla.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


def test_depth_1_1_equivalence_and_dynamic_plus_static_xla_cache_parity() -> None:
    backbone = build_tiny_fixture(num_layers=24, seed=42).eval()
    audit = verify_qwen35_hybrid_config(backbone.config, expected_num_layers=24)
    assert audit["num_linear_attention_blocks"] == 18
    assert audit["num_full_attention_blocks"] == 6

    x = torch.randint(10, 480, (1, 16))
    labels = x.clone()
    labels[:, :5] = -100

    with torch.no_grad():
        stock = backbone(input_ids=x, labels=labels, use_cache=False)
        sp1 = backbone(input_ids=x[:, :8], use_cache=True)
        sp2 = backbone(input_ids=x[:, 8:], cache=sp1.cache, use_cache=True)

    for arm in ("Q0", "Q1", "Q2"):
        s11 = build_schedule(arm, d_in=1, d_out=1, layer_types=backbone.config.layer_types)
        m = RecurrentQwen35ForCausalLM(backbone, s11, xla_delta_rule=False).eval()
        m_xla = RecurrentQwen35ForCausalLM(backbone, s11, xla_delta_rule=True).eval()
        with torch.no_grad():
            o = m(input_ids=x, labels=labels, use_cache=False)
            o_xla = m_xla(input_ids=x, labels=labels, use_cache=False)
            oc = m_xla(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=3)
            p1 = m(input_ids=x[:, :8], use_cache=True)
            p2 = m(input_ids=x[:, 8:], cache=p1.cache, use_cache=True)
        assert (o.logits - stock.logits).abs().max().item() == 0.0
        assert (o_xla.logits - stock.logits).abs().max().item() < 1e-5
        assert abs(o.loss.item() - stock.loss.item()) == 0.0
        assert abs(oc.loss.item() - stock.loss.item()) < 1e-5
        assert (p2.logits - sp2.logits).abs().max().item() == 0.0

    # 44-visit dynamic AND static XLA prefill + step-by-step decode parity vs use_cache=False
    for arm in ("Q1", "Q2"):
        sched = build_schedule(arm, layer_types=backbone.config.layer_types)
        m = RecurrentQwen35ForCausalLM(backbone, sched, xla_delta_rule=True).eval()
        with torch.no_grad():
            full = m(input_ids=x, use_cache=False)

            # Dynamic VisitIndexedHybridCache
            c_out = m(input_ids=x[:, :8], use_cache=True)
            c = c_out.cache
            parts = [c_out.logits]
            for t in range(8, 16):
                st = m(input_ids=x[:, t : t + 1], cache=c, use_cache=True)
                c = st.cache
                parts.append(st.logits)
            cat = torch.cat(parts, dim=1)
            assert (cat - full.logits).abs().max().item() < 1e-4
            cons = c.assert_step_consistency()
            assert cons["num_visit_slots"] == 44
            assert cons["full_attention_slots"] == 11
            assert cons["linear_attention_slots"] == 33
            assert cons["seq_length"] == 16

            # Static XLA StaticVisitIndexedHybridCache
            sc = m.allocate_cache(static_max_cache_len=32)
            sc_out = m(input_ids=x[:, :8], cache=sc, use_cache=True)
            sc = sc_out.cache
            sparts = [sc_out.logits]
            for t in range(8, 16):
                sst = m(input_ids=x[:, t : t + 1], cache=sc, use_cache=True)
                sc = sst.cache
                sparts.append(sst.logits)
            scat = torch.cat(sparts, dim=1)
            assert (scat - full.logits).abs().max().item() < 1e-4
            scons = sc.assert_step_consistency()
            assert scons["static_max_cache_len"] == 32 and scons["seq_length"] == 16

            # greedy_generate exact token parity: dynamic vs static XLA cache
            g_dyn, meta_dyn = m.greedy_generate(x[:, :8], max_new_tokens=6, eos_token_ids=(), use_cache=True)
            g_sta, meta_sta = m.greedy_generate(
                x[:, :8], max_new_tokens=6, eos_token_ids=(), use_cache=True, static_cache_len=32
            )
            assert torch.equal(g_dyn, g_sta)
            assert meta_dyn["used_static_xla_cache"] is False
            assert meta_sta["used_static_xla_cache"] is True


def test_kahan_bf16_adamw_small_lr_non_underflow_and_lr_schedule() -> None:
    torch.manual_seed(20261223)
    w0 = torch.ones((32, 32), dtype=torch.float32)
    g = torch.full((32, 32), 0.1, dtype=torch.float32)

    p_fp32 = torch.nn.Parameter(w0.clone())
    p_kahan = torch.nn.Parameter(w0.to(torch.bfloat16).clone())
    p_naive = torch.nn.Parameter(w0.to(torch.bfloat16).clone())

    opt_fp32 = torch.optim.AdamW([p_fp32], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    opt_kahan = KahanBF16AdamW([p_kahan], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    opt_naive = torch.optim.AdamW([p_naive], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)

    for step in range(400):
        cur_lr = 2e-5 * (0.5 + 0.5 * (step / 400.0))
        opt_fp32.param_groups[0]["lr"] = cur_lr
        opt_kahan.param_groups[0]["lr"] = cur_lr
        opt_naive.param_groups[0]["lr"] = cur_lr
        p_fp32.grad = g.clone()
        p_kahan.grad = g.to(torch.bfloat16).clone()
        p_naive.grad = g.to(torch.bfloat16).clone()
        opt_fp32.step()
        opt_kahan.step()
        opt_naive.step()

    # Naive BF16 AdamW stalls completely at 1.0 (ULP=0.0078125 >> 2e-5)
    assert float((p_naive.detach().float() - w0).abs().max().item()) == 0.0
    # KahanBF16AdamW tracks FP32 AdamW closely within half a BF16 ULP (~0.004)
    assert float((p_kahan.detach().float() - w0).abs().mean().item()) > 0.005
    assert float((p_kahan.detach().float() - p_fp32.detach()).abs().max().item()) < 0.005


def test_negative_cache_guards_and_unsupported_modes() -> None:
    backbone = build_tiny_fixture(num_layers=24, seed=7).eval()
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
    backbone = build_tiny_fixture(num_layers=24, seed=99)
    x = torch.randint(10, 480, (1, 10))
    labels = x.clone()
    labels[:, :3] = -100

    sched = build_schedule("Q2", layer_types=backbone.config.layer_types)
    obs = ReadOnlyVisitBPDObserver(sched)
    assert not obs.writes_enabled and not obs.in_decision_path and not obs.steers_model

    m_off = RecurrentQwen35ForCausalLM(
        backbone, sched, gradient_checkpointing=True, bpd_observer=None, xla_delta_rule=True
    )
    m_on = RecurrentQwen35ForCausalLM(
        backbone, sched, gradient_checkpointing=True, bpd_observer=obs, xla_delta_rule=True
    )

    audit = m_off.shared_weight_audit()
    assert audit["tied_embed_lm_head"] is True
    assert audit["all_repeated_visits_share_exact_data_ptr"] is True
    assert audit["logical_visits"] == 44 and audit["physical_blocks"] == 24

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
    assert obs.summary()["num_recorded_visits"] == 44
    assert obs.summary()["all_finite"] is True

    # Export/load parity (both FP32 and BF16 with FP32 inv_freq preservation) + tamper detection
    m_off.eval()
    with tempfile.TemporaryDirectory() as td:
        man = m_off.export_checkpoint(td)
        reloaded = RecurrentQwen35ForCausalLM.load_exported_checkpoint(td, xla_delta_rule=True).eval()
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
        reloaded_bf16 = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
            bf16_dir, dtype=torch.bfloat16, xla_delta_rule=True
        ).eval()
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

    d_stock = evaluate_promotion_decision({"stock_parity_passed": False}, {})
    assert d_stock["verdict"] == "NO_GO_STOCK_PARITY_FAIL"


def test_g_inf_qualification_gate_24l_and_32l_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        rec24 = run_qualification_gate(
            model_path="TINY_24L_FIXTURE",
            revision=None,
            dtype_name="float32",
            device_name="cpu",
            profile="0.8b_24l",
            seq_len=32,
            out_dir=Path(td) / "g24",
            local_files_only=True,
            run_export_check=True,
            xla_delta_rule=True,
        )
        assert rec24["stock_parity_passed"] is True
        assert rec24["profile"] == "0.8b_24l"
        assert rec24["xla_delta_rule_enabled"] is True
        assert rec24["negative_guards"]["passed"] is True
        assert rec24["export_load_parity"]["passed"] is True

        rec32 = run_qualification_gate(
            model_path="TINY_32L_FIXTURE",
            revision=None,
            dtype_name="float32",
            device_name="cpu",
            profile="4b_32l",
            seq_len=32,
            out_dir=Path(td) / "g32",
            local_files_only=True,
            run_export_check=False,
            xla_delta_rule=True,
        )
        assert rec32["stock_parity_passed"] is True
        assert rec32["profile"] == "4b_32l"


def test_smoke_sft_3arms_kahan_banking_resume_and_report_writer() -> None:
    """Verify 24L 3-arm SFT runner, KahanBF16AdamW, banking, --resume skipping, and report writer."""
    from qwen_gimme_01.run_experiment import main as runner_main

    # Also keep build_tiny_32layer_fixture import exercised
    assert build_tiny_32layer_fixture(seed=1).config.num_hidden_layers == 32

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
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
        base_args = [
            "--phase",
            "smoke",
            "--model-path",
            "TINY_24L_FIXTURE",
            "--revision",
            "none",
            "--profile",
            "0.8b_24l",
            "--sft-npz",
            str(sft_npz),
            "--data-dir",
            str(td_path),
            "--out-dir",
            str(out_dir),
            "--arms",
            "Q0,Q1,Q2",
            "--dtype",
            "bfloat16",
            "--device",
            "cpu",
            "--optimizer",
            "adamw_bf16_kahan",
            "--xla-delta-rule",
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
        rc = runner_main(base_args)
        assert rc == 0
        summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
        assert summary["overall_stop_reason"] == "completed_all_arms"
        assert summary["optimizer"] == "adamw_bf16_kahan"
        assert summary["xla_delta_rule"] is True
        ckpt_mtimes = {}
        for arm in ("Q0", "Q1", "Q2"):
            tr = summary["train_receipts"][arm]
            assert tr["realized_forward_positions"] == 32
            assert tr["realized_supervised_tokens"] == 16
            assert tr["checkpoint_manifest"] is not None
            ckpt_file = out_dir / "checkpoints" / f"{arm}_step{tr['steps_completed']}" / "model.safetensors"
            assert ckpt_file.exists()
            ckpt_mtimes[arm] = ckpt_file.stat().st_mtime_ns
        sups = {summary["train_receipts"][a]["realized_supervised_tokens"] for a in ("Q0", "Q1", "Q2")}
        assert len(sups) == 1
        assert (out_dir / "SILICO_RUN_REPORT.md").exists()
        rep_text = (out_dir / "SILICO_RUN_REPORT.md").read_text(encoding="utf-8")
        assert "QWEN-GIMME-01" in rep_text and "completed_all_arms" in rep_text

        # Re-run with --resume -> all 3 SHA-256 banked arms must skip cleanly without rewriting checkpoints
        rc_res = runner_main([*base_args, "--resume"])
        assert rc_res == 0
        for arm in ("Q0", "Q1", "Q2"):
            tr = summary["train_receipts"][arm]
            ckpt_file = out_dir / "checkpoints" / f"{arm}_step{tr['steps_completed']}" / "model.safetensors"
            assert ckpt_file.stat().st_mtime_ns == ckpt_mtimes[arm]


def test_colab_tpu_notebook_valid_json_and_bash_magic_first_line() -> None:
    nb_path = PKG_ROOT / "QWEN_GIMME_01_Colab_TPUv5.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "TPU"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells):
        src = cell["source"]
        assert len(src) > 0, f"Empty code cell {idx}"
        joined = "".join(src)
        if "%%bash" in joined:
            assert src[0].strip() == "%%bash", f"Cell {idx} has %%bash not on line 1: {src[0]!r}"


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
