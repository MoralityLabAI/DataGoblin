"""Unit & offline dry-run tests for NANCLOUD-02 (hosted-CI safe without torch/scipy)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from research.nancloud_01.harness_registry import audit_nancloud_security_hygiene
from research.nancloud_02.three_cycle_registry import ThreeCycleRegistry, verify_nancloud_02_item

NANCLOUD2_DIR = Path(__file__).resolve().parents[1] / "research" / "nancloud_02"


def test_three_cycle_registry_256_scale_dedup_and_verifiers() -> None:
    env_cb = os.environ.get("NANCLOUD_CB_EXAMPLES_DIR")
    cb_dir = Path(env_cb) if env_cb else None
    reg = ThreeCycleRegistry(cb_examples_dir=cb_dir if (cb_dir and cb_dir.is_dir()) else None, seed=20261231)
    splits = reg.build_splits(
        c1_train_per_role=256,
        c1_cal_per_role=6,
        c1_dev_per_role=6,
        c1_eval_per_role=12,
        c2_train_total=256,
        c2_dev_total=18,
        c2_eval_total=36,
        c3_train_total=256,
        c3_dev_total=18,
        c3_eval_total=36,
    )
    m = reg.export_manifest()
    cust = m["deduplication_and_custody"]
    assert cust["pairwise_root_and_fingerprint_overlaps"] == 0
    assert cust["sealed_reads"] == 0
    assert cust["unique_roots_assigned"] >= 2200

    for sp_name in ("eval_c1", "eval_c2", "eval_c3"):
        for it in splits[sp_name]:
            ok = verify_nancloud_02_item(it, it.gold_response)
            assert ok.passed, f"Gold failed on {sp_name} {it.item_id}: {ok}"
            bad = verify_nancloud_02_item(it, "garbage")
            assert not bad.passed and not bad.parse_ok


def test_nancloud_02_security_hygiene() -> None:
    audit = audit_nancloud_security_hygiene(NANCLOUD2_DIR)
    assert audit["passed"], f"Security findings: {audit['findings']}"
    assert audit["legacy_gb5_cli_inherited"] is False


def test_pass_conditioned_checkpointed_gradient_segregation_and_exact_rollback() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from research.nancloud_01.nanbeige43_rei_engine import MockCharTokenizer, MockNanbeige43
    from research.nancloud_02.pass_conditioned_engine import PassConditionedAdapterBank, forward_two_pass_pc

    torch.manual_seed(11)
    model = MockNanbeige43(vocab_size=128, d=32, n_layers=6)
    tok = MockCharTokenizer()
    bank = PassConditionedAdapterBank(model, rank_per_pass=2, alpha_per_pass=4.0)
    sha0 = bank.hash_frozen_base_weights()
    ids = torch.tensor([tok.encode("pass conditioned gradient segregation check")], dtype=torch.long)

    with torch.no_grad():
        base_lg, _, _ = forward_two_pass_pc(model, ids, bank=bank, pass_weights=({}, {}))

    bank.add_adapter("spec_a", seed=1)
    params = bank.trainable_parameters("spec_a")

    # Pass-0 ONLY with gradient checkpointing: MUST give non-zero grads on p0 and EXACT 0.0 on p1!
    for p in params:
        p.grad = None
    lg_p0, _, _ = forward_two_pass_pc(
        model, ids, bank=bank, pass_weights=({"spec_a": 1.0}, {}), use_checkpoint=True, logits_to_keep=1
    )
    F.cross_entropy(lg_p0.float(), torch.tensor([5], dtype=torch.long)).backward()
    for w in bank.wrappers.values():
        assert w.lora_B_p0["spec_a"].grad is not None and float(w.lora_B_p0["spec_a"].grad.abs().max()) > 0.0
        assert w.lora_B_p1["spec_a"].grad is None or float(w.lora_B_p1["spec_a"].grad.abs().max()) == 0.0

    # Pass-1 ONLY with gradient checkpointing: MUST give EXACT 0.0 on p0 and non-zero grads on p1!
    for p in params:
        p.grad = None
    lg_p1, _, _ = forward_two_pass_pc(
        model, ids, bank=bank, pass_weights=({}, {"spec_a": 1.0}), use_checkpoint=True, logits_to_keep=1
    )
    F.cross_entropy(lg_p1.float(), torch.tensor([5], dtype=torch.long)).backward()
    for w in bank.wrappers.values():
        assert w.lora_B_p0["spec_a"].grad is None or float(w.lora_B_p0["spec_a"].grad.abs().max()) == 0.0
        assert w.lora_B_p1["spec_a"].grad is not None and float(w.lora_B_p1["spec_a"].grad.abs().max()) > 0.0

    # Warm-start clone + exact 0.0 rollback to parent & frozen base
    with torch.no_grad():
        for w in bank.wrappers.values():
            w.lora_B_p0["spec_a"].fill_(0.05)
            w.lora_B_p1["spec_a"].fill_(-0.04)
        a_lg, _, _ = forward_two_pass_pc(model, ids, bank=bank, pass_weights=({"spec_a": 1.0}, {"spec_a": 1.0}))
    bank.add_adapter("spec_child", seed=2, init_from="spec_a")
    with torch.no_grad():
        for w in bank.wrappers.values():
            w.lora_B_p0["spec_child"].add_(0.1)
        rb_parent, _, _ = forward_two_pass_pc(model, ids, bank=bank, pass_weights=({"spec_a": 1.0}, {"spec_a": 1.0}))
        assert float((rb_parent - a_lg).abs().max().item()) == 0.0
        bank.rollback_to_base()
        rb_base, _, _ = forward_two_pass_pc(model, ids, bank=bank, pass_weights=({}, {}))
        assert float((rb_base - base_lg).abs().max().item()) == 0.0
    assert bank.hash_frozen_base_weights() == sha0


def test_three_cycle_cpu_dry_run_end_to_end() -> None:
    pytest.importorskip("torch")
    from research.nancloud_02.run_nancloud_02 import run_nancloud_02_campaign

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        res = run_nancloud_02_campaign(
            mode="cpu_dry_run",
            model_dir=None,
            cache_dir=td_p / "cache",
            cb_examples_dir=None,
            lease_id="cpu_dry_run",
            out_receipts_dir=td_p / "receipts",
            c1_train_per_role=4,
            c1_cal_per_role=2,
            c1_dev_per_role=2,
            c1_eval_per_role=2,
            c2_train_total=6,
            c2_dev_total=3,
            c2_eval_total=6,
            c3_train_total=6,
            c3_dev_total=3,
            c3_eval_total=6,
            c1_epochs=1,
            c23_spec_epochs=1,
            sleep_epochs=1,
            verify_cap_per_c1_role=4,
        )
        rb = res["rollback_audit"]
        assert rb["base_weights_bit_identical"] is True
        assert rb["c3_to_c2_max_logit_diff"] == 0.0
        assert rb["c3_to_c1_max_logit_diff"] == 0.0
        assert rb["c2_to_c1_max_logit_diff"] == 0.0
        assert rb["c3_to_base_max_logit_diff"] == 0.0
        assert res["human_promotion_gate"]["human_approved"] is False
        prov = json.loads((td_p / "receipts" / "adapter_provenance_manifest.json").read_text(encoding="utf-8"))
        # 6 C1 + 1 Sleep1 + 3 C2 + 2 C2 ctrls + 1 Sleep2 + 3 C3 + 1 C3 ctrl + 1 Sleep3 = 18 adapters!
        assert len(prov["adapters"]) == 18
