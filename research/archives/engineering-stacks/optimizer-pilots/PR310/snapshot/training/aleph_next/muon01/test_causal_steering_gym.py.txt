"""CPU unit tests for DG-CUDA-04F (Phase F0 causal delivery & Phase F2 reasoning gym)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch

MUON01_DIR = Path(__file__).resolve().parent
if str(MUON01_DIR) not in sys.path:
    sys.path.insert(0, str(MUON01_DIR))

from causal_steering_gym import (  # noqa: E402
    build_intervention_plan,
    load_verified_direction_basis,
    make_random_unit_direction,
    make_steered_native_forward,
)
from real_data_continuation import _ensure_native_paths  # noqa: E402
from reasoning_gym import (  # noqa: E402
    build_family_disjoint_gym,
    paired_family_bootstrap,
    verify_task_answer,
)


def _tiny_aleph(dim: int = 64, vocab: int = 128) -> torch.nn.Module:
    _ensure_native_paths()
    from restart import Aleph

    torch.manual_seed(1234)
    net = Aleph(dim, vocab, heads=4, kv=2, core_ff=128)
    net.eval()
    return net


def test_zero_write_exact_parity_and_schedule_and_immutable_weights() -> None:
    _ensure_native_paths()
    from tpu_backend import make_tpu_loss_fn

    net = _tiny_aleph(dim=64, vocab=128)
    w_before = {k: v.detach().clone() for k, v in net.named_parameters()}
    uninst = make_tpu_loss_fn(net, compile_tpu=False, remat=False)

    ids = torch.randint(0, 128, (1, 16))
    pos = torch.arange(16).unsqueeze(0)
    seg = torch.zeros((1, 16), dtype=torch.long)
    y = torch.randint(0, 128, (1, 16))
    y[0, :4] = -100
    elig = torch.ones((1, 16), dtype=torch.bool)

    u = make_random_unit_direction(64, seed=1)
    zero_plan = build_intervention_plan(
        name="zero",
        basis_key="bpd_core_b2_delta",
        physical_block=2,
        visits=(1,),
        direction=u,
        epsilon=0.0,
        sign=1,
        baseline_scale=10.0,
    )
    steered = make_steered_native_forward(net, zero_plan, return_logits=True)
    with torch.no_grad():
        loss_ref = float(uninst(ids, pos, seg, y))
        loss_z, logits_z, rec = steered(ids, pos, seg, y, eligibility_mask=elig)
        assert rec["executed_visit_count"] == 24
        assert rec["schedule_exact"]
        assert abs(float(loss_z) - loss_ref) == 0.0
        assert logits_z is not None and logits_z.shape == (1, 16, 128)
        # Verify weights untouched
        for k, v in net.named_parameters():
            assert torch.equal(v, w_before[k])


def test_signed_delivery_single_vs_shared_two_visit_matched_budget_and_masking() -> None:
    net = _tiny_aleph(dim=64, vocab=128)
    ids = torch.randint(0, 128, (1, 16))
    pos = torch.arange(16).unsqueeze(0)
    seg = torch.zeros((1, 16), dtype=torch.long)
    y1 = torch.randint(0, 128, (1, 16))
    y2 = torch.randint(0, 128, (1, 16))  # different future target labels
    prompt_mask = torch.zeros((1, 16), dtype=torch.bool)
    prompt_mask[0, :8] = True  # causal prompt-only eligibility

    u = make_random_unit_direction(64, seed=42)
    p_pos_1v = build_intervention_plan(
        name="b2_v1_pos",
        basis_key="bpd_core_b2_delta",
        physical_block=2,
        visits=(1,),
        direction=u,
        epsilon=0.02,
        sign=+1,
        baseline_scale=10.0,
    )
    p_neg_1v = build_intervention_plan(
        name="b2_v1_neg",
        basis_key="bpd_core_b2_delta",
        physical_block=2,
        visits=(1,),
        direction=u,
        epsilon=0.02,
        sign=-1,
        baseline_scale=10.0,
    )
    p_pos_2v = build_intervention_plan(
        name="b2_2v_pos",
        basis_key="bpd_core_b2_delta",
        physical_block=2,
        visits=(1, 2),
        direction=u,
        epsilon=0.02,
        sign=+1,
        baseline_scale=10.0,
    )

    f_pos_1v = make_steered_native_forward(net, p_pos_1v, return_logits=True)
    f_neg_1v = make_steered_native_forward(net, p_neg_1v, return_logits=True)
    f_pos_2v = make_steered_native_forward(net, p_pos_2v, return_logits=True)

    _, logits_p1, rec_p1 = f_pos_1v(ids, pos, seg, y1, eligibility_mask=prompt_mask)
    _, logits_p1_y2, _ = f_pos_1v(ids, pos, seg, y2, eligibility_mask=prompt_mask)
    _, logits_n1, rec_n1 = f_neg_1v(ids, pos, seg, y1, eligibility_mask=prompt_mask)
    _, _, rec_p2 = f_pos_2v(ids, pos, seg, y1, eligibility_mask=prompt_mask)

    # Zero future-label dependence: logits identical regardless of target y
    assert torch.equal(logits_p1, logits_p1_y2)
    # Signed delivery changes logits distinctly
    assert not torch.allclose(logits_p1, logits_n1)
    # Exact unaffected tokens (0.0 direct write norm on masked-out tokens)
    assert rec_p1["max_unaffected_token_l2"] == 0.0
    assert rec_p2["max_unaffected_token_l2"] == 0.0
    # Matched cumulative physical displacement between 1-visit and shared 2-visit arms
    assert abs(rec_p1["cumulative_realized_l2"] - 0.2) < 1e-5
    assert abs(rec_p2["cumulative_realized_l2"] - 0.2) < 1e-5
    assert abs(rec_p1["cumulative_realized_l2"] - rec_p2["cumulative_realized_l2"]) < 1e-5
    assert len(rec_p2["applied_writes"]) == 2
    assert abs(rec_n1["cumulative_realized_l2"] - 0.2) < 1e-5


def test_basis_verification_and_adversarial_rejections(tmp_path: Path) -> None:
    basis = {
        "bpd_core_b2_delta": make_random_unit_direction(64, seed=1),
        "bpd_core_b10_delta": make_random_unit_direction(64, seed=2),
        "vpd_input_shell_b0": make_random_unit_direction(64, seed=3),
        "vpd_output_shell_b13": make_random_unit_direction(64, seed=4),
    }
    bpath = tmp_path / "basis.pt"
    torch.save(basis, bpath)
    sha = hashlib.sha256(bpath.read_bytes()).hexdigest()

    loaded = load_verified_direction_basis(bpath, expected_sha256=sha, expected_dim=64)
    assert len(loaded) == 4

    with pytest.raises(ValueError, match="full 64-hex"):
        load_verified_direction_basis(bpath, expected_sha256=sha[:16], expected_dim=64)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_verified_direction_basis(bpath, expected_sha256="0" * 64, expected_dim=64)
    with pytest.raises(ValueError, match="fixed-depth block 13 only has visit 1"):
        build_intervention_plan(
            name="bad",
            basis_key="vpd_output_shell_b13",
            physical_block=13,
            visits=(2,),
            direction=loaded["vpd_output_shell_b13"],
            epsilon=0.01,
            sign=1,
            baseline_scale=1.0,
        )
    with pytest.raises(ValueError, match="zero-norm"):
        build_intervention_plan(
            name="zero_vec",
            basis_key="bpd_core_b2_delta",
            physical_block=2,
            visits=(1,),
            direction=torch.zeros(64),
            epsilon=0.01,
            sign=1,
            baseline_scale=1.0,
        )


def test_phase_f2_reasoning_gym_disjoint_and_verifier() -> None:
    splits, sha = build_family_disjoint_gym()
    assert len(sha) == 64
    assert len(splits["discovery"]) == 24
    assert len(splits["development"]) == 36
    assert len(splits["confirmation"]) == 72

    for split_tasks in splits.values():
        for t in split_tasks:
            assert verify_task_answer(t, t.answer)
            wrong = next(c for c in t.candidates if c != t.answer)
            assert not verify_task_answer(t, wrong)

    boot = paired_family_bootstrap(
        {f"f{i}": 1.0 for i in range(20)},
        {f"f{i}": 0.5 for i in range(20)},
    )
    assert boot["passes_10pp_and_ci"] and boot["wins"] == 20 and boot["losses"] == 0
