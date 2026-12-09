"""CPU qualification tests for DG-CUDA-OVERNIGHT-01: Prime-RL v0.12.0 v2 restart & generation pruning."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch

MUON01_DIR = Path(__file__).resolve().parent
if str(MUON01_DIR) not in sys.path:
    sys.path.insert(0, str(MUON01_DIR))

from compare_tpu_v2 import compare  # noqa: E402
from continuation_checkpoint import (  # noqa: E402
    ContinuationHybridOptimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
)
from real_data_continuation import _prune_old_v2_generations  # noqa: E402


def _make_tiny_opt(
    muon_variant: str = "prime_v012", *, gpu_resident: bool = False
) -> tuple[torch.nn.Module, ContinuationHybridOptimizer]:
    torch.manual_seed(2026)
    net = torch.nn.Module()
    net.embed = torch.nn.Embedding(16, 8)
    net.blocks = torch.nn.ModuleList([torch.nn.Module()])
    net.blocks[0].q = torch.nn.Linear(8, 8, bias=False)
    net.blocks[0].n1 = torch.nn.RMSNorm(8)
    masters = [(n, p.detach().clone().float()) for n, p in net.named_parameters()]
    working = list(net.named_parameters())
    opt = ContinuationHybridOptimizer(
        masters,
        working,
        arm="muon",
        global_step=10159,
        adamw_step=10159,
        muon_step=0,
        absolute_positions=2662564864,
        muon_variant=muon_variant,
        gpu_resident=gpu_resident,
    )
    # Seed realistic nonzero inherited AdamW moments on embedding/norm
    for name, _w in opt.named:
        if not opt.muon[name]:
            m, v = opt.moments[name]
            m.fill_(0.01)
            assert v is not None
            v.fill_(0.001)
    return net, opt


def _step_fake_group(net: torch.nn.Module, opt: ContinuationHybridOptimizer, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    for _name, p in net.named_parameters():
        p.grad = torch.randn(p.shape, generator=gen) * 0.05
    opt.accumulate()
    res = opt.update(2.5e-4, positions_delta=262144, valid_labels=261000)
    return {
        "group_sha256": f"g_{seed}",
        "positions": 262144,
        "labels": 261000,
        "lr": 2.5e-4,
        "stop": opt.absolute_positions,
        "stage_group": seed,
        **res,
    }


def test_prime_v012_v2_restart_exact_tensor_parity_and_cross_variant_rejection(tmp_path: Path) -> None:
    ident_prime = {
        "recipe": "rec_sha",
        "tokenizer": "tok_sha",
        "index": "idx_sha",
        "replay": "rep_sha",
        "prior_manifest": "parent_sha",
        "arm": "muon",
        "migration_policy": "zero",
        "muon_variant": "prime_v012",
        "momentum_convention": "prime_unnormalized",
    }
    parent_lineage = {"manifest_sha256": "parent_sha", "step": 10159, "absolute_positions": 2662564864}
    policy = {"muon_momentum_init": "zero"}

    # Uninterrupted path: Group 1 -> save v2_g1 -> Group 2 -> save v2_g2_unint
    net_u, opt_u = _make_tiny_opt("prime_v012")
    rec1 = _step_fake_group(net_u, opt_u, seed=1)
    d1, sha1 = save_v2_checkpoint(
        tmp_path / "unint",
        opt_u,
        identity=ident_prime,
        parent_lineage=parent_lineage,
        migration_policy=policy,
        stage_cursor={"groups_completed": 1, "sha256": "cur1"},
        records=[rec1],
        rng_state={"seed": 1},
    )
    # Confirm Prime unnormalized momentum is nonzero after Group 1
    q_m = opt_u.moments["blocks.0.q.weight"][0]
    assert float(q_m.norm().item()) > 0.0

    rec2_u = _step_fake_group(net_u, opt_u, seed=2)
    d2_u, sha2_u = save_v2_checkpoint(
        tmp_path / "unint",
        opt_u,
        identity=ident_prime,
        parent_lineage=parent_lineage,
        migration_policy=policy,
        stage_cursor={"groups_completed": 2, "sha256": "cur2"},
        records=[rec1, rec2_u],
        rng_state={"seed": 2},
    )

    # Fresh restored path: load v2_g1 -> Group 2 -> save v2_g2_rest
    net_r, opt_r = _make_tiny_opt("prime_v012")
    load_v2_checkpoint(
        d1,
        opt_r,
        expected_manifest_sha256=sha1,
        expected_identity=ident_prime,
        expected_parent_sha256="parent_sha",
    )
    assert opt_r.clocks() == {
        "global_step": 10160,
        "adamw_step": 10160,
        "muon_step": 1,
        "absolute_positions": 2662564864 + 262144,
        "muon_lr_multiplier": 1.0,
    }
    rec2_r = _step_fake_group(net_r, opt_r, seed=2)
    d2_r, sha2_r = save_v2_checkpoint(
        tmp_path / "rest",
        opt_r,
        identity=ident_prime,
        parent_lineage=parent_lineage,
        migration_policy=policy,
        stage_cursor={"groups_completed": 2, "sha256": "cur2"},
        records=[rec1, rec2_r],
        rng_state={"seed": 2},
    )

    # Actual FP32 tensor-difference comparison via compare_tpu_v2.compare
    cmp_res = compare(d2_u, sha2_u, d2_r, sha2_r)
    for k, val in cmp_res["relative_l2_tensor_difference"].items():
        assert val == 0.0, f"expected exact 0.0 tensor diff for {k}, got {val}"
    for k, val in cmp_res["max_per_tensor_relative_l2_difference"].items():
        assert val == 0.0, f"expected exact 0.0 max per-tensor diff for {k}, got {val}"

    # Cross-variant rejection: loading prime_v012 v2 with vanilla identity must fail closed
    ident_vanilla = {k: v for k, v in ident_prime.items() if k not in ("muon_variant", "momentum_convention")}
    _, opt_bad = _make_tiny_opt("vanilla")
    with pytest.raises(ValueError, match="identity"):
        load_v2_checkpoint(
            d1,
            opt_bad,
            expected_manifest_sha256=sha1,
            expected_identity=ident_vanilla,
            expected_parent_sha256="parent_sha",
        )


def test_prune_old_v2_generations_keeps_two_and_protects_latest_and_dev_passed(tmp_path: Path) -> None:
    d1 = tmp_path / "v2_step_10175_aaa"
    d2 = tmp_path / "v2_step_10191_bbb"
    d3 = tmp_path / "v2_step_10207_ccc"
    for d in (d1, d2, d3):
        d.mkdir()
        (d / "dummy.txt").write_text("ok")
        time.sleep(0.02)
    # Protect BOTH d1 (last dev-passed) and d3 (newest): only d2 should be pruned!
    removed = _prune_old_v2_generations(tmp_path, keep=2, protected_dirs={d1, d3})
    assert removed == ["v2_step_10191_bbb"]
    assert d1.exists() and not d2.exists() and d3.exists()


def test_gpu_resident_matches_streamed_prime_v012(tmp_path: Path) -> None:
    """Device-resident optimizer path matches streamed host path to exact 0.0 FP32 diff."""
    net_s, opt_s = _make_tiny_opt("prime_v012", gpu_resident=False)
    net_g, opt_g = _make_tiny_opt("prime_v012", gpu_resident=True)
    recs_s = [_step_fake_group(net_s, opt_s, seed=seed) for seed in (1, 2)]
    recs_g = [_step_fake_group(net_g, opt_g, seed=seed) for seed in (1, 2)]

    ident = {
        "recipe": "r",
        "tokenizer": "t",
        "index": "i",
        "replay": "rp",
        "prior_manifest": "parent_sha",
        "arm": "muon",
        "migration_policy": "zero",
        "muon_variant": "prime_v012",
        "momentum_convention": "prime_unnormalized",
    }
    parent_lineage = {"manifest_sha256": "parent_sha", "step": 10159, "absolute_positions": 2662564864}
    policy = {"policy": "zero"}
    ds, shas = save_v2_checkpoint(
        tmp_path / "streamed", opt_s, identity=ident, parent_lineage=parent_lineage,
        migration_policy=policy, stage_cursor={"groups_completed": 2}, records=recs_s, rng_state={},
    )
    dg, shag = save_v2_checkpoint(
        tmp_path / "resident", opt_g, identity=ident, parent_lineage=parent_lineage,
        migration_policy=policy, stage_cursor={"groups_completed": 2}, records=recs_g, rng_state={},
    )
    cmp_res = compare(ds, shas, dg, shag)
    for k, val in cmp_res["relative_l2_tensor_difference"].items():
        assert val == 0.0, f"expected 0.0 diff for {k}, got {val}"

