"""CPU-only contract tests for the native TPU adapter; no TPU allocation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from continuation_checkpoint import load_v2_checkpoint, migrate_v1_to_hybrid_optimizer, save_v2_checkpoint
from optimizer_placement import ARMS
from run_tpu_continuation import budget_ok
from test_continuation_checkpoint import TINY_IDENTITY, TinyDirectA, _make_opt, _write_synthetic_v1_parent
from tpu_hybrid import TPUHybridOptimizer


def _make_tpu_fixture(arm, seed=137):
    torch.manual_seed(seed)
    net = TinyDirectA()
    masters = [(n, p.detach().clone()) for n, p in net.named_parameters()]
    backend = SimpleNamespace(device=torch.device("cpu"), sync=lambda: None)
    return TPUHybridOptimizer(masters, net.named_parameters(), backend, arm=arm)


def _step(opt, seed):
    gen = torch.Generator().manual_seed(seed)
    opt.zero()
    for _ in range(2):
        for _, p in opt.device_named:
            p.grad = torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.01
        opt.accumulate()
    return opt.update(2.5e-4, positions_delta=16, valid_labels=13)


def _assert_state(a, b, *, exact):
    assert a.clocks() == b.clocks()
    tol = 0 if exact else 2e-6
    for (n, w), (n2, w2) in zip(a.named, b.named, strict=True):
        assert n == n2
        torch.testing.assert_close(w, w2, atol=tol, rtol=tol)
        for x, y in zip(a.moments[n], b.moments[n], strict=True):
            if x is None:
                assert y is None
            else:
                torch.testing.assert_close(x, y, atol=tol, rtol=tol)


@pytest.mark.parametrize("arm", ARMS)
def test_cpu_adapter_matches_existing_optimizer(arm):
    torch.set_num_threads(1)
    _, ref = _make_opt(arm)
    candidate = _make_tpu_fixture(arm)
    for opt in (ref, candidate):
        opt.global_step = opt.adamw_step = opt.step = 1528
        opt.absolute_positions = 400_000_000
    for seed in (19, 20, 21):
        x = _step(ref, seed)
        y = _step(candidate, seed)
        assert abs(x["grad_norm"] - y["grad_norm"]) <= 2e-6 * x["grad_norm"]
        _assert_state(ref, candidate, exact=False)
    assert candidate.global_step == candidate.adamw_step == 1531
    assert candidate.muon_step == (0 if arm == "adamw" else 3)


@pytest.mark.parametrize("policy", ("zero", "adamw_first_moment"))
def test_v1_migration_and_v2_cpu_restart(tmp_path: Path, policy):
    torch.set_num_threads(1)
    parent, sha, before_hashes = _write_synthetic_v1_parent(tmp_path / "parent")
    a = _make_tpu_fixture("muon")
    mig = migrate_v1_to_hybrid_optimizer(
        parent, a, migration_policy=policy, expected_manifest_sha256=sha, expected_identity=TINY_IDENTITY,
    )
    _step(a, 29)
    cursor = {"fixture_group": 1}
    directory, pin = save_v2_checkpoint(
        tmp_path / "v2", a, identity=TINY_IDENTITY, parent_lineage=mig["parent_checkpoint"],
        migration_policy=mig["migration_policy"], stage_cursor=cursor,
        records=[{"stop": a.absolute_positions, "step": a.global_step}], rng_state={},
    )
    b = _make_tpu_fixture("muon", seed=19)
    load_v2_checkpoint(
        directory, b, expected_manifest_sha256=pin, expected_identity=TINY_IDENTITY,
        expected_parent_sha256=sha, expected_cursor=cursor,
    )
    _assert_state(a, b, exact=True)
    _step(a, 30)
    _step(b, 30)
    _assert_state(a, b, exact=True)
    from continuation_checkpoint import sha256_file

    after = {p.name: sha256_file(p) for p in parent.iterdir()}
    after["LATEST.json"] = sha256_file(parent.parent / "LATEST.json")
    assert after == before_hashes


def test_nonfinite_group_invalidates_without_advancing():
    torch.set_num_threads(1)
    opt = _make_tpu_fixture("muon")
    opt.zero()
    for _, p in opt.device_named:
        p.grad = torch.ones_like(p)
    opt.accumulate()
    opt.grad_acc["embed.weight"].view(-1)[0] = float("nan")
    before = opt.clocks()
    with pytest.raises(FloatingPointError):
        opt.update(2.5e-4, positions_delta=16, valid_labels=13)
    assert opt.clocks() == before and opt.failed
    with pytest.raises(RuntimeError):
        opt.zero()


def test_cu_cap_accounts_for_prior_sessions_and_disconnect_reserve():
    assert budget_ok(rate=3.43, elapsed=10, wall=700, prior_cu=0, cap=2)
    assert not budget_ok(rate=3.43, elapsed=800, wall=1400, prior_cu=0, cap=2)
    assert not budget_ok(rate=3.43, elapsed=0, wall=700, prior_cu=1.5, cap=2)
    assert not budget_ok(rate=float("nan"), elapsed=0, wall=700, prior_cu=0, cap=2)
    assert not budget_ok(rate=3.43, elapsed=0, wall=700, prior_cu=0, cap=150)
