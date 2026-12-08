"""CPU qualification tests for DG-CUDA-04 (Phases A-E: custody, real-data continuation, Floodgates hooks)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from continuation_checkpoint import (
    load_v2_checkpoint,
    migrate_v1_to_hybrid_optimizer,
    save_v2_checkpoint,
    sha256_file,
)
from floodgates_hooks import FloodgatesSpectralCollector
from real_data_continuation import (
    evaluate_frozen_dev_panel,
    pack_digest,
    run_admitted_group,
    verify_and_stage_v1_parent,
)
from test_continuation_checkpoint import TINY_IDENTITY, TinyDirectA, _make_opt, _write_synthetic_v1_parent


def _make_packs(seed: int, count: int, seq_len: int = 8) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    pos = torch.arange(seq_len)
    seg = pos // 4
    docpos = pos % 4
    packs = []
    for _ in range(count):
        ids = torch.randint(0, 16, (seq_len,), generator=gen)
        labels = ids.roll(-1)
        labels[3::4] = -100
        packs.append({"ids": ids, "labels": labels, "seg": seg, "docpos": docpos})
    return packs


def test_phase_a_parent_custody_and_immutability(tmp_path: Path) -> None:
    src_root = tmp_path / "canonical_v1"
    src_dir, src_sha, before_hashes = _write_synthetic_v1_parent(src_root, step=383, absolute_positions=100_000_000)
    iso_dir = tmp_path / "isolated_scratch" / "parent_copy"

    receipt = verify_and_stage_v1_parent(
        src_dir,
        iso_dir,
        expected_manifest_sha256=src_sha,
        expected_tokenizer_sha256=TINY_IDENTITY["tokenizer"],
        expected_recipe_sha256=TINY_IDENTITY["recipe"],
    )
    assert receipt["manifest_sha256"] == src_sha
    assert receipt["step"] == 383
    assert receipt["absolute_positions"] == 100_000_000
    assert receipt["shard_count"] > 0 and receipt["total_bytes_copied"] > 0

    # Canonical source and LATEST.json untouched
    after_hashes = {p.name: sha256_file(p) for p in sorted(src_dir.iterdir())}
    after_hashes["LATEST.json"] = sha256_file(src_root / "LATEST.json")
    assert after_hashes == before_hashes

    # Refuses overwrite of existing isolated destination
    with pytest.raises(FileExistsError):
        verify_and_stage_v1_parent(src_dir, iso_dir, expected_manifest_sha256=src_sha)

    # Rejects wrong tokenizer hash
    with pytest.raises(ValueError, match="tokenizer sha256 mismatch"):
        verify_and_stage_v1_parent(src_dir, tmp_path / "iso_bad_tok", expected_tokenizer_sha256="wrong_tok")

    # Rejects corrupted shard in source
    corrupt_src = tmp_path / "corrupt_src"
    corrupt_src.mkdir()
    for f in src_dir.iterdir():
        (corrupt_src / f.name).write_bytes(f.read_bytes())
    last_shard = sorted(corrupt_src.glob("p*.pt"))[-1]
    last_shard.write_bytes(last_shard.read_bytes() + b"\x01")
    with pytest.raises(ValueError, match="corrupt or missing source shard"):
        verify_and_stage_v1_parent(corrupt_src, tmp_path / "iso_corrupt")


def test_phase_bc_admitted_group_dev_eval_and_restart_parity(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    src_root = tmp_path / "canonical_v1"
    src_dir, src_sha, _ = _write_synthetic_v1_parent(src_root, step=383, absolute_positions=100_000_000)
    iso_dir = tmp_path / "isolated_parent"
    verify_and_stage_v1_parent(src_dir, iso_dir, expected_manifest_sha256=src_sha)

    packs1 = _make_packs(seed=101, count=2)
    packs2 = _make_packs(seed=202, count=2)
    dev_packs = _make_packs(seed=303, count=3)
    assert pack_digest(packs1) != pack_digest(packs2)

    # Arm A: migrate from isolated parent -> dev_before -> group 1 -> save v2 -> group 2
    net_a, opt_a = _make_opt("muon")
    mig = migrate_v1_to_hybrid_optimizer(
        iso_dir,
        opt_a,
        migration_policy="zero",
        expected_manifest_sha256=src_sha,
        restore_rng_fn=lambda r: torch.set_rng_state(r["host"]),
    )

    def fwd_a(ids: torch.Tensor, _docpos: torch.Tensor, _seg: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return net_a.forward_loss(ids, labels)

    dev_before = evaluate_frozen_dev_panel(fwd_a, dev_packs, torch.device("cpu"))
    assert dev_before["dev_labels"] > 0 and dev_before["dev_nll"] > 0.0

    g1 = run_admitted_group(opt_a, fwd_a, packs1, torch.device("cpu"), lr=1.25e-4)
    assert g1["pack_sha256"] == pack_digest(packs1)
    assert opt_a.global_step == 384 and opt_a.adamw_step == 384 and opt_a.muon_step == 1

    v2_root = tmp_path / "scratch_v2"
    cursor_g1 = {"release": "stage_100m", "pack_idx": 2}
    v2_dir, v2_sha = save_v2_checkpoint(
        v2_root,
        opt_a,
        identity=TINY_IDENTITY,
        parent_lineage=mig["parent_checkpoint"],
        migration_policy=mig["migration_policy"],
        stage_cursor=cursor_g1,
        records=[{"step": 384, "stop": opt_a.absolute_positions}],
        rng_state={"host": torch.get_rng_state()},
    )
    g2_unint = run_admitted_group(opt_a, fwd_a, packs2, torch.device("cpu"), lr=1.25e-4)

    # Arm B: fresh process restore -> group 2 -> exact parity
    net_b, opt_b = _make_opt("muon", seed=777)
    load_v2_checkpoint(
        v2_dir,
        opt_b,
        expected_manifest_sha256=v2_sha,
        expected_cursor=cursor_g1,
        restore_rng_fn=lambda r: torch.set_rng_state(r["host"]),
    )

    def fwd_b(ids: torch.Tensor, _docpos: torch.Tensor, _seg: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return net_b.forward_loss(ids, labels)

    g2_rest = run_admitted_group(opt_b, fwd_b, packs2, torch.device("cpu"), lr=1.25e-4)
    assert g2_unint["loss"] == g2_rest["loss"]
    assert g2_unint["grad_norm"] == g2_rest["grad_norm"]
    assert g2_unint["pack_sha256"] == g2_rest["pack_sha256"]
    assert opt_a.clocks() == opt_b.clocks()


def test_phase_e_floodgates_read_only_hooks_and_bpd_vpd_summaries() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    net = TinyDirectA(d=8, vocab=16)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    labels = torch.tensor([[2, 3, -100, 5, 6, -100]])
    valid_mask = labels != -100

    # Baseline forward/backward without hooks
    loss_base = net.forward_loss(ids, labels)
    loss_base.backward()
    grads_base = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
    net.zero_grad()

    # Run identical forward/backward with read-only FloodgatesSpectralCollector
    collector = FloodgatesSpectralCollector(sketch_dim=8)
    collector.begin_forward(mask=valid_mask)
    h = net.embed(ids)
    schedule = [0, *range(1, 11), *range(1, 11), 11, 12, 13]
    for idx in schedule:
        blk = net.blocks[idx]
        z = blk.n1(h)
        q = blk.q(z)
        k = blk.kp(z).repeat(1, 1, 4)
        v = blk.v(z).repeat(1, 1, 4)
        h = h + blk.o(torch.tanh(q * k) * v)
        z2 = blk.n2(h)
        h = h + blk.down(torch.nn.functional.silu(blk.gate(z2)) * blk.up(z2))
        collector.observe(idx, h)
    logits = torch.nn.functional.linear(net.norm(h), net.embed.weight)
    loss_hooked = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100, reduction="sum"
    )
    loss_hooked.backward()

    # Strictly read-only: bit-exact loss and gradients
    torch.testing.assert_close(loss_hooked, loss_base, atol=0, rtol=0)
    for name, p in net.named_parameters():
        assert p.grad is not None
        torch.testing.assert_close(p.grad, grads_base[name], atol=0, rtol=0)

    report = collector.export_report()
    assert report["read_only"] is True
    # 10 recurrent core blocks x 2 visits = 20 recurrent BPD site-visits
    assert len(report["recurrent_bpd_sites"]) == 20
    # 4 fixed-depth blocks (0, 11, 12, 13) x 1 visit = 4 fixed-depth VPD site-visits
    assert len(report["fixed_depth_vpd_sites"]) == 4
    assert len(report["core_cross_visit_cosine"]) == 10
    for site in report["recurrent_bpd_sites"] + report["fixed_depth_vpd_sites"]:
        assert site["token_count"] == 4
        assert site["masked_count"] == 2
        assert site["effective_spectral_rank"] > 0.0


def test_real_data_continuation_cli_guards(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent / "real_data_continuation.py"
    # Missing --execute and --outer-watchdog-confirmed must exit 2
    r = subprocess.run(
        [
            sys.executable,
            str(script),
            "--phase",
            "smoke",
            "--isolated-parent-dir",
            str(tmp_path / "iso"),
            "--out",
            str(tmp_path / "out.jsonl"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 2
    assert not (tmp_path / "out.jsonl").exists()
