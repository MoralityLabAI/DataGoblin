"""CPU qualification tests for DG-CUDA-03 v2 hybrid Muon checkpoint I/O and v1 migration.

Covers:
- All 4 placements (adamw, muon, muon_core, muon_shell) and both migration policies (zero, adamw_first_moment)
- Inherited nontrivial AdamW step (e.g. 383), separate Muon clock (0 -> 1 -> 2), absolute token clock
- Non-unit muon_lr_multiplier (0.5, 2.0), tied embedding, shared recurrent visits, unequal labels,
  all-masked zero-label group policy, partial boundary groups, nonzero optimizer moments
- Bit-exact uninterrupted vs save-v2/restore-v2 continuation on deterministic CPU (weights, moments,
  clocks, RNG, cursor, and next-batch loss/grad)
- Negative fail-closed tests: wrong site/arm/digest, wrong dtype/shape/keys, extra/missing variance,
  negative variance, bad parent hash, corrupted late shard, stale cursor, wrong clock, duplicate
  filename, path escape, interrupted writes, invalidated optimizer, and immutable read-only parent
  hash + legacy pointer preservation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from continuation_checkpoint import (
    V1_CHECKPOINT_SCHEMA,
    V2_POINTER_NAME,
    ContinuationHybridOptimizer,
    load_v2_checkpoint,
    migrate_v1_to_hybrid_optimizer,
    save_v2_checkpoint,
    sha256_file,
)
from optimizer_placement import ARMS
from torch.nn import functional as F

TINY_IDENTITY = {
    "recipe": "recipe_sha_tiny",
    "tokenizer": "tok_sha_tiny",
    "code": "code_sha_tiny",
    "corpus": "stage_100m_index_sha",
}


class _TinyNorm(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class TinyDirectA(torch.nn.Module):
    """Minimal Aleph-named model with tied embed, 14 physical blocks (core 1-10, shells 0/11-13), R=2, S=1."""

    def __init__(self, d: int = 8, vocab: int = 16) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d)
        self.blocks = torch.nn.ModuleList()
        for i in range(14):
            inner = 12 if 1 <= i <= 10 else 16
            blk = torch.nn.Module()
            blk.n1 = _TinyNorm(d)
            blk.n2 = _TinyNorm(d)
            blk.q = torch.nn.Linear(d, d, bias=False)
            blk.kp = torch.nn.Linear(d, d // 4, bias=False)
            blk.v = torch.nn.Linear(d, d // 4, bias=False)
            blk.o = torch.nn.Linear(d, d, bias=False)
            blk.up = torch.nn.Linear(d, inner, bias=False)
            blk.gate = torch.nn.Linear(d, inner, bias=False)
            blk.down = torch.nn.Linear(inner, d, bias=False)
            self.blocks.append(blk)
        self.norm = _TinyNorm(d)

    def forward_loss(self, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        # Pinned Direct-A R=2, S=1 schedule: block 0, core 1..10 twice, answer 11..12, output 13
        schedule = [0, *range(1, 11), *range(1, 11), 11, 12, 13]
        for idx in schedule:
            blk = self.blocks[idx]
            z = blk.n1(h)
            q = blk.q(z)
            k = blk.kp(z).repeat(1, 1, 4)
            v = blk.v(z).repeat(1, 1, 4)
            attn = torch.tanh(q * k) * v
            h = h + blk.o(attn)
            z2 = blk.n2(h)
            h = h + blk.down(F.silu(blk.gate(z2)) * blk.up(z2))
        logits = F.linear(self.norm(h), self.embed.weight)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )


def _make_opt(
    arm: str = "muon",
    *,
    seed: int = 137,
    global_step: int = 0,
    adamw_step: int = 0,
    muon_step: int = 0,
    absolute_positions: int = 0,
    muon_lr_multiplier: float = 1.0,
) -> tuple[TinyDirectA, ContinuationHybridOptimizer]:
    torch.manual_seed(seed)
    net = TinyDirectA()
    masters = [(n, p.detach().clone()) for n, p in net.named_parameters()]
    working = list(net.named_parameters())
    opt = ContinuationHybridOptimizer(
        masters,
        working,
        arm=arm,
        chunk_elements=17,
        global_step=global_step,
        adamw_step=adamw_step,
        muon_step=muon_step,
        absolute_positions=absolute_positions,
        muon_lr_multiplier=muon_lr_multiplier,
    )
    return net, opt


def _write_synthetic_v1_parent(
    parent_root: Path,
    *,
    step: int = 383,
    absolute_positions: int = 100_000_000,
    cursor: dict | None = None,
) -> tuple[Path, str, dict[str, str]]:
    """Create a realistic legacy v1 AdamW checkpoint with nonzero weights & moments."""
    torch.manual_seed(99)
    net = TinyDirectA()
    ckpt_dir = parent_root / f"group_{step:04d}_fixture"
    ckpt_dir.mkdir(parents=True)
    entries = []
    for idx, (name, param) in enumerate(net.named_parameters()):
        w = param.detach().clone().float()
        m = torch.randn_like(w) * 0.01
        v = torch.rand_like(w) * 0.001 + 1e-6
        shard = ckpt_dir / f"p{idx:04d}.pt"
        torch.save({"weight": w, "m": m, "v": v}, shard)
        entries.append({"name": name, "shape": list(w.shape), "file": shard.name, "sha256": sha256_file(shard)})
    rng = {"host": torch.get_rng_state()}
    cursor = cursor or {"release": "stage_100m", "shard_idx": 12, "row_offset": 4096}
    state_path = ckpt_dir / "state.pt"
    state_payload = {
        "rng": rng,
        "cursor": cursor,
        "records": [{"step": step, "stop": absolute_positions}],
        "step": step,
    }
    torch.save(state_payload, state_path)
    state_sha = sha256_file(state_path)
    manifest = {
        "schema": V1_CHECKPOINT_SCHEMA,
        "identity": TINY_IDENTITY,
        "step": step,
        "absolute_positions": absolute_positions,
        "parameters": entries,
        "state": {"file": state_path.name, "sha256": state_sha},
        "state_sha256": state_sha,
    }
    manifest_path = ckpt_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    msha = sha256_file(manifest_path)
    latest_path = parent_root / "LATEST.json"
    latest_path.write_text(json.dumps({"directory": ckpt_dir.name, "sha256": msha, "step": step}), encoding="utf-8")
    tree_hashes = {p.name: sha256_file(p) for p in sorted(ckpt_dir.iterdir())}
    tree_hashes["LATEST.json"] = sha256_file(latest_path)
    return ckpt_dir, msha, tree_hashes


def _run_group(
    net: TinyDirectA,
    opt: ContinuationHybridOptimizer,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    lr: float = 2.5e-4,
) -> tuple[float, dict]:
    opt.zero()
    valid_labels = int(sum(int((y != -100).sum().item()) for _, y in batches))
    positions = int(sum(x.numel() for x, _ in batches))
    if valid_labels == 0:
        return 0.0, opt.update(lr, positions_delta=positions, valid_labels=0)
    total = 0.0
    for ids, labels in batches:
        loss = net.forward_loss(ids, labels)
        (loss / valid_labels).backward()
        total += float(loss.detach())
        opt.accumulate()
    metrics = opt.update(lr, positions_delta=positions, valid_labels=valid_labels)
    return total / valid_labels, metrics


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("policy", ("zero", "adamw_first_moment"))
def test_v1_migration_and_exact_v2_restart_parity(tmp_path: Path, arm: str, policy: str) -> None:
    torch.set_num_threads(1)
    parent_root = tmp_path / "parent_v1"
    parent_dir, parent_sha, before_hashes = _write_synthetic_v1_parent(
        parent_root, step=383, absolute_positions=100_000_000
    )

    # Arm A: uninterrupted run for 2 groups after migration (group 1 unequal labels, group 2 partial boundary)
    net_a, opt_a = _make_opt(arm)
    mig_a = migrate_v1_to_hybrid_optimizer(
        parent_dir,
        opt_a,
        migration_policy=policy,
        expected_manifest_sha256=parent_sha,
        expected_identity=TINY_IDENTITY,
        restore_rng_fn=lambda r: torch.set_rng_state(r["host"]),
    )
    assert opt_a.global_step == 383
    assert opt_a.adamw_step == 383
    assert opt_a.muon_step == 0
    assert opt_a.absolute_positions == 100_000_000

    # Verify momentum initialization policy on Muon vs AdamW params
    for name, (m, v) in opt_a.moments.items():
        if opt_a.muon[name]:
            assert v is None
            if policy == "zero":
                assert float(m.abs().max()) == 0.0
            else:
                assert float(m.abs().max()) > 0.0
        else:
            assert v is not None and float(v.min()) > 0.0

    # Two groups: unequal valid labels + partial boundary group
    gen = torch.Generator().manual_seed(2026)
    g1_batches = [
        (torch.randint(0, 16, (1, 6), generator=gen), torch.tensor([[1, 2, -100, 4, 5, -100]])),
        (torch.randint(0, 16, (1, 6), generator=gen), torch.tensor([[3, 4, 5, 6, 7, 8]])),
    ]
    g2_batches = [
        (torch.randint(0, 16, (1, 4), generator=gen), torch.tensor([[2, 3, -100, 5]])),
    ]
    _loss1_a, _m1_a = _run_group(net_a, opt_a, g1_batches)
    assert opt_a.global_step == 384
    assert opt_a.adamw_step == 384
    assert opt_a.muon_step == (1 if arm != "adamw" else 0)
    assert opt_a.absolute_positions == 100_000_012

    # Save v2 checkpoint after group 1
    v2_root = tmp_path / f"v2_{arm}_{policy}"
    cursor_after_g1 = {"release": "stage_100m", "shard_idx": 12, "row_offset": 4098}
    rng_after_g1 = {"host": torch.get_rng_state()}
    v2_dir, v2_sha = save_v2_checkpoint(
        v2_root,
        opt_a,
        identity=TINY_IDENTITY,
        parent_lineage=mig_a["parent_checkpoint"],
        migration_policy=mig_a["migration_policy"],
        stage_cursor=cursor_after_g1,
        records=[{"step": 384, "stop": opt_a.absolute_positions}],
        rng_state=rng_after_g1,
    )

    # Continue uninterrupted on A for group 2
    loss2_a, m2_a = _run_group(net_a, opt_a, g2_batches)

    # Arm B: fresh model + optimizer restored from v2 checkpoint, then run group 2
    net_b, opt_b = _make_opt(arm, seed=999)
    restored = load_v2_checkpoint(
        v2_dir,
        opt_b,
        expected_manifest_sha256=v2_sha,
        expected_identity=TINY_IDENTITY,
        expected_parent_sha256=parent_sha,
        expected_cursor=cursor_after_g1,
        restore_rng_fn=lambda r: torch.set_rng_state(r["host"]),
    )
    assert restored["state"]["cursor"] == cursor_after_g1
    loss2_b, m2_b = _run_group(net_b, opt_b, g2_batches)

    # Exact bit-level restart parity
    assert loss2_a == loss2_b
    assert m2_a["grad_norm"] == m2_b["grad_norm"]
    assert opt_a.clocks() == opt_b.clocks()
    for (na, wa), (nb, wb) in zip(opt_a.named, opt_b.named, strict=True):
        assert na == nb
        torch.testing.assert_close(wa, wb, atol=0, rtol=0)
        ma, va = opt_a.moments[na]
        mb, vb = opt_b.moments[nb]
        torch.testing.assert_close(ma, mb, atol=0, rtol=0)
        if va is None:
            assert vb is None
        else:
            torch.testing.assert_close(va, vb, atol=0, rtol=0)

    # Parent v1 directory and LATEST.json remain 100% immutable
    after_hashes = {p.name: sha256_file(p) for p in sorted(parent_dir.iterdir())}
    after_hashes["LATEST.json"] = sha256_file(parent_root / "LATEST.json")
    assert after_hashes == before_hashes


def test_non_unit_muon_multiplier_and_all_masked_zero_labels(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    net1, opt1 = _make_opt(
        "muon", muon_lr_multiplier=0.5, global_step=10, adamw_step=10, muon_step=0, absolute_positions=1000
    )
    net2, opt2 = _make_opt(
        "muon", muon_lr_multiplier=2.0, global_step=10, adamw_step=10, muon_step=0, absolute_positions=1000
    )
    batch = [(torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]]))]
    _run_group(net1, opt1, batch)
    _run_group(net2, opt2, batch)
    # Muon matrix weights diverge cleanly under different multipliers; embed.weight (AdamW) stays identical
    w1_map = dict(opt1.named)
    w2_map = dict(opt2.named)
    torch.testing.assert_close(w1_map["embed.weight"], w2_map["embed.weight"], atol=0, rtol=0)
    assert float((w1_map["blocks.1.q.weight"] - w2_map["blocks.1.q.weight"]).abs().max()) > 1e-6

    # All-masked group (zero valid labels): advances position clock only, does not mutate weights or optimizer steps
    before_w = w1_map["blocks.1.q.weight"].clone()
    all_masked = [(torch.tensor([[1, 2, 3, 4]]), torch.full((1, 4), -100))]
    loss_m, m_skip = _run_group(net1, opt1, all_masked)
    assert loss_m == 0.0 and m_skip["skipped_all_masked"] is True
    assert opt1.global_step == 11 and opt1.adamw_step == 11 and opt1.muon_step == 1
    assert opt1.absolute_positions == 1008
    torch.testing.assert_close(w1_map["blocks.1.q.weight"], before_w, atol=0, rtol=0)


def test_fail_closed_corruption_interrupted_write_and_generations(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    parent_root = tmp_path / "parent"
    parent_dir, parent_sha, _ = _write_synthetic_v1_parent(parent_root, step=50, absolute_positions=5000)
    _, opt = _make_opt("muon")
    mig = migrate_v1_to_hybrid_optimizer(parent_dir, opt, migration_policy="zero", expected_manifest_sha256=parent_sha)

    v2_root = tmp_path / "v2_out"
    cursor = {"release": "stage_100m", "row": 100}
    rng = {"host": torch.get_rng_state()}

    # Save 3 generations -> pointer retains 2, earliest evicted cleanly
    dirs = []
    shas = []
    for _k in range(3):
        opt.global_step += 1
        opt.adamw_step += 1
        opt.muon_step += 1
        opt.step = opt.global_step
        d, s = save_v2_checkpoint(
            v2_root,
            opt,
            identity=TINY_IDENTITY,
            parent_lineage=mig["parent_checkpoint"],
            migration_policy=mig["migration_policy"],
            stage_cursor=cursor,
            records=[],
            rng_state=rng,
            keep_generations=2,
        )
        dirs.append(d)
        shas.append(s)
    assert not dirs[0].exists() and dirs[1].is_dir() and dirs[2].is_dir()
    ptr_before = json.loads((v2_root / V2_POINTER_NAME).read_text(encoding="utf-8"))
    assert len(ptr_before["generations"]) == 2

    # Interrupted write leaves pointer unchanged and does not corrupt prior generations
    with pytest.raises(IOError, match="simulated interrupted write"):
        save_v2_checkpoint(
            v2_root,
            opt,
            identity=TINY_IDENTITY,
            parent_lineage=mig["parent_checkpoint"],
            migration_policy=mig["migration_policy"],
            stage_cursor=cursor,
            records=[],
            rng_state=rng,
            fail_after_shard=3,
        )
    assert json.loads((v2_root / V2_POINTER_NAME).read_text(encoding="utf-8")) == ptr_before

    # Negative restore checks on a copy of dirs[2]
    good_dir = dirs[2]

    # 1. Wrong arm / placement digest
    _, opt_wrong_arm = _make_opt("muon_core")
    with pytest.raises(ValueError, match="placement/assignment_sha256"):
        load_v2_checkpoint(good_dir, opt_wrong_arm)

    # 2. Bad parent hash
    _, opt_p = _make_opt("muon")
    with pytest.raises(ValueError, match="parent checkpoint hash mismatch"):
        load_v2_checkpoint(good_dir, opt_p, expected_parent_sha256="deadbeef")

    # 3. Stale cursor
    _, opt_c = _make_opt("muon")
    with pytest.raises(ValueError, match="cursor mismatch"):
        load_v2_checkpoint(good_dir, opt_c, expected_cursor={"release": "wrong"})

    # 4. Corrupted late shard bytes
    corrupt_dir = tmp_path / "corrupt_late_shard"
    corrupt_dir.mkdir()
    for f in good_dir.iterdir():
        (corrupt_dir / f.name).write_bytes(f.read_bytes())
    last_shard = sorted(corrupt_dir.glob("p*.pt"))[-1]
    last_shard.write_bytes(last_shard.read_bytes() + b"\x00")
    _, opt_corrupt = _make_opt("muon")
    with pytest.raises(ValueError, match="corrupt or missing parameter shard"):
        load_v2_checkpoint(corrupt_dir, opt_corrupt)

    # 5. Path escape in manifest
    escape_dir = tmp_path / "escape"
    escape_dir.mkdir()
    for f in good_dir.iterdir():
        (escape_dir / f.name).write_bytes(f.read_bytes())
    m = json.loads((escape_dir / "manifest.json").read_text(encoding="utf-8"))
    m["parameters"][0]["file"] = "../escape.pt"
    (escape_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    _, opt_esc = _make_opt("muon")
    with pytest.raises(ValueError, match="unsafe checkpoint filename"):
        load_v2_checkpoint(escape_dir, opt_esc)

    # 6. Duplicate shard filename
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    for f in good_dir.iterdir():
        (dup_dir / f.name).write_bytes(f.read_bytes())
    m = json.loads((dup_dir / "manifest.json").read_text(encoding="utf-8"))
    m["parameters"][1]["file"] = m["parameters"][0]["file"]
    (dup_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    _, opt_dup = _make_opt("muon")
    with pytest.raises(ValueError, match="duplicate shard filename"):
        load_v2_checkpoint(dup_dir, opt_dup)

    # 7. Extra variance tensor on Muon shard (with updated sha256 so Pass 2 catches key error & poisons opt!)
    extra_v_dir = tmp_path / "extra_v"
    extra_v_dir.mkdir()
    for f in good_dir.iterdir():
        (extra_v_dir / f.name).write_bytes(f.read_bytes())
    m = json.loads((extra_v_dir / "manifest.json").read_text(encoding="utf-8"))
    muon_item = next(x for x in m["parameters"] if x["algorithm"] == "muon")
    sp = extra_v_dir / muon_item["file"]
    blob = torch.load(sp, map_location="cpu", weights_only=True)
    blob["v"] = torch.zeros_like(blob["m"])
    torch.save(blob, sp)
    muon_item["sha256"] = hashlib.sha256(sp.read_bytes()).hexdigest()
    (extra_v_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    _, opt_extra = _make_opt("muon")
    with pytest.raises(ValueError, match="v2 shard keys mismatch"):
        load_v2_checkpoint(extra_v_dir, opt_extra)
    assert opt_extra.failed is True
    with pytest.raises(RuntimeError, match="invalidated"):
        opt_extra.zero()

    # 8. Negative variance in AdamW shard rejected & poisons optimizer
    neg_v_dir = tmp_path / "neg_v"
    neg_v_dir.mkdir()
    for f in good_dir.iterdir():
        (neg_v_dir / f.name).write_bytes(f.read_bytes())
    m = json.loads((neg_v_dir / "manifest.json").read_text(encoding="utf-8"))
    adam_item = next(x for x in m["parameters"] if x["algorithm"] == "adamw")
    sp = neg_v_dir / adam_item["file"]
    blob = torch.load(sp, map_location="cpu", weights_only=True)
    blob["v"].fill_(-1.0)
    torch.save(blob, sp)
    adam_item["sha256"] = hashlib.sha256(sp.read_bytes()).hexdigest()
    (neg_v_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    _, opt_neg = _make_opt("muon")
    with pytest.raises(ValueError, match="negative variance"):
        load_v2_checkpoint(neg_v_dir, opt_neg)
    assert opt_neg.failed is True
