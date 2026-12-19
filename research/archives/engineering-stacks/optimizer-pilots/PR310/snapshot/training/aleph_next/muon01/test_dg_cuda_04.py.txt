"""DG-CUDA-04A native-stream integration tests (real PackedStream, StageMixedStream, Aleph, Floodgates)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
import torch
from continuation_checkpoint import (
    V1_CHECKPOINT_SCHEMA,
    ContinuationHybridOptimizer,
    load_v2_checkpoint,
    migrate_v1_to_hybrid_optimizer,
    save_v2_checkpoint,
    sha256_file,
)
from floodgates_hooks import (
    FloodgatesSpectralCollector,
    make_observed_native_loss_fn,
    projection_fidelity,
)
from real_data_continuation import (
    build_v2_identity,
    capture_native_rng,
    evaluate_native_dev_index,
    load_verified_replay,
    open_stage_stream,
    restore_native_rng,
    run_disposable_prefix_smoke,
    run_native_stage_group,
)

ROOT = Path(__file__).resolve().parents[3]
for _rel in (
    "training/aleph_next/continuation10b",
    "training/aleph_rlt_placement",
    "training/aleph_next/candidate01",
):
    _p = str(ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab10m import RECIPE, RECIPE_SHA  # noqa: E402
from colab10m_xla import tensors  # noqa: E402
from packing import INDEX_SCHEMA  # noqa: E402
from restart import Aleph, rng_state  # noqa: E402
from runner import compute_absolute_lr  # noqa: E402
from stream import STAGE_INDEX_SCHEMA, replay_stage_release  # noqa: E402
from tpu_backend import make_tpu_loss_fn  # noqa: E402

CFG = json.loads(RECIPE.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_native_lane(
    lane_dir: Path,
    lane_name: str,
    *,
    docs: list[tuple[str, str, list[int], int]],
    split: str = "train",
    context: int = 8,
    vocab_size: int = 64,
    tokenizer_bytes: bytes = b'{"mini":"tok-04a"}',
) -> tuple[Path, str, str]:
    lane_dir.mkdir(parents=True, exist_ok=True)
    tok_path = lane_dir / "tokenizer.json"
    tok_path.write_bytes(tokenizer_bytes)
    tok_sha = sha256_file(tok_path)

    shard_path = lane_dir / "shard_0000.jsonl"
    lines: list[tuple[dict[str, Any], bytes]] = []
    for root, family, token_ids, presentation in docs:
        row = {
            "root": root,
            "family": family,
            "split": split,
            "presentation": presentation,
            "lane": lane_name,
            "objective": "next_token",
            "token_ids": token_ids,
            "target_mask": [False] + [True] * (len(token_ids) - 1),
            "receipt_sha256": None,
        }
        raw = json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")
        lines.append((row, raw))
    with shard_path.open("wb") as fp:
        for _, raw in lines:
            fp.write(raw + b"\n")
    shard_sha = sha256_file(shard_path)

    db_path = lane_dir / "registry.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(INDEX_SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO families VALUES (?, ?)", [(r["family"], split) for r, _ in lines])
        conn.executemany("INSERT OR IGNORE INTO roots VALUES (?, ?)", [(r["root"], r["family"]) for r, _ in lines])
        conn.executemany(
            "INSERT INTO views VALUES (?, ?, ?, ?, ?, ?)",
            [
                (r["root"], r["presentation"], shard_sha, ordinal, hashlib.sha256(raw).hexdigest(), None)
                for ordinal, (r, raw) in enumerate(lines)
            ],
        )
        conn.commit()
    finally:
        conn.close()

    manifest = {
        "schema": "aleph.packed-stream.v1",
        "context": context,
        "vocab_size": vocab_size,
        "pad_id": 0,
        "tokenizer": {"path": tok_path.name, "sha256": tok_sha},
        "registry": {"path": db_path.name, "sha256": sha256_file(db_path)},
        "shards": [{"path": shard_path.name, "sha256": shard_sha, "records": len(lines), "split": split}],
    }
    mpath = lane_dir / "manifest.json"
    return mpath, _write_json(mpath, manifest), tok_sha


def _make_stage_and_dev_fixture(base: Path) -> dict[str, Any]:
    """2-lane train stage (start=10M, new=26, group=16 -> full 16 + partial 10 with padding) + 2-lane dev."""
    tok_bytes = b'{"mini":"tok-04a-v1"}'
    train_base = base / "train_stage"
    _, sha_a, tok_sha = _make_native_lane(
        train_base / "lane_a",
        "lane_a",
        docs=[
            ("ra1", "fa1", [1, 2, 3, 4, 5, 6, 7, 8], 1),
            ("ra2", "fa2", [9, 10, 11, 12, 13, 14, 15, 16], 1),
        ],
        split="train",
        context=8,
        vocab_size=64,
        tokenizer_bytes=tok_bytes,
    )
    _, sha_b, _ = _make_native_lane(
        train_base / "lane_b",
        "lane_b",
        docs=[
            ("rb1", "fb1", [20, 21, 22, 23, 24, 25], 1),
            ("rb2", "fb2", [26, 27, 28, 29, 30, 31], 1),
        ],
        split="train",
        context=8,
        vocab_size=64,
        tokenizer_bytes=tok_bytes,
    )
    index_obj = {
        "schema": STAGE_INDEX_SCHEMA,
        "split": "train",
        "stage_start_positions": 10_000_000,
        "stage_stop_positions": 10_000_026,
        "stage_new_positions": 26,
        "update_group_positions": 16,
        "context": 8,
        "vocab_size": 64,
        "tokenizer_sha256": tok_sha,
        "lane_quotas": {"lane_a": 14, "lane_b": 12},
        "lanes": {
            "lane_a": {"manifest_path": "lane_a/manifest.json", "manifest_sha256": sha_a},
            "lane_b": {"manifest_path": "lane_b/manifest.json", "manifest_sha256": sha_b},
        },
    }
    index_path = train_base / "index.json"
    index_sha = _write_json(index_path, index_obj)
    replay_obj = replay_stage_release(train_base, index_sha)
    replay_path = train_base / "REPLAY.json"
    replay_sha = _write_json(replay_path, replay_obj)

    dev_base = base / "dev_panel"
    _, dsha_a, _ = _make_native_lane(
        dev_base / "dev_a",
        "dev_a",
        docs=[("da1", "dfa1", [3, 4, 5, 6, 7, 8, 9, 10], 1)],
        split="dev",
        context=8,
        vocab_size=64,
        tokenizer_bytes=tok_bytes,
    )
    _, dsha_b, _ = _make_native_lane(
        dev_base / "dev_b",
        "dev_b",
        docs=[("db1", "dfb1", [12, 13, 14, 15, 16, 17], 1)],
        split="dev",
        context=8,
        vocab_size=64,
        tokenizer_bytes=tok_bytes,
    )
    dev_index_obj = {
        "schema": STAGE_INDEX_SCHEMA,
        "split": "dev",
        "context": 8,
        "vocab_size": 64,
        "tokenizer_sha256": tok_sha,
        "lane_quotas": {"dev_a": 8, "dev_b": 6},
        "lanes": {
            "dev_a": {"manifest_path": "dev_a/manifest.json", "manifest_sha256": dsha_a},
            "dev_b": {"manifest_path": "dev_b/manifest.json", "manifest_sha256": dsha_b},
        },
    }
    dev_index_path = dev_base / "dev_index.json"
    dev_index_sha = _write_json(dev_index_path, dev_index_obj)
    return {
        "tok_sha": tok_sha,
        "train_base": train_base,
        "index_path": index_path,
        "index_sha": index_sha,
        "replay_path": replay_path,
        "replay_sha": replay_sha,
        "replay_obj": replay_obj,
        "dev_base": dev_base,
        "dev_index_path": dev_index_path,
        "dev_index_sha": dev_index_sha,
    }


def _make_native_aleph_and_v1_parent(
    parent_root: Path,
    *,
    tok_sha: str,
    step: int = 39,
    absolute_positions: int = 10_000_000,
) -> tuple[Path, str, dict[str, str]]:
    """Build a real v1 checkpoint from miniature native Aleph(d=16, vocab=64) with full native RNG."""
    torch.manual_seed(137)
    net = Aleph(16, 64, heads=4, kv=2, core_ff=24)
    ckpt_dir = parent_root / f"group_{step:04d}_native"
    ckpt_dir.mkdir(parents=True)
    entries = []
    for idx, (name, p) in enumerate(net.named_parameters()):
        w = p.detach().clone().float()
        m = torch.randn_like(w) * 0.01
        v = torch.rand_like(w) * 0.001 + 1e-6
        shard = ckpt_dir / f"p{idx:04d}.pt"
        torch.save({"weight": w, "m": m, "v": v}, shard)
        entries.append({"name": name, "shape": list(w.shape), "file": shard.name, "sha256": sha256_file(shard)})
    hist_records = [{"step": s, "stop": absolute_positions - (step - s)} for s in range(1, step + 1)]
    old_cursor = {"payload": {"index_sha256": "prior_10m_index_sha"}, "sha256": "prior_cursor_sha"}
    state_path = ckpt_dir / "state.pt"
    state_payload = {
        "rng": {"host": rng_state(), "cuda": None, "xla": None},
        "cursor": old_cursor,
        "records": hist_records,
        "step": step,
    }
    torch.save(state_payload, state_path)
    state_sha = sha256_file(state_path)
    manifest = {
        "schema": V1_CHECKPOINT_SCHEMA,
        "identity": {"recipe": RECIPE_SHA, "tokenizer": tok_sha, "index": "prior_10m_index_sha"},
        "step": step,
        "absolute_positions": absolute_positions,
        "parameters": entries,
        "state": {"file": state_path.name, "sha256": state_sha},
        "state_sha256": state_sha,
    }
    msha = _write_json(ckpt_dir / "manifest.json", manifest)
    latest_path = parent_root / "LATEST.json"
    _write_json(latest_path, {"directory": ckpt_dir.name, "sha256": msha, "step": step})
    tree_hashes = {p.name: sha256_file(p) for p in sorted(ckpt_dir.iterdir())}
    tree_hashes["LATEST.json"] = sha256_file(latest_path)
    return ckpt_dir, msha, tree_hashes


def _new_aleph_opt(arm: str = "muon", *, seed: int = 1) -> tuple[Aleph, ContinuationHybridOptimizer, Any]:
    torch.manual_seed(seed)
    net = Aleph(16, 64, heads=4, kv=2, core_ff=24)
    masters = [(n, p.detach().clone()) for n, p in net.named_parameters()]
    opt = ContinuationHybridOptimizer(masters, list(net.named_parameters()), arm=arm, chunk_elements=32)
    fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=False)
    return net, opt, fwd


def test_end_to_end_native_stream_stage_transition_and_restart_parity(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    fx = _make_stage_and_dev_fixture(tmp_path / "corpus")
    parent_root = tmp_path / "canonical_v1"
    src_dir, src_sha, before_hashes = _make_native_aleph_and_v1_parent(parent_root, tok_sha=fx["tok_sha"])
    iso_dir = tmp_path / "isolated_parent"

    # Phase A: verify & stage parent via actual CLI branch!
    script = Path(__file__).resolve().parent / "real_data_continuation.py"
    custody_out = tmp_path / "custody.json"
    r_cli = subprocess.run(
        [
            sys.executable,
            str(script),
            "--execute",
            "--outer-watchdog-confirmed",
            "--phase",
            "stage_parent",
            "--source-parent-dir",
            str(src_dir),
            "--isolated-parent-dir",
            str(iso_dir),
            "--expected-parent-sha256",
            src_sha,
            "--expected-recipe-sha256",
            RECIPE_SHA,
            "--expected-tokenizer-sha256",
            fx["tok_sha"],
            "--out",
            str(custody_out),
        ],
        capture_output=True,
        text=True,
    )
    assert r_cli.returncode == 0, r_cli.stderr
    custody = json.loads(custody_out.read_text(encoding="utf-8"))
    assert custody["manifest_sha256"] == src_sha and custody["records_count"] == 39

    # Verify detached REPLAY.json binding
    replay = load_verified_replay(fx["replay_path"], fx["replay_sha"], fx["index_sha"])
    assert len(replay["steps"]) == 2  # Group 1 (16 pos) + partial Group 2 (10 pos with padding)

    # Phase B: disposable prefix smoke (does not consume canonical parent)
    _, opt_smoke, fwd_smoke = _new_aleph_opt("muon")
    mig_smoke = migrate_v1_to_hybrid_optimizer(
        iso_dir,
        opt_smoke,
        migration_policy="zero",
        expected_manifest_sha256=src_sha,
        restore_rng_fn=lambda r: restore_native_rng(r, torch.device("cpu"), fallback_seed=39),
    )
    with ExitStack() as stack:
        sm_stream, sm_mode = open_stage_stream(
            stage_base=fx["train_base"],
            index_path=fx["index_path"],
            expected_index_sha256=fx["index_sha"],
            stack=stack,
            parent_cursor=mig_smoke["cursor"],
            parent_absolute_positions=opt_smoke.absolute_positions,
            allow_stage_transition=True,
        )
        assert sm_mode == "stage_transition_fresh_cursor"
        smoke_res = run_disposable_prefix_smoke(
            opt=opt_smoke, fwd=fwd_smoke, stream=sm_stream, cfg=CFG, device=torch.device("cpu"), microbatches=2
        )
        assert smoke_res["disposable_smoke"] is True and smoke_res["positions"] > 0

    # Phase C & D: restore same isolated parent -> native dev eval -> Group 1 -> save v2 -> Group 2 uninterrupted
    v2_identity = build_v2_identity(
        recipe_sha256=RECIPE_SHA,
        tokenizer_sha256=fx["tok_sha"],
        stage_index_sha256=fx["index_sha"],
        stage_replay_sha256=fx["replay_sha"],
        parent_manifest_sha256=src_sha,
        arm="muon",
        migration_policy="zero",
    )
    _, opt_a, fwd_a = _new_aleph_opt("muon", seed=11)
    mig_a = migrate_v1_to_hybrid_optimizer(
        iso_dir,
        opt_a,
        migration_policy="zero",
        expected_manifest_sha256=src_sha,
        expected_identity={"recipe": RECIPE_SHA, "tokenizer": fx["tok_sha"]},
        restore_rng_fn=lambda r: restore_native_rng(r, torch.device("cpu"), fallback_seed=39),
    )
    records_a = list(mig_a["records"])
    assert len(records_a) == 39

    # Native dev panel eval (split='dev', per-lane NLL)
    dev_before = evaluate_native_dev_index(
        fwd=fwd_a,
        dev_base=fx["dev_base"],
        dev_index_path=fx["dev_index_path"],
        expected_dev_index_sha256=fx["dev_index_sha"],
        device=torch.device("cpu"),
    )
    assert set(dev_before["per_lane"].keys()) == {"dev_a", "dev_b"}
    assert dev_before["total_positions"] == 14 and dev_before["overall_nll"] > 0.0

    v2_root = tmp_path / "scratch_v2"
    with ExitStack() as stack_a:
        stream_a, mode_a = open_stage_stream(
            stage_base=fx["train_base"],
            index_path=fx["index_path"],
            expected_index_sha256=fx["index_sha"],
            stack=stack_a,
            parent_cursor=mig_a["cursor"],
            parent_absolute_positions=opt_a.absolute_positions,
            allow_stage_transition=True,
        )
        assert mode_a == "stage_transition_fresh_cursor"
        g1 = run_native_stage_group(
            opt=opt_a,
            fwd=fwd_a,
            stream=stream_a,
            expected_step_meta=replay["steps"][0],
            cfg=CFG,
            device=torch.device("cpu"),
        )
        assert g1["lr"] == compute_absolute_lr(CFG, 10_000_016)
        assert g1["stop"] == 10_000_016 and g1["positions"] == 16
        records_a.append(g1)
        assert len(records_a) == 40
        v2_dir, v2_sha = save_v2_checkpoint(
            v2_root,
            opt_a,
            identity=v2_identity,
            parent_lineage=mig_a["parent_checkpoint"],
            migration_policy=mig_a["migration_policy"],
            stage_cursor=stream_a.cursor(),
            records=records_a,
            rng_state=capture_native_rng(torch.device("cpu")),
        )
        # Continue uninterrupted on partial boundary Group 2 (10 nonpadding positions + padding)
        g2_unint = run_native_stage_group(
            opt=opt_a,
            fwd=fwd_a,
            stream=stream_a,
            expected_step_meta=replay["steps"][1],
            cfg=CFG,
            device=torch.device("cpu"),
        )
        assert g2_unint["lr"] == compute_absolute_lr(CFG, 10_000_026)
        assert g2_unint["positions"] == 10 and g2_unint["padding"] > 0
        cursor_a_end = stream_a.cursor()["sha256"]

    # Fresh-process equivalent restore -> same-stage resume -> Group 2 bit-exact parity
    _, opt_b, fwd_b = _new_aleph_opt("muon", seed=999)
    restored = load_v2_checkpoint(
        v2_dir,
        opt_b,
        expected_manifest_sha256=v2_sha,
        expected_identity=v2_identity,
        expected_parent_sha256=src_sha,
        restore_rng_fn=lambda r: restore_native_rng(r, torch.device("cpu"), fallback_seed=opt_b.global_step),
    )
    assert len(restored["state"]["records"]) == 40
    with ExitStack() as stack_b:
        stream_b, mode_b = open_stage_stream(
            stage_base=fx["train_base"],
            index_path=fx["index_path"],
            expected_index_sha256=fx["index_sha"],
            stack=stack_b,
            parent_cursor=restored["state"]["cursor"],
            parent_absolute_positions=opt_b.absolute_positions,
            allow_stage_transition=False,
        )
        assert mode_b == "same_stage_resume"
        g2_rest = run_native_stage_group(
            opt=opt_b,
            fwd=fwd_b,
            stream=stream_b,
            expected_step_meta=replay["steps"][1],
            cfg=CFG,
            device=torch.device("cpu"),
        )
        cursor_b_end = stream_b.cursor()["sha256"]

    assert g2_unint["loss"] == g2_rest["loss"]
    assert g2_unint["grad_norm"] == g2_rest["grad_norm"]
    assert g2_unint["group_sha256"] == g2_rest["group_sha256"]
    assert cursor_a_end == cursor_b_end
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

    # Canonical parent v1 directory and LATEST.json untouched
    after_hashes = {p.name: sha256_file(p) for p in sorted(src_dir.iterdir())}
    after_hashes["LATEST.json"] = sha256_file(parent_root / "LATEST.json")
    assert after_hashes == before_hashes


def test_negative_integration_guards(tmp_path: Path) -> None:
    fx = _make_stage_and_dev_fixture(tmp_path / "corpus")
    # 1. Wrong replay hash rejected
    with pytest.raises(ValueError, match="replay sha256 mismatch"):
        load_verified_replay(fx["replay_path"], "deadbeef", fx["index_sha"])
    # 2. Wrong index binding rejected
    with pytest.raises(ValueError, match="replay index_sha256"):
        load_verified_replay(fx["replay_path"], fx["replay_sha"], "wrong_index")
    # 3. Stale cursor without allow_stage_transition rejected
    with ExitStack() as stack, pytest.raises(ValueError, match="stale or mismatched cursor"):
        open_stage_stream(
            stage_base=fx["train_base"],
            index_path=fx["index_path"],
            expected_index_sha256=fx["index_sha"],
            stack=stack,
            parent_cursor={"payload": {"index_sha256": "old_idx"}, "sha256": "x"},
            parent_absolute_positions=10_000_000,
            allow_stage_transition=False,
        )
    # 4. Stage transition boundary mismatch rejected
    with ExitStack() as stack, pytest.raises(ValueError, match="stage transition boundary mismatch"):
        open_stage_stream(
            stage_base=fx["train_base"],
            index_path=fx["index_path"],
            expected_index_sha256=fx["index_sha"],
            stack=stack,
            parent_cursor=None,
            parent_absolute_positions=9_999_999,
            allow_stage_transition=True,
        )
    # 5. CLI rejects missing required hashes & --execute
    script = Path(__file__).resolve().parent / "real_data_continuation.py"
    r = subprocess.run([sys.executable, str(script), "--phase", "smoke"], capture_output=True, text=True)
    assert r.returncode == 2


def test_native_floodgates_observer_24_visits_bit_exact_and_projection_fidelity(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(77)
    fx = _make_stage_and_dev_fixture(tmp_path / "corpus")
    net = Aleph(16, 64, heads=4, kv=2, core_ff=24)
    fwd_native = make_tpu_loss_fn(net, compile_tpu=False, remat=False)
    collector = FloodgatesSpectralCollector(sketch_dim=12, projection_seed=20261208)
    fwd_observed = make_observed_native_loss_fn(net, collector)

    with ExitStack() as stack:
        stream, _ = open_stage_stream(
            stage_base=fx["train_base"],
            index_path=fx["index_path"],
            expected_index_sha256=fx["index_sha"],
            stack=stack,
            parent_cursor=None,
            parent_absolute_positions=10_000_000,
            allow_stage_transition=True,
        )
        _, pack = stream.next_pack(8)
        ids, docpos, seg, labels = tensors(pack, torch.device("cpu"), 8)

    with torch.no_grad():
        loss_native = fwd_native(ids, docpos, seg, labels)
        loss_observed = fwd_observed(ids, docpos, seg, labels)

    # Bit-exact invariance against uninstrumented native forward
    torch.testing.assert_close(loss_observed, loss_native, atol=0, rtol=0)

    report = collector.export_report()
    assert report["read_only"] is True
    assert report["executed_visit_count"] == 24
    assert len(report["recurrent_bpd_sites"]) == 20
    assert len(report["fixed_depth_vpd_sites"]) == 4
    assert len(report["core_paired_token_cross_visit_cosine"]) == 10
    assert len(report["core_mean_direction_cross_visit_cosine"]) == 10

    # Quantify seeded random projection fidelity on a synthetic calibration matrix
    cal = torch.randn(128, 32)
    fid = projection_fidelity(cal, sketch_dim=32, seed=20261208)
    assert fid["trace_exact"] > 0.0 and fid["eff_rank_exact"] > 1.0
    assert fid["trace_rel_error"] < 0.5 and fid["eff_rank_rel_error"] < 0.5
