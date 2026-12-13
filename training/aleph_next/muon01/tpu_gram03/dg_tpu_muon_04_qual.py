"""DG-TPU-MUON-04 native TorchTPU v5e qualification harness.

Covers:
  - Independent immutable HF revision + SHA-256 pinning (parent checkpoint, corpus shard, dev panel, recipe).
  - Phase 1: Production qualification of `CanonicalWideBucketTPUOptimizer` via real fresh-process
    subprocess restart (`--mode restart-worker`), full 128-tensor FP32 `compare_tpu_v2.compare()`,
    matched next-group replay, and injected nonfinite fail-closed test.
  - Phase 2: Bounded transfer coalescing sweep (16, 32, 64 MiB reusable buffers for FP32 D2H + BF16 H2D)
    with full pack/xfer/unpack/sync accounting against `CanonicalWideBucketTPUOptimizer` control.
  - Phase 3: Separate experimental arm for partial FP32 K/V (512x2048) momentum residency (+112 MiB)
    if HBM headroom permits under the strict fail-closed 85% HBM ceiling.
  - Phase 4: Fresh-process restart + full FP32 `compare_tpu_v2` verification on the winning arm
    if any optimization clears >= +5% sustained throughput over the canonical bucket control.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_MUON01_DIR = _HERE.parent
_REPO_ROOT = _MUON01_DIR.parents[2]
for _rel in (
    _MUON01_DIR,
    _REPO_ROOT / "training/aleph_next/continuation10b",
    _REPO_ROOT / "training/aleph_rlt_placement",
    _REPO_ROOT / "training/aleph_next/candidate01",
):
    if str(_rel) not in sys.path:
        sys.path.insert(0, str(_rel))

from tpu_gram03.tpu_muon04_optimizers import (  # noqa: E402
    CanonicalWideBucketTPUOptimizer,
    CoalescedBucketTPUOptimizer,
    FailClosedHBMGuard,
    KVResidentCoalescedTPUOptimizer,
    StreamedSlabBucketTPUOptimizer,
    TransientSlabBucketTPUOptimizer,
    make_selective_remat_tpu_loss_fn,
)

# Independently verified immutable HF revision & SHA-256 pins (2026-12-13)
CKPT_REPO = "AlephFunk/aleph-10b-stage-100m-checkpoints"
CKPT_REV = "edabd855a45b5b8d1b2542dd973569f45637b7c3"
PARENT_CKPT_REL = "runs/dg_cuda_overnight_01_prime_v012/shard_45/v2_step_20488_d2ee58c78d07"
PIN_PARENT_MANIFEST_SHA = "e50735af5cba26f52ceb20b59445ee065bb13d8a3404af329eaf01a9d79642f0"

DATA_REPO = "AlephFunk/aleph-next-6b-v1"
DATA_REV = "86fe38cb2e0e6a8f92c1261fdbb2f3f8cc47d399"
PIN_SHARD = "shard_46"
PIN_INDEX_SHA = "1f86cb70f73a1aad9e6bdfd22f58fbf832ee5d0900d5758f9625ec2673d1c6d2"
PIN_REPLAY_SHA = "bb43c4d2792410a1c6a15089082ffc74768fe9bcc911ae61581b74bdf198939c"

DEV_REPO = "AlephFunk/aleph-10b-stage-400m-gold-v1"
DEV_REV = "615c72f4dc72bd1c8f9fc8247ae31b45461fc6f2"
PIN_DEV_INDEX_SHA = "727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7"

PARENT_V1_SHA = "223ae9b5936016a1b62e2fdba13409598f59e18d52917601ec27d6ac0e68250d"
RECIPE_SHA = "58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87"

TPU_BILL_RATE_CU_HR = 3.43
FULL_SHARD_GROUPS = 384
GROUP_POSITIONS = 262_144


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_pinned_assets(work_dir: Path, token: str) -> dict[str, Path]:
    """Download pinned HF revisions (read-only) and verify every independent SHA-256 pin."""
    from huggingface_hub import snapshot_download

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    ckpt_dl = work_dir / "pinned_ckpt"
    data_dl = work_dir / "pinned_data"
    dev_dl = work_dir / "pinned_dev"

    start_ckpt = ckpt_dl / PARENT_CKPT_REL
    if not (start_ckpt / "manifest.json").is_file():
        snapshot_download(
            repo_id=CKPT_REPO,
            repo_type="model",
            revision=CKPT_REV,
            allow_patterns=[f"{PARENT_CKPT_REL}/*"],
            local_dir=str(ckpt_dl),
            token=token,
        )
    got_m = sha256_file(start_ckpt / "manifest.json")
    if got_m != PIN_PARENT_MANIFEST_SHA:
        raise ValueError(f"Pinned parent manifest SHA mismatch: {got_m} != {PIN_PARENT_MANIFEST_SHA}")

    shard_dir = data_dl / PIN_SHARD
    if not (shard_dir / "index.json").is_file():
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            revision=DATA_REV,
            allow_patterns=[f"{PIN_SHARD}/**"],
            local_dir=str(data_dl),
            token=token,
        )
    got_idx = sha256_file(shard_dir / "index.json")
    got_rep = sha256_file(shard_dir / "REPLAY.json")
    if got_idx != PIN_INDEX_SHA:
        raise ValueError(f"Pinned index.json SHA mismatch: {got_idx} != {PIN_INDEX_SHA}")
    if got_rep != PIN_REPLAY_SHA:
        raise ValueError(f"Pinned REPLAY.json SHA mismatch: {got_rep} != {PIN_REPLAY_SHA}")

    dev_base = dev_dl / "dev_panel_gold"
    if not (dev_base / "dev_index.json").is_file():
        snapshot_download(
            repo_id=DEV_REPO,
            repo_type="dataset",
            revision=DEV_REV,
            allow_patterns=["dev_panel_gold/**"],
            local_dir=str(dev_dl),
            token=token,
        )
    got_dev = sha256_file(dev_base / "dev_index.json")
    if got_dev != PIN_DEV_INDEX_SHA:
        raise ValueError(f"Pinned dev_index.json SHA mismatch: {got_dev} != {PIN_DEV_INDEX_SHA}")

    recipe_path = _REPO_ROOT / "training/aleph_next/candidate01/RECIPE.json"
    if sha256_file(recipe_path) != RECIPE_SHA:
        raise ValueError("RECIPE.json SHA mismatch")

    return {
        "start_ckpt": start_ckpt,
        "shard_dir": shard_dir,
        "dev_base": dev_base,
        "recipe_path": recipe_path,
    }


def _build_arm_optimizer(
    arm_kind: str,
    masters: list[tuple[str, torch.Tensor]],
    working: list[tuple[str, torch.Tensor]],
    backend: Any,
    *,
    scalar_fn: Any = None,
    bucket_fn: Any = None,
) -> Any:
    from tpu_hybrid import TPUHybridOptimizer

    if arm_kind == "scalar_control":
        opt = TPUHybridOptimizer(
            masters, working, backend, arm="muon", direction=scalar_fn, variant="prime_v012"
        )
    elif arm_kind == "canonical_bucket":
        opt = CanonicalWideBucketTPUOptimizer(
            masters, working, backend, direction=scalar_fn, bucket_fn=bucket_fn
        )
    elif arm_kind in ("coalesced_16mib", "coalesced_32mib", "coalesced_64mib"):
        mib = int(arm_kind.split("_")[1].replace("mib", ""))
        opt = CoalescedBucketTPUOptimizer(
            masters, working, backend, buffer_mib=mib, direction=scalar_fn, bucket_fn=bucket_fn
        )
    elif arm_kind.startswith("kv_resident_"):
        mib = int(arm_kind.split("_")[2].replace("mib", ""))
        opt = KVResidentCoalescedTPUOptimizer(
            masters, working, backend, buffer_mib=mib, direction=scalar_fn, bucket_fn=bucket_fn
        )
    elif arm_kind == "transient_slab":
        opt = TransientSlabBucketTPUOptimizer(
            masters, working, backend, host_workers=8, direction=scalar_fn, bucket_fn=bucket_fn
        )
    elif arm_kind in ("streamed_slab", "streamed_slab_core4", "streamed_slab_core4_ch1", "streamed_slab_coda3_ch1"):
        opt = StreamedSlabBucketTPUOptimizer(
            masters,
            working,
            backend,
            host_workers=8,
            adamw_workers=1,
            direction=scalar_fn,
            bucket_fn=bucket_fn,
        )
    else:
        raise ValueError(f"Unknown arm_kind: {arm_kind!r}")
    opt.muon_lr_multiplier = 1.0
    opt.muon_variant = "prime_v012"
    return opt


def _build_arm_loss_fn(arm_kind: str, net: torch.nn.Module) -> Any:
    from tpu_backend import make_tpu_loss_fn

    if arm_kind == "streamed_slab_core4":
        return make_selective_remat_tpu_loss_fn(
            net,
            nonremat_steps=frozenset({17, 18, 19, 20}),
            head_chunks=2,
            compile_tpu=True,
        )
    if arm_kind == "streamed_slab_core4_ch1":
        return make_selective_remat_tpu_loss_fn(
            net,
            nonremat_steps=frozenset({17, 18, 19, 20}),
            head_chunks=1,
            compile_tpu=True,
        )
    if arm_kind == "streamed_slab_coda3_ch1":
        return make_selective_remat_tpu_loss_fn(
            net,
            nonremat_steps=frozenset({21, 22, 23}),
            head_chunks=1,
            compile_tpu=True,
        )
    return make_tpu_loss_fn(net, compile_tpu=True, remat=True)


def _core_identity() -> dict[str, Any]:
    from real_data_continuation import FROZEN_TOKENIZER_SHA256

    return {
        "recipe": RECIPE_SHA,
        "tokenizer": FROZEN_TOKENIZER_SHA256,
        "prior_manifest": PARENT_V1_SHA,
        "arm": "muon",
        "migration_policy": "zero",
        "muon_variant": "prime_v012",
    }


def _canonical_v2_identity() -> dict[str, Any]:
    """Canonical v2 identity shared across comparable checkpoints so compare_tpu_v2 enforces exact match."""
    return {
        **_core_identity(),
        "index": PIN_INDEX_SHA,
        "replay": PIN_REPLAY_SHA,
        "momentum_convention": "prime_unnormalized",
        "backend": "native_torch_tpu_v5e_dg_tpu_muon_04",
    }


def _save_opt_v2(
    ckpt_root: Path,
    opt: Any,
    *,
    parent_lineage: dict[str, Any],
    mig_policy: str,
    cursor: dict[str, Any],
    records: list[dict[str, Any]],
    rng_state: dict[str, Any],
) -> tuple[Path, str]:
    from continuation_checkpoint import save_v2_checkpoint

    if hasattr(opt, "sync_device_moments_to_host"):
        opt.sync_device_moments_to_host()
    return save_v2_checkpoint(
        ckpt_root,
        opt,
        identity=_canonical_v2_identity(),
        parent_lineage=parent_lineage,
        migration_policy=mig_policy,
        stage_cursor=cursor,
        records=records,
        rng_state=rng_state,
    )


def run_restart_worker(args: argparse.Namespace) -> None:
    """Fresh-process worker: loads saved v2 checkpoint from disk, executes next group(s), saves v2 checkpoint."""
    from continuation_checkpoint import load_v2_checkpoint
    from real_data_continuation import load_verified_replay, open_stage_stream, run_native_stage_group
    from restart import Aleph
    from tpu_backend import TorchTPUBackend, prepare_tpu_working_model

    torch.set_num_threads(min(24, os.cpu_count() or 1))
    torch._dynamo.config.suppress_errors = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    backend = TorchTPUBackend()
    guard = FailClosedHBMGuard(backend, hbm_frac=0.85, max_wall_s=args.max_wall_seconds)
    guard.check()

    shard_dir = Path(args.shard_dir)
    idx_path = shard_dir / "index.json"
    rep_path = shard_dir / "REPLAY.json"
    replay = load_verified_replay(rep_path, PIN_REPLAY_SHA, PIN_INDEX_SHA)
    cfg = json.loads((_REPO_ROOT / "training/aleph_next/candidate01/RECIPE.json").read_text(encoding="utf-8"))

    backend.seed(137)
    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    masters = [(n, w.detach()) for n, w in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = _build_arm_optimizer(args.arm, masters, net.named_parameters(), backend)
    fwd = _build_arm_loss_fn(args.arm, net)

    restored = load_v2_checkpoint(
        Path(args.resume_dir),
        opt,
        expected_manifest_sha256=args.resume_sha,
        expected_identity=_core_identity(),
        expected_parent_sha256=PARENT_V1_SHA,
        restore_rng_fn=backend.set_rng,
    )
    if hasattr(opt, "sync_host_moments_to_device"):
        opt.sync_host_moments_to_device()

    records = list(restored["state"]["records"])
    cur_cursor = restored["state"]["cursor"]
    parent_lineage = restored["manifest"]["parent_checkpoint"]
    mig_policy = restored["manifest"]["migration_policy"]

    new_recs: list[dict[str, Any]] = []
    with ExitStack() as stack:
        stream, mode = open_stage_stream(
            stage_base=shard_dir,
            index_path=idx_path,
            expected_index_sha256=PIN_INDEX_SHA,
            stack=stack,
            parent_cursor=cur_cursor,
            parent_absolute_positions=opt.absolute_positions,
            allow_stage_transition=False,
        )
        for _ in range(args.groups):
            guard.check()
            g_idx = stream.groups_completed
            g = run_native_stage_group(
                opt=opt,
                fwd=fwd,
                stream=stream,
                expected_step_meta=replay["steps"][g_idx],
                cfg=cfg,
                device=backend.device,
                guard=guard.check,
            )
            records.append(g)
            new_recs.append(g)
        end_cursor = stream.cursor()

    out_root = Path(args.out_ckpt_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    v2_dir, v2_sha = _save_opt_v2(
        out_root,
        opt,
        parent_lineage=parent_lineage,
        mig_policy=mig_policy,
        cursor=end_cursor,
        records=records,
        rng_state=backend.get_rng(),
    )
    receipt = {
        "arm": args.arm,
        "stream_mode": mode,
        "resumed_from_sha": args.resume_sha,
        "saved_dir": str(v2_dir),
        "saved_sha": v2_sha,
        "clocks": opt.clocks(),
        "new_groups": new_recs,
        "hbm": guard.summary(),
    }
    Path(args.out_receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[restart-worker] OK arm={args.arm} saved={v2_dir.name} sha={v2_sha[:12]}", flush=True)


def _spawn_fresh_restart_check(
    *,
    arm_kind: str,
    ckpt_before_dir: Path,
    ckpt_before_sha: str,
    uninterrupted_after_dir: Path,
    uninterrupted_after_sha: str,
    shard_dir: Path,
    scratch_root: Path,
    compare_label: str,
    scalar_after_dir: Path | None = None,
    scalar_after_sha: str | None = None,
) -> dict[str, Any]:
    from compare_tpu_v2 import compare as compare_v2

    out_ckpt_root = scratch_root / f"fresh_restart_ckpt_{compare_label}"
    out_receipt = scratch_root / f"fresh_restart_receipt_{compare_label}.json"
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--mode",
        "restart-worker",
        "--arm",
        arm_kind,
        "--resume-dir",
        str(ckpt_before_dir),
        "--resume-sha",
        ckpt_before_sha,
        "--shard-dir",
        str(shard_dir),
        "--groups",
        "1",
        "--out-ckpt-root",
        str(out_ckpt_root),
        "--out-receipt",
        str(out_receipt),
        "--max-wall-seconds",
        "420",
    ]
    print(f"[restart] Spawning fresh process for {compare_label} ({arm_kind})...", flush=True)
    subprocess.check_call(cmd)
    worker_rec = json.loads(out_receipt.read_text(encoding="utf-8"))
    fresh_dir = Path(worker_rec["saved_dir"])
    fresh_sha = worker_rec["saved_sha"]

    cmp_vs_uninterrupted = compare_v2(uninterrupted_after_dir, uninterrupted_after_sha, fresh_dir, fresh_sha)
    out: dict[str, Any] = {
        "worker_receipt": worker_rec,
        "compare_fresh_vs_uninterrupted": cmp_vs_uninterrupted,
    }
    if scalar_after_dir is not None and scalar_after_sha is not None:
        out["compare_fresh_vs_scalar"] = compare_v2(scalar_after_dir, scalar_after_sha, fresh_dir, fresh_sha)
    shutil.rmtree(out_ckpt_root, ignore_errors=True)
    return out


def _run_arm_groups(
    *,
    arm_kind: str,
    assets: dict[str, Path],
    backend: Any,
    guard: FailClosedHBMGuard,
    scalar_fn: Any,
    bucket_fn: Any,
    groups: int,
    eval_dev: bool = True,
    save_after_groups: tuple[int, ...] = (),
    ckpt_save_root: Path | None = None,
    steady_end: int | None = None,
) -> dict[str, Any]:
    from continuation_checkpoint import load_v2_checkpoint
    from real_data_continuation import (
        evaluate_native_dev_index,
        load_verified_replay,
        open_stage_stream,
        run_native_stage_group,
    )
    from restart import Aleph
    from tpu_backend import prepare_tpu_working_model

    shard_dir = assets["shard_dir"]
    dev_base = assets["dev_base"]
    cfg = json.loads(assets["recipe_path"].read_text(encoding="utf-8"))
    replay = load_verified_replay(shard_dir / "REPLAY.json", PIN_REPLAY_SHA, PIN_INDEX_SHA)

    guard.reset_peaks()
    guard.check()
    backend.seed(137)

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    masters = [(n, w.detach()) for n, w in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = _build_arm_optimizer(
        arm_kind, masters, net.named_parameters(), backend, scalar_fn=scalar_fn, bucket_fn=bucket_fn
    )
    fwd = _build_arm_loss_fn(arm_kind, net)

    restored = load_v2_checkpoint(
        assets["start_ckpt"],
        opt,
        expected_manifest_sha256=PIN_PARENT_MANIFEST_SHA,
        expected_identity=_core_identity(),
        expected_parent_sha256=PARENT_V1_SHA,
        restore_rng_fn=backend.set_rng,
    )
    if hasattr(opt, "sync_host_moments_to_device"):
        opt.sync_host_moments_to_device()

    parent_lineage = restored["manifest"]["parent_checkpoint"]
    mig_policy = restored["manifest"]["migration_policy"]
    cur_cursor = restored["state"]["cursor"]
    all_records = list(restored["state"]["records"])
    new_recs: list[dict[str, Any]] = []
    saved_ckpts: dict[int, tuple[str, str]] = {}

    with ExitStack() as stack:
        stream, _mode = open_stage_stream(
            stage_base=shard_dir,
            index_path=shard_dir / "index.json",
            expected_index_sha256=PIN_INDEX_SHA,
            stack=stack,
            parent_cursor=cur_cursor,
            parent_absolute_positions=opt.absolute_positions,
            allow_stage_transition=True,
        )
        for g_i in range(groups):
            guard.check()
            g = run_native_stage_group(
                opt=opt,
                fwd=fwd,
                stream=stream,
                expected_step_meta=replay["steps"][g_i],
                cfg=cfg,
                device=backend.device,
                guard=guard.check,
            )
            all_records.append(g)
            new_recs.append(g)
            print(
                f"  [{arm_kind} g{g_i+1}/{groups}] loss={g['loss']:.4f} "
                f"grp={g['group_seconds']:.2f}s fb={g['forward_backward_seconds']:.2f}s "
                f"opt={g['optimizer_seconds']:.2f}s d2h={g.get('grad_copy_seconds', 0):.2f}s "
                f"ns={g.get('ns_roundtrip_seconds', 0):.2f}s h2d={g.get('weight_sync_seconds', 0):.2f}s "
                f"pos/s={g['pos_per_s']:.1f}",
                flush=True,
            )
            if (g_i + 1) in save_after_groups and ckpt_save_root is not None:
                croot = ckpt_save_root / f"{arm_kind}_g{g_i+1}"
                if croot.exists():
                    shutil.rmtree(croot)
                v2_dir, v2_sha = _save_opt_v2(
                    croot,
                    opt,
                    parent_lineage=parent_lineage,
                    mig_policy=mig_policy,
                    cursor=stream.cursor(),
                    records=all_records,
                    rng_state=backend.get_rng(),
                )
                saved_ckpts[g_i + 1] = (str(v2_dir), v2_sha)
        end_cursor = stream.cursor()

    dev_out: dict[str, Any] | None = None
    if eval_dev:
        dev_res = evaluate_native_dev_index(
            fwd=fwd,
            dev_base=dev_base,
            dev_index_path=dev_base / "dev_index.json",
            expected_dev_index_sha256=PIN_DEV_INDEX_SHA,
            device=backend.device,
            positions_per_lane=32768,
            guard=guard.check,
        )
        dev_out = {
            "overall_nll": round(float(dev_res["overall_nll"]), 6),
            "per_lane": {k: round(float(v["nll"]), 6) for k, v in dev_res["per_lane"].items()},
        }

    # Steady-state excludes group 0 (fwd+bwd compile) and any optional trailing save-only group
    end_idx = steady_end if steady_end is not None else len(new_recs)
    steady = new_recs[1:end_idx] if end_idx > 1 else new_recs
    def _mean(key: str) -> float:
        return sum(float(r.get(key, 0.0)) for r in steady) / len(steady)

    mean_wall = _mean("group_seconds")
    mean_fb = _mean("forward_backward_seconds")
    mean_opt = _mean("optimizer_seconds")
    mean_d2h = _mean("grad_copy_seconds")
    mean_ns = _mean("ns_roundtrip_seconds")
    mean_h2d = _mean("weight_sync_seconds")
    mean_norm = _mean("norm_seconds")
    steady_pos_s = GROUP_POSITIONS / mean_wall
    cu_per_shard = (mean_wall * FULL_SHARD_GROUPS / 3600.0) * TPU_BILL_RATE_CU_HR

    res: dict[str, Any] = {
        "arm": arm_kind,
        "groups_run": groups,
        "groups": new_recs,
        "steady_mean_wall_s": round(mean_wall, 3),
        "steady_mean_fwdbwd_s": round(mean_fb, 3),
        "steady_mean_opt_s": round(mean_opt, 3),
        "steady_mean_d2h_s": round(mean_d2h, 3),
        "steady_mean_d2h_pack_s": round(_mean("grad_d2h_pack_seconds"), 3),
        "steady_mean_d2h_xfer_s": round(_mean("grad_d2h_xfer_seconds"), 3),
        "steady_mean_d2h_unpack_s": round(_mean("grad_d2h_unpack_seconds"), 3),
        "steady_mean_ns_s": round(mean_ns, 3),
        "steady_mean_h2d_s": round(mean_h2d, 3),
        "steady_mean_h2d_pack_s": round(_mean("weight_h2d_pack_seconds"), 3),
        "steady_mean_h2d_xfer_s": round(_mean("weight_h2d_xfer_seconds"), 3),
        "steady_mean_h2d_unpack_s": round(_mean("weight_h2d_unpack_seconds"), 3),
        "steady_mean_norm_s": round(mean_norm, 3),
        "steady_mean_host_arith_s": round(mean_opt - mean_d2h - mean_norm - mean_ns - mean_h2d, 3),
        "steady_pos_per_s": round(steady_pos_s, 1),
        "steady_pos_per_cu": round(steady_pos_s * 3600.0 / TPU_BILL_RATE_CU_HR, 0),
        "projected_cu_per_shard": round(cu_per_shard, 2),
        "dev_panel_gold": dev_out,
        "clocks": opt.clocks(),
        "cursor_sha256": end_cursor["sha256"],
        "hbm": guard.summary(),
        "saved_ckpts": saved_ckpts,
    }
    if hasattr(opt, "transfer_plan_summary"):
        res["transfer_plan"] = opt.transfer_plan_summary
    if hasattr(opt, "kv_resident_mib"):
        res["kv_resident_mib"] = opt.kv_resident_mib
    del net, masters, opt, fwd
    gc.collect()
    backend.sync()
    return res


def run_injected_nonfinite_tpu_check(backend: Any, scalar_fn: Any, bucket_fn: Any) -> dict[str, Any]:
    from restart import Aleph
    from tpu_backend import prepare_tpu_working_model

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    masters = [(n, w.detach()) for n, w in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = CanonicalWideBucketTPUOptimizer(
        masters, net.named_parameters(), backend, direction=scalar_fn, bucket_fn=bucket_fn
    )
    before = opt.clocks()
    opt.grad_acc["blocks.0.q.weight"].fill_(float("nan"))
    opt.accumulated = 1
    raised = False
    try:
        opt.update(2.5e-4, positions_delta=GROUP_POSITIONS, valid_labels=261900)
    except FloatingPointError:
        raised = True
    ok = raised and opt.failed and opt.clocks() == before
    del net, masters, opt
    gc.collect()
    return {"pass": ok, "raised_floating_point_error": raised}


def run_orchestrator(args: argparse.Namespace) -> None:
    from compare_tpu_v2 import compare as compare_v2
    from muon_variants import prime_default
    from prime_buckets import prime_bucket
    from tpu_backend import TorchTPUBackend

    torch.set_num_threads(min(24, os.cpu_count() or 1))
    torch._dynamo.config.suppress_errors = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    token = Path(args.hf_token_path).read_text(encoding="utf-8").strip()

    backend = TorchTPUBackend()
    guard = FailClosedHBMGuard(backend, hbm_frac=0.85, max_wall_s=args.max_wall_seconds)
    guard.check()

    print(f"[muon04] TPU identity: {backend.identity}", flush=True)
    assets = stage_pinned_assets(work_dir, token)
    print("[muon04] All independent HF revision + SHA-256 pins verified.", flush=True)

    scalar_fn = torch.compile(prime_default, backend="tpu", fullgraph=True, dynamic=False)
    bucket_fn = torch.compile(prime_bucket, backend="tpu", fullgraph=True, dynamic=False)

    report: dict[str, Any] = {
        "utc_start": utc_now(),
        "torch_version": str(torch.__version__),
        "hardware": str(backend.identity["hardware"]),
        "memory_limit_bytes": int(backend.identity["memory_limit"]),
        "bill_rate_cu_hr": TPU_BILL_RATE_CU_HR,
        "pins": {
            "ckpt_repo": CKPT_REPO,
            "ckpt_rev": CKPT_REV,
            "parent_ckpt_rel": PARENT_CKPT_REL,
            "parent_manifest_sha256": PIN_PARENT_MANIFEST_SHA,
            "data_repo": DATA_REPO,
            "data_rev": DATA_REV,
            "shard": PIN_SHARD,
            "index_sha256": PIN_INDEX_SHA,
            "replay_sha256": PIN_REPLAY_SHA,
            "dev_repo": DEV_REPO,
            "dev_rev": DEV_REV,
            "dev_index_sha256": PIN_DEV_INDEX_SHA,
            "recipe_sha256": RECIPE_SHA,
            "parent_v1_sha256": PARENT_V1_SHA,
        },
        "phases": {},
    }
    out_path = Path(args.out_json)

    def _flush() -> None:
        report["utc_updated"] = utc_now()
        report["elapsed_seconds"] = round(guard.elapsed_s(), 2)
        report["estimated_cu_spent"] = round(guard.elapsed_s() / 3600.0 * TPU_BILL_RATE_CU_HR, 3)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    # =========================================================================
    # PHASE 1: Production Qualification of CanonicalWideBucketTPUOptimizer
    #          (Fresh-process checkpoint restore + full FP32 compare_tpu_v2)
    # =========================================================================
    if not args.skip_phase1:
        print("\n=== PHASE 1: Production Fresh-Process Restart Qualification (Canonical-Wide Bucket) ===", flush=True)
        p1_ckpts = work_dir / "phase1_ckpts"
        p1_ckpts.mkdir(parents=True, exist_ok=True)
        scalar_p1 = _run_arm_groups(
            arm_kind="scalar_control",
            assets=assets,
            backend=backend,
            guard=guard,
            scalar_fn=scalar_fn,
            bucket_fn=bucket_fn,
            groups=3,
            eval_dev=False,
            save_after_groups=(2, 3),
            ckpt_save_root=p1_ckpts,
        )
        bucket_p1 = _run_arm_groups(
            arm_kind="canonical_bucket",
            assets=assets,
            backend=backend,
            guard=guard,
            scalar_fn=scalar_fn,
            bucket_fn=bucket_fn,
            groups=3,
            eval_dev=False,
            save_after_groups=(2, 3),
            ckpt_save_root=p1_ckpts,
        )
        s_g2_dir, s_g2_sha = scalar_p1["saved_ckpts"][2]
        s_g3_dir, s_g3_sha = scalar_p1["saved_ckpts"][3]
        b_g2_dir, b_g2_sha = bucket_p1["saved_ckpts"][2]
        b_g3_dir, b_g3_sha = bucket_p1["saved_ckpts"][3]

        cmp_g2 = compare_v2(Path(s_g2_dir), s_g2_sha, Path(b_g2_dir), b_g2_sha)
        fresh_restart = _spawn_fresh_restart_check(
            arm_kind="canonical_bucket",
            ckpt_before_dir=Path(b_g2_dir),
            ckpt_before_sha=b_g2_sha,
            uninterrupted_after_dir=Path(b_g3_dir),
            uninterrupted_after_sha=b_g3_sha,
            shard_dir=assets["shard_dir"],
            scratch_root=work_dir,
            compare_label="canonical_bucket_g3",
            scalar_after_dir=Path(s_g3_dir),
            scalar_after_sha=s_g3_sha,
        )
        nonfinite_chk = run_injected_nonfinite_tpu_check(backend, scalar_fn, bucket_fn)

        shutil.rmtree(p1_ckpts, ignore_errors=True)
        report["phases"]["phase1_canonical_bucket_prod_qual"] = {
            "scalar_3group_summary": {
                k: scalar_p1[k] for k in ("steady_mean_wall_s", "steady_pos_per_s", "hbm", "clocks", "cursor_sha256")
            },
            "bucket_3group_summary": {
                k: bucket_p1[k] for k in ("steady_mean_wall_s", "steady_pos_per_s", "hbm", "clocks", "cursor_sha256")
            },
            "compare_bucket_g2_vs_scalar_g2": cmp_g2,
            "fresh_process_restart_g3": fresh_restart,
            "injected_nonfinite_tpu_check": nonfinite_chk,
        }
        _flush()
        fresh_rel = fresh_restart["compare_fresh_vs_uninterrupted"]["max_per_tensor_relative_l2_difference"]
        print(
            "[phase1] COMPLETE: "
            f"g2_max_rel={cmp_g2['max_per_tensor_relative_l2_difference']} | "
            f"fresh_g3_max_rel={fresh_rel} | "
            f"nonfinite_pass={nonfinite_chk['pass']}",
            flush=True,
        )

    # =========================================================================
    # PHASE 2: Bounded Transfer Coalescing Benchmark (16, 32, 64 MiB vs Control)
    # =========================================================================
    print(
        "\n=== PHASE 2: Bounded Transfer Coalescing Sweep (16/32/64 MiB vs Canonical Bucket) ===",
        flush=True,
    )
    p2_arms: dict[str, Any] = {}
    for arm_kind in ("canonical_bucket", "coalesced_16mib", "coalesced_32mib", "coalesced_64mib"):
        try:
            print(f"\n[phase2] Running arm={arm_kind} ({args.bench_groups} groups)...", flush=True)
            p2_arms[arm_kind] = _run_arm_groups(
                arm_kind=arm_kind,
                assets=assets,
                backend=backend,
                guard=guard,
                scalar_fn=scalar_fn,
                bucket_fn=bucket_fn,
                groups=args.bench_groups,
                eval_dev=True,
            )
        except Exception as exc:
            p2_arms[arm_kind] = {"arm": arm_kind, "error": f"{type(exc).__name__}: {exc}", "hbm": guard.summary()}
            print(f"[phase2] Arm {arm_kind} FAILED: {type(exc).__name__}: {exc}", flush=True)
        report["phases"]["phase2_transfer_coalescing"] = {"arms": p2_arms}
        _flush()

    ctrl = p2_arms.get("canonical_bucket", {})
    ctrl_pos = float(ctrl.get("steady_pos_per_s", 0.0))
    ctrl_dev = float((ctrl.get("dev_panel_gold") or {}).get("overall_nll", float("nan")))
    ctrl_losses = [g["loss"] for g in ctrl.get("groups", [])]

    p2_summary: dict[str, Any] = {}
    best_coalesced_arm = None
    best_coalesced_pos = ctrl_pos
    for arm_kind in ("coalesced_16mib", "coalesced_32mib", "coalesced_64mib"):
        r = p2_arms.get(arm_kind, {})
        if "error" in r or not ctrl_pos:
            p2_summary[arm_kind] = {"status": "FAILED", "error": r.get("error")}
            continue
        pos = float(r["steady_pos_per_s"])
        gain_pct = 100.0 * (pos - ctrl_pos) / ctrl_pos
        losses = [g["loss"] for g in r.get("groups", [])]
        max_loss_diff = max(abs(a - b) for a, b in zip(ctrl_losses, losses, strict=True))
        dev_nll = float((r.get("dev_panel_gold") or {}).get("overall_nll", float("nan")))
        dev_delta = dev_nll - ctrl_dev
        p2_summary[arm_kind] = {
            "steady_pos_per_s": pos,
            "gain_pct_vs_canonical_bucket": round(gain_pct, 2),
            "projected_cu_per_shard": r["projected_cu_per_shard"],
            "d2h_saved_s": round(ctrl["steady_mean_d2h_s"] - r["steady_mean_d2h_s"], 3),
            "h2d_saved_s": round(ctrl["steady_mean_h2d_s"] - r["steady_mean_h2d_s"], 3),
            "opt_saved_s": round(ctrl["steady_mean_opt_s"] - r["steady_mean_opt_s"], 3),
            "max_group_loss_abs_diff": round(max_loss_diff, 6),
            "dev_nll_delta": round(dev_delta, 6),
            "true_allocator_peak_gib": r["hbm"]["true_allocator_peak_gib"],
            "meets_5pct_gate": gain_pct >= 5.0 and abs(dev_delta) <= 0.005,
        }
        if pos > best_coalesced_pos:
            best_coalesced_pos = pos
            best_coalesced_arm = arm_kind

    report["phases"]["phase2_transfer_coalescing"]["comparison"] = p2_summary
    _flush()

    # =========================================================================
    # PHASE 3: Experimental Partial FP32 Momentum Residency for K/V (+112 MiB)
    # =========================================================================
    best_buf_mib = int(best_coalesced_arm.split("_")[1].replace("mib", "")) if best_coalesced_arm else 32
    kv_arm_name = f"kv_resident_{best_buf_mib}mib"
    print(f"\n=== PHASE 3: Experimental Partial FP32 K/V Residency ({kv_arm_name}) ===", flush=True)
    try:
        kv_res = _run_arm_groups(
            arm_kind=kv_arm_name,
            assets=assets,
            backend=backend,
            guard=guard,
            scalar_fn=scalar_fn,
            bucket_fn=bucket_fn,
            groups=args.bench_groups,
            eval_dev=True,
        )
        pos = float(kv_res["steady_pos_per_s"])
        gain_pct = 100.0 * (pos - ctrl_pos) / ctrl_pos if ctrl_pos else 0.0
        losses = [g["loss"] for g in kv_res.get("groups", [])]
        max_loss_diff = max(abs(a - b) for a, b in zip(ctrl_losses, losses, strict=True))
        dev_delta = float(kv_res["dev_panel_gold"]["overall_nll"]) - ctrl_dev
        report["phases"]["phase3_kv_partial_fp32_residency"] = {
            "arm_result": kv_res,
            "comparison": {
                "steady_pos_per_s": pos,
                "gain_pct_vs_canonical_bucket": round(gain_pct, 2),
                "projected_cu_per_shard": kv_res["projected_cu_per_shard"],
                "max_group_loss_abs_diff": round(max_loss_diff, 6),
                "dev_nll_delta": round(dev_delta, 6),
                "true_allocator_peak_gib": kv_res["hbm"]["true_allocator_peak_gib"],
                "meets_5pct_gate": gain_pct >= 5.0 and abs(dev_delta) <= 0.005,
            },
        }
    except Exception as exc:
        report["phases"]["phase3_kv_partial_fp32_residency"] = {
            "arm": kv_arm_name,
            "error": f"{type(exc).__name__}: {exc}",
            "hbm": guard.summary(),
        }
        print(f"[phase3] {kv_arm_name} FAILED: {type(exc).__name__}: {exc}", flush=True)
    _flush()

    # =========================================================================
    # PHASE 4: Fresh-Process Restart Verification of Winning Promotion Candidate
    # =========================================================================
    candidates: list[tuple[str, float]] = []
    for k, v in p2_summary.items():
        if v.get("meets_5pct_gate"):
            candidates.append((k, float(v["steady_pos_per_s"])))
    p3_cmp = report["phases"]["phase3_kv_partial_fp32_residency"].get("comparison", {})
    if p3_cmp.get("meets_5pct_gate"):
        candidates.append((kv_arm_name, float(p3_cmp["steady_pos_per_s"])))

    if candidates:
        candidates.sort(key=lambda t: t[1], reverse=True)
        winner_arm = candidates[0][0]
        print(f"\n=== PHASE 4 (Save): Saving g2/g3 checkpoints for Winner ({winner_arm}) ===", flush=True)
        p4_ckpts = work_dir / "phase4_ckpts"
        if p4_ckpts.exists():
            shutil.rmtree(p4_ckpts)
        p4_ckpts.mkdir(parents=True, exist_ok=True)
        win_run = _run_arm_groups(
            arm_kind=winner_arm,
            assets=assets,
            backend=backend,
            guard=guard,
            scalar_fn=scalar_fn,
            bucket_fn=bucket_fn,
            groups=3,
            eval_dev=False,
            save_after_groups=(2, 3),
            ckpt_save_root=p4_ckpts,
        )
        w_g2_dir, w_g2_sha = win_run["saved_ckpts"][2]
        w_g3_dir, w_g3_sha = win_run["saved_ckpts"][3]
        report["phases"]["phase4_winner_saved"] = {
            "winner_arm": winner_arm,
            "g2_dir": w_g2_dir,
            "g2_sha": w_g2_sha,
            "g3_dir": w_g3_dir,
            "g3_sha": w_g3_sha,
            "ready_for_fresh_process_restart": True,
        }
    else:
        report["phases"]["phase4_winner_saved"] = {
            "skipped": True,
            "reason": "no_new_arm_cleared_5pct_gate_over_canonical_bucket_control",
        }

    report["utc_end"] = utc_now()
    _flush()
    print(
        f"\n[muon04] ALL PHASES COMPLETE elapsed={report['elapsed_seconds']}s "
        f"est_cu={report['estimated_cu_spent']}",
        flush=True,
    )


def _find_single_v2_dir(ckpt_root: Path) -> tuple[Path, str]:
    dirs = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    if len(dirs) != 1:
        raise RuntimeError(f"Expected 1 v2 checkpoint dir under {ckpt_root}, found {len(dirs)}")
    d = dirs[0]
    return d, sha256_file(d / "manifest.json")


def run_phase1_compare_cpu(args: argparse.Namespace) -> None:
    """Pure CPU mode (zero TPU open): run full 128-tensor FP32 compare_tpu_v2 on Phase 1 checkpoints."""
    from compare_tpu_v2 import compare as compare_v2

    p1_ckpts = Path(args.work_dir) / "phase1_ckpts"
    s_g2_dir, s_g2_sha = _find_single_v2_dir(p1_ckpts / "scalar_control_g2")
    s_g3_dir, s_g3_sha = _find_single_v2_dir(p1_ckpts / "scalar_control_g3")
    b_g2_dir, b_g2_sha = _find_single_v2_dir(p1_ckpts / "canonical_bucket_g2")
    b_g3_dir, b_g3_sha = _find_single_v2_dir(p1_ckpts / "canonical_bucket_g3")
    f_g3_dir, f_g3_sha = _find_single_v2_dir(Path(args.work_dir) / "fresh_restart_canonical_bucket_g3")

    print("[phase1-cmp] Running streaming FP32 compare_tpu_v2 (bucket_g2 vs scalar_g2)...", flush=True)
    cmp_g2 = compare_v2(s_g2_dir, s_g2_sha, b_g2_dir, b_g2_sha)
    print("[phase1-cmp] Running streaming FP32 compare_tpu_v2 (fresh_g3 vs uninterrupted bucket_g3)...", flush=True)
    cmp_fresh_vs_b = compare_v2(b_g3_dir, b_g3_sha, f_g3_dir, f_g3_sha)
    print("[phase1-cmp] Running streaming FP32 compare_tpu_v2 (fresh_g3 vs scalar_g3)...", flush=True)
    cmp_fresh_vs_s = compare_v2(s_g3_dir, s_g3_sha, f_g3_dir, f_g3_sha)

    out = {
        "utc": utc_now(),
        "scalar_g2_sha": s_g2_sha,
        "bucket_g2_sha": b_g2_sha,
        "scalar_g3_sha": s_g3_sha,
        "bucket_g3_sha": b_g3_sha,
        "fresh_restart_g3_sha": f_g3_sha,
        "compare_bucket_g2_vs_scalar_g2": cmp_g2,
        "compare_fresh_g3_vs_bucket_g3": cmp_fresh_vs_b,
        "compare_fresh_g3_vs_scalar_g3": cmp_fresh_vs_s,
    }
    Path(args.out_receipt).write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(
        "[phase1-cmp] DONE: "
        f"g2_max={cmp_g2['max_per_tensor_relative_l2_difference']} | "
        f"fresh_vs_bucket_max={cmp_fresh_vs_b['max_per_tensor_relative_l2_difference']} | "
        f"fresh_vs_scalar_max={cmp_fresh_vs_s['max_per_tensor_relative_l2_difference']}",
        flush=True,
    )


def run_slab_bench(args: argparse.Namespace) -> None:
    """Counterbalanced native TPU benchmark of TransientSlabBucketTPUOptimizer vs CanonicalWideBucket control."""
    from muon_variants import prime_default
    from prime_buckets import prime_bucket
    from tpu_backend import TorchTPUBackend

    torch.set_num_threads(min(24, os.cpu_count() or 1))
    torch._dynamo.config.suppress_errors = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    token = Path(args.hf_token_path).read_text(encoding="utf-8").strip()

    backend = TorchTPUBackend()
    guard = FailClosedHBMGuard(backend, hbm_frac=0.85, max_wall_s=args.max_wall_seconds)
    guard.check()
    assets = stage_pinned_assets(work_dir, token)
    scalar_fn = torch.compile(prime_default, backend="tpu", fullgraph=True, dynamic=False)
    bucket_fn = torch.compile(prime_bucket, backend="tpu", fullgraph=True, dynamic=False)

    slab_ckpts = work_dir / "slab_ckpts"
    if slab_ckpts.exists():
        shutil.rmtree(slab_ckpts)
    slab_ckpts.mkdir(parents=True, exist_ok=True)

    # Counterbalanced A -> B -> A' order: canonical_bucket (4g) -> transient_slab (4g) -> canonical_bucket_rep (3g)
    print("\n=== SLAB BENCH (A): canonical_bucket control (4 groups) ===", flush=True)
    ctrl_a = _run_arm_groups(
        arm_kind="canonical_bucket",
        assets=assets,
        backend=backend,
        guard=guard,
        scalar_fn=scalar_fn,
        bucket_fn=bucket_fn,
        groups=4,
        eval_dev=True,
        save_after_groups=(3,),
        ckpt_save_root=slab_ckpts,
    )
    print("\n=== SLAB BENCH (B): transient_slab candidate (4 groups) ===", flush=True)
    cand_b = _run_arm_groups(
        arm_kind="transient_slab",
        assets=assets,
        backend=backend,
        guard=guard,
        scalar_fn=scalar_fn,
        bucket_fn=bucket_fn,
        groups=4,
        eval_dev=True,
        save_after_groups=(2, 3),
        ckpt_save_root=slab_ckpts,
    )
    print("\n=== SLAB BENCH (A'): counterbalanced canonical_bucket repeat (3 groups) ===", flush=True)
    ctrl_a2 = _run_arm_groups(
        arm_kind="canonical_bucket",
        assets=assets,
        backend=backend,
        guard=guard,
        scalar_fn=scalar_fn,
        bucket_fn=bucket_fn,
        groups=3,
        eval_dev=False,
    )

    ctrl_pos_mean = 0.5 * (ctrl_a["steady_pos_per_s"] + ctrl_a2["steady_pos_per_s"])
    cand_pos = cand_b["steady_pos_per_s"]
    gain_vs_a = 100.0 * (cand_pos - ctrl_a["steady_pos_per_s"]) / ctrl_a["steady_pos_per_s"]
    gain_vs_mean = 100.0 * (cand_pos - ctrl_pos_mean) / ctrl_pos_mean
    max_loss_diff = max(
        abs(a["loss"] - b["loss"]) for a, b in zip(ctrl_a["groups"], cand_b["groups"], strict=True)
    )
    dev_delta = cand_b["dev_panel_gold"]["overall_nll"] - ctrl_a["dev_panel_gold"]["overall_nll"]

    out = {
        "utc": utc_now(),
        "elapsed_seconds": round(guard.elapsed_s(), 2),
        "estimated_cu_spent": round(guard.elapsed_s() / 3600.0 * TPU_BILL_RATE_CU_HR, 3),
        "control_canonical_bucket_A": ctrl_a,
        "candidate_transient_slab_B": cand_b,
        "control_canonical_bucket_A2": ctrl_a2,
        "comparison": {
            "control_A_pos_per_s": ctrl_a["steady_pos_per_s"],
            "control_A2_pos_per_s": ctrl_a2["steady_pos_per_s"],
            "control_counterbalanced_mean_pos_per_s": round(ctrl_pos_mean, 1),
            "transient_slab_pos_per_s": cand_pos,
            "gain_pct_vs_control_A": round(gain_vs_a, 2),
            "gain_pct_vs_counterbalanced_mean": round(gain_vs_mean, 2),
            "projected_cu_per_shard_control_A": ctrl_a["projected_cu_per_shard"],
            "projected_cu_per_shard_transient_slab": cand_b["projected_cu_per_shard"],
            "max_group_loss_abs_diff": round(max_loss_diff, 6),
            "dev_nll_delta": round(dev_delta, 6),
            "clocks_exact_match": ctrl_a["clocks"] == cand_b["clocks"],
            "cursor_exact_match": ctrl_a["cursor_sha256"] == cand_b["cursor_sha256"],
            "true_allocator_peak_gib_control": ctrl_a["hbm"]["true_allocator_peak_gib"],
            "true_allocator_peak_gib_transient_slab": cand_b["hbm"]["true_allocator_peak_gib"],
            "meets_5pct_gate": gain_vs_mean >= 5.0 and abs(dev_delta) <= 0.005,
        },
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[slab-bench] DONE: {json.dumps(out['comparison'])}", flush=True)


def run_nonfinite_mode(args: argparse.Namespace) -> None:
    """Standalone TPU process for injected NaN fail-closed qualification."""
    from muon_variants import prime_default
    from prime_buckets import prime_bucket
    from restart import Aleph
    from tpu_backend import TorchTPUBackend, prepare_tpu_working_model

    backend = TorchTPUBackend()
    scalar_fn = torch.compile(prime_default, backend="tpu", fullgraph=True, dynamic=False)
    bucket_fn = torch.compile(prime_bucket, backend="tpu", fullgraph=True, dynamic=False)
    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    masters = [(n, w.detach()) for n, w in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = _build_arm_optimizer(
        args.arm,
        masters,
        net.named_parameters(),
        backend,
        scalar_fn=scalar_fn,
        bucket_fn=bucket_fn,
    )
    before = opt.clocks()
    opt.grad_acc["blocks.0.q.weight"].fill_(float("nan"))
    opt.accumulated = 1
    raised = False
    try:
        opt.update(2.5e-4, positions_delta=GROUP_POSITIONS, valid_labels=261900)
    except FloatingPointError:
        raised = True
    res = {
        "arm": args.arm,
        "pass": bool(raised and opt.failed and opt.clocks() == before),
        "raised_floating_point_error": raised,
    }
    Path(args.out_receipt).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[nonfinite] result={res}", flush=True)


def run_phase4_compare_cpu(args: argparse.Namespace) -> None:
    """Pure CPU compare_tpu_v2 for Phase 4 winning arm fresh-process restart."""
    from compare_tpu_v2 import compare as compare_v2

    u_dir, u_sha = _find_single_v2_dir(Path(args.resume_dir))
    f_dir, f_sha = _find_single_v2_dir(Path(args.out_ckpt_root))
    cmp = compare_v2(u_dir, u_sha, f_dir, f_sha)
    Path(args.out_receipt).write_text(json.dumps(cmp, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[phase4-cmp] DONE: max_rel={cmp['max_per_tensor_relative_l2_difference']}", flush=True)


def run_single_arm_mode(args: argparse.Namespace) -> None:
    """Isolated OS-process single-arm qualification run (zero cross-arm XLA cache bleed)."""
    from muon_variants import prime_default
    from prime_buckets import prime_bucket
    from tpu_backend import TorchTPUBackend

    torch.set_num_threads(min(24, os.cpu_count() or 1))
    torch._dynamo.config.suppress_errors = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    token = Path(args.hf_token_path).read_text(encoding="utf-8").strip()

    backend = TorchTPUBackend()
    guard = FailClosedHBMGuard(backend, hbm_frac=0.85, max_wall_s=args.max_wall_seconds)
    guard.check()
    assets = stage_pinned_assets(work_dir, token)
    scalar_fn = torch.compile(prime_default, backend="tpu", fullgraph=True, dynamic=False)
    bucket_fn = torch.compile(prime_bucket, backend="tpu", fullgraph=True, dynamic=False)

    save_groups = tuple(int(x) for x in args.save_after_groups.split(",") if x.strip())
    ckpt_root = Path(args.out_ckpt_root) if args.out_ckpt_root else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)
    steady_end = args.steady_end if args.steady_end > 0 else None

    res = _run_arm_groups(
        arm_kind=args.arm,
        assets=assets,
        backend=backend,
        guard=guard,
        scalar_fn=scalar_fn,
        bucket_fn=bucket_fn,
        groups=args.groups,
        eval_dev=bool(args.eval_dev),
        save_after_groups=save_groups,
        ckpt_save_root=ckpt_root,
        steady_end=steady_end,
    )
    res["utc"] = utc_now()
    res["elapsed_seconds"] = round(guard.elapsed_s(), 2)
    Path(args.out_receipt).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[single-arm] DONE arm={args.arm} steady_pos_s={res['steady_pos_per_s']} "
        f"cu_sh={res['projected_cu_per_shard']} pk={res['hbm']['true_allocator_peak_gib']} GiB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="DG-TPU-MUON-04/05 native TorchTPU v5e qualification")
    ap.add_argument(
        "--mode",
        choices=(
            "orchestrator",
            "restart-worker",
            "phase1-compare",
            "nonfinite-check",
            "phase4-compare",
            "slab-bench",
            "single-arm",
        ),
        default="orchestrator",
    )
    ap.add_argument("--out-json", default="/content/dg_tpu_muon_04_results.json")
    ap.add_argument("--work-dir", default="/content/muon04_scratch")
    ap.add_argument("--hf-token-path", default="/content/.hf_token")
    ap.add_argument("--max-wall-seconds", type=float, default=3000.0)
    ap.add_argument("--bench-groups", type=int, default=4)
    ap.add_argument("--skip-phase1", action="store_true")
    # Restart-worker / compare / single-arm flags
    ap.add_argument("--arm", default="canonical_bucket")
    ap.add_argument("--resume-dir", default="")
    ap.add_argument("--resume-sha", default="")
    ap.add_argument("--shard-dir", default="")
    ap.add_argument("--groups", type=int, default=1)
    ap.add_argument("--out-ckpt-root", default="")
    ap.add_argument("--out-receipt", default="")
    ap.add_argument("--save-after-groups", default="")
    ap.add_argument("--eval-dev", action="store_true")
    ap.add_argument("--steady-end", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "restart-worker":
        run_restart_worker(args)
    elif args.mode == "phase1-compare":
        run_phase1_compare_cpu(args)
    elif args.mode == "nonfinite-check":
        run_nonfinite_mode(args)
    elif args.mode == "phase4-compare":
        run_phase4_compare_cpu(args)
    elif args.mode == "slab-bench":
        run_slab_bench(args)
    elif args.mode == "single-arm":
        run_single_arm_mode(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
