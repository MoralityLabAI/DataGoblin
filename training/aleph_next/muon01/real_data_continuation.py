"""DG-CUDA-04: isolated real-data Aleph 1B continuation driver (Phases A-D).

Never mutates any canonical production checkpoint, LATEST.json pointer, or production corpus
cursor. All live execution requires explicit --execute --outer-watchdog-confirmed flags and
isolated external scratch paths.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from continuation_checkpoint import (
    MIGRATION_POLICIES,
    V1_CHECKPOINT_SCHEMA,
    V2_POINTER_NAME,
    ContinuationHybridOptimizer,
    load_v2_checkpoint,
    migrate_v1_to_hybrid_optimizer,
    save_v2_checkpoint,
    sha256_bytes,
    sha256_file,
)
from optimizer_placement import ARMS, validate_native_placement

ROOT = Path(__file__).resolve().parents[3]
GIB = 2**30
FROZEN_TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def pack_digest(packs: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint of exact pack order, IDs, masks, and labels."""
    h = hashlib.sha256()
    for pack in packs:
        ids = torch.as_tensor(pack["ids"], dtype=torch.int64).contiguous().cpu().numpy().tobytes()
        labels = torch.as_tensor(pack["labels"], dtype=torch.int64).contiguous().cpu().numpy().tobytes()
        seg = torch.as_tensor(pack["seg"], dtype=torch.int64).contiguous().cpu().numpy().tobytes()
        h.update(ids)
        h.update(labels)
        h.update(seg)
    return h.hexdigest()


def verify_and_stage_v1_parent(
    source_dir: Path,
    isolated_dst: Path,
    *,
    expected_manifest_sha256: str | None = None,
    expected_tokenizer_sha256: str | None = None,
    expected_recipe_sha256: str | None = None,
) -> dict[str, Any]:
    """Phase A: read-only verification of a v1 AdamW checkpoint and verified copy to isolated scratch.

    Never writes to source_dir or any sibling LATEST.json. Re-verifies every file SHA-256 in
    isolated_dst after copy and returns a custody receipt.
    """
    source_dir = Path(source_dir).resolve()
    isolated_dst = Path(isolated_dst).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source v1 checkpoint directory not found: {source_dir}")
    if isolated_dst == source_dir or source_dir in isolated_dst.parents:
        raise ValueError("isolated scratch copy must stay outside source checkpoint directory")
    if isolated_dst.exists():
        raise FileExistsError(f"isolated destination already exists (refusing overwrite): {isolated_dst}")
    if isolated_dst.is_relative_to(ROOT) and (ROOT / ".git").exists():
        raise ValueError("isolated checkpoint copy must stay outside Git checkout")

    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("source v1 checkpoint missing manifest.json")
    manifest_raw = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_raw)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(f"source manifest sha256 mismatch: {manifest_sha} != {expected_manifest_sha256}")
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if manifest.get("schema") != V1_CHECKPOINT_SCHEMA:
        raise ValueError(f"expected v1 schema {V1_CHECKPOINT_SCHEMA!r}, got {manifest.get('schema')!r}")

    identity = manifest.get("identity", {})
    if expected_tokenizer_sha256 is not None:
        tok = identity.get("tokenizer") or identity.get("tokenizer_sha256")
        if tok != expected_tokenizer_sha256:
            raise ValueError(f"tokenizer sha256 mismatch: {tok!r} != {expected_tokenizer_sha256!r}")
    if expected_recipe_sha256 is not None and identity.get("recipe") != expected_recipe_sha256:
        raise ValueError(f"recipe sha256 mismatch: {identity.get('recipe')!r} != {expected_recipe_sha256!r}")

    # Pass 1: verify every shard and state.pt in source_dir read-only
    files_to_copy: list[tuple[str, str]] = [("manifest.json", manifest_sha)]
    for item in manifest["parameters"]:
        fname = str(item["file"])
        fpath = source_dir / fname
        if not fpath.is_file() or sha256_file(fpath) != item["sha256"]:
            raise ValueError(f"corrupt or missing source shard {fname}")
        files_to_copy.append((fname, str(item["sha256"])))
    state_meta = manifest.get("state")
    state_file = str(state_meta["file"]) if isinstance(state_meta, dict) else "state.pt"
    state_sha = str(state_meta["sha256"]) if isinstance(state_meta, dict) else str(manifest["state_sha256"])
    state_path = source_dir / state_file
    state_raw = state_path.read_bytes()
    if sha256_bytes(state_raw) != state_sha:
        raise ValueError(f"corrupt source {state_file}")
    state_obj = torch.load(io.BytesIO(state_raw), map_location="cpu", weights_only=False)
    files_to_copy.append((state_file, state_sha))

    # Copy into isolated_dst and re-verify every copied file hash
    isolated_dst.mkdir(parents=True)
    total_bytes = 0
    for fname, expected_sha in files_to_copy:
        dst_file = isolated_dst / fname
        shutil.copy2(source_dir / fname, dst_file)
        if sha256_file(dst_file) != expected_sha:
            shutil.rmtree(isolated_dst, ignore_errors=True)
            raise OSError(f"post-copy SHA-256 verification failed for {fname}")
        total_bytes += dst_file.stat().st_size

    return {
        "schema": "aleph.dg-cuda-04.parent-custody.v1",
        "source_directory": source_dir.name,
        "isolated_directory": isolated_dst.name,
        "manifest_sha256": manifest_sha,
        "v1_schema": V1_CHECKPOINT_SCHEMA,
        "step": int(manifest["step"]),
        "absolute_positions": int(manifest.get("absolute_positions", 0)),
        "identity": identity,
        "cursor": state_obj.get("cursor"),
        "shard_count": len(manifest["parameters"]),
        "total_bytes_copied": total_bytes,
    }


def evaluate_frozen_dev_panel(
    fwd: Any,
    dev_packs: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact valid-label-weighted NLL on a frozen dev panel (no grad, no cursor mutation)."""
    total_loss = 0.0
    total_labels = 0
    total_positions = 0
    with torch.no_grad():
        for pack in dev_packs:
            ids = torch.as_tensor(pack["ids"], dtype=torch.long, device=device)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            labels = torch.as_tensor(pack["labels"], dtype=torch.long, device=device)
            if labels.ndim == 1:
                labels = labels.unsqueeze(0)
            seg = torch.as_tensor(pack["seg"], dtype=torch.long, device=device)
            if seg.ndim == 1:
                seg = seg.unsqueeze(0)
            docpos = torch.as_tensor(pack["docpos"], dtype=torch.long, device=device)
            if docpos.ndim == 1:
                docpos = docpos.unsqueeze(0)
            n_labels = int((labels != -100).sum().item())
            total_positions += int(ids.numel())
            if n_labels == 0:
                continue
            loss_sum = float(fwd(ids, docpos, seg, labels).detach().cpu())
            if not math.isfinite(loss_sum):
                raise FloatingPointError("nonfinite dev panel loss")
            total_loss += loss_sum
            total_labels += n_labels
    return {
        "dev_packs": len(dev_packs),
        "dev_positions": total_positions,
        "dev_labels": total_labels,
        "dev_nll": (total_loss / total_labels) if total_labels > 0 else float("nan"),
        "dev_pack_sha256": pack_digest(dev_packs),
    }


def run_admitted_group(
    opt: ContinuationHybridOptimizer,
    fwd: Any,
    packs: list[dict[str, Any]],
    device: torch.device,
    *,
    lr: float,
    guard: Any = lambda: None,
) -> dict[str, Any]:
    """Execute one admitted group preserving exact pack order, document masks, and valid-label denominator."""
    opt.zero()
    started = time.monotonic()
    total_positions = 0
    total_labels = 0
    for pack in packs:
        lbl = torch.as_tensor(pack["labels"], dtype=torch.long)
        total_positions += int(torch.as_tensor(pack["ids"]).numel())
        total_labels += int((lbl != -100).sum().item())
    if total_labels == 0:
        metrics = opt.update(lr, positions_delta=total_positions, valid_labels=0, guard=guard)
        return {
            "loss": 0.0,
            "positions": total_positions,
            "labels": 0,
            "pack_sha256": pack_digest(packs),
            "forward_backward_seconds": 0.0,
            "group_seconds": time.monotonic() - started,
            **metrics,
        }
    total_loss = 0.0
    for pack in packs:
        guard()
        ids = torch.as_tensor(pack["ids"], dtype=torch.long, device=device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        labels = torch.as_tensor(pack["labels"], dtype=torch.long, device=device)
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
        seg = torch.as_tensor(pack["seg"], dtype=torch.long, device=device)
        if seg.ndim == 1:
            seg = seg.unsqueeze(0)
        docpos = torch.as_tensor(pack["docpos"], dtype=torch.long, device=device)
        if docpos.ndim == 1:
            docpos = docpos.unsqueeze(0)
        loss = fwd(ids, docpos, seg, labels)
        (loss / total_labels).backward()
        total_loss += float(loss.detach().cpu())
        opt.accumulate()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fb_s = time.monotonic() - started
    metrics = opt.update(lr, positions_delta=total_positions, valid_labels=total_labels, guard=guard)
    guard()
    elapsed = time.monotonic() - started
    return {
        "loss": total_loss / total_labels,
        "positions": total_positions,
        "labels": total_labels,
        "pack_sha256": pack_digest(packs),
        "forward_backward_seconds": round(fb_s, 4),
        "group_seconds": round(elapsed, 4),
        "pos_per_s": round(total_positions / max(elapsed, 1e-9), 2),
        **metrics,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    p.add_argument(
        "--phase",
        choices=("stage_parent", "smoke", "restart_save", "restart_restore", "pilot_1m"),
        required=True,
    )
    p.add_argument("--arm", choices=ARMS, default="muon")
    p.add_argument("--migration-policy", choices=MIGRATION_POLICIES, default="zero")
    p.add_argument("--muon-lr-multiplier", type=float, default=1.0)
    p.add_argument("--source-parent-dir", type=Path)
    p.add_argument("--isolated-parent-dir", type=Path, required=True)
    p.add_argument("--expected-parent-sha256", type=str)
    p.add_argument("--stage-index", type=Path)
    p.add_argument("--dev-panel", type=Path)
    p.add_argument("--scratch-ckpt-root", type=Path)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--gpu-cap-gib", type=float, default=12.5)
    p.add_argument("--host-reserve-gib", type=float, default=1.5)
    p.add_argument("--wall-seconds", type=int, default=1800)
    p.add_argument("--out", type=Path, required=True)
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if not (
        args.execute
        and args.outer_watchdog_confirmed
        and 0 < args.wall_seconds <= 3600
        and 0 < args.gpu_cap_gib <= 13.0
        and 1.0 <= args.host_reserve_gib <= 8.0
        and math.isfinite(args.muon_lr_multiplier)
        and args.muon_lr_multiplier > 0
    ):
        parser.error("explicit bounded execution and independent watchdog required")
    if args.out.exists() or (args.out.resolve().is_relative_to(ROOT) and (ROOT / ".git").exists()):
        parser.error("new external receipt path outside Git checkout required")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.phase == "stage_parent":
        if not args.source_parent_dir:
            parser.error("--source-parent-dir required for stage_parent")
        receipt = verify_and_stage_v1_parent(
            args.source_parent_dir,
            args.isolated_parent_dir,
            expected_manifest_sha256=args.expected_parent_sha256,
            expected_tokenizer_sha256=FROZEN_TOKENIZER_SHA256,
        )
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt), flush=True)
        return

    if not args.stage_index or not args.stage_index.is_file():
        parser.error("--stage-index pointing to an admitted stage index JSON is required")

    for rel in (
        "training/aleph_next/continuation10b",
        "training/aleph_rlt_placement",
        "training/aleph_next/candidate01",
    ):
        sys.path.insert(0, str(ROOT / rel))
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from restart import Aleph
    from run_cuda02 import host_available
    from runner import compute_absolute_lr
    from stream import StageMixedStream, collect_stage_group
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model

    start = time.monotonic()
    deadline = start + args.wall_seconds
    reserve = args.host_reserve_gib * GIB
    cap = int(args.gpu_cap_gib * GIB)

    def guard() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("wall cap reached")
        host = host_available()
        if min(host["available_physical"], host.get("available_commit", float("inf"))) < reserve:
            raise MemoryError("host physical/commit reserve exhausted")
        if torch.cuda.memory_reserved(0) > cap:
            raise MemoryError("CUDA allocator reserve exceeded cap")

    def emit(event: str, **fields: object) -> None:
        row = {
            "event": event,
            "wall_s": round(time.monotonic() - start, 4),
            "host_peak_rss_kib": host_peak_rss_kib(),
            **host_available(),
            **fields,
        }
        with args.out.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        print(json.dumps(row, allow_nan=False), flush=True)

    backend = LocalCUDABackend()
    torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(min(20, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")

    cfg = json.loads((ROOT / "training/aleph_next/candidate01/RECIPE.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        meta = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    placement = validate_native_placement(((n, p.shape) for n, p in meta.named_parameters()), 2048, args.arm)
    del meta

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    masters = [(n, p.detach()) for n, p in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = ContinuationHybridOptimizer(
        masters,
        list(net.named_parameters()),
        arm=args.arm,
        muon_lr_multiplier=args.muon_lr_multiplier,
    )
    fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=True)
    emit("preflight", phase=args.phase, arm=args.arm, placement=placement, hardware=backend.identity)

    stream = StageMixedStream(args.stage_index)
    if args.phase == "restart_restore":
        if not args.scratch_ckpt_root:
            parser.error("--scratch-ckpt-root required for restart_restore")
        ptr = json.loads((args.scratch_ckpt_root / V2_POINTER_NAME).read_text(encoding="utf-8"))
        restored = load_v2_checkpoint(
            args.scratch_ckpt_root / ptr["directory"],
            opt,
            expected_manifest_sha256=ptr["manifest_sha256"],
            restore_rng_fn=lambda r: (
                torch.set_rng_state(r["host"]),
                torch.cuda.set_rng_state(r["cuda"], 0) if r.get("cuda") is not None else None,
            ),
        )
        stream.restore_cursor(restored["state"]["cursor"])
        emit("restored_v2", manifest_sha256=restored["manifest_sha256"], clocks=opt.clocks())
        packs, _ = collect_stage_group(stream, target_positions=262_144)
        lr_val = compute_absolute_lr(cfg, opt.absolute_positions)
        g2 = run_admitted_group(opt, fwd, packs, backend.device, lr=lr_val, guard=guard)
        emit("group_restored", lr=lr_val, **g2, memory=backend.memory())
        emit("complete", phase=args.phase, production_checkpoint_promoted=False)
        return

    # Phases smoke, restart_save, pilot_1m: migrate from isolated read-only v1 parent
    mig = migrate_v1_to_hybrid_optimizer(
        args.isolated_parent_dir,
        opt,
        migration_policy=args.migration_policy,
        expected_manifest_sha256=args.expected_parent_sha256,
        restore_rng_fn=lambda r: torch.set_rng_state(r["host"]),
    )
    if mig.get("cursor"):
        stream.restore_cursor(mig["cursor"])
    emit("migrated_v1", parent=mig["parent_checkpoint"], policy=mig["migration_policy"], clocks=opt.clocks())

    if args.phase == "smoke":
        packs, _ = collect_stage_group(stream, target_positions=2 * 2048)
        lr_val = compute_absolute_lr(cfg, opt.absolute_positions)
        res = run_admitted_group(opt, fwd, packs, backend.device, lr=lr_val, guard=guard)
        emit("smoke_group", lr=lr_val, **res, memory=backend.memory())
    elif args.phase == "restart_save":
        if not args.scratch_ckpt_root:
            parser.error("--scratch-ckpt-root required for restart_save")
        packs1, _ = collect_stage_group(stream, target_positions=262_144)
        lr1 = compute_absolute_lr(cfg, opt.absolute_positions)
        g1 = run_admitted_group(opt, fwd, packs1, backend.device, lr=lr1, guard=guard)
        emit("group1", lr=lr1, **g1, memory=backend.memory())
        v2_dir, v2_sha = save_v2_checkpoint(
            args.scratch_ckpt_root,
            opt,
            identity=mig["identity"],
            parent_lineage=mig["parent_checkpoint"],
            migration_policy=mig["migration_policy"],
            stage_cursor=stream.snapshot_cursor(),
            records=[{"step": opt.global_step, "stop": opt.absolute_positions}],
            rng_state={"host": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(0)},
        )
        emit("saved_v2", directory=v2_dir.name, manifest_sha256=v2_sha, clocks=opt.clocks())
        packs2, _ = collect_stage_group(stream, target_positions=262_144)
        lr2 = compute_absolute_lr(cfg, opt.absolute_positions)
        g2 = run_admitted_group(opt, fwd, packs2, backend.device, lr=lr2, guard=guard)
        emit("group2_uninterrupted", lr=lr2, **g2, memory=backend.memory())
    elif args.phase == "pilot_1m":
        dev_packs = json.loads(args.dev_panel.read_text(encoding="utf-8")) if args.dev_panel else []
        if dev_packs:
            emit("dev_before", **evaluate_frozen_dev_panel(fwd, dev_packs, backend.device))
        for idx in range(args.groups):
            packs, _ = collect_stage_group(stream, target_positions=262_144)
            lr_val = compute_absolute_lr(cfg, opt.absolute_positions)
            g = run_admitted_group(opt, fwd, packs, backend.device, lr=lr_val, guard=guard)
            emit("pilot_group", group_idx=idx + 1, lr=lr_val, **g, memory=backend.memory())
        if dev_packs:
            emit("dev_after", **evaluate_frozen_dev_panel(fwd, dev_packs, backend.device))
        if args.scratch_ckpt_root:
            v2_dir, v2_sha = save_v2_checkpoint(
                args.scratch_ckpt_root,
                opt,
                identity=mig["identity"],
                parent_lineage=mig["parent_checkpoint"],
                migration_policy=mig["migration_policy"],
                stage_cursor=stream.snapshot_cursor(),
                records=[{"step": opt.global_step, "stop": opt.absolute_positions}],
                rng_state={"host": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(0)},
            )
            emit("saved_v2_final", directory=v2_dir.name, manifest_sha256=v2_sha, clocks=opt.clocks())
    emit("complete", phase=args.phase, production_checkpoint_promoted=False)


if __name__ == "__main__":
    main()
