"""DG-CUDA-04A: native-stream isolated real-data Aleph 1B continuation driver (Phases A-D).

Integrates directly with continuation10b/stream.py (StageMixedStream, collect_stage_group,
verify_lane_manifest, ExitStack), colab10m_xla.py (tensors), restart.py (rng_state, restore_rng),
and runner.py (compute_absolute_lr). Never mutates canonical checkpoints, LATEST.json, or
production cursors.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from continuation_checkpoint import (
    MIGRATION_POLICIES,
    V1_CHECKPOINT_SCHEMA,
    V2_POINTER_NAME,
    ContinuationHybridOptimizer,
    _safe_child_path,
    load_v2_checkpoint,
    migrate_v1_to_hybrid_optimizer,
    save_v2_checkpoint,
    sha256_bytes,
    sha256_file,
)
from muon_variants import VARIANTS, validate_variant
from optimizer_placement import ARMS, validate_native_placement

ROOT = Path(__file__).resolve().parents[3]
GIB = 2**30
FROZEN_TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def _ensure_native_paths() -> None:
    for rel in (
        "training/aleph_next/continuation10b",
        "training/aleph_rlt_placement",
        "training/aleph_next/candidate01",
    ):
        p = str(ROOT / rel)
        if p not in sys.path:
            sys.path.insert(0, p)


def capture_native_rng(device: torch.device) -> dict[str, Any]:
    """Capture full Python/NumPy/Torch host RNG + optional CUDA RNG matching runner.py."""
    _ensure_native_paths()
    from restart import rng_state

    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return {"host": rng_state(), "cuda": cuda_state, "xla": None}


def restore_native_rng(payload: dict[str, Any], device: torch.device, *, fallback_seed: int) -> dict[str, Any]:
    """Restore native Python/NumPy/Torch RNG payload; explicitly log CUDA seed migration if absent."""
    _ensure_native_paths()
    from restart import restore_rng

    host = payload.get("host")
    if not isinstance(host, dict) or not {"python", "torch", "numpy"}.issubset(host.keys()):
        raise ValueError("invalid native RNG payload: expected host dict with python/torch/numpy keys")
    restore_rng(host)
    migrated_cuda = False
    if device.type == "cuda":
        if payload.get("cuda") is not None:
            torch.cuda.set_rng_state(payload["cuda"], device)
        else:
            torch.cuda.manual_seed_all(int(fallback_seed))
            migrated_cuda = True
    return {"host_restored": True, "cuda_migrated_seed": int(fallback_seed) if migrated_cuda else None}


def verify_and_stage_v1_parent(
    source_dir: Path,
    isolated_dst: Path,
    *,
    expected_manifest_sha256: str,
    expected_tokenizer_sha256: str,
    expected_recipe_sha256: str,
) -> dict[str, Any]:
    """Phase A: read-only SHA-256 verification of a v1 AdamW checkpoint and isolated scratch copy."""
    source_dir = Path(source_dir).resolve()
    isolated_dst = Path(isolated_dst).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source v1 checkpoint directory not found: {source_dir}")
    if isolated_dst == source_dir or source_dir in isolated_dst.parents or isolated_dst in source_dir.parents:
        raise ValueError("isolated scratch copy must not alias or overlap source checkpoint directory")
    if isolated_dst.exists():
        raise FileExistsError(f"isolated destination already exists (refusing overwrite): {isolated_dst}")
    if isolated_dst.is_relative_to(ROOT) and (ROOT / ".git").exists():
        raise ValueError("isolated checkpoint copy must stay outside Git checkout")

    manifest_path = _safe_child_path(source_dir, "manifest.json")
    manifest_raw = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_raw)
    if manifest_sha != expected_manifest_sha256:
        raise ValueError(f"source manifest sha256 mismatch: {manifest_sha} != {expected_manifest_sha256}")
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if manifest.get("schema") != V1_CHECKPOINT_SCHEMA:
        raise ValueError(f"expected v1 schema {V1_CHECKPOINT_SCHEMA!r}, got {manifest.get('schema')!r}")

    identity = manifest.get("identity", {})
    tok = identity.get("tokenizer") or identity.get("tokenizer_sha256")
    if tok != expected_tokenizer_sha256:
        raise ValueError(f"tokenizer sha256 mismatch: {tok!r} != {expected_tokenizer_sha256!r}")
    if identity.get("recipe") != expected_recipe_sha256:
        raise ValueError(f"recipe sha256 mismatch: {identity.get('recipe')!r} != {expected_recipe_sha256!r}")

    seen_files: set[str] = {"manifest.json"}
    files_to_copy: list[tuple[str, str]] = [("manifest.json", manifest_sha)]
    for item in manifest["parameters"]:
        fname = str(item["file"])
        if fname in seen_files:
            raise ValueError(f"duplicate shard filename in parent manifest: {fname}")
        seen_files.add(fname)
        fpath = _safe_child_path(source_dir, fname)
        if not fpath.is_file() or sha256_file(fpath) != item["sha256"]:
            raise ValueError(f"corrupt or missing source shard {fname}")
        files_to_copy.append((fname, str(item["sha256"])))

    state_meta = manifest.get("state")
    state_file = str(state_meta["file"]) if isinstance(state_meta, dict) else "state.pt"
    state_sha = str(state_meta["sha256"]) if isinstance(state_meta, dict) else str(manifest["state_sha256"])
    if state_file in seen_files:
        raise ValueError(f"reserved/duplicate state filename: {state_file}")
    seen_files.add(state_file)
    state_path = _safe_child_path(source_dir, state_file)
    state_raw = state_path.read_bytes()
    if sha256_bytes(state_raw) != state_sha:
        raise ValueError(f"corrupt source {state_file}")
    state_obj = torch.load(io.BytesIO(state_raw), map_location="cpu", weights_only=False)
    if int(state_obj.get("step", -1)) != int(manifest["step"]):
        raise ValueError("source state.pt step != manifest step")
    files_to_copy.append((state_file, state_sha))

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
        "records_count": len(state_obj.get("records", [])),
        "shard_count": len(manifest["parameters"]),
        "total_bytes_copied": total_bytes,
    }


def load_verified_replay(replay_path: Path, expected_replay_sha256: str, expected_index_sha256: str) -> dict[str, Any]:
    """Verify detached REPLAY.json SHA-256, schema, and stage index binding."""
    _ensure_native_paths()
    from stream import STAGE_REPLAY_SCHEMA

    replay_path = Path(replay_path).resolve()
    raw = replay_path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != expected_replay_sha256:
        raise ValueError(f"replay sha256 mismatch: {actual_sha} != {expected_replay_sha256}")
    replay = json.loads(raw.decode("utf-8"))
    if replay.get("schema") != STAGE_REPLAY_SCHEMA:
        raise ValueError(f"unexpected replay schema: {replay.get('schema')!r}")
    if replay.get("index_sha256") != expected_index_sha256:
        raise ValueError(f"replay index_sha256 {replay.get('index_sha256')} != expected {expected_index_sha256}")
    return replay


def open_stage_stream(
    *,
    stage_base: Path,
    index_path: Path,
    expected_index_sha256: str,
    stack: ExitStack,
    parent_cursor: dict[str, Any] | None,
    parent_absolute_positions: int,
    allow_stage_transition: bool,
    verify_all_members: bool = True,
) -> tuple[Any, str]:
    """Open native StageMixedStream handling same-stage resume vs verified stage transition."""
    _ensure_native_paths()
    from stream import StageMixedStream

    cursor_idx = None
    if isinstance(parent_cursor, dict) and isinstance(parent_cursor.get("payload"), dict):
        cursor_idx = parent_cursor["payload"].get("index_sha256")

    if cursor_idx == expected_index_sha256:
        stream = StageMixedStream(
            stage_base,
            index_path,
            expected_index_sha256,
            stack,
            cursor=parent_cursor,
            verify_all_members=verify_all_members,
        )
        if stream.absolute_positions != parent_absolute_positions:
            raise ValueError(
                f"same-stage cursor absolute_positions {stream.absolute_positions} != "
                f"checkpoint {parent_absolute_positions}"
            )
        return stream, "same_stage_resume"

    if not allow_stage_transition:
        raise ValueError(
            f"stale or mismatched cursor index_sha256={cursor_idx!r} != {expected_index_sha256!r} "
            "without explicit stage transition"
        )
    stream = StageMixedStream(
        stage_base,
        index_path,
        expected_index_sha256,
        stack,
        cursor=None,
        verify_all_members=verify_all_members,
    )
    if stream.stage_start != parent_absolute_positions:
        raise ValueError(
            f"stage transition boundary mismatch: new stage_start={stream.stage_start} != "
            f"parent_absolute_positions={parent_absolute_positions}"
        )
    return stream, "stage_transition_fresh_cursor"


def run_native_stage_group(
    *,
    opt: ContinuationHybridOptimizer,
    fwd: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    stream: Any,
    expected_step_meta: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    microbatch_packs: int = 1,
    guard: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Collect and execute one verified native StageMixedStream group using canonical tensors() & end-of-group LR."""
    _ensure_native_paths()
    from colab10m_xla import tensors
    from runner import compute_absolute_lr
    from stream import collect_stage_group

    packs, total_labels, meta = collect_stage_group(
        stream,
        int(expected_step_meta["stage_stop"]),
        expected_digest=str(expected_step_meta["sha256"]),
        expected_labels=int(expected_step_meta["labels"]),
    )
    if meta != expected_step_meta:
        raise ValueError(f"native stage group metadata mismatch at group {meta.get('stage_group')}")
    # Frozen schedule: evaluate LR at end of update group (absolute_stop), never start.
    lr_val = compute_absolute_lr(cfg, int(meta["absolute_stop"]))
    opt.zero()
    started = time.monotonic()
    total_loss = 0.0
    mb = max(1, int(microbatch_packs))
    for i in range(0, len(packs), mb):
        guard()
        chunk = packs[i : i + mb]
        if len(chunk) == 1:
            ids, docpos, seg, labels = tensors(chunk[0][1], device, stream.context)
        else:
            ts = [tensors(p[1], device, stream.context) for p in chunk]
            ids = torch.cat([t[0] for t in ts], dim=0)
            docpos = torch.cat([t[1] for t in ts], dim=0)
            seg = torch.cat([t[2] for t in ts], dim=0)
            labels = torch.cat([t[3] for t in ts], dim=0)
        loss = fwd(ids, docpos, seg, labels)
        (loss / total_labels).backward()
        total_loss += float(loss.detach().cpu())
        opt.accumulate()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fb_s = time.monotonic() - started
    metrics = opt.update(
        lr_val,
        positions_delta=int(meta["positions"]),
        valid_labels=int(total_labels),
        guard=guard,
    )
    guard()
    if opt.absolute_positions != int(meta["absolute_stop"]):
        raise RuntimeError(f"absolute_positions {opt.absolute_positions} != meta absolute_stop {meta['absolute_stop']}")
    elapsed = time.monotonic() - started
    return {
        "stage_group": int(meta["stage_group"]),
        "stage_stop": int(meta["stage_stop"]),
        "stop": int(meta["absolute_stop"]),
        "positions": int(meta["positions"]),
        "labels": int(total_labels),
        "packs": int(meta["packs"]),
        "padding": int(meta["padding"]),
        "lane_positions": meta["lane_positions"],
        "lane_labels": meta["lane_labels"],
        "group_sha256": meta["sha256"],
        "lr": lr_val,
        "loss": total_loss / total_labels,
        "forward_backward_seconds": round(fb_s, 4),
        "group_seconds": round(elapsed, 4),
        "pos_per_s": round(int(meta["positions"]) / max(elapsed, 1e-9), 2),
        **metrics,
    }


def run_disposable_prefix_smoke(
    *,
    opt: ContinuationHybridOptimizer,
    fwd: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    stream: Any,
    cfg: dict[str, Any],
    device: torch.device,
    microbatches: int = 2,
    guard: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Disposable prefix smoke (never claims a canonical group or mutates production cursor)."""
    _ensure_native_paths()
    from colab10m_xla import tensors
    from runner import compute_absolute_lr

    if microbatches < 1:
        raise ValueError("microbatches must be >= 1")
    packs: list[tuple[str, dict[str, Any], int]] = []
    total_positions = 0
    total_labels = 0
    for _ in range(microbatches):
        rem = stream.stage_new_positions - stream.processed_stage_positions
        if rem <= 0:
            break
        lane, pack = stream.next_pack(min(rem, stream.context))
        k = sum(1 for v in pack["labels_at_query"] if v != -100)
        packs.append((lane, pack, k))
        total_positions += int(pack["nonpadding"])
        total_labels += k
    if total_labels <= 0:
        raise ValueError("disposable smoke prefix has zero supervised labels")
    stop_abs = stream.absolute_positions
    lr_val = compute_absolute_lr(cfg, stop_abs)
    opt.zero()
    started = time.monotonic()
    total_loss = 0.0
    for _lane, pack, _k in packs:
        guard()
        ids, docpos, seg, labels = tensors(pack, device, stream.context)
        loss = fwd(ids, docpos, seg, labels)
        (loss / total_labels).backward()
        total_loss += float(loss.detach().cpu())
        opt.accumulate()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fb_s = time.monotonic() - started
    metrics = opt.update(lr_val, positions_delta=total_positions, valid_labels=total_labels, guard=guard)
    guard()
    return {
        "disposable_smoke": True,
        "packs": len(packs),
        "positions": total_positions,
        "labels": total_labels,
        "lr": lr_val,
        "loss": total_loss / total_labels,
        "forward_backward_seconds": round(fb_s, 4),
        **metrics,
    }


def evaluate_native_dev_index(
    *,
    fwd: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    dev_base: Path,
    dev_index_path: Path,
    expected_dev_index_sha256: str,
    device: torch.device,
    positions_per_lane: int | None = None,
    guard: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Evaluate per-lane and overall valid-label-weighted NLL using native PackedStream(split='dev')."""
    _ensure_native_paths()
    from colab10m_xla import tensors
    from packing import PackedStream
    from stream import verify_lane_manifest

    dev_base = Path(dev_base).resolve()
    dev_index_path = Path(dev_index_path).resolve()
    raw = dev_index_path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != expected_dev_index_sha256:
        raise ValueError(f"dev index sha256 mismatch: {actual_sha} != {expected_dev_index_sha256}")
    idx = json.loads(raw.decode("utf-8"))
    context = int(idx.get("context", 2048))
    vocab_size = int(idx.get("vocab_size", 49152))
    tok_sha = str(idx["tokenizer_sha256"])

    seen_roots: set[str] = set()
    per_lane: dict[str, dict[str, Any]] = {}
    total_loss = 0.0
    total_labels = 0
    total_positions = 0
    with ExitStack() as stack, torch.no_grad():
        for lane in sorted(idx["lanes"].keys()):
            meta = idx["lanes"][lane]
            mpath = (dev_base / meta["manifest_path"]).resolve()
            if not mpath.is_relative_to(dev_base):
                raise ValueError(f"dev lane manifest escapes dev_base: {meta['manifest_path']}")
            checked = verify_lane_manifest(
                mpath,
                meta["manifest_sha256"],
                split="dev",
                expected_tokenizer_sha256=tok_sha,
                context=context,
                vocab_size=vocab_size,
            )
            overlap = seen_roots & checked["roots"]
            if overlap:
                raise ValueError(f"dev panel duplicate root across lanes in {lane}: {len(overlap)}")
            seen_roots |= checked["roots"]
            if "lane_quotas" in idx:
                quota = int(idx["lane_quotas"][lane])
            else:
                avail = int(meta["available_positions"])
                req = int(positions_per_lane) if positions_per_lane is not None else avail
                quota = min(avail, req)
            pstream = stack.enter_context(PackedStream(mpath, meta["manifest_sha256"], "dev", None))
            l_loss = 0.0
            l_labels = 0
            l_pos = 0
            l_packs = 0
            while l_pos < quota:
                guard()
                cap = min(context, quota - l_pos)
                pack = pstream.next_pack(l_pos + cap)
                if pack is None:
                    raise RuntimeError(f"dev lane {lane!r} exhausted at {l_pos}/{quota}")
                np_cnt = int(pack["nonpadding"])
                if np_cnt != cap:
                    raise RuntimeError(f"dev lane {lane!r} short pack: {np_cnt} != {cap}")
                k = sum(1 for v in pack["labels_at_query"] if v != -100)
                ids, docpos, seg, labels = tensors(pack, device, context)
                if k > 0:
                    lsum = float(fwd(ids, docpos, seg, labels).detach().cpu())
                    if not math.isfinite(lsum):
                        raise FloatingPointError(f"nonfinite dev loss in lane {lane}")
                    l_loss += lsum
                    l_labels += k
                l_pos += np_cnt
                l_packs += 1
            per_lane[lane] = {
                "packs": l_packs,
                "positions": l_pos,
                "labels": l_labels,
                "nll": (l_loss / l_labels) if l_labels > 0 else float("nan"),
            }
            total_loss += l_loss
            total_labels += l_labels
            total_positions += l_pos
    return {
        "dev_index_sha256": expected_dev_index_sha256,
        "total_positions": total_positions,
        "total_labels": total_labels,
        "overall_nll": (total_loss / total_labels) if total_labels > 0 else float("nan"),
        "per_lane": per_lane,
    }


def build_v2_identity(
    *,
    recipe_sha256: str,
    tokenizer_sha256: str,
    stage_index_sha256: str,
    stage_replay_sha256: str,
    parent_manifest_sha256: str,
    arm: str,
    migration_policy: str,
) -> dict[str, Any]:
    return {
        "recipe": recipe_sha256,
        "tokenizer": tokenizer_sha256,
        "index": stage_index_sha256,
        "replay": stage_replay_sha256,
        "prior_manifest": parent_manifest_sha256,
        "arm": arm,
        "migration_policy": migration_policy,
        "driver_sha256": sha256_file(Path(__file__)),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    p.add_argument(
        "--phase",
        choices=("stage_parent", "smoke", "restart_save", "restart_restore", "pilot_1m", "overnight_segment"),
        required=True,
    )
    p.add_argument("--arm", choices=ARMS, default="muon")
    p.add_argument("--muon-variant", choices=VARIANTS, default="vanilla")
    p.add_argument("--migration-policy", choices=MIGRATION_POLICIES, default="zero")
    p.add_argument("--muon-lr-multiplier", type=float, default=1.0)
    p.add_argument("--source-parent-dir", type=Path)
    p.add_argument("--isolated-parent-dir", type=Path, required=True)
    p.add_argument("--expected-parent-sha256", type=str, required=True)
    p.add_argument("--expected-recipe-sha256", type=str, required=True)
    p.add_argument("--expected-tokenizer-sha256", type=str, default=FROZEN_TOKENIZER_SHA256)
    p.add_argument("--stage-base", type=Path)
    p.add_argument("--stage-index", type=Path)
    p.add_argument("--expected-index-sha256", type=str)
    p.add_argument("--stage-replay", type=Path)
    p.add_argument("--expected-replay-sha256", type=str)
    p.add_argument("--allow-stage-transition", action="store_true")
    p.add_argument("--dev-base", type=Path)
    p.add_argument("--dev-index", type=Path)
    p.add_argument("--expected-dev-index-sha256", type=str)
    p.add_argument("--dev-positions-per-lane", type=int, default=262144)
    p.add_argument("--scratch-ckpt-root", type=Path)
    p.add_argument("--resume-v2-dir", type=Path)
    p.add_argument("--expected-v2-manifest-sha256", type=str)
    p.add_argument("--groups", type=int, choices=range(1, 385), default=4)
    p.add_argument("--checkpoint-every", type=int, choices=range(1, 65), default=16)
    p.add_argument("--keep-generations", type=int, choices=range(2, 9), default=2)
    p.add_argument("--dev-every-groups", type=int, choices=range(1, 129), default=38)
    p.add_argument("--max-dev-regression-nats", type=float, default=0.15)
    p.add_argument("--baseline-dev-nll", type=float)
    p.add_argument("--microbatch-packs", type=int, choices=(1, 2, 4, 8, 16), default=1)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--no-remat", action="store_true")
    p.add_argument("--compile-cuda", action="store_true")
    p.add_argument("--gpu-cap-gib", type=float, default=12.5)
    p.add_argument("--host-reserve-gib", type=float, default=1.5)
    p.add_argument("--wall-seconds", type=int, default=1800)
    p.add_argument("--out", type=Path, required=True)
    return p


def _assert_external_non_aliasing(path: Path, *, forbidden: list[Path], label: str) -> Path:
    res = path.resolve()
    if res.is_relative_to(ROOT) and (ROOT / ".git").exists():
        raise ValueError(f"{label} must stay outside Git checkout: {res}")
    for other in forbidden:
        ores = other.resolve()
        if res == ores or ores in res.parents or res in ores.parents:
            raise ValueError(f"{label} must not alias or overlap {ores}")
    return res


def _state_norms(opt: ContinuationHybridOptimizer) -> dict[str, float]:
    """Summarize FP32 master weight and optimizer moment L2 norms for independent restart parity."""
    w_sq = m_muon_sq = m_adam_sq = v_adam_sq = 0.0
    for name, w in opt.named:
        w_sq += float(w.double().square().sum().item())
        m, v = opt.moments[name]
        if opt.muon[name]:
            m_muon_sq += float(m.double().square().sum().item())
        else:
            m_adam_sq += float(m.double().square().sum().item())
            if v is not None:
                v_adam_sq += float(v.double().square().sum().item())
    return {
        "master_l2": math.sqrt(w_sq),
        "muon_m_l2": math.sqrt(m_muon_sq),
        "adamw_m_l2": math.sqrt(m_adam_sq),
        "adamw_v_l2": math.sqrt(v_adam_sq),
    }


def _prune_old_v2_generations(
    ckpt_root: Path, *, keep: int, protected_dirs: set[Path] | list[Path] | Path
) -> list[str]:
    """Prune oldest v2_step_* generations beyond `keep`, never deleting any path in `protected_dirs`."""
    prot_set = (
        {protected_dirs.resolve()}
        if isinstance(protected_dirs, Path)
        else {p.resolve() for p in protected_dirs if p is not None}
    )
    dirs = sorted(
        (p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("v2_step_")),
        key=lambda p: p.stat().st_mtime,
    )
    removed: list[str] = []
    # Only prune oldest unprotected dirs while total count > keep
    unprotected = [d for d in dirs if d.resolve() not in prot_set]
    excess = len(dirs) - keep
    for cand in unprotected[: max(0, excess)]:
        if cand.is_symlink():
            cand.unlink()
        else:
            shutil.rmtree(cand, ignore_errors=False)
        removed.append(cand.name)
    return removed


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    max_wall = 36000 if args.phase == "overnight_segment" else 3600
    if not (
        args.execute
        and args.outer_watchdog_confirmed
        and 0 < args.wall_seconds <= max_wall
        and 0 < args.gpu_cap_gib <= 76.0
        and 1.0 <= args.host_reserve_gib <= 8.0
        and math.isfinite(args.muon_lr_multiplier)
        and args.muon_lr_multiplier > 0
    ):
        parser.error("explicit bounded execution and independent watchdog required")
    if args.phase == "pilot_1m" and args.groups > 4:
        parser.error("pilot_1m is bounded to --groups 1..4")
    if args.phase == "overnight_segment" and not args.scratch_ckpt_root:
        parser.error("overnight_segment requires --scratch-ckpt-root")
    if (
        args.phase == "overnight_segment"
        and args.resume_v2_dir
        and args.dev_index
        and args.baseline_dev_nll is None
    ):
        parser.error("overnight_segment with --resume-v2-dir and --dev-index requires --baseline-dev-nll")
    if args.out.exists():
        parser.error("new external receipt path required")
    forbidden = [args.isolated_parent_dir]
    if args.source_parent_dir:
        forbidden.append(args.source_parent_dir)
    _assert_external_non_aliasing(args.out, forbidden=forbidden, label="--out")
    if args.scratch_ckpt_root:
        _assert_external_non_aliasing(args.scratch_ckpt_root, forbidden=forbidden, label="--scratch-ckpt-root")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.phase == "stage_parent":
        if not args.source_parent_dir:
            parser.error("--source-parent-dir required for stage_parent")
        receipt = verify_and_stage_v1_parent(
            args.source_parent_dir,
            args.isolated_parent_dir,
            expected_manifest_sha256=args.expected_parent_sha256,
            expected_tokenizer_sha256=args.expected_tokenizer_sha256,
            expected_recipe_sha256=args.expected_recipe_sha256,
        )
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt), flush=True)
        return

    if not (
        args.stage_base
        and args.stage_index
        and args.expected_index_sha256
        and args.stage_replay
        and args.expected_replay_sha256
    ):
        parser.error(
            "--stage-base, --stage-index, --expected-index-sha256, --stage-replay, --expected-replay-sha256 required"
        )
    if args.phase == "pilot_1m" and not (args.dev_base and args.dev_index and args.expected_dev_index_sha256):
        parser.error("pilot_1m requires frozen --dev-base, --dev-index, and --expected-dev-index-sha256")

    _ensure_native_paths()
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from restart import Aleph
    from run_cuda02 import host_available
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model

    recipe_path = ROOT / "training/aleph_next/candidate01/RECIPE.json"
    if sha256_file(recipe_path) != args.expected_recipe_sha256:
        raise ValueError("local RECIPE.json sha256 != --expected-recipe-sha256")
    cfg = json.loads(recipe_path.read_text(encoding="utf-8"))
    replay = load_verified_replay(args.stage_replay, args.expected_replay_sha256, args.expected_index_sha256)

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
    if int(str(backend.identity["compute_capability"]).split(".")[0]) < 8:
        raise RuntimeError(
            f"expected sm_80+ CUDA GPU, got {backend.identity['hardware']} sm_{backend.identity['compute_capability']}"
        )
    if not torch.cuda.is_bf16_supported() or backend.identity["memory_free_at_start"] < cap + GIB:
        raise RuntimeError("BF16 or free VRAM preflight failed")
    torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(min(20, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")

    with torch.device("meta"):
        meta = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    placement = validate_native_placement(((n, p.shape) for n, p in meta.named_parameters()), 2048, args.arm)
    del meta

    host = host_available()
    if min(host["available_physical"], host.get("available_commit", float("inf"))) < (
        placement["host_payload_bytes"] + reserve + GIB / 2
    ):
        raise MemoryError("host payload + scratch + reserve preflight failed")

    validate_variant(args.arm, args.migration_policy, args.muon_variant)
    v2_identity = build_v2_identity(
        recipe_sha256=args.expected_recipe_sha256,
        tokenizer_sha256=args.expected_tokenizer_sha256,
        stage_index_sha256=args.expected_index_sha256,
        stage_replay_sha256=args.expected_replay_sha256,
        parent_manifest_sha256=args.expected_parent_sha256,
        arm=args.arm,
        migration_policy=args.migration_policy,
    )
    if args.muon_variant != "vanilla":
        v2_identity["muon_variant"] = args.muon_variant
        v2_identity["momentum_convention"] = "prime_unnormalized"

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    if args.gpu_resident:
        masters = [
            (n, p.detach().to(device=backend.device, dtype=torch.float32).clone())
            for n, p in net.named_parameters()
        ]
    else:
        masters = [(n, p.detach()) for n, p in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = ContinuationHybridOptimizer(
        masters,
        list(net.named_parameters()),
        arm=args.arm,
        muon_lr_multiplier=args.muon_lr_multiplier,
        muon_variant=args.muon_variant,
        gpu_resident=args.gpu_resident,
    )
    use_remat = not args.no_remat
    if args.compile_cuda:
        from packing import sdpa_mask
        from restart import schedule
        from torch.utils.checkpoint import checkpoint as _ckpt
        from tpu_backend import _tpu_block_op, _tpu_head_loss_op

        _blk_compiled = torch.compile(_tpu_block_op, backend="inductor")
        _head_compiled = torch.compile(_tpu_head_loss_op, backend="inductor")

        def fwd(ids: torch.Tensor, pos: torch.Tensor, seg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            h = net.embed(ids).float()
            mask = sdpa_mask(seg)
            for i in schedule(2, 1):
                blk = net.blocks[i]
                bargs = (
                    h, pos, mask, blk.n1, blk.q.weight, blk.kp.weight, blk.v.weight,
                    blk.o.weight, blk.n2, blk.gate.weight, blk.up.weight, blk.down.weight,
                    blk.h, blk.kv, blk.k,
                )
                h = (
                    _ckpt(_blk_compiled, *bargs, use_reentrant=False, preserve_rng_state=False)
                    if use_remat
                    else _blk_compiled(*bargs)
                )
            return _head_compiled(h, net.norm, net.embed.weight, y)
    else:
        fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=use_remat)
    emit(
        "preflight",
        phase=args.phase,
        arm=args.arm,
        gpu_resident=args.gpu_resident,
        microbatch_packs=args.microbatch_packs,
        remat=use_remat,
        compile_cuda=args.compile_cuda,
        placement=placement,
        identity=v2_identity,
        hardware=backend.identity,
    )

    with ExitStack() as stack:
        if args.phase == "overnight_segment":
            if args.resume_v2_dir:
                if not args.expected_v2_manifest_sha256:
                    parser.error("--resume-v2-dir requires --expected-v2-manifest-sha256")
                skip_keys = {"driver_sha256", "index", "replay"} if args.allow_stage_transition else {"driver_sha256"}
                restore_ident = {k: v for k, v in v2_identity.items() if k not in skip_keys}
                restored = load_v2_checkpoint(
                    args.resume_v2_dir,
                    opt,
                    expected_manifest_sha256=args.expected_v2_manifest_sha256,
                    expected_identity=restore_ident,
                    expected_parent_sha256=args.expected_parent_sha256,
                    restore_rng_fn=lambda r: restore_native_rng(r, backend.device, fallback_seed=opt.global_step),
                )
                records = list(restored["state"]["records"])
                parent_lineage = restored["manifest"]["parent_checkpoint"]
                mig_policy = restored["manifest"]["migration_policy"]
                stream, mode = open_stage_stream(
                    stage_base=args.stage_base,
                    index_path=args.stage_index,
                    expected_index_sha256=args.expected_index_sha256,
                    stack=stack,
                    parent_cursor=restored["state"]["cursor"],
                    parent_absolute_positions=opt.absolute_positions,
                    allow_stage_transition=args.allow_stage_transition,
                )
                emit("restored_v2", manifest_sha256=restored["manifest_sha256"], mode=mode, clocks=opt.clocks())
            else:
                mig = migrate_v1_to_hybrid_optimizer(
                    args.isolated_parent_dir,
                    opt,
                    migration_policy=args.migration_policy,
                    expected_manifest_sha256=args.expected_parent_sha256,
                    expected_identity={
                        "recipe": args.expected_recipe_sha256,
                        "tokenizer": args.expected_tokenizer_sha256,
                    },
                    restore_rng_fn=lambda r: restore_native_rng(r, backend.device, fallback_seed=opt.global_step),
                )
                records = list(mig["records"])
                parent_lineage = mig["parent_checkpoint"]
                mig_policy = mig["migration_policy"]
                stream, mode = open_stage_stream(
                    stage_base=args.stage_base,
                    index_path=args.stage_index,
                    expected_index_sha256=args.expected_index_sha256,
                    stack=stack,
                    parent_cursor=mig["cursor"],
                    parent_absolute_positions=opt.absolute_positions,
                    allow_stage_transition=args.allow_stage_transition,
                )
                emit("migrated_v1", parent=parent_lineage, policy=mig_policy, mode=mode, clocks=opt.clocks())

            has_dev = bool(args.dev_base and args.dev_index and args.expected_dev_index_sha256)
            baseline_nll = args.baseline_dev_nll
            if has_dev and not args.resume_v2_dir:
                dev0 = evaluate_native_dev_index(
                    fwd=fwd,
                    dev_base=args.dev_base,
                    dev_index_path=args.dev_index,
                    expected_dev_index_sha256=args.expected_dev_index_sha256,
                    device=backend.device,
                    positions_per_lane=args.dev_positions_per_lane,
                    guard=guard,
                )
                baseline_nll = float(dev0["overall_nll"])
                emit("dev_before", **dev0)

            args.scratch_ckpt_root.mkdir(parents=True, exist_ok=True)
            realized_positions = 0
            completed_in_seg = 0
            last_saved_group = stream.groups_completed
            last_saved_dir: Path | None = args.resume_v2_dir.resolve() if args.resume_v2_dir else None
            last_dev_passed_dir: Path | None = args.resume_v2_dir.resolve() if args.resume_v2_dir else None
            stop_reason = "segment_groups_complete"
            for _ in range(args.groups):
                g_idx = stream.groups_completed
                if g_idx >= len(replay["steps"]):
                    stop_reason = "shard_complete"
                    break
                # Reserve 240s before wall cap for safe final checkpoint + dev eval
                if time.monotonic() >= deadline - 240:
                    stop_reason = "wall_reserve_reached"
                    break
                g = run_native_stage_group(
                    opt=opt,
                    fwd=fwd,
                    stream=stream,
                    expected_step_meta=replay["steps"][g_idx],
                    cfg=cfg,
                    device=backend.device,
                    microbatch_packs=args.microbatch_packs,
                    guard=guard,
                )
                if not math.isfinite(g["loss"]) or not math.isfinite(g["grad_norm"]):
                    raise FloatingPointError(f"nonfinite loss/grad_norm at group {g_idx + 1}")
                realized_positions += int(g["positions"])
                completed_in_seg += 1
                records.append(g)
                emit("overnight_group", **g, cursor_sha256=stream.cursor()["sha256"], memory=backend.memory())

                at_shard_end = stream.groups_completed >= len(replay["steps"])
                need_ckpt = (stream.groups_completed % args.checkpoint_every == 0) or at_shard_end
                need_dev = has_dev and ((stream.groups_completed % args.dev_every_groups == 0) or at_shard_end)

                if need_ckpt:
                    free_b = shutil.disk_usage(args.scratch_ckpt_root).free
                    if free_b < 10 * GIB:
                        raise OSError(f"insufficient disk space for v2 checkpoint: {free_b / GIB:.2f} GiB free")
                    t_s = time.monotonic()
                    v2_dir, v2_sha = save_v2_checkpoint(
                        args.scratch_ckpt_root,
                        opt,
                        identity=v2_identity,
                        parent_lineage=parent_lineage,
                        migration_policy=mig_policy,
                        stage_cursor=stream.cursor(),
                        records=records,
                        rng_state=capture_native_rng(backend.device),
                    )
                    last_saved_group = stream.groups_completed
                    last_saved_dir = v2_dir.resolve()
                    pruned: list[str] = []
                    if not need_dev:
                        prot = {p for p in (last_saved_dir, last_dev_passed_dir) if p is not None}
                        pruned = _prune_old_v2_generations(
                            args.scratch_ckpt_root, keep=args.keep_generations, protected_dirs=prot
                        )
                    emit(
                        "saved_v2",
                        directory=v2_dir.name,
                        manifest_sha256=v2_sha,
                        save_seconds=round(time.monotonic() - t_s, 2),
                        pruned_generations=pruned,
                        disk_free_gib=round(shutil.disk_usage(args.scratch_ckpt_root).free / GIB, 2),
                        clocks=opt.clocks(),
                    )

                if need_dev:
                    dev_cur = evaluate_native_dev_index(
                        fwd=fwd,
                        dev_base=args.dev_base,
                        dev_index_path=args.dev_index,
                        expected_dev_index_sha256=args.expected_dev_index_sha256,
                        device=backend.device,
                        positions_per_lane=args.dev_positions_per_lane,
                        guard=guard,
                    )
                    emit("dev_eval", stage_groups_completed=stream.groups_completed, **dev_cur)
                    if (
                        baseline_nll is not None
                        and dev_cur["overall_nll"] > baseline_nll + args.max_dev_regression_nats
                    ):
                        stop_reason = "safety_stop_dev_regression"
                        emit(
                            "safety_stop_dev_regression",
                            baseline_nll=baseline_nll,
                            current_nll=dev_cur["overall_nll"],
                            threshold=args.max_dev_regression_nats,
                            last_dev_passed_dir=last_dev_passed_dir.name if last_dev_passed_dir else None,
                        )
                        break
                    # Dev passed: update protected last_dev_passed_dir and now safely prune
                    if last_saved_dir is not None:
                        last_dev_passed_dir = last_saved_dir
                    prot = {p for p in (last_saved_dir, last_dev_passed_dir) if p is not None}
                    _prune_old_v2_generations(
                        args.scratch_ckpt_root, keep=args.keep_generations, protected_dirs=prot
                    )

                if at_shard_end:
                    stop_reason = "shard_complete"
                    break

            # Save final checkpoint if any unsaved groups remain
            if completed_in_seg > 0 and last_saved_group != stream.groups_completed:
                t_s = time.monotonic()
                v2_dir, v2_sha = save_v2_checkpoint(
                    args.scratch_ckpt_root,
                    opt,
                    identity=v2_identity,
                    parent_lineage=parent_lineage,
                    migration_policy=mig_policy,
                    stage_cursor=stream.cursor(),
                    records=records,
                    rng_state=capture_native_rng(backend.device),
                )
                last_saved_dir = v2_dir.resolve()
                prot = {p for p in (last_saved_dir, last_dev_passed_dir) if p is not None}
                pruned = _prune_old_v2_generations(
                    args.scratch_ckpt_root, keep=args.keep_generations, protected_dirs=prot
                )
                emit(
                    "saved_v2",
                    directory=v2_dir.name,
                    manifest_sha256=v2_sha,
                    save_seconds=round(time.monotonic() - t_s, 2),
                    pruned_generations=pruned,
                    disk_free_gib=round(shutil.disk_usage(args.scratch_ckpt_root).free / GIB, 2),
                    clocks=opt.clocks(),
                )
            emit(
                "complete",
                phase=args.phase,
                stop_reason=stop_reason,
                realized_positions=realized_positions,
                stage_groups_completed=stream.groups_completed,
                stage_groups_total=len(replay["steps"]),
                clocks=opt.clocks(),
                production_checkpoint_promoted=False,
            )
            return

        if args.phase == "restart_restore":
            if not args.scratch_ckpt_root:
                parser.error("--scratch-ckpt-root required for restart_restore")
            ptr = json.loads((args.scratch_ckpt_root / V2_POINTER_NAME).read_text(encoding="utf-8"))
            expected_v2_sha = args.expected_v2_manifest_sha256 or ptr["manifest_sha256"]
            if ptr["manifest_sha256"] != expected_v2_sha:
                raise ValueError(
                    f"{V2_POINTER_NAME} manifest_sha256 mismatch: {ptr['manifest_sha256']} != {expected_v2_sha}"
                )
            restored = load_v2_checkpoint(
                args.scratch_ckpt_root / ptr["directory"],
                opt,
                expected_manifest_sha256=expected_v2_sha,
                expected_identity=v2_identity,
                expected_parent_sha256=args.expected_parent_sha256,
                restore_rng_fn=lambda r: restore_native_rng(r, backend.device, fallback_seed=opt.global_step),
            )
            stream, mode = open_stage_stream(
                stage_base=args.stage_base,
                index_path=args.stage_index,
                expected_index_sha256=args.expected_index_sha256,
                stack=stack,
                parent_cursor=restored["state"]["cursor"],
                parent_absolute_positions=opt.absolute_positions,
                allow_stage_transition=False,
            )
            emit("restored_v2", manifest_sha256=restored["manifest_sha256"], mode=mode, clocks=opt.clocks())
            next_idx = stream.groups_completed
            if next_idx >= len(replay["steps"]):
                raise RuntimeError("stage exhausted; no next group to verify")
            g2 = run_native_stage_group(
                opt=opt,
                fwd=fwd,
                stream=stream,
                expected_step_meta=replay["steps"][next_idx],
                cfg=cfg,
                device=backend.device,
                guard=guard,
            )
            emit(
                "group_restored",
                **g2,
                cursor_sha256=stream.cursor()["sha256"],
                state_norms=_state_norms(opt),
                memory=backend.memory(),
            )
            emit("complete", phase=args.phase, production_checkpoint_promoted=False)
            return

        mig = migrate_v1_to_hybrid_optimizer(
            args.isolated_parent_dir,
            opt,
            migration_policy=args.migration_policy,
            expected_manifest_sha256=args.expected_parent_sha256,
            expected_identity={"recipe": args.expected_recipe_sha256, "tokenizer": args.expected_tokenizer_sha256},
            restore_rng_fn=lambda r: restore_native_rng(r, backend.device, fallback_seed=opt.global_step),
        )
        records = list(mig["records"])
        stream, mode = open_stage_stream(
            stage_base=args.stage_base,
            index_path=args.stage_index,
            expected_index_sha256=args.expected_index_sha256,
            stack=stack,
            parent_cursor=mig["cursor"],
            parent_absolute_positions=opt.absolute_positions,
            allow_stage_transition=args.allow_stage_transition,
        )
        emit(
            "migrated_v1",
            parent=mig["parent_checkpoint"],
            policy=mig["migration_policy"],
            mode=mode,
            clocks=opt.clocks(),
        )

        if args.phase == "smoke":
            res = run_disposable_prefix_smoke(
                opt=opt, fwd=fwd, stream=stream, cfg=cfg, device=backend.device, microbatches=2, guard=guard
            )
            emit("smoke_group", **res, memory=backend.memory())
        elif args.phase == "restart_save":
            if not args.scratch_ckpt_root:
                parser.error("--scratch-ckpt-root required for restart_save")
            idx1 = stream.groups_completed
            if idx1 + 1 >= len(replay["steps"]):
                raise RuntimeError("stage has fewer than 2 remaining groups for restart_save")
            g1 = run_native_stage_group(
                opt=opt,
                fwd=fwd,
                stream=stream,
                expected_step_meta=replay["steps"][idx1],
                cfg=cfg,
                device=backend.device,
                guard=guard,
            )
            records.append(g1)
            emit("group1", **g1, cursor_sha256=stream.cursor()["sha256"], memory=backend.memory())
            v2_dir, v2_sha = save_v2_checkpoint(
                args.scratch_ckpt_root,
                opt,
                identity=v2_identity,
                parent_lineage=mig["parent_checkpoint"],
                migration_policy=mig["migration_policy"],
                stage_cursor=stream.cursor(),
                records=records,
                rng_state=capture_native_rng(backend.device),
            )
            emit("saved_v2", directory=v2_dir.name, manifest_sha256=v2_sha, clocks=opt.clocks())
            g2 = run_native_stage_group(
                opt=opt,
                fwd=fwd,
                stream=stream,
                expected_step_meta=replay["steps"][idx1 + 1],
                cfg=cfg,
                device=backend.device,
                guard=guard,
            )
            emit(
                "group2_uninterrupted",
                **g2,
                cursor_sha256=stream.cursor()["sha256"],
                state_norms=_state_norms(opt),
                memory=backend.memory(),
            )
        elif args.phase == "pilot_1m":
            dev_before = evaluate_native_dev_index(
                fwd=fwd,
                dev_base=args.dev_base,
                dev_index_path=args.dev_index,
                expected_dev_index_sha256=args.expected_dev_index_sha256,
                device=backend.device,
                positions_per_lane=args.dev_positions_per_lane,
                guard=guard,
            )
            emit("dev_before", **dev_before)
            realized_positions = 0
            for _ in range(args.groups):
                g_idx = stream.groups_completed
                if g_idx >= len(replay["steps"]):
                    break
                g = run_native_stage_group(
                    opt=opt,
                    fwd=fwd,
                    stream=stream,
                    expected_step_meta=replay["steps"][g_idx],
                    cfg=cfg,
                    device=backend.device,
                    microbatch_packs=args.microbatch_packs,
                    guard=guard,
                )
                realized_positions += int(g["positions"])
                records.append(g)
                emit("pilot_group", **g, cursor_sha256=stream.cursor()["sha256"], memory=backend.memory())
            dev_after = evaluate_native_dev_index(
                fwd=fwd,
                dev_base=args.dev_base,
                dev_index_path=args.dev_index,
                expected_dev_index_sha256=args.expected_dev_index_sha256,
                device=backend.device,
                positions_per_lane=args.dev_positions_per_lane,
                guard=guard,
            )
            emit("dev_after", realized_positions=realized_positions, **dev_after)
            if args.scratch_ckpt_root:
                v2_dir, v2_sha = save_v2_checkpoint(
                    args.scratch_ckpt_root,
                    opt,
                    identity=v2_identity,
                    parent_lineage=mig["parent_checkpoint"],
                    migration_policy=mig["migration_policy"],
                    stage_cursor=stream.cursor(),
                    records=records,
                    rng_state=capture_native_rng(backend.device),
                )
                emit("saved_v2_final", directory=v2_dir.name, manifest_sha256=v2_sha, clocks=opt.clocks())
    emit("complete", phase=args.phase, production_checkpoint_promoted=False)


if __name__ == "__main__":
    main()
