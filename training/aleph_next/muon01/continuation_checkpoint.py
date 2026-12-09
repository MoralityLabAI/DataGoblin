"""DG-CUDA-03 versioned v2 hybrid Muon checkpoint I/O and memory-bounded v1 migration.

Preserves legacy v1 checkpoints read-only, keeps separate global / AdamW / Muon clocks
and absolute position schedule, and fails closed on any schema, digest, hash, path, or
numerical mismatch without mutating live state or advancing production pointers.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from muon_variants import VARIANTS, direction_kernel, direction_payload, nesterov_input
from optimizer_placement import (
    ARMS,
    SITES,
    parameter_site,
    placement_summary,
    uses_muon,
)
from streamed_cuda import StreamedHostOptimizer, ns_direction

V1_CHECKPOINT_SCHEMA = "aleph.direct-a.continuation.v1"
V2_CHECKPOINT_SCHEMA = "aleph.direct-a.hybrid-muon.v2"
MIGRATION_POLICIES = ("zero", "adamw_first_moment")
V2_POINTER_NAME = "LATEST_V2.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while block := fp.read(chunk_bytes):
            h.update(block)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with tmp.open("wb") as fp:
        fp.write(raw)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)
    return sha256_bytes(raw)


def _safe_child_path(root: Path, filename: str) -> Path:
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or filename in {".", ".."}
        or Path(filename).is_absolute()
    ):
        raise ValueError(f"unsafe checkpoint filename: {filename!r}")
    root_resolved = root.resolve()
    candidate = (root_resolved / filename).resolve()
    if candidate.parent != root_resolved:
        raise ValueError(f"checkpoint path escape rejected: {filename!r}")
    if candidate.is_symlink():
        raise ValueError(f"symlink shard rejected: {filename!r}")
    return candidate


def _read_verified_bytes(path: Path, expected_sha256: str, label: str) -> bytes:
    if not path.is_file():
        raise ValueError(f"missing {label}: {path.name}")
    data = path.read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise ValueError(f"sha256 mismatch for {label} ({path.name}): expected {expected_sha256}, got {actual}")
    return data


def _validate_fp32_tensor(
    tensor: Any,
    *,
    expected_shape: tuple[int, ...],
    label: str,
    nonnegative: bool = False,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"non-tensor payload for {label}")
    if tensor.dtype != torch.float32:
        raise ValueError(f"expected float32 for {label}, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"shape mismatch for {label}: {tuple(tensor.shape)} != {expected_shape}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"nonfinite values in {label}")
    if nonnegative and bool((tensor < 0).any()):
        raise ValueError(f"negative variance in {label}")
    return tensor


class ContinuationHybridOptimizer(StreamedHostOptimizer):
    """Streamed host optimizer with explicit global / AdamW / Muon clocks and token schedule."""

    def __init__(
        self,
        masters: list[tuple[str, torch.Tensor]],
        working: list[tuple[str, torch.Tensor]],
        *,
        arm: str,
        chunk_elements: int = 2**20,
        global_step: int = 0,
        adamw_step: int = 0,
        muon_step: int = 0,
        absolute_positions: int = 0,
        muon_lr_multiplier: float = 1.0,
        muon_variant: str = "vanilla",
        gpu_resident: bool = False,
    ) -> None:
        if global_step < 0 or adamw_step < 0 or muon_step < 0 or absolute_positions < 0:
            raise ValueError("clocks and absolute_positions must be non-negative")
        if not math.isfinite(muon_lr_multiplier) or muon_lr_multiplier <= 0:
            raise ValueError("muon_lr_multiplier must be finite and positive")
        if muon_variant not in VARIANTS:
            raise ValueError(f"unknown muon_variant: {muon_variant}")
        super().__init__(masters, working, arm=arm, chunk_elements=chunk_elements, gpu_resident=gpu_resident)
        self.global_step = int(global_step)
        self.adamw_step = int(adamw_step)
        self.muon_step = int(muon_step)
        self.absolute_positions = int(absolute_positions)
        self.muon_lr_multiplier = float(muon_lr_multiplier)
        self.muon_variant = str(muon_variant)
        self.step = self.global_step

    def clocks(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "adamw_step": self.adamw_step,
            "muon_step": self.muon_step,
            "absolute_positions": self.absolute_positions,
            "muon_lr_multiplier": self.muon_lr_multiplier,
        }

    @torch.no_grad()
    def update(
        self,
        lr: float,
        *,
        positions_delta: int = 0,
        valid_labels: int | None = None,
        guard: Callable[[], None] = lambda: None,
    ) -> dict[str, Any]:
        self._check()
        if positions_delta < 0:
            raise ValueError("positions_delta must be non-negative")
        if valid_labels is not None and valid_labels < 0:
            raise ValueError("valid_labels must be non-negative")
        if valid_labels == 0:
            # Explicit all-masked group policy: do not divide by zero or mutate weights/moments.
            self.zero()
            self.absolute_positions += int(positions_delta)
            return {
                "skipped_all_masked": True,
                "grad_norm": 0.0,
                "clip": 0.0,
                "optimizer_seconds": 0.0,
                "norm_seconds": 0.0,
                "grad_copy_seconds": 0.0,
                "ns_roundtrip_seconds": 0.0,
                "weight_sync_seconds": 0.0,
                "max_single_gradient_copy_bytes": 0,
                **self.clocks(),
            }
        if self.accumulated <= 0 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("no accumulated gradients or invalid rate")
        start = time.perf_counter()
        grad_copy_s = ns_s = 0.0
        max_grad_bytes = 0
        try:
            guard()
            norms = [torch.linalg.vector_norm(self.grad_acc[n]) for n, _ in self.named]
            norm = float(torch.linalg.vector_norm(torch.stack(norms)).cpu())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = time.perf_counter() - start
            next_adamw_step = self.adamw_step + 1
            bc1 = 1.0 - 0.9**next_adamw_step
            bc2 = math.sqrt(1.0 - 0.95**next_adamw_step)
            has_muon = self.placement["muon_tensors"] > 0
            for name, w in self.named:
                guard()
                acc = self.grad_acc[name]
                m, v = self.moments[name]
                if self.gpu_resident:
                    g = acc * clip
                    if self.muon[name]:
                        nes = nesterov_input(m, g, self.muon_variant)
                        t = time.perf_counter()
                        payload = direction_payload(nes, self.muon_variant)
                        if self.muon_variant == "vanilla":
                            u = ns_direction(payload).float()
                        else:
                            u = direction_kernel(self.muon_variant)(payload).float()
                        ns_s += time.perf_counter() - t
                        w.mul_(1.0 - lr * 0.1).add_(
                            u,
                            alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape)),
                        )
                        del g, nes, payload, u
                    else:
                        if v is None:
                            raise ValueError("missing AdamW variance")
                        decay = 0.1 if w.ndim >= 2 else 0.0
                        m.lerp_(g, 0.1)
                        v.mul_(0.95).addcmul_(g, g, value=0.05)
                        w.mul_(1.0 - lr * decay)
                        w.add_((-lr / bc1) * m / (v.sqrt() / bc2 + 1e-8))
                        del g
                    continue
                if self.muon[name]:
                    t = time.perf_counter()
                    g = acc.to("cpu", copy=True).mul_(clip)
                    grad_copy_s += time.perf_counter() - t
                    max_grad_bytes = max(max_grad_bytes, g.numel() * g.element_size())
                    nes = nesterov_input(m, g, self.muon_variant)
                    t = time.perf_counter()
                    payload = direction_payload(nes, self.muon_variant).to(self.device)
                    if self.muon_variant == "vanilla":
                        u = ns_direction(payload).cpu()
                    else:
                        u = direction_kernel(self.muon_variant)(payload).float().cpu()
                    self.sync()
                    ns_s += time.perf_counter() - t
                    w.mul_(1.0 - lr * 0.1).add_(
                        u,
                        alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape)),
                    )
                    if not all(bool(torch.isfinite(x).all()) for x in (w, m, u)):
                        raise FloatingPointError(f"nonfinite Muon update: {name}")
                    del g, u
                else:
                    if v is None:
                        raise ValueError("missing AdamW variance")
                    decay = 0.1 if w.ndim >= 2 else 0.0
                    for lo in range(0, w.numel(), self.chunk_elements):
                        guard()
                        hi = lo + self.chunk_elements
                        t = time.perf_counter()
                        g = acc.view(-1)[lo:hi].to("cpu", copy=True).mul_(clip)
                        grad_copy_s += time.perf_counter() - t
                        max_grad_bytes = max(max_grad_bytes, g.numel() * g.element_size())
                        ws, ms, vs = (x.view(-1)[lo:hi] for x in (w, m, v))
                        ms.lerp_(g, 0.1)
                        vs.mul_(0.95).addcmul_(g, g, value=0.05)
                        ws.mul_(1.0 - lr * decay)
                        ws.add_((-lr / bc1) * ms / (vs.sqrt() / bc2 + 1e-8))
                        if not all(bool(torch.isfinite(x).all()) for x in (ws, ms, vs)):
                            raise FloatingPointError(f"nonfinite AdamW update: {name}")
                        del g, ws, ms, vs
            guard()
            if self.gpu_resident:
                self.sync()
                for name, w in self.named:
                    m, v = self.moments[name]
                    if not bool(torch.isfinite(w).all()) or not bool(torch.isfinite(m).all()):
                        raise FloatingPointError(f"nonfinite GPU-resident update: {name}")
                    if v is not None and not bool(torch.isfinite(v).all()):
                        raise FloatingPointError(f"nonfinite GPU-resident AdamW variance: {name}")
            t = time.perf_counter()
            self.sync_weights()
            h2d_s = time.perf_counter() - t
            self.zero()
            self.sync()
            # Advance clocks ONLY after complete successful update & sync.
            self.global_step += 1
            self.adamw_step = next_adamw_step
            if has_muon:
                self.muon_step += 1
            self.absolute_positions += int(positions_delta)
            self.step = self.global_step
            return {
                "skipped_all_masked": False,
                "grad_norm": norm,
                "clip": clip,
                "optimizer_seconds": time.perf_counter() - start,
                "norm_seconds": norm_s,
                "grad_copy_seconds": grad_copy_s,
                "ns_roundtrip_seconds": ns_s,
                "weight_sync_seconds": h2d_s,
                "max_single_gradient_copy_bytes": max_grad_bytes,
                **self.clocks(),
            }
        except Exception:
            self.failed = True
            raise


def _verify_identity(actual: dict[str, Any], expected: dict[str, Any] | None) -> None:
    if expected is None:
        return
    for key, val in expected.items():
        if actual.get(key) != val:
            raise ValueError(f"checkpoint identity mismatch for {key}: {actual.get(key)!r} != {val!r}")


def _verify_manifest_entries(
    ckpt_dir: Path,
    entries: list[dict[str, Any]],
    named: list[tuple[str, torch.Tensor]],
    *,
    expected_arm: str | None = None,
) -> list[tuple[str, torch.Tensor, dict[str, Any], Path]]:
    if not isinstance(entries, list) or len(entries) != len(named):
        raise ValueError(f"parameter shard count mismatch: {len(entries)} != {len(named)}")
    seen_files: set[str] = set()
    seen_names: set[str] = set()
    verified: list[tuple[str, torch.Tensor, dict[str, Any], Path]] = []
    for (name, param), item in zip(named, entries, strict=True):
        if item.get("name") != name or list(param.shape) != item.get("shape"):
            raise ValueError(f"parameter identity/shape mismatch for {name}")
        if name in seen_names:
            raise ValueError(f"duplicate parameter name: {name}")
        seen_names.add(name)
        fname = str(item.get("file", ""))
        if fname in seen_files:
            raise ValueError(f"duplicate shard filename: {fname}")
        seen_files.add(fname)
        fpath = _safe_child_path(ckpt_dir, fname)
        if expected_arm is not None:
            expected_site = parameter_site(name, param.shape)
            expected_algo = "muon" if uses_muon(expected_arm, name, param.shape) else "adamw"
            if item.get("site") not in SITES or item.get("site") != expected_site:
                raise ValueError(f"site mismatch for {name}: {item.get('site')!r} != {expected_site!r}")
            if item.get("algorithm") != expected_algo:
                raise ValueError(f"algorithm mismatch for {name}: {item.get('algorithm')!r} != {expected_algo!r}")
        if not fpath.is_file() or sha256_file(fpath) != item.get("sha256"):
            raise ValueError(f"corrupt or missing parameter shard {fname} ({name})")
        verified.append((name, param, item, fpath))
    return verified


def migrate_v1_to_hybrid_optimizer(
    parent_dir: Path,
    opt: ContinuationHybridOptimizer,
    *,
    migration_policy: str,
    expected_manifest_sha256: str | None = None,
    expected_identity: dict[str, Any] | None = None,
    expected_cursor: dict[str, Any] | None = None,
    restore_rng_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Memory-bounded two-pass v1 AdamW reader -> initialized ContinuationHybridOptimizer.

    Pass 1 validates manifest hash, schema, identity, clocks, state.pt hash, and all shard hashes
    without mutating any tensor. Pass 2 streams one shard at a time, re-verifying SHA-256 on the
    exact bytes loaded (TOCTOU-safe) before copying into opt masters/moments.
    """
    opt._check()
    if migration_policy not in MIGRATION_POLICIES:
        raise ValueError(f"unknown migration policy: {migration_policy!r}")
    parent_dir = Path(parent_dir)
    manifest_path = _safe_child_path(parent_dir, "manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_bytes)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(f"parent manifest sha256 mismatch: {manifest_sha} != {expected_manifest_sha256}")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema") != V1_CHECKPOINT_SCHEMA:
        raise ValueError(f"expected v1 schema {V1_CHECKPOINT_SCHEMA!r}, got {manifest.get('schema')!r}")
    _verify_identity(manifest.get("identity", {}), expected_identity)
    parent_step = int(manifest["step"])
    parent_abs_pos = int(manifest.get("absolute_positions", 0))
    if parent_step < 0 or parent_abs_pos < 0:
        raise ValueError("negative parent step or absolute_positions")

    # Pass 1: verify every shard and state.pt hash before mutating anything
    verified_shards = _verify_manifest_entries(parent_dir, manifest["parameters"], opt.named)
    state_meta = manifest.get("state")
    if isinstance(state_meta, dict):
        state_file, state_sha = str(state_meta["file"]), str(state_meta["sha256"])
    elif "state_sha256" in manifest:
        state_file, state_sha = "state.pt", str(manifest["state_sha256"])
    else:
        raise ValueError("v1 manifest missing state digest")
    state_path = _safe_child_path(parent_dir, state_file)
    state_bytes = _read_verified_bytes(state_path, state_sha, "v1 state.pt")
    state = torch.load(io.BytesIO(state_bytes), map_location="cpu", weights_only=False)
    if "step" in state and int(state["step"]) != parent_step:
        raise ValueError(f"v1 state step {state['step']} != manifest step {parent_step}")
    cursor = state.get("cursor")
    if expected_cursor is not None and cursor != expected_cursor:
        raise ValueError("parent checkpoint cursor mismatch")

    # Pass 2: stream shards one by one with TOCTOU hash re-check on exact loaded bytes
    try:
        max_shard_bytes = 0
        with torch.no_grad():
            for name, master, item, fpath in verified_shards:
                raw = _read_verified_bytes(fpath, item["sha256"], f"v1 shard {name}")
                max_shard_bytes = max(max_shard_bytes, len(raw))
                blob = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                if not isinstance(blob, dict) or set(blob.keys()) != {"weight", "m", "v"}:
                    got = sorted(blob.keys()) if isinstance(blob, dict) else type(blob)
                    raise ValueError(f"invalid v1 shard keys for {name}: {got}")
                shape = tuple(master.shape)
                w_src = _validate_fp32_tensor(blob["weight"], expected_shape=shape, label=f"{name}.weight")
                m_src = _validate_fp32_tensor(blob["m"], expected_shape=shape, label=f"{name}.m")
                v_src = _validate_fp32_tensor(blob["v"], expected_shape=shape, label=f"{name}.v", nonnegative=True)
                master.copy_(w_src)
                m_dst, v_dst = opt.moments[name]
                if opt.muon[name]:
                    if v_dst is not None:
                        raise ValueError(f"unexpected variance buffer for Muon param {name}")
                    if migration_policy == "zero":
                        m_dst.zero_()
                    else:
                        m_dst.copy_(m_src)
                else:
                    if v_dst is None:
                        raise ValueError(f"missing variance buffer for AdamW param {name}")
                    m_dst.copy_(m_src)
                    v_dst.copy_(v_src)
                del blob, raw, w_src, m_src, v_src
        opt.sync_weights()
        opt.zero()
        opt.global_step = parent_step
        opt.adamw_step = parent_step
        opt.muon_step = 0
        opt.absolute_positions = parent_abs_pos
        opt.step = parent_step
        if restore_rng_fn is not None and "rng" in state:
            restore_rng_fn(state["rng"])
    except Exception:
        opt.failed = True
        raise

    return {
        "parent_checkpoint": {
            "directory": parent_dir.name,
            "manifest_sha256": manifest_sha,
            "schema": V1_CHECKPOINT_SCHEMA,
            "step": parent_step,
            "absolute_positions": parent_abs_pos,
        },
        "migration_policy": {
            "muon_momentum_init": migration_policy,
            "adamw_beta1_source": 0.9,
            "muon_momentum_target": 0.95,
            "bias_correction_applied_to_mapped_m": False,
        },
        "identity": manifest.get("identity", {}),
        "cursor": cursor,
        "records": state.get("records", []),
        "rng": state.get("rng"),
        "max_shard_file_bytes": max_shard_bytes,
    }


def save_v2_checkpoint(
    out_root: Path,
    opt: ContinuationHybridOptimizer,
    *,
    identity: dict[str, Any],
    parent_lineage: dict[str, Any],
    migration_policy: dict[str, Any],
    stage_cursor: dict[str, Any],
    records: list[dict[str, Any]],
    rng_state: dict[str, Any],
    keep_generations: int = 2,
    fail_after_shard: int | None = None,
) -> tuple[Path, str]:
    """Atomically write a verified v2 hybrid Muon checkpoint with >=2 durable generations."""
    opt._check()
    if keep_generations < 2:
        raise ValueError("keep_generations must be at least 2")
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    needed = opt.placement["host_payload_bytes"] + 64 * 1024 * 1024
    if shutil.disk_usage(out_root).free < needed:
        raise RuntimeError("insufficient disk capacity for v2 hybrid checkpoint")

    # Verify live optimizer matches placement ledger before writing
    live_placement = placement_summary(((n, w.shape) for n, w in opt.named), opt.arm)
    if live_placement != opt.placement:
        raise RuntimeError("optimizer placement diverged from verified ledger")
    actual_opt_bytes = sum(
        x.numel() * x.element_size() for pair in opt.moments.values() for x in pair if x is not None
    )
    if actual_opt_bytes != opt.placement["optimizer_bytes"]:
        raise RuntimeError("optimizer state bytes diverged from verified ledger")

    tag = f"v2_step_{opt.global_step:04d}_{uuid.uuid4().hex[:12]}"
    partial = out_root / f"{tag}.partial"
    partial.mkdir()
    entries: list[dict[str, Any]] = []
    for idx, (name, master) in enumerate(opt.named):
        if fail_after_shard is not None and idx >= fail_after_shard:
            raise OSError(f"simulated interrupted write at shard {idx}")
        m, v = opt.moments[name]
        is_m = opt.muon[name]
        if is_m and v is not None:
            raise ValueError(f"Muon param {name} unexpectedly carries variance tensor")
        if not is_m and v is None:
            raise ValueError(f"AdamW param {name} missing variance tensor")
        payload = {"weight": master.detach().cpu(), "m": m.detach().cpu()}
        if not is_m:
            payload["v"] = v.detach().cpu()
        shard = partial / f"p{idx:04d}.pt"
        with shard.open("wb") as fp:
            torch.save(payload, fp)
            fp.flush()
            os.fsync(fp.fileno())
        del payload
        entries.append(
            {
                "name": name,
                "shape": list(master.shape),
                "site": parameter_site(name, master.shape),
                "algorithm": "muon" if is_m else "adamw",
                "file": shard.name,
                "bytes": shard.stat().st_size,
                "sha256": sha256_file(shard),
            }
        )

    state_path = partial / "state.pt"
    with state_path.open("wb") as fp:
        torch.save(
            {
                "clocks": opt.clocks(),
                "cursor": stage_cursor,
                "records": records,
                "rng": rng_state,
                "parent_lineage": parent_lineage,
                "migration_policy": migration_policy,
            },
            fp,
        )
        fp.flush()
        os.fsync(fp.fileno())
    state_sha = sha256_file(state_path)

    manifest = {
        "schema": V2_CHECKPOINT_SCHEMA,
        "identity": identity,
        "parent_checkpoint": parent_lineage,
        "migration_policy": migration_policy,
        "placement": opt.placement,
        "clocks": opt.clocks(),
        "step": opt.global_step,
        "absolute_positions": opt.absolute_positions,
        "parameters": entries,
        "state": {"file": state_path.name, "sha256": state_sha},
    }
    _atomic_write_json(partial / "manifest.json", manifest)
    final_dir = out_root / tag
    os.replace(partial, final_dir)
    manifest_sha = sha256_file(final_dir / "manifest.json")

    pointer_path = out_root / V2_POINTER_NAME
    history: list[dict[str, Any]] = []
    if pointer_path.is_file():
        old = json.loads(pointer_path.read_text(encoding="utf-8"))
        history = list(old.get("generations", []))
    entry = {
        "directory": tag,
        "manifest_sha256": manifest_sha,
        "global_step": opt.global_step,
        "adamw_step": opt.adamw_step,
        "muon_step": opt.muon_step,
        "absolute_positions": opt.absolute_positions,
        "assignment_sha256": opt.placement["assignment_sha256"],
    }
    history.append(entry)
    retained = history[-keep_generations:]
    evicted = history[:-keep_generations]
    _atomic_write_json(pointer_path, {**entry, "schema": V2_CHECKPOINT_SCHEMA, "generations": retained})
    for stale in evicted:
        stale_dir = out_root / str(stale["directory"])
        if stale_dir.is_dir():
            shutil.rmtree(stale_dir, ignore_errors=True)
    return final_dir, manifest_sha


def load_v2_checkpoint(
    ckpt_dir: Path,
    opt: ContinuationHybridOptimizer,
    *,
    expected_manifest_sha256: str | None = None,
    expected_identity: dict[str, Any] | None = None,
    expected_parent_sha256: str | None = None,
    expected_cursor: dict[str, Any] | None = None,
    restore_rng_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Memory-bounded two-pass verified restore of a v2 hybrid Muon checkpoint."""
    opt._check()
    ckpt_dir = Path(ckpt_dir)
    manifest_path = _safe_child_path(ckpt_dir, "manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_bytes)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(f"v2 manifest sha256 mismatch: {manifest_sha} != {expected_manifest_sha256}")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema") != V2_CHECKPOINT_SCHEMA:
        raise ValueError(f"expected v2 schema {V2_CHECKPOINT_SCHEMA!r}, got {manifest.get('schema')!r}")
    _verify_identity(manifest.get("identity", {}), expected_identity)
    if expected_parent_sha256 is not None:
        parent_sha = manifest.get("parent_checkpoint", {}).get("manifest_sha256")
        if parent_sha != expected_parent_sha256:
            raise ValueError(f"parent checkpoint hash mismatch: {parent_sha} != {expected_parent_sha256}")

    # Verify placement metadata & assignment digest match live optimizer exactly
    m_placement = manifest.get("placement")
    if not isinstance(m_placement, dict) or m_placement.get("arm") not in ARMS:
        raise ValueError("invalid or missing placement in v2 manifest")
    if m_placement != opt.placement:
        raise ValueError("v2 checkpoint placement/assignment_sha256 does not match target optimizer")
    ckpt_variant = str(manifest.get("identity", {}).get("muon_variant", "vanilla"))
    opt_variant = str(getattr(opt, "muon_variant", "vanilla"))
    if ckpt_variant != opt_variant:
        raise ValueError(f"v2 checkpoint identity muon_variant mismatch: {ckpt_variant!r} != {opt_variant!r}")

    clocks = manifest.get("clocks")
    if not isinstance(clocks, dict):
        raise ValueError("v2 manifest missing clocks")
    g_step = int(clocks["global_step"])
    a_step = int(clocks["adamw_step"])
    m_step = int(clocks["muon_step"])
    abs_pos = int(clocks["absolute_positions"])
    mult = float(clocks["muon_lr_multiplier"])
    if g_step != int(manifest["step"]) or abs_pos != int(manifest["absolute_positions"]):
        raise ValueError("v2 manifest clock inconsistency")
    if g_step < 0 or a_step < 0 or m_step < 0 or abs_pos < 0 or not math.isfinite(mult) or mult <= 0:
        raise ValueError("invalid v2 clock values")

    # Pass 1: verify all shard paths, sites, algorithms, and SHA-256 hashes before mutating
    verified_shards = _verify_manifest_entries(ckpt_dir, manifest["parameters"], opt.named, expected_arm=opt.arm)
    state_meta = manifest.get("state")
    if not isinstance(state_meta, dict):
        raise ValueError("v2 manifest missing state metadata")
    state_path = _safe_child_path(ckpt_dir, str(state_meta["file"]))
    state_bytes = _read_verified_bytes(state_path, str(state_meta["sha256"]), "v2 state.pt")
    state = torch.load(io.BytesIO(state_bytes), map_location="cpu", weights_only=False)
    if state.get("clocks") != clocks:
        raise ValueError("v2 state.pt clocks != manifest clocks")
    if expected_cursor is not None and state.get("cursor") != expected_cursor:
        raise ValueError("v2 checkpoint cursor mismatch")

    # Pass 2: stream shards one by one with TOCTOU hash re-check on exact loaded bytes
    try:
        with torch.no_grad():
            for name, master, item, fpath in verified_shards:
                raw = _read_verified_bytes(fpath, item["sha256"], f"v2 shard {name}")
                blob = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                is_m = opt.muon[name]
                expected_keys = {"weight", "m"} if is_m else {"weight", "m", "v"}
                if not isinstance(blob, dict) or set(blob.keys()) != expected_keys:
                    raise ValueError(
                        f"v2 shard keys mismatch for {name}: expected {sorted(expected_keys)}, "
                        f"got {sorted(blob.keys()) if isinstance(blob, dict) else type(blob)}"
                    )
                shape = tuple(master.shape)
                w_src = _validate_fp32_tensor(blob["weight"], expected_shape=shape, label=f"{name}.weight")
                m_src = _validate_fp32_tensor(blob["m"], expected_shape=shape, label=f"{name}.m")
                master.copy_(w_src)
                m_dst, v_dst = opt.moments[name]
                m_dst.copy_(m_src)
                if not is_m:
                    if v_dst is None:
                        raise ValueError(f"missing destination variance buffer for {name}")
                    v_src = _validate_fp32_tensor(
                        blob["v"], expected_shape=shape, label=f"{name}.v", nonnegative=True
                    )
                    v_dst.copy_(v_src)
                    del v_src
                elif v_dst is not None:
                    raise ValueError(f"unexpected destination variance buffer for Muon param {name}")
                del blob, raw, w_src, m_src
        opt.sync_weights()
        opt.zero()
        opt.global_step = g_step
        opt.adamw_step = a_step
        opt.muon_step = m_step
        opt.absolute_positions = abs_pos
        opt.muon_lr_multiplier = mult
        opt.step = g_step
        if restore_rng_fn is not None and "rng" in state:
            restore_rng_fn(state["rng"])
    except Exception:
        opt.failed = True
        raise

    return {
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "state": state,
    }
