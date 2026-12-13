"""DG-TPU-MUON-04 opt-in TPU v5e optimizers: canonical-wide buckets, bounded transfer coalescing,
and experimental partial K/V FP32 momentum residency.

Design invariants:
  - Strictly `arm == "muon"` and `variant == "prime_v012"` (no Gram approximation, no quantized momentum).
  - Production `tpu_hybrid.py` remains untouched; scalar fallback always preserved.
  - Fail-closed HBM telemetry guard: raises if allocator telemetry keys are absent or exceed 85% HBM.
  - Exact FP32 master weights, FP32 momentum, AdamW order, global grad-norm reduction order,
    per-matrix RMS scaling, clocks, nonfinite fail-closed semantics, and canonical 128-shard v2 state.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from muon_variants import nesterov_input
from prime_buckets import prime_bucket
from tpu_hybrid import TPUHybridOptimizer

GIB = 2**30
MIB = 2**20

CURRENT_HBM_KEYS: tuple[str, ...] = (
    "allocated_bytes.all.current",
    "reserved_bytes.all.current",
    "allocated_bytes.current",
    "reserved_bytes.current",
)
PEAK_HBM_KEYS: tuple[str, ...] = (
    "allocated_bytes.all.peak",
    "reserved_bytes.all.peak",
    "allocated_bytes.peak",
    "reserved_bytes.peak",
)


def host_available_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 64 * GIB
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Missing MemAvailable in /proc/meminfo")


class FailClosedHBMGuard:
    """Enforces 85% HBM ceiling and fails closed if TPU memory telemetry keys are missing."""

    def __init__(
        self,
        backend: Any,
        *,
        hbm_frac: float = 0.85,
        min_host_gib: float = 2.0,
        max_wall_s: float | None = None,
        bill_rate_cu_hr: float = 3.43,
    ) -> None:
        self.backend = backend
        self.t0 = time.monotonic()
        self.max_wall_s = max_wall_s
        self.bill_rate_cu_hr = bill_rate_cu_hr
        self.min_host_bytes = int(min_host_gib * GIB)
        limit = int(backend.identity.get("memory_limit") or 0)
        if limit <= 0:
            raise RuntimeError(f"Invalid backend memory_limit telemetry: {limit!r}")
        self.hbm_limit = limit
        self.hbm_cap = int(limit * hbm_frac)
        self.sampled_current_peak = 0
        self.true_allocator_peak = 0
        self.min_host_avail = host_available_bytes()
        self.telemetry_keys_seen: list[str] = []

    def elapsed_s(self) -> float:
        return time.monotonic() - self.t0

    def reset_peaks(self) -> None:
        self.sampled_current_peak = 0
        self.true_allocator_peak = 0

    def sample(self) -> tuple[int, int]:
        stats = self.backend.memory()
        if not isinstance(stats, dict):
            raise RuntimeError("HBM telemetry returned non-dict; failing closed")
        cur_vals = [int(stats[k]) for k in CURRENT_HBM_KEYS if k in stats]
        peak_vals = [int(stats[k]) for k in PEAK_HBM_KEYS if k in stats]
        if not cur_vals and not peak_vals:
            raise RuntimeError(
                f"Missing TPU HBM allocator telemetry keys (got keys={sorted(stats.keys())}); failing closed"
            )
        if not self.telemetry_keys_seen:
            self.telemetry_keys_seen = sorted(k for k in (*CURRENT_HBM_KEYS, *PEAK_HBM_KEYS) if k in stats)
        cur = max(cur_vals) if cur_vals else max(peak_vals)
        peak = max(peak_vals) if peak_vals else cur
        self.sampled_current_peak = max(self.sampled_current_peak, cur)
        self.true_allocator_peak = max(self.true_allocator_peak, peak)
        ha = host_available_bytes()
        self.min_host_avail = min(self.min_host_avail, ha)
        return cur, peak

    def check(self) -> None:
        cur, peak = self.sample()
        observed = max(cur, peak)
        if observed > self.hbm_cap:
            raise MemoryError(
                f"TPU HBM {observed / GIB:.3f} GiB (cur={cur / GIB:.3f}, peak={peak / GIB:.3f}) "
                f"exceeded 85% guard ({self.hbm_cap / GIB:.3f} GiB / {self.hbm_limit / GIB:.3f} GiB)"
            )
        if host_available_bytes() < self.min_host_bytes:
            raise MemoryError("Host RAM below reserve")
        if self.max_wall_s is not None and self.elapsed_s() >= self.max_wall_s:
            raise TimeoutError(f"Exceeded wall cap {self.max_wall_s:.0f}s")

    def summary(self) -> dict[str, Any]:
        return {
            "hbm_limit_gib": round(self.hbm_limit / GIB, 3),
            "hbm_cap_85pct_gib": round(self.hbm_cap / GIB, 3),
            "sampled_current_peak_gib": round(self.sampled_current_peak / GIB, 3),
            "true_allocator_peak_gib": round(self.true_allocator_peak / GIB, 3),
            "min_host_avail_gib": round(self.min_host_avail / GIB, 2),
            "telemetry_keys": self.telemetry_keys_seen,
        }


class CanonicalWideBucketTPUOptimizer(TPUHybridOptimizer):
    """DG-TPU-MUON-03 production candidate: B=2 for square, B=4 for rectangular, wide-canonical tall.

    Restricted strictly to `arm == "muon"` and `variant == "prime_v012"`.
    """

    def __init__(
        self,
        masters: list[tuple[str, torch.Tensor]],
        working: list[tuple[str, torch.Tensor]],
        backend: Any,
        *,
        arm: str = "muon",
        direction: Any = None,
        variant: str = "prime_v012",
        rect_bucket_size: int = 4,
        square_bucket_size: int = 2,
        bucket_fn: Any = None,
    ) -> None:
        if arm != "muon" or variant != "prime_v012":
            raise ValueError("CanonicalWideBucketTPUOptimizer is restricted to arm='muon', variant='prime_v012'")
        super().__init__(masters, working, backend, arm=arm, direction=direction, variant=variant)
        self.muon_variant = variant
        self.rect_bucket_size = int(rect_bucket_size)
        self.square_bucket_size = int(square_bucket_size)
        if bucket_fn is not None:
            self._bucket_fn = bucket_fn
        elif self.device.type == "tpu":
            self._bucket_fn = torch.compile(prime_bucket, backend="tpu", fullgraph=True, dynamic=False)
        else:
            self._bucket_fn = prime_bucket

    def _collect_grads_d2h(self, guard: Callable[[], None]) -> tuple[list[torch.Tensor], dict[str, float]]:
        t0 = time.perf_counter()
        grads = [self.grad_acc[n].detach().to("cpu", dtype=torch.float32) for n, _ in self.named]
        if self.device.type == "cpu":
            grads = [g.clone() for g in grads]
        self.sync()
        dt = time.perf_counter() - t0
        return grads, {"grad_copy_seconds": dt}

    def _sync_weights_timed(self, guard: Callable[[], None]) -> dict[str, float]:
        t0 = time.perf_counter()
        self.sync_weights()
        return {"weight_sync_seconds": time.perf_counter() - t0}

    def _apply_bucketed_muon(
        self,
        muon_buckets: dict[tuple[int, int], list[tuple[str, torch.Tensor, torch.Tensor]]],
        lr: float,
        updated_names: set[str],
        guard: Callable[[], None],
    ) -> tuple[float, int]:
        ns_s = 0.0
        dispatches = 0
        for shape, items in muon_buckets.items():
            bsize = self.square_bucket_size if shape[0] == shape[1] else self.rect_bucket_size
            tall = shape[0] > shape[1]
            for lo in range(0, len(items), bsize):
                guard()
                chunk = items[lo : lo + bsize]
                stacked = torch.stack([z for _, _, z in chunk])
                if tall:
                    stacked = stacked.transpose(-1, -2)
                stacked = stacked.contiguous()
                t_ns = time.perf_counter()
                u_batch = self._bucket_fn(stacked.to(self.device)).cpu()
                self.sync()
                ns_s += time.perf_counter() - t_ns
                if tall:
                    u_batch = u_batch.transpose(-1, -2).contiguous()
                dispatches += 1
                if u_batch.dtype != torch.bfloat16 or not bool(torch.isfinite(u_batch).all()):
                    raise FloatingPointError("invalid bucketed Muon direction")
                for idx, (name, w, _z) in enumerate(chunk):
                    if name in updated_names:
                        raise RuntimeError(f"duplicate Muon update: {name}")
                    u = u_batch[idx]
                    w.mul_(1.0 - lr * 0.1).add_(
                        u, alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape))
                    )
                    if not bool(torch.isfinite(w).all()):
                        raise FloatingPointError(f"nonfinite master: {name}")
                    updated_names.add(name)
                del stacked, u_batch
        return ns_s, dispatches

    @torch.no_grad()
    def update(self, lr: float, *, positions_delta: int, valid_labels: int, guard: Callable[[], None] = lambda: None):
        self._check()
        if (
            self.accumulated <= 0
            or not math.isfinite(lr)
            or lr <= 0
            or positions_delta <= 0
            or valid_labels <= 0
        ):
            raise ValueError("invalid native update group")
        start = time.perf_counter()
        try:
            guard()
            grads, d2h_meta = self._collect_grads_d2h(guard)

            t = time.perf_counter()
            norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = time.perf_counter() - t

            adamw_step = self.adamw_step + 1
            bc1 = 1.0 - 0.9**adamw_step
            bc2 = math.sqrt(1.0 - 0.95**adamw_step)

            muon_buckets: dict[tuple[int, int], list[tuple[str, torch.Tensor, torch.Tensor]]] = {}
            updated_names: set[str] = set()
            for (name, w), g in zip(self.named, grads, strict=True):
                guard()
                g.mul_(clip)
                m, v = self.moments[name]
                if self.muon[name]:
                    z = nesterov_input(m, g, self.variant).to(torch.bfloat16)
                    if not bool(torch.isfinite(m).all()):
                        raise FloatingPointError(f"nonfinite Muon momentum: {name}")
                    muon_buckets.setdefault(tuple(w.shape), []).append((name, w, z))
                else:
                    if v is None:
                        raise ValueError("missing AdamW variance")
                    for lo in range(0, w.numel(), 2**20):
                        guard()
                        hi = lo + 2**20
                        ws, ms, vs, gs = (x.view(-1)[lo:hi] for x in (w, m, v, g))
                        ms.lerp_(gs, 0.1)
                        vs.mul_(0.95).addcmul_(gs, gs, value=0.05)
                        ws.mul_(1.0 - lr * (0.1 if w.ndim >= 2 else 0.0))
                        ws.add_((-lr / bc1) * ms / (vs.sqrt() / bc2 + 1e-8))
                        if not all(bool(torch.isfinite(x).all()) for x in (ms, vs)):
                            raise FloatingPointError(f"nonfinite AdamW moment: {name}")
                    if not bool(torch.isfinite(w).all()):
                        raise FloatingPointError(f"nonfinite master: {name}")
                    updated_names.add(name)
            del grads

            ns_s, dispatches = self._apply_bucketed_muon(muon_buckets, lr, updated_names, guard)
            if len(updated_names) != len(self.named):
                raise RuntimeError(f"updated {len(updated_names)} != {len(self.named)} params")

            guard()
            h2d_meta = self._sync_weights_timed(guard)
            self.zero()
            self.sync()
            guard()

            self.global_step += 1
            self.step = self.global_step
            self.adamw_step = adamw_step
            self.muon_step += int(self.placement["muon_tensors"] > 0)
            self.absolute_positions += int(positions_delta)
            return {
                "grad_norm": norm,
                "clip": clip,
                "optimizer_seconds": time.perf_counter() - start,
                "norm_seconds": norm_s,
                "ns_roundtrip_seconds": ns_s,
                "muon_dispatches": dispatches,
                **d2h_meta,
                **h2d_meta,
            }
        except Exception:
            self.failed = True
            raise


@dataclass(frozen=True)
class TransferSegment:
    """Contiguous bounded segment of tensors packed into a reusable flat buffer."""

    dtype: torch.dtype
    entries: tuple[tuple[int, str, tuple[int, ...], int, int], ...]  # (orig_idx, name, shape, off, end)
    total_elems: int
    oversized: bool = False  # True if single tensor exceeds buffer_bytes (transferred directly)


def build_transfer_plan(
    named_tensors: list[tuple[int, str, tuple[int, ...], torch.dtype]],
    *,
    buffer_bytes: int,
) -> list[TransferSegment]:
    """Greedily pack tensors of the same dtype into bounded segments <= ``buffer_bytes``."""
    by_dtype: dict[torch.dtype, list[tuple[int, str, tuple[int, ...]]]] = {}
    for orig_idx, name, shape, dt in named_tensors:
        by_dtype.setdefault(dt, []).append((orig_idx, name, shape))

    segments: list[TransferSegment] = []
    for dt, items in by_dtype.items():
        elem_size = torch.tensor([], dtype=dt).element_size()
        cap_elems = max(1, buffer_bytes // elem_size)
        cur_entries: list[tuple[int, str, tuple[int, ...], int, int]] = []
        cur_off = 0
        for orig_idx, name, shape in items:
            n = math.prod(shape)
            if n > cap_elems:
                if cur_entries:
                    segments.append(TransferSegment(dt, tuple(cur_entries), cur_off, oversized=False))
                    cur_entries = []
                    cur_off = 0
                segments.append(TransferSegment(dt, ((orig_idx, name, shape, 0, n),), n, oversized=True))
                continue
            if cur_entries and cur_off + n > cap_elems:
                segments.append(TransferSegment(dt, tuple(cur_entries), cur_off, oversized=False))
                cur_entries = []
                cur_off = 0
            cur_entries.append((orig_idx, name, shape, cur_off, cur_off + n))
            cur_off += n
        if cur_entries:
            segments.append(TransferSegment(dt, tuple(cur_entries), cur_off, oversized=False))
    return segments


class CoalescedBucketTPUOptimizer(CanonicalWideBucketTPUOptimizer):
    """DG-TPU-MUON-04: Bounded reusable-buffer transfer coalescing (16/32/64 MiB) for D2H grads & H2D weights."""

    def __init__(
        self,
        masters: list[tuple[str, torch.Tensor]],
        working: list[tuple[str, torch.Tensor]],
        backend: Any,
        *,
        buffer_mib: int = 32,
        **kwargs: Any,
    ) -> None:
        if buffer_mib not in (16, 32, 64):
            raise ValueError(f"buffer_mib must be one of (16, 32, 64), got {buffer_mib}")
        self.buffer_mib = int(buffer_mib)
        self.buffer_bytes = self.buffer_mib * MIB
        # Initialize parent (calls sync_weights once using direct fallback before buffers exist)
        self._coalesce_ready = False
        super().__init__(masters, working, backend, **kwargs)

        self._dev_param_by_name = dict(self.device_named)
        self._init_transfer_plans(excluded_grad_names=set())
        self._coalesce_ready = True

    def _init_transfer_plans(self, *, excluded_grad_names: set[str]) -> None:
        grad_specs = [
            (i, n, tuple(w.shape), torch.float32)
            for i, (n, w) in enumerate(self.named)
            if n not in excluded_grad_names
        ]
        weight_specs = [
            (i, n, tuple(p.shape), p.dtype)
            for i, (n, p) in enumerate(self.device_named)
        ]
        self._grad_plan = build_transfer_plan(grad_specs, buffer_bytes=self.buffer_bytes)
        self._weight_plan = build_transfer_plan(weight_specs, buffer_bytes=self.buffer_bytes)

        # Allocate strictly bounded reusable scratch buffers (only for dtypes with non-oversized segments)
        max_grad_elems = max((s.total_elems for s in self._grad_plan if not s.oversized), default=0)
        self._d2h_dev_fp32 = (
            torch.empty(max_grad_elems, dtype=torch.float32, device=self.device) if max_grad_elems > 0 else None
        )
        self._d2h_host_fp32 = (
            torch.empty(max_grad_elems, dtype=torch.float32, device="cpu") if max_grad_elems > 0 else None
        )

        self._h2d_host_bufs: dict[torch.dtype, torch.Tensor] = {}
        self._h2d_dev_bufs: dict[torch.dtype, torch.Tensor] = {}
        for dt in (torch.bfloat16, torch.float32):
            max_w_elems = max(
                (s.total_elems for s in self._weight_plan if not s.oversized and s.dtype == dt),
                default=0,
            )
            if max_w_elems > 0:
                self._h2d_host_bufs[dt] = torch.empty(max_w_elems, dtype=dt, device="cpu")
                self._h2d_dev_bufs[dt] = torch.empty(max_w_elems, dtype=dt, device=self.device)

        self.transfer_plan_summary = {
            "buffer_mib": self.buffer_mib,
            "d2h_segments_total": len(self._grad_plan),
            "d2h_coalesced_segments": sum(1 for s in self._grad_plan if not s.oversized),
            "d2h_direct_oversized": sum(1 for s in self._grad_plan if s.oversized),
            "h2d_segments_total": len(self._weight_plan),
            "h2d_coalesced_segments": sum(1 for s in self._weight_plan if not s.oversized),
            "h2d_direct_oversized": sum(1 for s in self._weight_plan if s.oversized),
            "reusable_dev_buf_mib": round(
                (
                    (self._d2h_dev_fp32.numel() * 4 if self._d2h_dev_fp32 is not None else 0)
                    + sum(b.numel() * b.element_size() for b in self._h2d_dev_bufs.values())
                )
                / MIB,
                2,
            ),
        }

    def _collect_grads_d2h(self, guard: Callable[[], None]) -> tuple[list[torch.Tensor], dict[str, float]]:
        grads_out: list[torch.Tensor | None] = [None] * len(self.named)
        t_all = time.perf_counter()
        pack_s = xfer_s = unpack_s = 0.0

        for seg in self._grad_plan:
            guard()
            if seg.oversized:
                orig_idx, name, _shape, _lo, _hi = seg.entries[0]
                t1 = time.perf_counter()
                g = self.grad_acc[name].detach().to("cpu", dtype=torch.float32)
                if self.device.type == "cpu":
                    g = g.clone()
                xfer_s += time.perf_counter() - t1
                grads_out[orig_idx] = g
                continue

            if len(seg.entries) == 1:
                orig_idx, name, _shape, _lo, _hi = seg.entries[0]
                t1 = time.perf_counter()
                g = self.grad_acc[name].detach().to("cpu", dtype=torch.float32)
                if self.device.type == "cpu":
                    g = g.clone()
                xfer_s += time.perf_counter() - t1
                grads_out[orig_idx] = g
                continue

            assert self._d2h_dev_fp32 is not None and self._d2h_host_fp32 is not None
            t0 = time.perf_counter()
            dev_slice = self._d2h_dev_fp32[: seg.total_elems]
            flat_grads = [self.grad_acc[name].detach().reshape(-1) for _i, name, _sh, _lo, _hi in seg.entries]
            try:
                torch.cat(flat_grads, dim=0, out=dev_slice)
            except Exception:
                for (_orig_idx, _name, _shape, lo, hi), fg in zip(seg.entries, flat_grads, strict=True):
                    self._d2h_dev_fp32[lo:hi].copy_(fg)
            pack_s += time.perf_counter() - t0

            t1 = time.perf_counter()
            host_view = self._d2h_host_fp32[: seg.total_elems]
            host_view.copy_(dev_slice.to("cpu", dtype=torch.float32))
            self.sync()
            xfer_s += time.perf_counter() - t1

            t2 = time.perf_counter()
            for orig_idx, _name, shape, lo, hi in seg.entries:
                grads_out[orig_idx] = host_view[lo:hi].view(shape).clone()
            unpack_s += time.perf_counter() - t2

        self.sync()
        total_s = time.perf_counter() - t_all
        return [g for g in grads_out if g is not None], {
            "grad_copy_seconds": total_s,
            "grad_d2h_pack_seconds": pack_s,
            "grad_d2h_xfer_seconds": xfer_s,
            "grad_d2h_unpack_seconds": unpack_s,
        }

    @torch.no_grad()
    def sync_weights(self) -> None:
        self._check()
        if not self._coalesce_ready:
            super().sync_weights()
            return
        self._sync_weights_coalesced(lambda: None)

    def _sync_weights_coalesced(self, guard: Callable[[], None]) -> dict[str, float]:
        t_all = time.perf_counter()
        pack_s = xfer_s = unpack_s = 0.0
        masters_by_idx = self.named

        for seg in self._weight_plan:
            guard()
            if seg.oversized or len(seg.entries) == 1:
                orig_idx, name, _shape, _lo, _hi = seg.entries[0]
                _, w = masters_by_idx[orig_idx]
                p = self._dev_param_by_name[name]
                t1 = time.perf_counter()
                p.copy_(w.to(dtype=p.dtype).to(device=p.device))
                xfer_s += time.perf_counter() - t1
                continue

            hbuf = self._h2d_host_bufs[seg.dtype]
            dbuf = self._h2d_dev_bufs[seg.dtype]
            t0 = time.perf_counter()
            for orig_idx, _name, _shape, lo, hi in seg.entries:
                _, w = masters_by_idx[orig_idx]
                hbuf[lo:hi].copy_(w.to(dtype=seg.dtype).reshape(-1))
            pack_s += time.perf_counter() - t0

            t1 = time.perf_counter()
            dbuf[: seg.total_elems].copy_(hbuf[: seg.total_elems].to(device=self.device))
            xfer_s += time.perf_counter() - t1

            t2 = time.perf_counter()
            dst_views = [self._dev_param_by_name[name].reshape(-1) for _i, name, _sh, _lo, _hi in seg.entries]
            src_views = [dbuf[lo:hi] for _i, _name, _sh, lo, hi in seg.entries]
            try:
                torch._foreach_copy_(dst_views, src_views)
            except Exception:
                for dst_v, src_v in zip(dst_views, src_views, strict=True):
                    dst_v.copy_(src_v)
            unpack_s += time.perf_counter() - t2

        if self.device.type == "tpu":
            _ = float(self.device_named[-1][1].detach().view(-1)[0].float().cpu())
        self.sync()
        return {
            "weight_sync_seconds": time.perf_counter() - t_all,
            "weight_h2d_pack_seconds": pack_s,
            "weight_h2d_xfer_seconds": xfer_s,
            "weight_h2d_unpack_seconds": unpack_s,
        }

    def _sync_weights_timed(self, guard: Callable[[], None]) -> dict[str, float]:
        return self._sync_weights_coalesced(guard)


class KVResidentCoalescedTPUOptimizer(CoalescedBucketTPUOptimizer):
    """Experimental Arm: Partial FP32 momentum residency on TPU for 28 K/V (512x2048) matrices (+112 MiB).

    Eliminates 28 K/V FP32 gradient D2H transfers + 28 BF16 NS H2D transfers + host K/V Nesterov loops,
    while maintaining exact FP32 momentum and canonical 128-shard checkpoint compatibility via
    `sync_device_moments_to_host()` / `sync_host_moments_to_device()`.
    """

    def __init__(
        self,
        masters: list[tuple[str, torch.Tensor]],
        working: list[tuple[str, torch.Tensor]],
        backend: Any,
        *,
        buffer_mib: int = 32,
        kv_shape: tuple[int, int] = (512, 2048),
        **kwargs: Any,
    ) -> None:
        super().__init__(masters, working, backend, buffer_mib=buffer_mib, **kwargs)
        self.kv_names: list[str] = [
            name for name, w in self.named if self.muon[name] and tuple(w.shape) == kv_shape
        ]
        self._kv_name_set = set(self.kv_names)
        self._kv_dev_moments: dict[str, torch.Tensor] = {
            name: self.moments[name][0].to(device=self.device, dtype=torch.float32)
            for name in self.kv_names
        }
        # Rebuild transfer plan excluding K/V grads from D2H!
        self._init_transfer_plans(excluded_grad_names=self._kv_name_set)
        self._idx_by_name = {n: i for i, (n, _) in enumerate(self.named)}
        self.kv_resident_mib = round(
            sum(t.numel() * 4 for t in self._kv_dev_moments.values()) / MIB, 2
        )

    @torch.no_grad()
    def sync_host_moments_to_device(self) -> None:
        """Call after `load_v2_checkpoint` restores host FP32 moments so on-device K/V moments mirror them."""
        for name in self.kv_names:
            self._kv_dev_moments[name].copy_(self.moments[name][0].to(device=self.device, dtype=torch.float32))
        self.sync()

    @torch.no_grad()
    def sync_device_moments_to_host(self) -> None:
        """Call before `save_v2_checkpoint` so canonical host `self.moments` holds exact latest FP32 state."""
        for name in self.kv_names:
            self.moments[name][0].copy_(self._kv_dev_moments[name].detach().to("cpu", dtype=torch.float32))
        self.sync()

    @torch.no_grad()
    def update(self, lr: float, *, positions_delta: int, valid_labels: int, guard: Callable[[], None] = lambda: None):
        self._check()
        if (
            self.accumulated <= 0
            or not math.isfinite(lr)
            or lr <= 0
            or positions_delta <= 0
            or valid_labels <= 0
        ):
            raise ValueError("invalid native update group")
        start = time.perf_counter()
        try:
            guard()
            # 1. Compute exact FP32 squared-norms for device-resident K/V grads on TPU (28 scalars)
            t_kv_norm = time.perf_counter()
            kv_sq_dev = torch.stack([self.grad_acc[n].detach().square().sum() for n in self.kv_names])
            kv_sq_cpu = kv_sq_dev.to("cpu", dtype=torch.float32)
            self.sync()
            kv_sq_by_name = {n: kv_sq_cpu[i] for i, n in enumerate(self.kv_names)}
            kv_norm_s = time.perf_counter() - t_kv_norm

            # 2. Coalesced D2H for non-K/V grads only
            host_grads_list, d2h_meta = self._collect_grads_d2h(guard)
            host_grad_by_name: dict[str, torch.Tensor] = {}
            non_kv_names = [n for n, _ in self.named if n not in self._kv_name_set]
            for n, g in zip(non_kv_names, host_grads_list, strict=True):
                host_grad_by_name[n] = g

            # 3. Exact original-order global gradient norm reduction
            t = time.perf_counter()
            sq_list = [
                kv_sq_by_name[n] if n in self._kv_name_set else host_grad_by_name[n].square().sum()
                for n, _ in self.named
            ]
            norm = float(torch.stack(sq_list).sum().sqrt())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = (time.perf_counter() - t) + kv_norm_s

            adamw_step = self.adamw_step + 1
            bc1 = 1.0 - 0.9**adamw_step
            bc2 = math.sqrt(1.0 - 0.95**adamw_step)

            # 4. On-device FP32 Nesterov + batched prime_bucket for 28 K/V matrices (zero K/V grad D2H or NS H2D)
            updated_names: set[str] = set()
            master_by_name = dict(self.named)
            t_kv = time.perf_counter()
            kv_dispatches = 0
            for lo in range(0, len(self.kv_names), self.rect_bucket_size):
                guard()
                batch_names = self.kv_names[lo : lo + self.rect_bucket_size]
                z_list = []
                for name in batch_names:
                    g_dev = self.grad_acc[name].detach() * clip
                    m_dev = self._kv_dev_moments[name]
                    m_dev.mul_(0.95).add_(g_dev)
                    z_list.append((m_dev * 0.95 + g_dev).to(torch.bfloat16))
                z_batch = torch.stack(z_list).contiguous()
                u_batch = self._bucket_fn(z_batch).cpu()
                self.sync()
                kv_dispatches += 1
                if u_batch.dtype != torch.bfloat16 or not bool(torch.isfinite(u_batch).all()):
                    raise FloatingPointError("invalid on-device K/V Muon direction")
                for idx, name in enumerate(batch_names):
                    w = master_by_name[name]
                    w.mul_(1.0 - lr * 0.1).add_(
                        u_batch[idx],
                        alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape)),
                    )
                    if not bool(torch.isfinite(w).all()):
                        raise FloatingPointError(f"nonfinite K/V master: {name}")
                    updated_names.add(name)
                del z_list, z_batch, u_batch
            kv_ondev_s = time.perf_counter() - t_kv

            # 5. Host AdamW + non-K/V Muon Nesterov + bucketed NS
            muon_buckets: dict[tuple[int, int], list[tuple[str, torch.Tensor, torch.Tensor]]] = {}
            for name, w in self.named:
                if name in self._kv_name_set:
                    continue
                guard()
                g = host_grad_by_name[name]
                g.mul_(clip)
                m, v = self.moments[name]
                if self.muon[name]:
                    z = nesterov_input(m, g, self.variant).to(torch.bfloat16)
                    if not bool(torch.isfinite(m).all()):
                        raise FloatingPointError(f"nonfinite Muon momentum: {name}")
                    muon_buckets.setdefault(tuple(w.shape), []).append((name, w, z))
                else:
                    if v is None:
                        raise ValueError("missing AdamW variance")
                    for lo in range(0, w.numel(), 2**20):
                        guard()
                        hi = lo + 2**20
                        ws, ms, vs, gs = (x.view(-1)[lo:hi] for x in (w, m, v, g))
                        ms.lerp_(gs, 0.1)
                        vs.mul_(0.95).addcmul_(gs, gs, value=0.05)
                        ws.mul_(1.0 - lr * (0.1 if w.ndim >= 2 else 0.0))
                        ws.add_((-lr / bc1) * ms / (vs.sqrt() / bc2 + 1e-8))
                        if not all(bool(torch.isfinite(x).all()) for x in (ms, vs)):
                            raise FloatingPointError(f"nonfinite AdamW moment: {name}")
                    if not bool(torch.isfinite(w).all()):
                        raise FloatingPointError(f"nonfinite master: {name}")
                    updated_names.add(name)
            del host_grad_by_name, host_grads_list

            ns_s, dispatches = self._apply_bucketed_muon(muon_buckets, lr, updated_names, guard)
            if len(updated_names) != len(self.named):
                raise RuntimeError(f"updated {len(updated_names)} != {len(self.named)} params")

            guard()
            h2d_meta = self._sync_weights_timed(guard)
            self.zero()
            self.sync()
            guard()

            self.global_step += 1
            self.step = self.global_step
            self.adamw_step = adamw_step
            self.muon_step += int(self.placement["muon_tensors"] > 0)
            self.absolute_positions += int(positions_delta)
            return {
                "grad_norm": norm,
                "clip": clip,
                "optimizer_seconds": time.perf_counter() - start,
                "norm_seconds": norm_s,
                "ns_roundtrip_seconds": ns_s + kv_ondev_s,
                "kv_ondevice_ns_seconds": kv_ondev_s,
                "muon_dispatches": dispatches + kv_dispatches,
                **d2h_meta,
                **h2d_meta,
            }
        except Exception:
            self.failed = True
            raise


class TransientSlabBucketTPUOptimizer(CanonicalWideBucketTPUOptimizer):
    """DG-TPU-MUON-04B: Zero-bloat transient 1-slab D2H, pipelined async NS, overlapped AdamW, & nonblocking H2D.

    Key findings applied from native TorchTPU v5e-1 allocator & latency profiling:
      - Zero persistent device scratch buffers and zero persistent parameter reshape views across
        forward+backward (avoids PJRT 1.67 GiB reshape-view CoW and keeps true peak HBM ~12.6 GiB).
      - D2H: 1 transient torch.cat (3.72 GiB during ~6.2 GiB idle update window) + 1 bulk .to('cpu')
        + zero-copy split views (~2.26s vs ~6.13s; +0.000 GiB true peak HBM).
      - Host CPU: parallel per-tensor squared norm (exact original-order stack reduction), threaded
        FP32 Nesterov packing directly into pre-allocated canonical-wide host BF16 batch buffers, and
        chunked Host AdamW overlapped concurrently with asynchronous TPU Newton-Schulz.
      - NS: Pipelined asynchronous dispatch of the 32 canonical-wide `prime_bucket` batches
        (non_blocking H2D/D2H, 1 end sync, zero unrolled mega-graph HBM bloat; ~2.47s vs ~5.6-9.6s).
      - H2D: Cache-hot threaded FP32->BF16 staging + direct `p.copy_(host_buf, non_blocking=True)`
        + 1 end barrier (~2.39s vs ~8.09s; +0.002 GiB true peak HBM).
    """

    def __init__(
        self,
        masters: list[tuple[str, torch.Tensor]],
        working: list[tuple[str, torch.Tensor]],
        backend: Any,
        *,
        host_workers: int = 8,
        **kwargs: Any,
    ) -> None:
        self._slab_ready = False
        self.host_workers = max(1, int(host_workers))
        super().__init__(masters, working, backend, **kwargs)

        # Precompute exact index mappings for D2H split, host BF16 staging, and 32 canonical-wide NS batches
        self._grad_sizes = [w.numel() for _, w in self.named]
        self._grad_shapes = [tuple(w.shape) for _, w in self.named]

        # Reusable HOST-ONLY BF16 staging buffers (0 bytes of TPU HBM!)
        self._host_sync_bufs: list[torch.Tensor] = [
            torch.empty(w.shape, dtype=torch.bfloat16, device="cpu") if p.dtype == torch.bfloat16 else w
            for (_, w), (_, p) in zip(self.named, self.device_named, strict=True)
        ]
        self._bf16_sync_indices: list[int] = [
            i for i, (_, p) in enumerate(self.device_named) if p.dtype == torch.bfloat16
        ]

        # Canonical-wide Muon batch plan matching CanonicalWideBucketTPUOptimizer (B=2 square, B=4 rect)
        canon_groups: dict[tuple[int, int], list[tuple[int, str, torch.Tensor, bool]]] = {}
        self._adamw_indices: list[tuple[int, str, torch.Tensor]] = []
        for idx, (name, w) in enumerate(self.named):
            if self.muon[name]:
                r, c = w.shape
                tall = r > c
                cshape = (c, r) if tall else (r, c)
                canon_groups.setdefault(cshape, []).append((idx, name, w, tall))
            else:
                self._adamw_indices.append((idx, name, w))

        # 32 pre-allocated HOST-ONLY BF16 batch tensors (0 bytes of TPU HBM!)
        self._ns_batches: list[tuple[torch.Tensor, list[tuple[int, str, torch.Tensor, bool]]]] = []
        for cshape, items in canon_groups.items():
            bsize = self.square_bucket_size if cshape[0] == cshape[1] else self.rect_bucket_size
            for lo in range(0, len(items), bsize):
                chunk = items[lo : lo + bsize]
                buf = torch.empty((len(chunk), cshape[0], cshape[1]), dtype=torch.bfloat16, device="cpu")
                self._ns_batches.append((buf, chunk))
        self._slab_ready = True

    @torch.no_grad()
    def sync_weights(self) -> None:
        self._check()
        if not self._slab_ready:
            super().sync_weights()
            return
        self._sync_weights_nonblocking(precast=False)

    def _sync_weights_nonblocking(self, *, precast: bool) -> dict[str, float]:
        t_all = time.perf_counter()
        t_p0 = time.perf_counter()
        if not precast and self._bf16_sync_indices:
            def _cast_idx(i: int) -> None:
                self._host_sync_bufs[i].copy_(self.named[i][1])

            if self.host_workers > 1 and len(self._bf16_sync_indices) > 1:
                with ThreadPoolExecutor(max_workers=self.host_workers) as ex:
                    list(ex.map(_cast_idx, self._bf16_sync_indices))
            else:
                for i in self._bf16_sync_indices:
                    _cast_idx(i)
        pack_s = time.perf_counter() - t_p0

        t_x0 = time.perf_counter()
        for i, (_, p) in enumerate(self.device_named):
            p.copy_(self._host_sync_bufs[i], non_blocking=True)
        if self.device.type == "tpu":
            _ = float(self.device_named[-1][1].detach().view(-1)[0].float().cpu())
        self.sync()
        xfer_s = time.perf_counter() - t_x0
        return {
            "weight_sync_seconds": time.perf_counter() - t_all,
            "weight_h2d_pack_seconds": pack_s,
            "weight_h2d_xfer_seconds": xfer_s,
            "weight_h2d_unpack_seconds": 0.0,
        }

    def _run_host_adamw(
        self,
        grads: list[torch.Tensor],
        clip: float,
        lr: float,
        bc1: float,
        bc2: float,
    ) -> list[str]:
        done: list[str] = []
        for idx, name, w in self._adamw_indices:
            g = grads[idx]
            g.mul_(clip)
            m, v = self.moments[name]
            if v is None:
                raise ValueError("missing AdamW variance")
            for lo in range(0, w.numel(), 2**20):
                hi = lo + 2**20
                ws, ms, vs, gs = (x.view(-1)[lo:hi] for x in (w, m, v, g))
                ms.lerp_(gs, 0.1)
                vs.mul_(0.95).addcmul_(gs, gs, value=0.05)
                ws.mul_(1.0 - lr * (0.1 if w.ndim >= 2 else 0.0))
                ws.add_((-lr / bc1) * ms / (vs.sqrt() / bc2 + 1e-8))
                if not all(bool(torch.isfinite(x).all()) for x in (ms, vs)):
                    raise FloatingPointError(f"nonfinite AdamW moment: {name}")
            if not bool(torch.isfinite(w).all()):
                raise FloatingPointError(f"nonfinite master: {name}")
            done.append(name)
        return done

    @torch.no_grad()
    def update(self, lr: float, *, positions_delta: int, valid_labels: int, guard: Callable[[], None] = lambda: None):
        self._check()
        if (
            self.accumulated <= 0
            or not math.isfinite(lr)
            or lr <= 0
            or positions_delta <= 0
            or valid_labels <= 0
        ):
            raise ValueError("invalid native update group")
        start = time.perf_counter()
        try:
            guard()
            # 1. Transient 1-slab D2H of all 128 FP32 accumulated gradients (~3.72 GiB -> ~2.26s, +0.00 GiB peak)
            t_d0 = time.perf_counter()
            cat_dev = torch.cat([self.grad_acc[n].detach().reshape(-1) for n, _ in self.named], dim=0)
            cat_cpu = cat_dev.to("cpu", dtype=torch.float32)
            if self.device.type == "cpu":
                cat_cpu = cat_cpu.clone()
            self.sync()
            del cat_dev
            grads = [v.view(sh) for v, sh in zip(cat_cpu.split(self._grad_sizes), self._grad_shapes, strict=True)]
            d2h_s = time.perf_counter() - t_d0

            # 2. Exact original-order global gradient norm (parallel per-tensor square-sums, exact stack reduction)
            t_n0 = time.perf_counter()
            if self.host_workers > 1:
                with ThreadPoolExecutor(max_workers=self.host_workers) as ex:
                    sq_list = list(ex.map(lambda g: g.square().sum(), grads))
            else:
                sq_list = [g.square().sum() for g in grads]
            norm = float(torch.stack(sq_list).sum().sqrt())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = time.perf_counter() - t_n0

            adamw_step = self.adamw_step + 1
            bc1 = 1.0 - 0.9**adamw_step
            bc2 = math.sqrt(1.0 - 0.95**adamw_step)

            # 3. Threaded FP32 Muon Nesterov packing directly into 32 canonical-wide host BF16 batch buffers
            def _prep_muon_item(job: tuple[torch.Tensor, str, bool, torch.Tensor, int]) -> None:
                g, name, tall, dst_batch, slot = job
                g.mul_(clip)
                m, _v = self.moments[name]
                m.mul_(0.95).add_(g)
                if not bool(torch.isfinite(m).all()):
                    raise FloatingPointError(f"nonfinite Muon momentum: {name}")
                # Exact rounding match to `m * 0.95 + g` (avoids FMA 1-ULP drift), freed immediately per item
                z_fp32 = m * 0.95
                z_fp32.add_(g)
                if tall:
                    dst_batch[slot].copy_(z_fp32.T)
                else:
                    dst_batch[slot].copy_(z_fp32)

            prep_jobs: list[tuple[torch.Tensor, str, bool, torch.Tensor, int]] = []
            for dst_batch, chunk in self._ns_batches:
                for slot, (idx, name, _w, tall) in enumerate(chunk):
                    prep_jobs.append((grads[idx], name, tall, dst_batch, slot))

            if self.host_workers > 1 and len(prep_jobs) > 1:
                with ThreadPoolExecutor(max_workers=self.host_workers) as ex:
                    for _ in ex.map(_prep_muon_item, prep_jobs):
                        pass
            else:
                for job in prep_jobs:
                    _prep_muon_item(job)
            del prep_jobs

            # 4. Pipelined asynchronous 32-batch TPU NS overlapped with Host AdamW on CPU!
            updated_names: set[str] = set()
            t_ns0 = time.perf_counter()
            u_batches_cpu: list[torch.Tensor] = []
            with ThreadPoolExecutor(max_workers=1) as adamw_ex:
                adamw_fut = adamw_ex.submit(self._run_host_adamw, grads, clip, lr, bc1, bc2)
                try:
                    for dst_batch, _chunk in self._ns_batches:
                        guard()
                        in_dev = dst_batch.to(self.device, non_blocking=True)
                        u_dev = self._bucket_fn(in_dev)
                        del in_dev
                        u_cpu = u_dev.to("cpu", non_blocking=True)
                        del u_dev
                        u_batches_cpu.append(u_cpu)
                    self.sync()
                finally:
                    # Always join AdamW thread before exiting/raising so host buffers are never touched concurrently
                    adamw_done = adamw_fut.result()
            ns_s = time.perf_counter() - t_ns0
            dispatches = len(self._ns_batches)
            updated_names.update(adamw_done)
            del grads, cat_cpu

            for u_cpu in u_batches_cpu:
                if u_cpu.dtype != torch.bfloat16 or not bool(torch.isfinite(u_cpu).all()):
                    raise FloatingPointError("invalid pipelined bucket Muon direction")

            # 5. Threaded FP32 master update + cache-hot BF16 staging copy for all 98 Muon matrices
            def _apply_muon_master(job: tuple[int, str, torch.Tensor, bool, torch.Tensor, int]) -> str:
                idx, name, w, tall, u_batch, slot = job
                u = u_batch[slot].T.contiguous() if tall else u_batch[slot]
                w.mul_(1.0 - lr * 0.1).add_(
                    u, alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape))
                )
                if not bool(torch.isfinite(w).all()):
                    raise FloatingPointError(f"nonfinite master: {name}")
                # Cast updated FP32 master -> host BF16 staging buffer while hot in L3 cache
                if self._host_sync_bufs[idx] is not w:
                    self._host_sync_bufs[idx].copy_(w)
                return name

            upd_jobs: list[tuple[int, str, torch.Tensor, bool, torch.Tensor, int]] = []
            for (_dst_batch, chunk), u_batch in zip(self._ns_batches, u_batches_cpu, strict=True):
                for slot, (idx, name, w, tall) in enumerate(chunk):
                    upd_jobs.append((idx, name, w, tall, u_batch, slot))

            if self.host_workers > 1 and len(upd_jobs) > 1:
                with ThreadPoolExecutor(max_workers=self.host_workers) as ex:
                    for name in ex.map(_apply_muon_master, upd_jobs):
                        if name in updated_names:
                            raise RuntimeError(f"duplicate Muon update: {name}")
                        updated_names.add(name)
            else:
                for job in upd_jobs:
                    name = _apply_muon_master(job)
                    if name in updated_names:
                        raise RuntimeError(f"duplicate Muon update: {name}")
                    updated_names.add(name)
            del u_batches_cpu, upd_jobs

            # Also stage any non-Muon BF16 tensors (none on Aleph 1B, kept general for arbitrary models)
            for idx, _name, w in self._adamw_indices:
                if self._host_sync_bufs[idx] is not w:
                    self._host_sync_bufs[idx].copy_(w)

            if len(updated_names) != len(self.named):
                raise RuntimeError(f"updated {len(updated_names)} != {len(self.named)} params")

            # 6. Direct nonblocking H2D weight sync (~2.39s vs ~8.09s, +0.002 GiB peak HBM)
            guard()
            h2d_meta = self._sync_weights_nonblocking(precast=True)
            self.zero()
            self.sync()
            guard()

            self.global_step += 1
            self.step = self.global_step
            self.adamw_step = adamw_step
            self.muon_step += int(self.placement["muon_tensors"] > 0)
            self.absolute_positions += int(positions_delta)
            return {
                "grad_norm": norm,
                "clip": clip,
                "optimizer_seconds": time.perf_counter() - start,
                "norm_seconds": norm_s,
                "grad_copy_seconds": d2h_s,
                "ns_roundtrip_seconds": ns_s,
                "muon_dispatches": dispatches,
                **h2d_meta,
            }
        except Exception:
            self.failed = True
            raise


class StreamedSlabBucketTPUOptimizer(TransientSlabBucketTPUOptimizer):
    """DG-TPU-MUON-05: LPT-scheduled streamed CPU<->TPU pipeline + chunk-parallel AdamW + fused foreach_zero_.

    Overlaps every phase of the optimizer step without adding any device HBM buffers or changing a single
    bit of FP32/BF16 Prime-RL v0.12 arithmetic:
      - Stage 1: Transient 1-slab D2H (`torch.cat` + `.to('cpu')` + zero-copy `split`).
      - Stage 2: Parallel per-tensor squared norm + exact original-order stack reduction.
      - Stage 3: LPT-ordered (largest MLP batches first) streaming pipeline:
          * Worker pool computes FP32 Nesterov inputs per batch; main thread dispatches each batch to TPU
            `bucket_fn` (`non_blocking=True` H2D -> NS -> D2H) the instant its prep completes.
          * Chunk-parallel Host FP32 AdamW (disjoint `2**20` slices of `embed.weight` + 1D norms) runs
            concurrently with TPU NS and immediately starts `embed.weight` (384 MiB) H2D before NS D2H ends.
          * Once NS completes and passes finite validation, worker pool applies FP32 master weight updates
            + cache-hot BF16 staging per batch while main thread streams `p.copy_(buf, non_blocking=True)`.
          * Fused `torch._foreach_zero_` replaces 128 per-tensor `zero_()` launches.
    """

    def __init__(
        self,
        masters: list[tuple[str, torch.Tensor]],
        working: list[tuple[str, torch.Tensor]],
        backend: Any,
        *,
        host_workers: int = 8,
        adamw_workers: int = 4,
        mlp_bucket_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.adamw_workers = max(1, int(adamw_workers))
        self.mlp_bucket_size = int(mlp_bucket_size) if mlp_bucket_size is not None else None
        super().__init__(masters, working, backend, host_workers=host_workers, **kwargs)

        # Optional smaller MLP bucket size (e.g. B=2 for 8192/8960) to trim compiled NS graph HBM
        if self.mlp_bucket_size is not None:
            canon_groups: dict[tuple[int, int], list[tuple[int, str, torch.Tensor, bool]]] = {}
            for idx, (name, w) in enumerate(self.named):
                if self.muon[name]:
                    r, c = w.shape
                    tall = r > c
                    cshape = (c, r) if tall else (r, c)
                    canon_groups.setdefault(cshape, []).append((idx, name, w, tall))
            self._ns_batches = []
            for cshape, items in canon_groups.items():
                if cshape[1] >= 8192:
                    bsize = self.mlp_bucket_size
                elif cshape[0] == cshape[1]:
                    bsize = self.square_bucket_size
                else:
                    bsize = self.rect_bucket_size
                for lo in range(0, len(items), bsize):
                    chunk = items[lo : lo + bsize]
                    buf = torch.empty((len(chunk), cshape[0], cshape[1]), dtype=torch.bfloat16, device="cpu")
                    self._ns_batches.append((buf, chunk))

        # LPT scheduling: largest batches first so 70 MiB MLP matrices enter NS and H2D earliest
        self._ns_batches.sort(key=lambda item: item[0].numel(), reverse=True)

    @torch.no_grad()
    def _zero_accumulators_fast(self) -> None:
        for _, p in self.device_named:
            p.grad = None
        try:
            torch._foreach_zero_(self._acc_list)
        except Exception:
            for buf in self._acc_list:
                buf.zero_()
        self.accumulated = 0

    def _run_host_adamw_parallel(
        self,
        grads: list[torch.Tensor],
        clip: float,
        lr: float,
        bc1: float,
        bc2: float,
        ex_aw: ThreadPoolExecutor | None,
    ) -> list[str]:
        def _chunk_job(
            job: tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, float],
        ) -> None:
            name, w, m, v, g, lo, hi, wd = job
            ws, ms, vs, gs = (x.view(-1)[lo:hi] for x in (w, m, v, g))
            ms.lerp_(gs, 0.1)
            vs.mul_(0.95).addcmul_(gs, gs, value=0.05)
            ws.mul_(1.0 - lr * wd)
            ws.add_((-lr / bc1) * ms / (vs.sqrt() / bc2 + 1e-8))
            if not all(bool(torch.isfinite(x).all()) for x in (ms, vs)):
                raise FloatingPointError(f"nonfinite AdamW moment: {name}")

        jobs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, float]] = []
        done: list[str] = []
        for idx, name, w in self._adamw_indices:
            g = grads[idx]
            g.mul_(clip)
            m, v = self.moments[name]
            if v is None:
                raise ValueError("missing AdamW variance")
            wd = 0.1 if w.ndim >= 2 else 0.0
            for lo in range(0, w.numel(), 2**20):
                jobs.append((name, w, m, v, g, lo, lo + 2**20, wd))
            done.append(name)

        if ex_aw is not None and len(jobs) > 1:
            for _ in ex_aw.map(_chunk_job, jobs):
                pass
        else:
            for job in jobs:
                _chunk_job(job)

        for idx, name, w in self._adamw_indices:
            if not bool(torch.isfinite(w).all()):
                raise FloatingPointError(f"nonfinite master: {name}")
            if self._host_sync_bufs[idx] is not w:
                self._host_sync_bufs[idx].copy_(w)
        return done

    @torch.no_grad()
    def update(self, lr: float, *, positions_delta: int, valid_labels: int, guard: Callable[[], None] = lambda: None):
        self._check()
        if (
            self.accumulated <= 0
            or not math.isfinite(lr)
            or lr <= 0
            or positions_delta <= 0
            or valid_labels <= 0
        ):
            raise ValueError("invalid native update group")
        start = time.perf_counter()
        try:
            guard()
            # 1. Transient 1-slab D2H (~2.5s, +0.00 GiB true peak HBM)
            t_d0 = time.perf_counter()
            cat_dev = torch.cat([self.grad_acc[n].detach().reshape(-1) for n, _ in self.named], dim=0)
            cat_cpu = cat_dev.to("cpu", dtype=torch.float32)
            if self.device.type == "cpu":
                cat_cpu = cat_cpu.clone()
            self.sync()
            del cat_dev
            grads = [v.view(sh) for v, sh in zip(cat_cpu.split(self._grad_sizes), self._grad_shapes, strict=True)]
            d2h_s = time.perf_counter() - t_d0

            # 2. Exact original-order global gradient norm
            t_n0 = time.perf_counter()
            if self.host_workers > 1:
                with ThreadPoolExecutor(max_workers=self.host_workers) as ex:
                    sq_list = list(ex.map(lambda g: g.square().sum(), grads))
            else:
                sq_list = [g.square().sum() for g in grads]
            norm = float(torch.stack(sq_list).sum().sqrt())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = time.perf_counter() - t_n0

            adamw_step = self.adamw_step + 1
            bc1 = 1.0 - 0.9**adamw_step
            bc2 = math.sqrt(1.0 - 0.95**adamw_step)

            def _prep_batch(b_idx: int, grad_list: list[torch.Tensor]) -> int:
                dst_batch, chunk = self._ns_batches[b_idx]
                for slot, (idx, name, _w, tall) in enumerate(chunk):
                    g = grad_list[idx]
                    g.mul_(clip)
                    m, _v = self.moments[name]
                    m.mul_(0.95).add_(g)
                    if not bool(torch.isfinite(m).all()):
                        raise FloatingPointError(f"nonfinite Muon momentum: {name}")
                    z_fp32 = m * 0.95
                    z_fp32.add_(g)
                    dst_batch[slot].copy_(z_fp32.T if tall else z_fp32)
                return b_idx

            def _apply_batch(b_idx: int, u_cpu: torch.Tensor) -> list[tuple[int, str]]:
                _dst_batch, chunk = self._ns_batches[b_idx]
                out: list[tuple[int, str]] = []
                for slot, (idx, name, w, tall) in enumerate(chunk):
                    u = u_cpu[slot].T.contiguous() if tall else u_cpu[slot]
                    w.mul_(1.0 - lr * 0.1).add_(
                        u, alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape))
                    )
                    if not bool(torch.isfinite(w).all()):
                        raise FloatingPointError(f"nonfinite master: {name}")
                    if self._host_sync_bufs[idx] is not w:
                        self._host_sync_bufs[idx].copy_(w)
                    out.append((idx, name))
                return out

            # 3. Streamed LPT pipeline: Nesterov prep <-> TPU NS <-> AdamW -> Master update <-> H2D
            #    Uses one bounded ThreadPoolExecutor (avoiding nested OpenMP oversubscription) and starts
            #    Muon master workers BEFORE pushing 384 MiB embed.weight H2D so CPU & PCIe fully overlap.
            updated_names: set[str] = set()
            t_ns0 = time.perf_counter()
            u_batches_cpu: list[torch.Tensor | None] = [None] * len(self._ns_batches)
            n_w = max(1, self.host_workers)
            with ThreadPoolExecutor(max_workers=n_w) as ex:
                prep_futs = [ex.submit(_prep_batch, i, grads) for i in range(len(self._ns_batches))]
                adamw_fut = ex.submit(self._run_host_adamw_parallel, grads, clip, lr, bc1, bc2, None)
                try:
                    for i, pf in enumerate(prep_futs):
                        pf.result()
                        guard()
                        dst_batch, _chunk = self._ns_batches[i]
                        in_dev = dst_batch.to(self.device, non_blocking=True)
                        u_dev = self._bucket_fn(in_dev)
                        del in_dev
                        u_batches_cpu[i] = u_dev.to("cpu", non_blocking=True)
                        del u_dev
                finally:
                    # Ensure AdamW and remaining prep futures finish cleanly before leaving/re-raising
                    adamw_err: BaseException | None = None
                    try:
                        adamw_done = adamw_fut.result()
                    except BaseException as exc:
                        adamw_err = exc
                        adamw_done = []
                    for pf in prep_futs:
                        if not pf.done():
                            with contextlib.suppress(BaseException):
                                pf.result()
                if adamw_err is not None:
                    raise adamw_err
                updated_names.update(adamw_done)

                self.sync()
                ns_s = time.perf_counter() - t_ns0
                del grads, cat_cpu

                for u_cpu in u_batches_cpu:
                    if u_cpu is None or u_cpu.dtype != torch.bfloat16 or not bool(torch.isfinite(u_cpu).all()):
                        raise FloatingPointError("invalid streamed bucket Muon direction")

                # Start Muon master update workers FIRST, then overlap 384 MiB embed/norm H2D + Muon H2D!
                t_h2d0 = time.perf_counter()
                upd_futs = [ex.submit(_apply_batch, i, u_batches_cpu[i]) for i in range(len(self._ns_batches))]
                for idx, _name, _w in self._adamw_indices:
                    self.device_named[idx][1].copy_(self._host_sync_bufs[idx], non_blocking=True)
                for uf in upd_futs:
                    for idx, name in uf.result():
                        if name in updated_names:
                            raise RuntimeError(f"duplicate Muon update: {name}")
                        updated_names.add(name)
                        self.device_named[idx][1].copy_(self._host_sync_bufs[idx], non_blocking=True)
                del u_batches_cpu, upd_futs

            if len(updated_names) != len(self.named):
                raise RuntimeError(f"updated {len(updated_names)} != {len(self.named)} params")

            # Fused accumulator zero + single end execution barrier
            self._zero_accumulators_fast()
            if self.device.type == "tpu":
                _ = float(self.device_named[-1][1].detach().view(-1)[0].float().cpu())
            self.sync()
            h2d_s = time.perf_counter() - t_h2d0
            guard()

            self.global_step += 1
            self.step = self.global_step
            self.adamw_step = adamw_step
            self.muon_step += int(self.placement["muon_tensors"] > 0)
            self.absolute_positions += int(positions_delta)
            return {
                "grad_norm": norm,
                "clip": clip,
                "optimizer_seconds": time.perf_counter() - start,
                "norm_seconds": norm_s,
                "grad_copy_seconds": d2h_s,
                "ns_roundtrip_seconds": ns_s,
                "weight_sync_seconds": h2d_s,
                "muon_dispatches": len(self._ns_batches),
            }
        except Exception:
            self.failed = True
            raise


def make_selective_remat_tpu_loss_fn(
    net: torch.nn.Module,
    *,
    nonremat_steps: frozenset[int] = frozenset({17, 18, 19, 20}),
    head_chunks: int = 2,
    compile_tpu: bool = True,
) -> Any:
    """Opt-in DG-TPU-MUON-05 forward+loss callable with single-shape selective remat & chunked vocab head.

    Exact same Direct-A math as `tpu_backend.make_tpu_loss_fn`, leaving `tpu_backend.py` untouched:
      - `Aleph` `schedule(2, 1)` executes 24 logical block steps (`1` prelude + `2x10` core + `3` coda).
      - Default `nonremat_steps={17, 18, 19, 20}` (`core_last4`) skips remat on the last 4 pass-2
        `core_ff=8960` blocks (keeping all `ff=8192` blocks checkpointed so only one non-remat backward
        graph compiles; saves ~1.4s/group while keeping g2 peak HBM ~13.34 GiB < 13.60 GiB).
      - Splitting the output vocab projection + `loss_sum` into `head_chunks` sequence slices inside one
        compiled head graph trims vocab logit peak HBM while keeping exact `loss_sum` arithmetic.
    """
    from colab10m_xla import loss_sum, norm
    from packing import sdpa_mask
    from restart import schedule
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from tpu_backend import _tpu_block_op, _tpu_head_loss_op

    use_compile = compile_tpu and next(net.parameters()).device.type == "tpu"
    n_ch = max(1, int(head_chunks))

    def _chunked_head_op(
        h: torch.Tensor,
        n_final: torch.Tensor,
        w_embed: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        hn = norm(h, n_final).to(torch.bfloat16)
        w = w_embed.to(torch.bfloat16)
        ch = h.shape[1] // n_ch
        total = None
        for k in range(n_ch):
            lo, hi = k * ch, (k + 1) * ch
            z = F.linear(hn[:, lo:hi], w).float()
            lc = loss_sum(z, y[:, lo:hi])
            total = lc if total is None else total + lc
        return total

    head_target = _tpu_head_loss_op if n_ch == 1 else _chunked_head_op
    block_fn = torch.compile(_tpu_block_op, backend="tpu") if use_compile else _tpu_block_op
    head_fn = torch.compile(head_target, backend="tpu") if use_compile else head_target
    order = list(schedule(2, 1))
    skip_set = frozenset(int(x) for x in nonremat_steps)

    def _fwd_loss(ids: torch.Tensor, pos: torch.Tensor, seg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = net.embed(ids).float()
        mask = sdpa_mask(seg)
        for step_idx, i in enumerate(order):
            blk = net.blocks[i]
            args = (
                h,
                pos,
                mask,
                blk.n1,
                blk.q.weight,
                blk.kp.weight,
                blk.v.weight,
                blk.o.weight,
                blk.n2,
                blk.gate.weight,
                blk.up.weight,
                blk.down.weight,
                blk.h,
                blk.kv,
                blk.k,
            )
            if step_idx in skip_set:
                h = block_fn(*args)
            else:
                h = checkpoint(block_fn, *args, use_reentrant=False, preserve_rng_state=False)
        return head_fn(h, net.norm, net.embed.weight, y)

    return _fwd_loss
