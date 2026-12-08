"""Native TorchTPU hybrid optimizer with the CUDA-qualified v2 state contract.

Keep the incumbent TPU foreach accumulation and scalar execution barrier.
One FP32 host gradient copy per group; BF16 Newton-Schulz runs per physical matrix.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch
from optimizer_placement import placement_summary, uses_muon
from muon_variants import VARIANTS, direction_kernel, direction_payload, nesterov_input


class TPUHybridOptimizer:
    """FP32 host masters/moments, native device FP32 accumulators; one update per matrix."""

    def __init__(self, masters, working, backend, *, arm="muon", direction=None, variant="vanilla"):
        self.backend = backend
        self.arm = arm
        if variant not in VARIANTS or (arm == "adamw" and variant != "vanilla"):
            raise ValueError("invalid optimizer/variant combination")
        self.variant = variant
        self.named = list(masters)
        self.device_named = list(working)
        if not self.device_named:
            raise ValueError("empty working parameter list")
        self.device = self.device_named[0][1].device
        if self.device.type != backend.device.type:
            raise ValueError("working model and backend device type differ")
        self.failed = False
        self.global_step = self.adamw_step = self.muon_step = self.step = self.absolute_positions = 0
        self.muon_lr_multiplier = 1.0
        self.accumulated = 0
        self.moments = {}
        self.muon = {}
        self.grad_acc = {}
        if not self.named or len({w.data_ptr() for _, w in self.named}) != len(self.named):
            raise ValueError("empty or aliased master tensors")
        if len({id(p) for _, p in self.device_named}) != len(self.device_named):
            raise ValueError("duplicate working parameter")
        self.placement = placement_summary(((n, w.shape) for n, w in self.named), arm)
        for (name, w), (dev_name, p) in zip(self.named, self.device_named, strict=True):
            if (name != dev_name or w.shape != p.shape or w.dtype != torch.float32
                    or w.device.type != "cpu" or p.device != self.device
                    or (self.device.type == "cpu" and w.data_ptr() == p.data_ptr())):
                raise ValueError(f"master/working mismatch: {name}")
            self.muon[name] = uses_muon(arm, name, w.shape)
            self.moments[name] = (torch.zeros_like(w), None if self.muon[name] else torch.zeros_like(w))
            self.grad_acc[name] = torch.zeros(p.shape, dtype=torch.float32, device=self.device)
        self._acc_list = list(self.grad_acc.values())
        if direction is not None:
            self._direction = direction
        elif self.device.type == "tpu":
            self._direction = torch.compile(direction_kernel(variant), backend="tpu", fullgraph=True, dynamic=False)
        elif self.device.type == "cpu":
            self._direction = direction_kernel(variant)
        else:
            raise ValueError("expected native TorchTPU or explicit CPU fixture")
        self.sync_weights()

    def _check(self):
        if self.failed:
            raise RuntimeError("optimizer invalidated; restore immutable prior checkpoint")

    def clocks(self):
        return dict(global_step=self.global_step, adamw_step=self.adamw_step,
                    muon_step=self.muon_step, absolute_positions=self.absolute_positions,
                    muon_lr_multiplier=self.muon_lr_multiplier)

    def sync(self):
        self.backend.sync()

    def _barrier(self):
        if self.device.type == "tpu":
            _ = float(self._acc_list[-1].detach().view(-1)[0].cpu())
        else:
            self.sync()

    @torch.no_grad()
    def sync_weights(self):
        self._check()
        for (_, w), (_, p) in zip(self.named, self.device_named, strict=True):
            p.copy_(w.to(dtype=p.dtype).to(device=p.device))
        if self.device.type == "tpu":
            _ = float(self.device_named[-1][1].detach().view(-1)[0].float().cpu())
        self.sync()

    @torch.no_grad()
    def zero(self):
        self._check()
        for _, p in self.device_named:
            p.grad = None
        for acc in self._acc_list:
            acc.zero_()
        self.accumulated = 0
        self._barrier()

    @torch.no_grad()
    def accumulate(self):
        self._check()
        try:
            grads = []
            for name, p in self.device_named:
                if p.grad is None:
                    raise ValueError(f"missing gradient: {name}")
                grads.append(p.grad)
            torch._foreach_add_(self._acc_list, grads)
            for _, p in self.device_named:
                p.grad = None
            self.accumulated += 1
            self._barrier()
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def direction(self, x):
        """Host input and result; TPU math explicitly synchronized."""
        u = self._direction(direction_payload(x, self.variant).to(self.device)).cpu()
        self.sync()
        if u.shape != x.shape or u.dtype != torch.bfloat16 or not bool(torch.isfinite(u).all()):
            raise FloatingPointError("invalid Muon direction")
        return u

    @torch.no_grad()
    def update(self, lr, *, positions_delta, valid_labels, guard: Callable[[], None] = lambda: None):
        self._check()
        if (self.accumulated <= 0 or not math.isfinite(lr) or lr <= 0
                or positions_delta <= 0 or valid_labels <= 0):
            raise ValueError("invalid native update group")
        start = time.perf_counter()
        try:
            guard()
            # Preserve incumbent TPU transfer and FP32 square/sum reduction.
            t = time.perf_counter()
            grads = [self.grad_acc[n].detach().to("cpu", dtype=torch.float32) for n, _ in self.named]
            if self.device.type == "cpu":
                grads = [g.clone() for g in grads]
            self.sync()
            d2h_s = time.perf_counter() - t
            t = time.perf_counter()
            norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = time.perf_counter() - t
            adamw_step = self.adamw_step + 1
            bc1 = 1.0 - 0.9**adamw_step
            bc2 = math.sqrt(1.0 - 0.95**adamw_step)
            ns_s = 0.0
            for (name, w), g in zip(self.named, grads, strict=True):
                guard()
                g.mul_(clip)
                m, v = self.moments[name]
                if self.muon[name]:
                    z = nesterov_input(m, g, self.variant)
                    t = time.perf_counter()
                    u = self.direction(z)
                    del z
                    ns_s += time.perf_counter() - t
                    w.mul_(1.0 - lr * 0.1).add_(
                        u, alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape))
                    )
                    del u
                    if not bool(torch.isfinite(m).all()):
                        raise FloatingPointError(f"nonfinite Muon momentum: {name}")
                else:
                    if v is None:
                        raise ValueError("missing AdamW variance")
                    # Flat host chunks bound the tied-embedding arithmetic workspace.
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
            del grads, g
            guard()
            t = time.perf_counter()
            self.sync_weights()
            h2d_s = time.perf_counter() - t
            self.zero()
            self.sync()
            guard()
            self.global_step += 1
            self.step = self.global_step
            self.adamw_step = adamw_step
            self.muon_step += int(self.placement["muon_tensors"] > 0)
            self.absolute_positions += int(positions_delta)
            return dict(grad_norm=norm, clip=clip, optimizer_seconds=time.perf_counter() - start,
                        norm_seconds=norm_s, grad_copy_seconds=d2h_s, ns_roundtrip_seconds=ns_s,
                        weight_sync_seconds=h2d_s,
                        bulk_gradient_bytes=4 * self.placement["parameters"], **self.clocks())
        except Exception:
            self.failed = True
            raise
