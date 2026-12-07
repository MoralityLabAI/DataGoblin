"""DG-CUDA-02 streamed host optimizer; synthetic qualification only.

No production checkpoint I/O. A failed update invalidates the instance.
"""
from __future__ import annotations

import math
import re
import time

import torch


@torch.no_grad()
def ns_direction(x):
    """Same five BF16 quintic iterations as DG-MUON-01."""
    z = x.to(torch.bfloat16)
    tall = z.shape[0] > z.shape[1]
    if tall:
        z = z.T
    z = z / z.norm().clamp(min=1e-7)
    for _ in range(5):
        a = z @ z.T
        b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
        z = torch.addmm(z, b, z, beta=3.4445)
    return z.T if tall else z


def matrix_role(name, p):
    if re.fullmatch(r"blocks\.\d+\.(q|kp|v|o|up|gate|down)\.weight", name) and p.ndim == 2:
        return True
    if name == "embed.weight" and p.ndim == 2:
        return False
    if (name == "norm.weight" or re.fullmatch(r"blocks\.\d+\.n[12]\.weight", name)) and p.ndim == 1:
        return False
    raise ValueError(f"unexpected parameter identity or shape: {name}")


class StreamedHostOptimizer:
    """FP32 CPU masters/moments, FP32 device accumulators, bounded D2H scratch.

    Masters must be retained from the FP32 source *before* working-weight casts.
    AdamW works in flat chunks; Muon uses one complete physical matrix at a time.
    """

    def __init__(self, masters, working, *, arm, chunk_elements=2**20):
        if arm not in {"adamw", "muon"} or not 1 <= chunk_elements <= 2**22:
            raise ValueError("invalid optimizer or chunk size")
        self.arm = arm
        self.chunk_elements = chunk_elements
        self.named = list(masters)
        self.device_named = list(working)
        if not self.named or len({n for n, _ in self.named}) != len(self.named):
            raise ValueError("empty or duplicate names")
        if len({p.data_ptr() for _, p in self.named}) != len(self.named):
            raise ValueError("duplicate master storage")
        if len({p.data_ptr() for _, p in self.device_named}) != len(self.device_named):
            raise ValueError("duplicate working storage")
        self.moments = {}
        self.grad_acc = {}
        self.muon = {}
        self.step = 0
        self.accumulated = 0
        self.failed = False
        self.device = self.device_named[0][1].device
        for (name, w), (dev_name, p) in zip(self.named, self.device_named, strict=True):
            if (name != dev_name or w.shape != p.shape or w.dtype != torch.float32
                    or w.device.type != "cpu" or p.device != self.device
                    or not w.is_contiguous() or not p.is_contiguous()
                    or (p.device.type == "cpu" and w.data_ptr() == p.data_ptr())):
                raise ValueError(f"master/working mismatch: {name}")
            eligible = matrix_role(name, w)
            self.muon[name] = arm == "muon" and eligible
            self.moments[name] = (torch.zeros_like(w), None if self.muon[name] else torch.zeros_like(w))
            self.grad_acc[name] = torch.zeros_like(p, dtype=torch.float32)
        self.sync_weights()

    def _check(self):
        if self.failed:
            raise RuntimeError("optimizer invalidated; discard and restore a verified prior checkpoint")

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def sync_weights(self):
        self._check()
        for (_, w), (_, p) in zip(self.named, self.device_named, strict=True):
            for lo in range(0, w.numel(), self.chunk_elements):
                hi = lo + self.chunk_elements
                p.view(-1)[lo:hi].copy_(w.view(-1)[lo:hi])
        self.sync()

    @torch.no_grad()
    def zero(self):
        self._check()
        for name, p in self.device_named:
            p.grad = None
            self.grad_acc[name].zero_()
        self.accumulated = 0

    @torch.no_grad()
    def accumulate(self):
        self._check()
        try:
            for name, p in self.device_named:
                if p.grad is None:
                    raise ValueError(f"missing gradient: {name}")
                self.grad_acc[name].add_(p.grad)
                p.grad = None
            self.accumulated += 1
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def update(self, lr, *, guard=lambda: None):
        self._check()
        if self.accumulated <= 0 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("no accumulated gradients or invalid rate")
        start = time.perf_counter()
        grad_copy_s = ns_s = 0.0
        max_grad_bytes = 0
        try:
            guard()
            # Reduce all FP32 gradients before mutating any master or moment.
            # Device reduction order differs from the old CPU square/sum reduction.
            norms = [torch.linalg.vector_norm(self.grad_acc[n]) for n, _ in self.named]
            norm = float(torch.linalg.vector_norm(torch.stack(norms)).cpu())
            if not math.isfinite(norm):
                raise FloatingPointError("nonfinite global gradient norm")
            clip = min(1.0, 1.0 / (norm + 1e-6))
            norm_s = time.perf_counter() - start
            step = self.step + 1
            bc1 = 1.0 - 0.9**step
            bc2 = math.sqrt(1.0 - 0.95**step)
            for name, w in self.named:
                guard()
                acc = self.grad_acc[name]
                m, v = self.moments[name]
                if self.muon[name]:
                    t = time.perf_counter()
                    g = acc.to("cpu", copy=True).mul_(clip)
                    grad_copy_s += time.perf_counter() - t
                    max_grad_bytes = max(max_grad_bytes, g.numel() * g.element_size())
                    m.lerp_(g, 0.05)
                    t = time.perf_counter()
                    u = ns_direction(g.lerp(m, 0.95).to(self.device, dtype=torch.bfloat16)).cpu()
                    self.sync()
                    ns_s += time.perf_counter() - t
                    w.mul_(1.0 - lr * 0.1).add_(u, alpha=-lr * 0.2 * math.sqrt(max(w.shape)))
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
            t = time.perf_counter()
            self.sync_weights()
            h2d_s = time.perf_counter() - t
            self.zero()
            self.sync()
            self.step = step
            return {"grad_norm": norm, "clip": clip, "optimizer_seconds": time.perf_counter() - start,
                    "norm_seconds": norm_s, "grad_copy_seconds": grad_copy_s,
                    "ns_roundtrip_seconds": ns_s, "weight_sync_seconds": h2d_s,
                    "max_single_gradient_copy_bytes": max_grad_bytes}
        except Exception:
            self.failed = True
            raise


def self_test():
    """Reference parity, bounded gradient payload and failure invalidation on CPU."""
    torch.set_num_threads(1)
    torch.manual_seed(137)
    names = ["embed.weight", "blocks.0.q.weight", "blocks.0.up.weight", "norm.weight"]
    initial = [torch.randn(s) for s in ((17, 8), (8, 8), (19, 8), (8,))]
    for arm in ("adamw", "muon"):
        master = [(n, w.clone()) for n, w in zip(names, initial, strict=True)]
        work = [(n, torch.nn.Parameter(w.clone())) for n, w in master]
        opt = StreamedHostOptimizer(master, work, arm=arm, chunk_elements=11)
        reference = [torch.nn.Parameter(w.clone()) for w in initial]
        refs = []
        for name, p in zip(names, reference, strict=True):
            if arm == "muon" and matrix_role(name, p):
                refs.append(torch.optim.Muon([p], lr=2.5e-4, momentum=0.95,
                                             weight_decay=0.1, adjust_lr_fn="match_rms_adamw"))
            else:
                refs.append(torch.optim.AdamW([p], lr=2.5e-4, betas=(0.9, 0.95),
                                              weight_decay=0.1 if p.ndim == 2 else 0.0, foreach=False))
        for _ in range(3):
            opt.zero()
            for _ in range(2):
                for _, p in work:
                    p.grad = torch.randn_like(p)
                opt.accumulate()
            grads = [opt.grad_acc[n].clone() for n in names]
            norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
            for p, g, ref in zip(reference, grads, refs, strict=True):
                p.grad = g * min(1.0, 1.0 / (norm + 1e-6))
                ref.step()
            receipt = opt.update(2.5e-4)
            assert abs(receipt["grad_norm"] - norm) <= 1e-5 * norm
            assert receipt["max_single_gradient_copy_bytes"] <= (19 * 8 * 4 if arm == "muon" else 44)
            for (name, w), (_, p), r, ref in zip(master, work, reference, refs, strict=True):
                torch.testing.assert_close(w, r, atol=2e-7, rtol=1e-6)
                torch.testing.assert_close(w, p, atol=0, rtol=0)
                m, v = opt.moments[name]
                state = ref.state[r]
                torch.testing.assert_close(m, state["momentum_buffer" if v is None else "exp_avg"],
                                           atol=1e-7, rtol=1e-6)
                if v is not None:
                    torch.testing.assert_close(v, state["exp_avg_sq"], atol=1e-7, rtol=1e-6)
        assert opt.step == 3
        before = [w.clone() for _, w in master]
        for _, p in work:
            p.grad = torch.ones_like(p)
        opt.accumulate()
        opt.grad_acc[names[0]].view(-1)[0] = float("nan")
        try:
            opt.update(2.5e-4)
        except FloatingPointError:
            pass
        else:
            raise AssertionError("accepted nonfinite gradient")
        assert opt.failed and opt.step == 3
        for (_, w), old in zip(master, before, strict=True):
            torch.testing.assert_close(w, old, atol=0, rtol=0)
        try:
            opt.zero()
        except RuntimeError:
            pass
        else:
            raise AssertionError("reused invalidated optimizer")
    print("DG-CUDA-02 CPU PASS: 6 reference updates, 24 parameter comparisons, chunk bounds, invalidation")


if __name__ == "__main__":
    self_test()
