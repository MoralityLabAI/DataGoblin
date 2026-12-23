"""Unified TPU v5e (torch_xla / torch_tpu) + CUDA + CPU backend and KahanBF16AdamW optimizer.

Colab TPU v5e-1 notes:
  - Provides 1 chip with 16 GB HBM (15.7 GiB usable) and 197 TFLOPS BF16 MXU.
  - Preinstalled `torch_xla` + `libtpu` should NOT be overwritten by pip.
  - Supports both `torch_xla` (lazy XLA graph with explicit sync/mark_step) and native
    `torch_tpu` (`PrivateUse1` `torch.device("tpu")`) automatically.
  - `KahanBF16AdamW` stores BF16 weights + BF16 Kahan compensation residual + BF16 moments
    (`10 B/param` -> `7.01 GiB` static on Qwen3.5-0.8B vs `11.21 GiB` for FP32 AdamW),
    preserving FP32-equivalent small-LR weight updates while leaving ~8.7 GiB HBM headroom
    on 16 GB TPU v5e-1 for `micro_batch_size=4, seq_len=1024`.
"""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class AcceleratorBackend:
    kind: str  # "xla" | "tpu" | "cuda" | "cpu"
    device: torch.device
    device_name: str
    world_size: int = 1
    xla_module: Any = None
    xm_module: Any = None

    @property
    def is_tpu(self) -> bool:
        return self.kind in ("xla", "tpu")


def resolve_backend(requested: str = "auto") -> AcceleratorBackend:
    """Resolve accelerator backend cleanly across Colab TPU v5e, CUDA, and CPU."""
    req = requested.lower().strip()

    if req in ("auto", "xla", "tpu"):
        # 1. Prefer preinstalled torch_xla on Google Colab TPU v5e
        if req in ("auto", "xla", "tpu"):
            try:
                import torch_xla
                import torch_xla.core.xla_model as xm

                dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
                dev_str = str(dev)
                if "xla" in dev_str:
                    hw = "TPU (torch_xla)"
                    with suppress(Exception):
                        hw_type = xm.xla_device_hw(dev)
                        hw = f"TPU {hw_type} (torch_xla)"
                    world = 1
                    with suppress(Exception):
                        world = int(torch_xla.runtime.world_size())
                    return AcceleratorBackend(
                        kind="xla",
                        device=dev,
                        device_name=hw,
                        world_size=world,
                        xla_module=torch_xla,
                        xm_module=xm,
                    )
            except Exception:
                if req == "xla":
                    raise

        # 2. Check native TorchTPU (`torch_tpu`) if installed
        try:
            import torch_tpu  # noqa: F401

            dev = torch.device("tpu")
            return AcceleratorBackend(kind="tpu", device=dev, device_name="TPU (torch_tpu)")
        except Exception as err:
            if req == "tpu":
                raise RuntimeError(
                    "Requested TPU backend, but neither torch_xla nor torch_tpu is available."
                ) from err

    if req in ("auto", "cuda") and torch.cuda.is_available():
        dev = torch.device("cuda")
        return AcceleratorBackend(kind="cuda", device=dev, device_name=torch.cuda.get_device_name(dev))

    return AcceleratorBackend(kind="cpu", device=torch.device("cpu"), device_name="cpu")


def sync_device(backend: AcceleratorBackend) -> None:
    """Synchronize accelerator execution cleanly."""
    if backend.kind == "xla":
        if hasattr(backend.xla_module, "sync"):
            backend.xla_module.sync()
        else:
            backend.xm_module.mark_step()
    elif backend.kind == "tpu":
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()
    elif backend.kind == "cuda":
        torch.cuda.synchronize(backend.device)


def step_optimizer(backend: AcceleratorBackend, optimizer: torch.optim.Optimizer) -> None:
    """Step optimizer and flush XLA graph cleanly when on TPU."""
    if backend.kind == "xla":
        if backend.world_size > 1:
            backend.xm_module.optimizer_step(optimizer, barrier=True)
        else:
            optimizer.step()
            sync_device(backend)
    else:
        optimizer.step()


def autocast_context(backend: AcceleratorBackend, dtype: torch.dtype, *, enabled: bool = True) -> Any:
    """Return appropriate BF16 autocast context manager for XLA, CUDA, or CPU."""
    if not enabled or dtype != torch.bfloat16:
        return nullcontext()
    if backend.kind == "xla":
        return torch.amp.autocast("xla", dtype=torch.bfloat16)
    if backend.kind == "tpu":
        return torch.amp.autocast("tpu", dtype=torch.bfloat16)
    if backend.kind == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def query_peak_memory_mib(backend: AcceleratorBackend) -> float:
    """Return peak accelerator memory in MiB where supported (0.0 if unavailable)."""
    if backend.kind == "cuda":
        return float(torch.cuda.max_memory_allocated(backend.device) / (1024.0 * 1024.0))
    if backend.kind == "xla":
        try:
            info = backend.xm_module.get_memory_info(backend.device)
            peak_b = info.get("peak_bytes_used") or info.get("bytes_used") or 0
            return float(peak_b) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    if backend.kind == "tpu":
        try:
            return float(torch.tpu.max_memory_allocated()) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def reset_peak_memory(backend: AcceleratorBackend) -> None:
    if backend.kind == "cuda":
        torch.cuda.synchronize(backend.device)
        torch.cuda.reset_peak_memory_stats(backend.device)


class KahanBF16AdamW(torch.optim.Optimizer):
    """Pure-PyTorch XLA-friendly Kahan-compensated BF16 AdamW (Zamirai et al. / TorchAO style).

    Maintains BF16 parameters with a BF16 Kahan summation residual `comp` so tiny updates
    (e.g. lr=1.5e-5 where |delta| < BF16 ULP) accumulate cleanly with FP32-equivalent
    precision without storing a full 4-byte FP32 master weight copy.

    Static memory per parameter:
      - param (BF16): 2 B
      - grad (BF16):  2 B
      - comp (BF16):  2 B
      - m (BF16):     2 B
      - v (BF16):     2 B (or 4 B if `v_fp32=True`)
      Total: 10 B/param (7.01 GiB on Qwen3.5-0.8B) or 12 B/param (8.41 GiB with v_fp32=True).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.5e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        v_fp32: bool = False,
    ) -> None:
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "v_fp32": v_fp32,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr_val = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            v_fp32 = bool(group["v_fp32"])

            # Store LR in a persistent 0-D device tensor so cosine LR schedules
            # never embed changing Python float constants into XLA HLO graphs.
            lr_t: torch.Tensor | None = group.get("_lr_tensor")
            lr_synced = False

            for p in group["params"]:
                if p.grad is None:
                    continue
                if lr_t is None or lr_t.device != p.device:
                    lr_t = torch.zeros((), dtype=torch.float32, device=p.device)
                    group["_lr_tensor"] = lr_t
                if not lr_synced:
                    lr_t.copy_(torch.tensor(lr_val, dtype=torch.float32))
                    lr_synced = True
                grad = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    state["exp_avg"] = torch.zeros_like(p, dtype=p.dtype)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32 if v_fp32 else p.dtype)
                    state["kahan_comp"] = torch.zeros_like(p, dtype=p.dtype)

                state["step"].add_(1.0)
                step_t = state["step"]
                m = state["exp_avg"].float()
                v = state["exp_avg_sq"].float()

                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - (beta1**step_t)
                bc2 = 1.0 - (beta2**step_t)
                step_size = lr_t / bc1
                denom = (v.sqrt() / bc2.sqrt()).add_(eps)

                # Compute full FP32 update (AdamW decoupled weight decay + adaptive step)
                p_f = p.float()
                delta = -step_size * (m / denom)
                if wd != 0.0:
                    delta = delta - (lr_t * wd) * p_f

                if p.dtype == torch.bfloat16:
                    # Kahan summation in FP32, storing rounded BF16 param + BF16 compensation residual
                    comp = state["kahan_comp"].float()
                    y = delta - comp
                    t_bf16 = (p_f + y).to(torch.bfloat16)
                    new_comp = (t_bf16.float() - p_f) - y
                    p.copy_(t_bf16)
                    state["kahan_comp"].copy_(new_comp.to(torch.bfloat16))
                else:
                    p.copy_((p_f + delta).to(p.dtype))

                state["exp_avg"].copy_(m.to(state["exp_avg"].dtype))
                state["exp_avg_sq"].copy_(v.to(state["exp_avg_sq"].dtype))

        return loss
