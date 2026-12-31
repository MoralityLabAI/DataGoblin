#!/usr/bin/env python3
"""REI-META-01 Frozen-Base Multi-Adapter LoRA Engine (Zero Base Mutation, Instant Bit-Exact Rollback).

Wraps attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) across mid/late physical layers
(`layers 10..21`) of frozen `Nanbeige4.2-3B` BF16 — targeting sequence-wide K/V and attention routing
so adaptations persist across Pass-1's fresh KV re-reading (`loop_share_kv = False`, per BAE-05).

Guarantees:
  - Base `nn.Linear` weights stay strictly frozen (`requires_grad=False`, never merged in-place!).
  - Setting `active_weights = {}` restores the exact frozen base forward pass (`max_diff == 0.0`).
  - Supports individual training of named adapters AND exact live convex combinations
    `y = base(x) + sum_i w_i * scale * B_i(A_i(x))` without mutating base weights!
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import torch
import torch.nn as nn

TARGET_LAYER_INDICES: tuple[int, ...] = tuple(range(10, 22))
TARGET_PROJECTIONS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
DEFAULT_LORA_RANK: int = 8
DEFAULT_LORA_ALPHA: float = 16.0


class MultiAdapterLoRALinear(nn.Module):
    """Frozen `nn.Linear` base with a registry of small named LoRA adapters & live convex routing."""

    def __init__(self, base_linear: nn.Linear, rank: int = DEFAULT_LORA_RANK, alpha: float = DEFAULT_LORA_ALPHA):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.active_weights: dict[str, float] = {}

    def add_adapter(self, name: str, *, seed: int | None = None) -> None:
        dev = self.base.weight.device
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        a_init = torch.empty((self.rank, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        b_init = torch.zeros((self.out_features, self.rank), dtype=torch.float32)
        self.lora_A[name] = nn.Parameter(a_init.to(dev))
        self.lora_B[name] = nn.Parameter(b_init.to(dev))

    def set_trainable(self, adapter_name: str | None) -> None:
        for p in self.base.parameters():
            p.requires_grad_(False)
        for k, p in self.lora_A.items():
            p.requires_grad_(k == adapter_name)
        for k, p in self.lora_B.items():
            p.requires_grad_(k == adapter_name)

    def set_active_weights(self, weights: dict[str, float]) -> None:
        self.active_weights = {k: float(v) for k, v in weights.items() if abs(float(v)) > 1e-9}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active_weights:
            return out
        x_f = x.float()
        delta = torch.zeros_like(out, dtype=torch.float32)
        for name, w in self.active_weights.items():
            if name not in self.lora_A:
                raise KeyError(f"Adapter {name!r} not registered on MultiAdapterLoRALinear")
            A = self.lora_A[name]
            B = self.lora_B[name]
            delta = delta + (w * self.scaling) * ((x_f @ A.t()) @ B.t())
        return out + delta.to(out.dtype)


class NanbeigeAdapterBank:
    """Manages all MultiAdapterLoRALinear wrappers across frozen Nanbeige4.2-3B (or synthetic fixture)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_indices: tuple[int, ...] = TARGET_LAYER_INDICES,
        projections: tuple[str, ...] = TARGET_PROJECTIONS,
        rank: int = DEFAULT_LORA_RANK,
        alpha: float = DEFAULT_LORA_ALPHA,
    ) -> None:
        self.model = model
        self.layer_indices = tuple(layer_indices)
        self.projections = tuple(projections)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.wrappers: dict[str, MultiAdapterLoRALinear] = {}
        self.adapter_names: list[str] = []
        self._install_wrappers()

    def _install_wrappers(self) -> None:
        # Freeze entire base model strictly!
        for p in self.model.parameters():
            p.requires_grad_(False)

        layers = self.model.model.layers  # type: ignore[union-attr]
        for li in self.layer_indices:
            attn = layers[li].self_attn
            for proj_name in self.projections:
                orig_mod = getattr(attn, proj_name)
                if isinstance(orig_mod, MultiAdapterLoRALinear):
                    wrap = orig_mod
                else:
                    wrap = MultiAdapterLoRALinear(orig_mod, rank=self.rank, alpha=self.alpha)
                    setattr(attn, proj_name, wrap)
                self.wrappers[f"L{li}.{proj_name}"] = wrap

    def add_adapter(self, name: str, *, seed: int = 42, init_from: str | None = None) -> int:
        if name in self.adapter_names:
            raise ValueError(f"Adapter {name!r} already exists")
        total_params = 0
        for idx, (_key, w) in enumerate(sorted(self.wrappers.items())):
            w.add_adapter(name, seed=seed + idx * 17)
            if init_from is not None:
                with torch.no_grad():
                    w.lora_A[name].copy_(w.lora_A[init_from])
                    w.lora_B[name].copy_(w.lora_B[init_from])
            total_params += w.lora_A[name].numel() + w.lora_B[name].numel()
        self.adapter_names.append(name)
        return int(total_params)

    def set_active_weights(self, weights: dict[str, float]) -> None:
        for w in self.wrappers.values():
            w.set_active_weights(weights)

    def rollback_to_base(self) -> None:
        """Disable all adapters immediately -> restores exact frozen base forward pass."""
        self.set_active_weights({})

    def trainable_parameters(self, adapter_name: str) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for _k, w in sorted(self.wrappers.items()):
            w.set_trainable(adapter_name)
            params.append(w.lora_A[adapter_name])
            params.append(w.lora_B[adapter_name])
        return params

    def freeze_all_adapters(self) -> None:
        for w in self.wrappers.values():
            w.set_trainable(None)

    def export_adapter_state_fp16(self, adapter_name: str) -> tuple[dict[str, torch.Tensor], str, int]:
        """Export one adapter's tensors in fp16 along with deterministic SHA-256 and byte count."""
        state: dict[str, torch.Tensor] = {}
        h = hashlib.sha256()
        nbytes = 0
        for key, w in sorted(self.wrappers.items()):
            for tag, p in (("A", w.lora_A[adapter_name]), ("B", w.lora_B[adapter_name])):
                t = p.detach().cpu().to(torch.float16).contiguous()
                k = f"{key}.{tag}"
                state[k] = t
                raw = t.view(torch.uint8).numpy().tobytes()
                h.update(k.encode("utf-8"))
                h.update(raw)
                nbytes += len(raw)
        return state, h.hexdigest(), nbytes

    def hash_frozen_base_weights(self) -> str:
        """SHA-256 over ALL non-LoRA frozen base model parameters (verifies zero base weight mutation!)."""
        h = hashlib.sha256()
        for name, p in sorted(self.model.named_parameters(), key=lambda kv: kv[0]):
            if ".lora_A." in name or ".lora_B." in name:
                continue
            h.update(name.encode("utf-8"))
            t_cpu = p.detach().cpu().contiguous().view(torch.uint8)
            h.update(t_cpu.numpy().tobytes())
        return h.hexdigest()

    def cost_summary(self) -> dict[str, Any]:
        per_adapter_params = sum(
            self.rank * (w.in_features + w.out_features) for w in self.wrappers.values()
        )
        per_tok_macs = sum(
            2 * self.rank * (w.in_features + w.out_features) for w in self.wrappers.values()
        )
        return {
            "wrapped_modules": len(self.wrappers),
            "layer_indices": list(self.layer_indices),
            "projections": list(self.projections),
            "lora_rank": self.rank,
            "lora_alpha": self.alpha,
            "params_per_adapter": int(per_adapter_params),
            "fp16_mb_per_adapter": round(per_adapter_params * 2 / (1024**2), 4),
            "overhead_mflops_per_token_per_loop": round(per_tok_macs / 1e6, 4),
            "overhead_mflops_per_token_2loops": round(2 * per_tok_macs / 1e6, 4),
        }
