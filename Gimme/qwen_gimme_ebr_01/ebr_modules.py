"""Energy-based and matched ordinary refinement modules for QWEN-GIMME-EBR-01.

Implements:
  - `ScalarEnergyNet`: compact smooth C^inf scalar energy E_phi(z_hat; u_hat) anchored
    to the frozen prelude state u (per LSA-02 dynamical signature & EBR arXiv:2611.08977).
  - `E1EnergyMetaCoda`: single bounded Riemannian energy-gradient step at outer-cycle
    boundaries: P ((A)^r B M_E)^s C.
  - `E2EnergySecondaryLoop`: k-step iterated dynamical energy-gradient loop alternating
    with conventional recurrent reasoning: P ((A)^r (G_E)^k)^s C (both frozen-parent-safe
    augmented and literal replacement variants).
  - `O1OrdinaryMetaCoda` and `O2OrdinarySecondaryLoop`: parameter-matched and
    inference-FLOP-matched ordinary refinement controls (no scalar energy, no grad_h E).
  - `RecurrentQwen35EBRWrapper`: wraps a frozen `RecurrentQwen35ForCausalLM` while
    strictly preserving Qwen3.5 hybrid GatedDeltaNet + FullAttn `VisitIndexedHybridCache`
    semantics and exact zero-init identity parity with the banked Q2 parent.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep

from qwen_gimme_01.recurrent_qwen import UNSUPPORTED_MULTIMODAL_KEYS, RecurrentQwen35ForCausalLM
from qwen_gimme_01.schedules import STAGE_BLOCKS_24L, ExecutionSchedule, VisitSpec
from qwen_gimme_01.visit_cache import VisitIndexedHybridCache, validate_cache_for_schedule
from qwen_gimme_01.xla_delta_rule import use_xla_delta_rule

RMS_EPS = 1e-6


def rms_normalize(x: torch.Tensor, eps: float = RMS_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize along the last dimension to unit RMS sphere while returning the original RMS."""
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms, rms


def project_tangent_rms_sphere(vec: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
    """Project `vec` onto the tangent space of the unit-RMS sphere at `z_hat`."""
    inner = (vec * z_hat).mean(dim=-1, keepdim=True)
    return vec - inner * z_hat


def smooth_rms_clip(vec: torch.Tensor, max_rms: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    """Smooth C^inf norm bounding: RMS(out) < max_rms everywhere."""
    v_rms = torch.sqrt(vec.pow(2).mean(dim=-1, keepdim=True) + eps)
    return vec / (1.0 + v_rms / max_rms)


def retract_rms_sphere(z_hat: torch.Tensor, step_vec: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Retract `z_hat + step_vec` back onto the unit-RMS sphere."""
    z_new = z_hat + step_vec
    rms_new = torch.sqrt(z_new.pow(2).mean(dim=-1, keepdim=True) + eps)
    return z_new / rms_new


@dataclass(frozen=True)
class RefinementStepStats:
    step_idx: int
    energy_before: float | None
    energy_after: float | None
    delta_energy: float | None
    grad_norm: float | None
    tan_grad_norm: float | None
    rel_move: float
    alpha: float


class ScalarEnergyNet(nn.Module):
    """Smooth scalar energy E_phi(z_hat; u_hat) -> scalar per token.

    Uses smooth SiLU nonlinearities so nabla_z E_phi exists everywhere and supports
    second-order autograd (`create_graph=True`) during training.
    """

    def __init__(self, d_model: int, d_energy: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_energy = int(d_energy)
        self.proj_z = nn.Linear(self.d_model, self.d_energy, bias=True)
        self.proj_u = nn.Linear(self.d_model, self.d_energy, bias=False)
        self.hidden = nn.Linear(self.d_energy, self.d_energy, bias=True)
        self.out_head = nn.Linear(self.d_energy, 1, bias=False)
        self._scale = 1.0 / math.sqrt(float(self.d_energy))

        # Small well-conditioned init so initial latent gradients are O(1) and stable.
        nn.init.xavier_uniform_(self.proj_z.weight, gain=0.8)
        nn.init.zeros_(self.proj_z.bias)
        nn.init.xavier_uniform_(self.proj_u.weight, gain=0.8)
        nn.init.xavier_uniform_(self.hidden.weight, gain=0.8)
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.out_head.weight, gain=0.8)

    def forward(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.proj_z(z_hat) + self.proj_u(u_hat))
        q = F.silu(self.hidden(h))
        return self.out_head(q).squeeze(-1) * self._scale

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_single_token_flops(self) -> dict[str, int]:
        """Exact MAC-based FLOPs (2 * MACs) for 1 token: forward E and inference grad_z E."""
        d, e = self.d_model, self.d_energy
        fwd_macs = d * e + d * e + e * e + e
        # Inference gradient dE/dz_hat only backprops through out_head -> hidden -> proj_z
        # (no dE/du_hat and no weight gradients needed at inference time).
        grad_z_macs = e + e * e + e * d
        return {
            "energy_fwd_flops": 2 * fwd_macs,
            "energy_grad_z_flops": 2 * grad_z_macs,
            "total_step_flops": 2 * (fwd_macs + grad_z_macs),
        }


class OrdinaryResidualNet(nn.Module):
    """Ordinary direct residual field f_theta(z_hat; u_hat) -> R^{d_model} (no scalar energy)."""

    def __init__(self, d_model: int, d_hidden: int = 180) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden)
        self.proj_z = nn.Linear(self.d_model, self.d_hidden, bias=True)
        self.proj_u = nn.Linear(self.d_model, self.d_hidden, bias=False)
        self.hidden = nn.Linear(self.d_hidden, self.d_hidden, bias=True)
        self.out_proj = nn.Linear(self.d_hidden, self.d_model, bias=False)

        nn.init.xavier_uniform_(self.proj_z.weight, gain=0.8)
        nn.init.zeros_(self.proj_z.bias)
        nn.init.xavier_uniform_(self.proj_u.weight, gain=0.8)
        nn.init.xavier_uniform_(self.hidden.weight, gain=0.8)
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.8)

    def forward(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.proj_z(z_hat) + self.proj_u(u_hat))
        q = F.silu(self.hidden(h))
        return self.out_proj(q)

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_single_token_flops(self) -> dict[str, int]:
        d, h = self.d_model, self.d_hidden
        fwd_macs = d * h + d * h + h * h + h * d
        return {
            "energy_fwd_flops": 0,
            "energy_grad_z_flops": 0,
            "ordinary_fwd_flops": 2 * fwd_macs,
            "total_step_flops": 2 * fwd_macs,
        }


class _BaseEnergyRefiner(nn.Module):
    """Shared Riemannian energy-gradient descent dynamical operator for E1 (k=1) and E2 (k>=1)."""

    is_energy_based: bool = True

    def __init__(
        self,
        d_model: int,
        *,
        d_energy: int = 256,
        num_steps: int = 1,
        max_step: float = 0.5,
        max_grad_rms: float = 1.0,
        init_alpha_logit: float = -2.0,
        zero_init: bool = False,
        langevin_sigma: float = 0.0,
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.d_model = int(d_model)
        self.d_energy = int(d_energy)
        self.num_steps = int(num_steps)
        self.max_step = float(max_step)
        self.max_grad_rms = float(max_grad_rms)
        self.langevin_sigma = float(langevin_sigma)
        self.energy_net = ScalarEnergyNet(self.d_model, self.d_energy)
        self.alpha_logits = nn.Parameter(torch.full((self.num_steps,), float(init_alpha_logit)))
        self.register_buffer("active_mask", torch.tensor(0.0 if zero_init else 1.0, dtype=torch.float32))

    def set_zero_init(self, zero_init: bool) -> None:
        self.active_mask.fill_(0.0 if zero_init else 1.0)

    def step_alphas(self) -> torch.Tensor:
        return self.max_step * torch.sigmoid(self.alpha_logits) * self.active_mask

    def compute_energy_and_grad(
        self,
        z_hat: torch.Tensor,
        u_hat: torch.Tensor,
        *,
        create_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute scalar E(z_hat; u_hat), raw grad_z E, and Riemannian tangent grad_M E."""
        with torch.enable_grad():
            z_var = z_hat if z_hat.requires_grad else z_hat.detach().requires_grad_(True)
            u_const = u_hat if create_graph else u_hat.detach()
            energy = self.energy_net(z_var, u_const)
            grad = torch.autograd.grad(
                energy.sum(),
                z_var,
                create_graph=create_graph,
                retain_graph=create_graph,
            )[0]
        g_tan = project_tangent_rms_sphere(grad, z_var)
        return energy, grad, g_tan

    def forward(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        *,
        return_trace: bool = False,
        eval_final_energy: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        orig_dtype = h.dtype
        h_f = h.float()
        u_f = u.float()
        z_hat, rms_h = rms_normalize(h_f)
        u_hat, _ = rms_normalize(u_f)

        # Short-circuit exact identity when zero_init active_mask == 0 and no trace needed.
        alphas = self.step_alphas()
        create_graph = bool(self.training and torch.is_grad_enabled())

        z_cur = z_hat
        energies: list[torch.Tensor] = []
        grad_norms: list[torch.Tensor] = []
        tan_grad_norms: list[torch.Tensor] = []
        rel_moves: list[torch.Tensor] = []
        step_alphas_list: list[float] = []

        for step_idx in range(self.num_steps):
            if self.training and self.langevin_sigma > 0.0:
                z_in = z_cur + self.langevin_sigma * torch.randn_like(z_cur)
                z_in, _ = rms_normalize(z_in)
            else:
                z_in = z_cur

            energy, grad, g_tan = self.compute_energy_and_grad(z_in, u_hat, create_graph=create_graph)
            g_bounded = smooth_rms_clip(g_tan, max_rms=self.max_grad_rms)
            alpha_t = alphas[step_idx]
            z_next = retract_rms_sphere(z_in, -alpha_t * g_bounded)

            delta_z = z_next - z_cur
            rel_move = delta_z.pow(2).mean(dim=-1).sqrt() / (z_cur.pow(2).mean(dim=-1).sqrt() + 1e-8)

            energies.append(energy)
            grad_norms.append(grad.pow(2).mean(dim=-1).sqrt())
            tan_grad_norms.append(g_tan.pow(2).mean(dim=-1).sqrt())
            rel_moves.append(rel_move)
            step_alphas_list.append(float(alpha_t.detach().item()))
            z_cur = z_next

        # Evaluate post-update scalar energy for exact delta_E and BLC-16 diagnostics.
        if eval_final_energy or return_trace:
            with torch.set_grad_enabled(create_graph):
                e_final = self.energy_net(z_cur, u_hat)
            energies.append(e_final)
        else:
            e_final = energies[-1]

        # Exact bitwise 0.0 identity when active_mask == 0 (zero_init=True).
        h_out = h_f + self.active_mask * (z_cur - z_hat) * rms_h.detach()
        h_out = h_out.to(dtype=orig_dtype)

        info: dict[str, Any] = {
            "is_energy_based": True,
            "num_steps": self.num_steps,
            "energy_before": energies[0],
            "energy_after": e_final,
            "delta_energy": e_final - energies[0],
            "grad_norm_last": grad_norms[-1],
            "tan_grad_norm_last": tan_grad_norms[-1],
            "rel_move_last": rel_moves[-1],
            "rel_move_total": (z_cur - z_hat).pow(2).mean(dim=-1).sqrt(),
            "step_alphas": step_alphas_list,
        }
        if return_trace:
            info["energy_trace"] = torch.stack([e.detach() for e in energies], dim=-1)
            info["grad_norm_trace"] = torch.stack([g.detach() for g in grad_norms], dim=-1)
            info["tan_grad_norm_trace"] = torch.stack([g.detach() for g in tan_grad_norms], dim=-1)
            info["rel_move_trace"] = torch.stack([r.detach() for r in rel_moves], dim=-1)
        return h_out, info

    def accounting_summary(self, *, num_outer_cycles: int = 2) -> dict[str, Any]:
        step_flops = self.energy_net.exact_single_token_flops()
        total_steps = self.num_steps * num_outer_cycles
        return {
            "is_energy_based": True,
            "d_model": self.d_model,
            "d_hidden": self.d_energy,
            "steps_per_cycle": self.num_steps,
            "outer_cycles": num_outer_cycles,
            "total_refinement_steps": total_steps,
            "unique_parameters": sum(p.numel() for p in self.parameters()),
            "applied_parameters_per_token": self.energy_net.exact_param_count() * total_steps,
            "energy_fwd_flops_per_token": step_flops["energy_fwd_flops"] * total_steps,
            "energy_grad_z_flops_per_token": step_flops["energy_grad_z_flops"] * total_steps,
            "ordinary_fwd_flops_per_token": 0,
            "total_inference_flops_per_token": step_flops["total_step_flops"] * total_steps,
        }


class E1EnergyMetaCoda(_BaseEnergyRefiner):
    """E1: Energy Meta-Coda — single bounded energy-gradient step (k=1) at outer-cycle boundary."""

    def __init__(
        self,
        d_model: int,
        *,
        d_energy: int = 256,
        max_step: float = 0.5,
        max_grad_rms: float = 1.0,
        init_alpha_logit: float = -2.0,
        zero_init: bool = False,
    ) -> None:
        super().__init__(
            d_model,
            d_energy=d_energy,
            num_steps=1,
            max_step=max_step,
            max_grad_rms=max_grad_rms,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
            langevin_sigma=0.0,
        )


class E2EnergySecondaryLoop(_BaseEnergyRefiner):
    """E2: Energy Secondary Loop — k-step dynamical operator (G_E)^k with shared E_phi."""

    def __init__(
        self,
        d_model: int,
        *,
        d_energy: int = 256,
        num_steps: int = 4,
        max_step: float = 0.5,
        max_grad_rms: float = 1.0,
        init_alpha_logit: float = -2.0,
        zero_init: bool = False,
        langevin_sigma: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            d_energy=d_energy,
            num_steps=num_steps,
            max_step=max_step,
            max_grad_rms=max_grad_rms,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
            langevin_sigma=langevin_sigma,
        )


class _BaseOrdinaryRefiner(nn.Module):
    """Matched ordinary residual refinement control (no scalar energy, no grad_h E)."""

    is_energy_based: bool = False

    def __init__(
        self,
        d_model: int,
        *,
        d_hidden: int = 180,
        num_steps: int = 1,
        max_step: float = 0.5,
        max_update_rms: float = 1.0,
        init_alpha_logit: float = -2.0,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden)
        self.num_steps = int(num_steps)
        self.max_step = float(max_step)
        self.max_update_rms = float(max_update_rms)
        self.residual_net = OrdinaryResidualNet(self.d_model, self.d_hidden)
        self.alpha_logits = nn.Parameter(torch.full((self.num_steps,), float(init_alpha_logit)))
        self.register_buffer("active_mask", torch.tensor(0.0 if zero_init else 1.0, dtype=torch.float32))

    def set_zero_init(self, zero_init: bool) -> None:
        self.active_mask.fill_(0.0 if zero_init else 1.0)

    def step_alphas(self) -> torch.Tensor:
        return self.max_step * torch.sigmoid(self.alpha_logits) * self.active_mask

    def forward(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        *,
        return_trace: bool = False,
        eval_final_energy: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del eval_final_energy
        orig_dtype = h.dtype
        h_f = h.float()
        u_f = u.float()
        z_hat, rms_h = rms_normalize(h_f)
        u_hat, _ = rms_normalize(u_f)

        alphas = self.step_alphas()
        z_cur = z_hat
        rel_moves: list[torch.Tensor] = []
        field_norms: list[torch.Tensor] = []
        step_alphas_list: list[float] = []

        for step_idx in range(self.num_steps):
            delta_raw = self.residual_net(z_cur, u_hat)
            delta_tan = project_tangent_rms_sphere(delta_raw, z_cur)
            delta_bounded = smooth_rms_clip(delta_tan, max_rms=self.max_update_rms)
            alpha_t = alphas[step_idx]
            z_next = retract_rms_sphere(z_cur, alpha_t * delta_bounded)

            rel_move = (z_next - z_cur).pow(2).mean(dim=-1).sqrt() / (z_cur.pow(2).mean(dim=-1).sqrt() + 1e-8)
            rel_moves.append(rel_move)
            field_norms.append(delta_tan.pow(2).mean(dim=-1).sqrt())
            step_alphas_list.append(float(alpha_t.detach().item()))
            z_cur = z_next

        h_out = h_f + self.active_mask * (z_cur - z_hat) * rms_h.detach()
        h_out = h_out.to(dtype=orig_dtype)

        info: dict[str, Any] = {
            "is_energy_based": False,
            "num_steps": self.num_steps,
            "energy_before": None,
            "energy_after": None,
            "delta_energy": None,
            "grad_norm_last": None,
            "tan_grad_norm_last": field_norms[-1],
            "rel_move_last": rel_moves[-1],
            "rel_move_total": (z_cur - z_hat).pow(2).mean(dim=-1).sqrt(),
            "step_alphas": step_alphas_list,
        }
        if return_trace:
            info["rel_move_trace"] = torch.stack([r.detach() for r in rel_moves], dim=-1)
            info["field_norm_trace"] = torch.stack([g.detach() for g in field_norms], dim=-1)
        return h_out, info

    def accounting_summary(self, *, num_outer_cycles: int = 2) -> dict[str, Any]:
        step_flops = self.residual_net.exact_single_token_flops()
        total_steps = self.num_steps * num_outer_cycles
        return {
            "is_energy_based": False,
            "d_model": self.d_model,
            "d_hidden": self.d_hidden,
            "steps_per_cycle": self.num_steps,
            "outer_cycles": num_outer_cycles,
            "total_refinement_steps": total_steps,
            "unique_parameters": sum(p.numel() for p in self.parameters()),
            "applied_parameters_per_token": self.residual_net.exact_param_count() * total_steps,
            "energy_fwd_flops_per_token": 0,
            "energy_grad_z_flops_per_token": 0,
            "ordinary_fwd_flops_per_token": step_flops["ordinary_fwd_flops"] * total_steps,
            "total_inference_flops_per_token": step_flops["total_step_flops"] * total_steps,
        }


class O1OrdinaryMetaCoda(_BaseOrdinaryRefiner):
    """O1: Matched ordinary boundary meta-coda refinement (k=1; param- or FLOP-matched)."""

    def __init__(
        self,
        d_model: int,
        *,
        d_hidden: int = 180,
        max_step: float = 0.5,
        max_update_rms: float = 1.0,
        init_alpha_logit: float = -2.0,
        zero_init: bool = False,
    ) -> None:
        super().__init__(
            d_model,
            d_hidden=d_hidden,
            num_steps=1,
            max_step=max_step,
            max_update_rms=max_update_rms,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )


class O2OrdinarySecondaryLoop(_BaseOrdinaryRefiner):
    """O2: Matched ordinary iterated secondary refinement loop (k steps; param- or FLOP-matched)."""

    def __init__(
        self,
        d_model: int,
        *,
        d_hidden: int = 180,
        num_steps: int = 4,
        max_step: float = 0.5,
        max_update_rms: float = 1.0,
        init_alpha_logit: float = -2.0,
        zero_init: bool = False,
    ) -> None:
        super().__init__(
            d_model,
            d_hidden=d_hidden,
            num_steps=num_steps,
            max_step=max_step,
            max_update_rms=max_update_rms,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )


def solve_matched_ordinary_width(d_model: int, d_energy: int, *, mode: str) -> int:
    """Compute exact hidden width `d_hidden` for OrdinaryResidualNet to match ScalarEnergyNet.

    - mode == 'param': matches unique parameter count within < 1%.
    - mode == 'flop':  matches inference FLOPs (E_fwd + grad_z E) within < 1%.
    """
    ref = ScalarEnergyNet(d_model, d_energy)
    if mode == "param":
        target = ref.exact_param_count()
        # 3*d*h + h^2 + 2*h ~= target
        best_h = max(8, int(round((-3 * d_model + math.sqrt((3 * d_model) ** 2 + 4 * target)) / 2)))
        return min(
            range(max(8, best_h - 4), best_h + 5),
            key=lambda h: abs(OrdinaryResidualNet(d_model, h).exact_param_count() - target),
        )
    if mode == "flop":
        target = ref.exact_single_token_flops()["total_step_flops"]
        # 2*(3*d*h + h^2) ~= target -> 3*d*h + h^2 ~= target/2
        half_t = target / 2.0
        best_h = max(8, int(round((-3 * d_model + math.sqrt((3 * d_model) ** 2 + 4 * half_t)) / 2)))
        return min(
            range(max(8, best_h - 4), best_h + 5),
            key=lambda h: abs(OrdinaryResidualNet(d_model, h).exact_single_token_flops()["total_step_flops"] - target),
        )
    raise ValueError(f"Unsupported matching mode: {mode!r}")


def build_refinement_module(
    arm_key: str,
    *,
    d_model: int = 1024,
    d_energy: int = 256,
    e2_steps: int = 4,
    max_step: float = 0.5,
    init_alpha_logit: float = -2.0,
    zero_init: bool = False,
) -> nn.Module:
    """Factory for canonical QWEN-GIMME-EBR-01 modules and matched controls."""
    key = arm_key.lower().strip()
    h_param = solve_matched_ordinary_width(d_model, d_energy, mode="param")
    h_flop = solve_matched_ordinary_width(d_model, d_energy, mode="flop")

    if key == "e1":
        return E1EnergyMetaCoda(
            d_model,
            d_energy=d_energy,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    if key == "o1_param":
        return O1OrdinaryMetaCoda(
            d_model,
            d_hidden=h_param,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    if key == "o1_flop":
        return O1OrdinaryMetaCoda(
            d_model,
            d_hidden=h_flop,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    if key == "e2":
        return E2EnergySecondaryLoop(
            d_model,
            d_energy=d_energy,
            num_steps=e2_steps,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    if key == "o2_param":
        return O2OrdinarySecondaryLoop(
            d_model,
            d_hidden=h_param,
            num_steps=e2_steps,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    if key == "o2_flop":
        return O2OrdinarySecondaryLoop(
            d_model,
            d_hidden=h_flop,
            num_steps=e2_steps,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    if key == "o2_deep_ctrl":
        # Parameter-matched to E2, compute-matched via extra ordinary steps (e.g. k=6 for e2_steps=4).
        e_step_flops = ScalarEnergyNet(d_model, d_energy).exact_single_token_flops()["total_step_flops"]
        o_step_flops = OrdinaryResidualNet(d_model, h_param).exact_single_token_flops()["total_step_flops"]
        matched_k = max(e2_steps + 1, int(round((e_step_flops * e2_steps) / o_step_flops)))
        return O2OrdinarySecondaryLoop(
            d_model,
            d_hidden=h_param,
            num_steps=matched_k,
            max_step=max_step,
            init_alpha_logit=init_alpha_logit,
            zero_init=zero_init,
        )
    raise ValueError(f"Unknown refinement arm_key: {arm_key!r}")


def build_e2_replace_schedule(
    layer_types: tuple[str, ...],
    *,
    d_in: int = 2,
    d_out: int = 2,
    k_energy: int = 4,
) -> ExecutionSchedule:
    """Build the literal E2 replacement schedule P4 ((A4)^2 (G_E)^k)^2 C8 (28 physical visits + 2k G_E steps).

    Note: physical layers B4 (8..11) and M4 (12..15) are omitted from the execution graph
    and replaced by the dynamical operator (G_E)^k. This schedule gets its own distinct
    fingerprint so `VisitIndexedHybridCache` refuses any silent cross-schedule cache reuse.
    """
    if len(layer_types) != 24:
        raise ValueError(f"E2 replacement schedule currently targets 24-layer 0.8B profile, got {len(layer_types)}")
    segments: list[tuple[str, str, int, int]] = [("P4", "prelude", 1, 1)]
    for out_idx in range(1, d_out + 1):
        for in_idx in range(1, d_in + 1):
            segments.append(("A4", "inner_core", in_idx, out_idx))
    segments.append(("C8", "terminal_coda", 1, 1))

    visits: list[VisitSpec] = []
    seen: Counter[int] = Counter()
    visit_idx = 0
    for stage_name, role, in_c, out_c in segments:
        blocks = STAGE_BLOCKS_24L[stage_name]
        for pos, phys in enumerate(blocks):
            seen[phys] += 1
            is_exit = pos == len(blocks) - 1
            visits.append(
                VisitSpec(
                    visit_idx=visit_idx,
                    physical_layer_idx=phys,
                    stage=stage_name,
                    stage_role=role,
                    inner_cycle=in_c,
                    outer_cycle=out_c,
                    occurrence_of_physical=seen[phys],
                    layer_type=layer_types[phys],
                    is_stage_exit=is_exit,
                    is_metacoda_exit=(role == "inner_core" and in_c == d_in and is_exit),
                )
            )
            visit_idx += 1

    lsa_word = f"P4 ((A4)^{d_in} (G_E)^{k_energy})^{d_out} C8"
    fp_payload = json.dumps(
        {
            "arm": "E2_REPLACE",
            "d_in": d_in,
            "d_out": d_out,
            "k_energy": k_energy,
            "num_layers": 24,
            "physical_order": [v.physical_layer_idx for v in visits],
            "layer_types": [v.layer_type for v in visits],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return ExecutionSchedule(
        arm="E2_REPLACE",
        lsa_word=lsa_word,
        d_in=d_in,
        d_out=d_out,
        num_physical_layers=24,
        profile="0.8b_24l",
        stage_blocks=STAGE_BLOCKS_24L,
        visits=tuple(visits),
        fingerprint=hashlib.sha256(fp_payload).hexdigest(),
    )


class RecurrentQwen35EBRWrapper(nn.Module):
    """Frozen-parent Qwen3.5 recurrent wrapper supporting E1, E2, O1, O2 with exact cache safety.

    Preserves all 24 physical blocks untouched and frozen (`requires_grad=False`) and maintains
    strict `VisitIndexedHybridCache` (GatedDeltaNet conv/recurrent + FullAttn KV) compatibility.
    Because energy/ordinary refinement is pointwise across sequence positions (conditioned on
    the current token state `h_t` and frozen prelude anchor `u_t`), prefill + incremental
    single-token decode with `use_cache=True` remains numerically equivalent to `use_cache=False`.
    """

    VALID_MODES = ("q2_parent", "e1_metacoda", "e2_secondary_aug", "e2_secondary_replace")

    def __init__(
        self,
        parent: RecurrentQwen35ForCausalLM,
        *,
        mode: str = "e1_metacoda",
        refiner: nn.Module | None = None,
        freeze_parent: bool = True,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {self.VALID_MODES}")
        self.parent = parent
        self.mode = mode
        self.refiner = refiner
        self.config = parent.config

        if freeze_parent:
            for p in self.parent.parameters():
                p.requires_grad_(False)

        if mode == "e2_secondary_replace":
            k_steps = int(getattr(refiner, "num_steps", 4))
            self.schedule = build_e2_replace_schedule(
                tuple(parent.config.layer_types),
                d_in=parent.schedule.d_in,
                d_out=parent.schedule.d_out,
                k_energy=k_steps,
            )
            self.hook_visits = tuple(
                v.visit_idx
                for v in self.schedule.visits
                if v.stage_role == "inner_core" and v.inner_cycle == self.schedule.d_in and v.is_stage_exit
            )
        else:
            self.schedule = parent.schedule
            if mode == "q2_parent":
                self.hook_visits = ()
            elif mode == "e1_metacoda":
                # Outer-cycle boundary right after M4: visits (19, 35) on 24L Q2.
                self.hook_visits = self.schedule.metacoda_exit_visit_indices
            else:
                # e2_secondary_aug: after inner (A4)^2 before slow integrator B4: visits (11, 27).
                self.hook_visits = tuple(
                    v.visit_idx
                    for v in self.schedule.visits
                    if v.stage_role == "inner_core" and v.inner_cycle == self.schedule.d_in and v.is_stage_exit
                )

        if mode != "q2_parent" and refiner is None:
            raise ValueError(f"Mode {mode!r} requires a non-None refiner module.")

        self.prelude_exit_visit = next(
            v.visit_idx for v in self.schedule.visits if v.stage_role == "prelude" and v.is_stage_exit
        )
        self.last_diagnostics: list[dict[str, Any]] = []

    def allocate_cache(self, *, static_max_cache_len: int | None = None) -> VisitIndexedHybridCache:
        return VisitIndexedHybridCache(self.schedule, static_max_cache_len=static_max_cache_len)

    def freeze_audit(self) -> dict[str, Any]:
        parent_trainable = sum(p.numel() for p in self.parent.parameters() if p.requires_grad)
        parent_total = sum(p.numel() for p in set(self.parent.parameters()))
        refiner_trainable = (
            sum(p.numel() for p in self.refiner.parameters() if p.requires_grad) if self.refiner is not None else 0
        )
        return {
            "mode": self.mode,
            "schedule_lsa_word": self.schedule.lsa_word,
            "schedule_fingerprint": self.schedule.fingerprint,
            "hook_visits": list(self.hook_visits),
            "prelude_exit_visit": self.prelude_exit_visit,
            "parent_unique_params": parent_total,
            "parent_trainable_params": parent_trainable,
            "parent_strictly_frozen": parent_trainable == 0,
            "refiner_trainable_params": refiner_trainable,
        }

    def forward_hidden(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        capture_visits: tuple[int, ...] = (),
        capture_last_positions: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Cache | None, dict[int, torch.Tensor]]:
        for bad_key in UNSUPPORTED_MULTIMODAL_KEYS:
            if kwargs.get(bad_key) is not None:
                raise NotImplementedError(f"QWEN-GIMME-EBR-01 is text-only; {bad_key!r} is unsupported.")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

        text_model = self.parent.backbone.model
        if inputs_embeds is None:
            inputs_embeds = text_model.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = bool(self.config.use_cache) and not self.training

        if cache is not None:
            validate_cache_for_schedule(cache, self.schedule)
        elif use_cache:
            cache = self.allocate_cache()

        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            rope_position_ids = position_ids

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)
        use_visit_cache = isinstance(cache, VisitIndexedHybridCache)
        hook_set = set(self.hook_visits)
        capture_set = set(capture_visits)
        captured: dict[int, torch.Tensor] = {}
        prelude_anchor: torch.Tensor | None = None
        self.last_diagnostics = []

        with use_xla_delta_rule(self.parent.xla_delta_rule):
            for visit in self.schedule.visits:
                decoder_layer = text_model.layers[visit.physical_layer_idx]
                layer_mask = causal_mask_mapping[visit.layer_type]
                if use_visit_cache:
                    with cache.visit_scope(visit.visit_idx, visit.physical_layer_idx):
                        hidden_states = decoder_layer(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=layer_mask,
                            position_ids=text_position_ids,
                            cache=cache,
                            use_cache=use_cache,
                            **kwargs,
                        )
                else:
                    hidden_states = decoder_layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=layer_mask,
                        position_ids=text_position_ids,
                        cache=cache,
                        use_cache=use_cache,
                        **kwargs,
                    )

                if visit.visit_idx == self.prelude_exit_visit:
                    prelude_anchor = hidden_states.detach()

                if visit.visit_idx in capture_set:
                    if capture_last_positions is not None:
                        b_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
                        captured[visit.visit_idx] = hidden_states[b_idx, capture_last_positions].detach()
                    else:
                        captured[visit.visit_idx] = hidden_states.detach()

                if visit.visit_idx in hook_set and self.refiner is not None:
                    assert prelude_anchor is not None
                    hidden_states, diag = self.refiner(hidden_states, prelude_anchor, return_trace=False)
                    self.last_diagnostics.append(
                        {
                            "visit_idx": visit.visit_idx,
                            "outer_cycle": visit.outer_cycle,
                            "is_energy_based": bool(diag["is_energy_based"]),
                            "num_steps": int(diag["num_steps"]),
                            "energy_before_mean": (
                                float(diag["energy_before"].detach().mean().item())
                                if diag["energy_before"] is not None
                                else None
                            ),
                            "energy_after_mean": (
                                float(diag["energy_after"].detach().mean().item())
                                if diag["energy_after"] is not None
                                else None
                            ),
                            "tan_grad_norm_mean": float(diag["tan_grad_norm_last"].detach().mean().item()),
                            "rel_move_mean": float(diag["rel_move_last"].detach().mean().item()),
                        }
                    )

        hidden_states = text_model.norm(hidden_states)
        return hidden_states, cache, captured

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        hidden_states, out_cache, _ = self.forward_hidden(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        sliced = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.parent.backbone.lm_head(sliced)
        loss = None
        if labels is not None:
            loss = self.parent.backbone.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=out_cache)
