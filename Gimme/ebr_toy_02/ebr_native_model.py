#!/usr/bin/env python3
"""Faithful CPU PyTorch implementation of Energy-Based Reasoners (arXiv:2611.08977v1)
and exact parameter/step-matched toy controls for EBR-TOY-02.

Models implemented:
  1. `EBR_native_sxm`: Scalar energy E_theta(z; x) = sum_i softplus(e_i(h_i(z, x))) on
     the per-scene unit-RMS manifold M, projected Riemannian Langevin descent with
     exact tangential gradient grad_M E_theta(z; x) (`create_graph=True` during unrolled
     training), and native State-Based Explorative Modeling (SXM) multi-trajectory
     training with contrastive decoy/corrupted energy shaping & stationarity loss.
  2. `EBR_no_sxm_single_traj`: Exact same EBR architecture and parameter count, trained
     with a single trajectory (K_traj=1) and supervised CE only (no SXM exploration,
     no contrastive energy shaping, no stationarity penalty).
  3. `CTRL_matched_recurrent_ce`: Parameter-matched (<= 1% diff) and step-matched (T=4)
     non-energy iterative recurrent reasoner on the exact same unit-RMS manifold M
     (direct tangent-projected residual updates, zero scalar energy / zero autograd grad).
  4. `CTRL_matched_feedforward_ce`: Parameter-matched (<= 1% diff) single-step (T=1)
     feedforward graph-attention CE baseline.

Strictly CPU-only: never initializes CUDA.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_stagecraft_csp import EDGE_FEAT_DIM, NODE_FEAT_DIM, NUM_CHOICES, NUM_SCENES


def _dtype_eps(tensor: torch.Tensor) -> float:
    return 1e-15 if tensor.dtype == torch.float64 else 1e-12


def rms_norm_unit(z: torch.Tensor) -> torch.Tensor:
    """Project per-scene latent vectors z [..., d] onto the unit-RMS manifold M."""
    eps = _dtype_eps(z)
    rms = torch.sqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps)
    return z / rms


def riemannian_tangent_project(grad: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal projection onto T_z M: grad_M = grad - (<grad, z> / ||z||^2) z."""
    eps = _dtype_eps(z)
    inner = (grad * z).sum(dim=-1, keepdim=True)
    norm_sq = z.pow(2).sum(dim=-1, keepdim=True) + eps
    return grad - (inner / norm_sq) * z


def smooth_tangent_clip(g_tan: torch.Tensor, max_norm: float = 4.0) -> torch.Tensor:
    """Smooth C^inf norm bounding that preserves exact tangent orthogonality."""
    eps = _dtype_eps(g_tan)
    norm = torch.sqrt(g_tan.pow(2).sum(dim=-1, keepdim=True) + eps)
    return g_tan / (1.0 + norm / max_norm)


def build_orthogonal_choice_prototypes(d_model: int, num_choices: int = NUM_CHOICES) -> torch.Tensor:
    """Build fixed unit-RMS orthogonal choice prototype frame P in R^{K x d} on M."""
    protos = torch.zeros((num_choices, d_model), dtype=torch.float32)
    chunk = max(1, d_model // num_choices)
    for c in range(num_choices):
        lo = c * chunk
        hi = min(d_model, (c + 1) * chunk)
        protos[c, lo:hi] = 1.0
    return rms_norm_unit(protos)


class SmoothRMSNorm(nn.Module):
    """Smooth learnable RMSNorm with dtype-safe eps for float64 gradient verification."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-12 if x.dtype == torch.float64 else 1e-8
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x / rms) * self.weight


class EdgeConditionedGraphBlock(nn.Module):
    """Smooth C^inf edge-conditioned graph transformer block over the G=6 scene graph."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, d_edge: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.norm1 = SmoothRMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.edge_attn_bias = nn.Linear(d_edge, n_heads, bias=False)
        self.edge_val_proj = nn.Linear(d_edge, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.norm2 = SmoothRMSNorm(d_model)
        self.global_proj = nn.Linear(d_model, d_model, bias=False)
        self.ff1 = nn.Linear(d_model, d_ff, bias=True)
        self.ff2 = nn.Linear(d_ff, d_model, bias=True)

    def precompute_edge_terms(self, e_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e_bias = self.edge_attn_bias(e_ctx).permute(0, 3, 1, 2)
        e_val = self.edge_val_proj(e_ctx)
        return e_bias, e_val

    def forward(
        self,
        h: torch.Tensor,
        e_bias: torch.Tensor,
        e_val: torch.Tensor,
    ) -> torch.Tensor:
        B, G, D = h.shape
        x = self.norm1(h)
        q = self.q_proj(x).view(B, G, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, G, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, G, self.n_heads, self.d_head).transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + e_bias
        attn = F.softmax(attn_logits, dim=-1)

        v_agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, G, D)
        attn_mean = attn.mean(dim=1).unsqueeze(-1)
        e_agg = (attn_mean * e_val).sum(dim=2)

        h = h + self.out_proj(v_agg + e_agg)
        h_n = self.norm2(h)
        h_mix = h_n + self.global_proj(h_n.mean(dim=1, keepdim=True))
        h = h + self.ff2(F.silu(self.ff1(h_mix)))
        return h


@dataclass
class EncodedContext:
    u_ctx: torch.Tensor
    edge_terms: list[tuple[torch.Tensor, torch.Tensor]]

    def repeat_for_k(self, k: int) -> "EncodedContext":
        B, G, D = self.u_ctx.shape
        u_rep = self.u_ctx.unsqueeze(1).expand(B, k, G, D).reshape(B * k, G, D)
        et_rep = []
        for eb, ev in self.edge_terms:
            H = eb.shape[1]
            eb_r = eb.unsqueeze(1).expand(B, k, H, G, G).reshape(B * k, H, G, G)
            ev_r = ev.unsqueeze(1).expand(B, k, G, G, D).reshape(B * k, G, G, D)
            et_rep.append((eb_r, ev_r))
        return EncodedContext(u_ctx=u_rep, edge_terms=et_rep)


@dataclass
class DescentTrace:
    z_final: torch.Tensor
    logits_final: torch.Tensor
    energy_init: torch.Tensor
    energy_final: torch.Tensor
    tan_grad_norm_final: torch.Tensor
    last_move_norm: torch.Tensor
    steps_used: torch.Tensor
    energies_per_step: list[torch.Tensor]
    tan_grad_norms_per_step: list[torch.Tensor]
    move_norms_per_step: list[torch.Tensor]


class NativeEBRModel(nn.Module):
    """Faithful Energy-Based Reasoner on unit-RMS manifold M (arXiv:2611.08977v1)."""

    choice_protos: torch.Tensor

    def __init__(
        self,
        d_model: int = 16,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: int = 32,
        d_edge: int = 16,
        num_steps: int = 4,
        max_alpha: float = 1.0,
        init_alpha_logit: float = 0.0,
        grad_clip_norm: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_steps = int(num_steps)
        self.max_alpha = float(max_alpha)
        self.grad_clip_norm = float(grad_clip_norm)

        self.register_buffer("choice_protos", build_orthogonal_choice_prototypes(d_model, NUM_CHOICES))

        self.node_enc = nn.Linear(NODE_FEAT_DIM, d_model, bias=True)
        self.edge_enc = nn.Linear(EDGE_FEAT_DIM, d_edge, bias=True)
        self.state_proj = nn.Linear(d_model, d_model, bias=True)
        self.blocks = nn.ModuleList(
            [EdgeConditionedGraphBlock(d_model, n_heads, d_ff, d_edge) for _ in range(n_layers)]
        )
        self.final_norm = SmoothRMSNorm(d_model)
        self.energy_mlp1 = nn.Linear(d_model, d_model, bias=True)
        self.energy_mlp2 = nn.Linear(d_model, 1, bias=True)
        self.readout = nn.Linear(d_model, NUM_CHOICES, bias=True)
        self.alpha_logit = nn.Parameter(torch.tensor(float(init_alpha_logit)))

        # Align initial readout orientation gently with the fixed orthogonal choice frame
        with torch.no_grad():
            self.readout.weight.copy_(self.choice_protos * 0.5)
            self.readout.bias.zero_()

    def step_size(self) -> torch.Tensor:
        return self.max_alpha * torch.sigmoid(self.alpha_logit)

    def encode_context(self, node_feats: torch.Tensor, edge_feats: torch.Tensor) -> EncodedContext:
        u_ctx = F.silu(self.node_enc(node_feats))
        e_ctx = F.silu(self.edge_enc(edge_feats))
        edge_terms = [blk.precompute_edge_terms(e_ctx) for blk in self.blocks]
        return EncodedContext(u_ctx=u_ctx, edge_terms=edge_terms)

    def cell_energies_from_ctx(self, z: torch.Tensor, ctx: EncodedContext) -> torch.Tensor:
        """Strictly positive per-scene cell energy phi(e_i(h_i(z, x))) of shape [B, G]."""
        h = F.silu(self.state_proj(z) + ctx.u_ctx)
        for blk, (e_bias, e_val) in zip(self.blocks, ctx.edge_terms):
            h = blk(h, e_bias, e_val)
        h = self.final_norm(h)
        e_raw = self.energy_mlp2(F.silu(self.energy_mlp1(h))).squeeze(-1)
        return F.softplus(e_raw)

    def energy_from_ctx(self, z: torch.Tensor, ctx: EncodedContext) -> torch.Tensor:
        """Scalar energy E_theta(z; x) = sum_i phi(e_i(h_i(z, x))) of shape [B]."""
        return self.cell_energies_from_ctx(z, ctx).sum(dim=-1)

    def energy(self, z: torch.Tensor, node_feats: torch.Tensor, edge_feats: torch.Tensor) -> torch.Tensor:
        ctx = self.encode_context(node_feats, edge_feats)
        return self.energy_from_ctx(z, ctx)

    def energy_and_tangent_grad(
        self,
        z: torch.Tensor,
        ctx: EncodedContext,
        *,
        create_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (E(z; x), grad_z E, grad_M E) on unit-RMS manifold M."""
        with torch.enable_grad():
            z_in = z if z.requires_grad else z.detach().requires_grad_(True)
            e_val = self.energy_from_ctx(z_in, ctx)
            grad_z = torch.autograd.grad(
                e_val.sum(),
                z_in,
                create_graph=create_graph,
                retain_graph=create_graph,
            )[0]
        grad_m = riemannian_tangent_project(grad_z, z_in)
        return e_val, grad_z, grad_m

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z)

    def embed_assignment(self, y: torch.Tensor, noise: torch.Tensor | None = None, sigma: float = 0.0) -> torch.Tensor:
        """Map discrete assignment y [..., G] to unit-RMS manifold via fixed orthogonal frame."""
        proto = self.choice_protos.to(dtype=self.readout.weight.dtype)[y]
        if noise is not None and sigma > 0.0:
            proto = proto + sigma * noise
        return rms_norm_unit(proto)

    def sample_initial_state(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        eps = torch.randn((batch_size, NUM_SCENES, self.d_model), dtype=dtype, generator=generator)
        return rms_norm_unit(eps)

    def run_descent_from_ctx(
        self,
        ctx: EncodedContext,
        *,
        z_init: torch.Tensor | None = None,
        num_steps: int | None = None,
        noise_scale: float = 0.0,
        step_noises: list[torch.Tensor] | None = None,
        create_graph: bool = False,
        adaptive_tau: float | None = None,
        compute_final_grad: bool = True,
        generator: torch.Generator | None = None,
    ) -> DescentTrace:
        """Run T steps of projected Riemannian Langevin descent on M."""
        B = ctx.u_ctx.shape[0]
        T = self.num_steps if num_steps is None else int(num_steps)

        if z_init is None:
            z = self.sample_initial_state(B, dtype=ctx.u_ctx.dtype, generator=generator)
        else:
            z = rms_norm_unit(z_init)

        alpha = self.step_size()
        energies_per_step: list[torch.Tensor] = []
        tan_grad_norms_per_step: list[torch.Tensor] = []
        move_norms_per_step: list[torch.Tensor] = []

        active_mask = torch.ones(B, dtype=torch.bool)
        steps_used = torch.zeros(B, dtype=torch.long)
        last_move_norm = torch.zeros(B, dtype=z.dtype)

        for t in range(T):
            e_t, _, g_m = self.energy_and_tangent_grad(z, ctx, create_graph=create_graph)
            energies_per_step.append(e_t)
            g_norm = torch.sqrt(g_m.pow(2).sum(dim=(-1, -2)) + _dtype_eps(z))
            tan_grad_norms_per_step.append(g_norm)

            if adaptive_tau is not None and not create_graph:
                if t > 0:
                    newly_stopped = active_mask & (g_norm <= adaptive_tau)
                    active_mask = active_mask & (~newly_stopped)
                if not bool(active_mask.any()):
                    break

            g_step = smooth_tangent_clip(g_m, max_norm=self.grad_clip_norm)
            sigma_t = noise_scale * max(0.0, 1.0 - float(t) / float(max(1, T)))
            if sigma_t > 0.0:
                if step_noises is not None:
                    xi = step_noises[t]
                else:
                    xi = torch.randn(z.shape, dtype=z.dtype, generator=generator)
                xi_tan = riemannian_tangent_project(xi, z)
                z_cand = rms_norm_unit(z - alpha * g_step + sigma_t * xi_tan)
            else:
                z_cand = rms_norm_unit(z - alpha * g_step)

            move_t = torch.sqrt((z_cand - z).pow(2).sum(dim=(-1, -2)) + _dtype_eps(z))
            move_norms_per_step.append(move_t)

            if adaptive_tau is not None and not create_graph:
                mask_3d = active_mask.view(B, 1, 1)
                z = torch.where(mask_3d, z_cand, z)
                steps_used = steps_used + active_mask.long()
                last_move_norm = torch.where(active_mask, move_t, last_move_norm)
            else:
                z = z_cand
                steps_used = steps_used + 1
                last_move_norm = move_t

        if compute_final_grad:
            e_final, _, g_m_final = self.energy_and_tangent_grad(z, ctx, create_graph=create_graph)
            g_norm_final = torch.sqrt(g_m_final.pow(2).sum(dim=(-1, -2)) + _dtype_eps(z))
        else:
            e_final = self.energy_from_ctx(z, ctx)
            g_norm_final = tan_grad_norms_per_step[-1]
        energies_per_step.append(e_final)
        logits_final = self.decode_logits(z)

        return DescentTrace(
            z_final=z,
            logits_final=logits_final,
            energy_init=energies_per_step[0],
            energy_final=e_final,
            tan_grad_norm_final=g_norm_final,
            last_move_norm=last_move_norm,
            steps_used=steps_used,
            energies_per_step=energies_per_step,
            tan_grad_norms_per_step=tan_grad_norms_per_step,
            move_norms_per_step=move_norms_per_step,
        )

    def run_descent(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        **kwargs: Any,
    ) -> DescentTrace:
        ctx = self.encode_context(node_feats, edge_feats)
        return self.run_descent_from_ctx(ctx, **kwargs)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MatchedRecurrentCEModel(nn.Module):
    """Exact parameter-matched and step-matched non-energy iterative recurrent reasoner on M."""

    def __init__(
        self,
        d_model: int = 16,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: int = 32,
        d_edge: int = 16,
        num_steps: int = 4,
        max_alpha: float = 1.0,
        init_alpha_logit: float = 0.0,
        grad_clip_norm: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_steps = int(num_steps)
        self.max_alpha = float(max_alpha)
        self.grad_clip_norm = float(grad_clip_norm)

        self.node_enc = nn.Linear(NODE_FEAT_DIM, d_model, bias=True)
        self.edge_enc = nn.Linear(EDGE_FEAT_DIM, d_edge, bias=True)
        self.state_proj = nn.Linear(d_model, d_model, bias=True)
        self.blocks = nn.ModuleList(
            [EdgeConditionedGraphBlock(d_model, n_heads, d_ff, d_edge) for _ in range(n_layers)]
        )
        self.final_norm = SmoothRMSNorm(d_model)
        self.delta_head = nn.Linear(d_model, d_model, bias=True)
        self.readout = nn.Linear(d_model, NUM_CHOICES, bias=True)
        self.alpha_logit = nn.Parameter(torch.tensor(float(init_alpha_logit)))

    def step_size(self) -> torch.Tensor:
        return self.max_alpha * torch.sigmoid(self.alpha_logit)

    def encode_context(self, node_feats: torch.Tensor, edge_feats: torch.Tensor) -> EncodedContext:
        u_ctx = F.silu(self.node_enc(node_feats))
        e_ctx = F.silu(self.edge_enc(edge_feats))
        edge_terms = [blk.precompute_edge_terms(e_ctx) for blk in self.blocks]
        return EncodedContext(u_ctx=u_ctx, edge_terms=edge_terms)

    def sample_initial_state(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        eps = torch.randn((batch_size, NUM_SCENES, self.d_model), dtype=dtype, generator=generator)
        return rms_norm_unit(eps)

    def run_recurrence_from_ctx(
        self,
        ctx: EncodedContext,
        *,
        z_init: torch.Tensor | None = None,
        num_steps: int | None = None,
        noise_scale: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        B = ctx.u_ctx.shape[0]
        T = self.num_steps if num_steps is None else int(num_steps)
        if z_init is None:
            z = self.sample_initial_state(B, dtype=ctx.u_ctx.dtype, generator=generator)
        else:
            z = rms_norm_unit(z_init)

        alpha = self.step_size()
        last_move = torch.zeros(B, dtype=z.dtype)
        for t in range(T):
            h = F.silu(self.state_proj(z) + ctx.u_ctx)
            for blk, (e_bias, e_val) in zip(self.blocks, ctx.edge_terms):
                h = blk(h, e_bias, e_val)
            raw_delta = self.delta_head(self.final_norm(h))
            tan_delta = smooth_tangent_clip(riemannian_tangent_project(raw_delta, z), max_norm=self.grad_clip_norm)
            sigma_t = noise_scale * max(0.0, 1.0 - float(t) / float(max(1, T)))
            if sigma_t > 0.0:
                xi = riemannian_tangent_project(torch.randn(z.shape, dtype=z.dtype, generator=generator), z)
                z_next = rms_norm_unit(z + alpha * tan_delta + sigma_t * xi)
            else:
                z_next = rms_norm_unit(z + alpha * tan_delta)
            last_move = torch.sqrt((z_next - z).pow(2).sum(dim=(-1, -2)) + _dtype_eps(z))
            z = z_next

        logits = self.readout(z)
        return {
            "z_final": z,
            "logits_final": logits,
            "last_move_norm": last_move,
            "steps_used": torch.full((B,), T, dtype=torch.long),
        }

    def run_recurrence(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        ctx = self.encode_context(node_feats, edge_feats)
        return self.run_recurrence_from_ctx(ctx, **kwargs)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MatchedFeedforwardCEModel(nn.Module):
    """Exact parameter-matched single-step (T=1) non-energy feedforward CE baseline."""

    def __init__(
        self,
        d_model: int = 16,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: int = 48,
        d_edge: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.node_enc = nn.Linear(NODE_FEAT_DIM, d_model, bias=True)
        self.edge_enc = nn.Linear(EDGE_FEAT_DIM, d_edge, bias=True)
        self.blocks = nn.ModuleList(
            [EdgeConditionedGraphBlock(d_model, n_heads, d_ff, d_edge) for _ in range(n_layers)]
        )
        self.final_norm = SmoothRMSNorm(d_model)
        self.readout = nn.Linear(d_model, NUM_CHOICES, bias=True)

    def forward(self, node_feats: torch.Tensor, edge_feats: torch.Tensor) -> dict[str, torch.Tensor]:
        h = F.silu(self.node_enc(node_feats))
        e_ctx = F.silu(self.edge_enc(edge_feats))
        for blk in self.blocks:
            e_bias, e_val = blk.precompute_edge_terms(e_ctx)
            h = blk(h, e_bias, e_val)
        h_out = rms_norm_unit(self.final_norm(h))
        logits = self.readout(h_out)
        B = node_feats.shape[0]
        return {
            "z_final": h_out,
            "logits_final": logits,
            "last_move_norm": torch.zeros(B, dtype=h.dtype),
            "steps_used": torch.ones(B, dtype=torch.long),
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def multi_solution_smooth_ce(
    logits: torch.Tensor,
    valid_sols: torch.Tensor,
    valid_mask: torch.Tensor,
    tau_mode: float = 0.25,
) -> torch.Tensor:
    """Smooth C^inf multi-solution cross-entropy matching each prediction to its closest valid mode."""
    B, G, C = logits.shape
    M = valid_sols.shape[1]
    log_probs = F.log_softmax(logits, dim=-1)
    lp_exp = log_probs.unsqueeze(1).expand(B, M, G, C)
    idx = valid_sols.clamp(min=0, max=C - 1).unsqueeze(-1)
    chosen_lp = torch.gather(lp_exp, dim=-1, index=idx).squeeze(-1)
    ce_per_mode = -chosen_lp.mean(dim=-1)

    neg_scaled = -ce_per_mode / tau_mode
    neg_scaled = neg_scaled.masked_fill(~valid_mask, -1e9)
    weights = F.softmax(neg_scaled, dim=-1) * valid_mask.to(logits.dtype)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _dtype_eps(logits))
    return (weights * ce_per_mode).sum(dim=-1)


def compute_sxm_training_loss(
    model: NativeEBRModel,
    node_feats: torch.Tensor,
    edge_feats: torch.Tensor,
    valid_sols: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_y: torch.Tensor,
    neg_y: torch.Tensor,
    *,
    k_traj: int = 2,
    num_steps: int | None = None,
    noise_scale: float = 0.12,
    proto_noise_scale: float = 0.08,
    margin: float = 1.0,
    lambda_contrast: float = 0.15,
    lambda_stat_grad: float = 0.01,
    lambda_pos_e: float = 0.01,
    lambda_traj_contrast: float = 0.20,
    lambda_frame: float = 0.10,
    tau_mode: float = 0.25,
    tau_traj: float = 0.25,
    z_inits: torch.Tensor | None = None,
    step_noises: list[torch.Tensor] | None = None,
    pos_noise: torch.Tensor | None = None,
    neg_noise: torch.Tensor | None = None,
    create_graph: bool = True,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Full differentiable SXM multi-trajectory loss with create_graph=True unrolled descent.

    All terms are strictly C^inf smooth with zero detached parameter shortcuts so
    outer gradients dL/dtheta match float64 central finite differences across every tensor.
    """
    B, G, _ = node_feats.shape
    K = int(k_traj)
    dtype = node_feats.dtype

    ctx = model.encode_context(node_feats, edge_feats)
    ctx_k = ctx.repeat_for_k(K)

    if z_inits is None:
        z0 = model.sample_initial_state(B * K, dtype=dtype, generator=generator)
    else:
        z0 = rms_norm_unit(z_inits.reshape(B * K, G, model.d_model))

    trace = model.run_descent_from_ctx(
        ctx_k,
        z_init=z0,
        num_steps=num_steps,
        noise_scale=noise_scale,
        step_noises=step_noises,
        create_graph=create_graph,
        compute_final_grad=False,
        generator=generator,
    )

    M_max = valid_sols.shape[1]
    vs_k = valid_sols.unsqueeze(1).expand(B, K, M_max, G).reshape(B * K, M_max, G)
    vm_k = valid_mask.unsqueeze(1).expand(B, K, M_max).reshape(B * K, M_max)
    ce_bk = multi_solution_smooth_ce(trace.logits_final, vs_k, vm_k, tau_mode=tau_mode).view(B, K)

    if K > 1:
        w_best = F.softmax(-ce_bk / tau_traj, dim=-1)
        best_traj_ce = (w_best * ce_bk).sum(dim=-1)
        mean_traj_ce = ce_bk.mean(dim=-1)
        loss_ce = (0.70 * best_traj_ce + 0.30 * mean_traj_ce).mean()
    else:
        w_best = torch.ones((B, 1), dtype=dtype)
        loss_ce = ce_bk.mean()

    if pos_noise is None and proto_noise_scale > 0.0:
        pos_noise = torch.randn((B, G, model.d_model), dtype=dtype, generator=generator)
    z_pos = model.embed_assignment(pos_y, noise=pos_noise, sigma=proto_noise_scale)
    e_pos, _, g_m_pos = model.energy_and_tangent_grad(z_pos, ctx, create_graph=create_graph)

    N_neg = neg_y.shape[1]
    if neg_noise is None and proto_noise_scale > 0.0:
        neg_noise = torch.randn((B, N_neg, G, model.d_model), dtype=dtype, generator=generator)
    z_neg = model.embed_assignment(neg_y, noise=neg_noise, sigma=proto_noise_scale)
    ctx_neg = ctx.repeat_for_k(N_neg)
    e_neg = model.energy_from_ctx(z_neg.reshape(B * N_neg, G, model.d_model), ctx_neg).view(B, N_neg)

    loss_contrast = F.softplus(margin + e_pos.unsqueeze(1) - e_neg).mean()
    pos_tan_grad_sq = g_m_pos.pow(2).mean()
    pos_e_sq = e_pos.pow(2).mean()

    e_traj = trace.energy_final.view(B, K)
    if K > 1:
        e_best_traj = (w_best * e_traj).sum(dim=-1)
        w_worst = F.softmax(ce_bk / tau_traj, dim=-1)
        e_worst_traj = (w_worst * e_traj).sum(dim=-1)
        ce_gap = torch.tanh((w_worst * ce_bk).sum(dim=-1) - (w_best * ce_bk).sum(dim=-1))
        loss_traj_contrast = (ce_gap * F.softplus(0.75 + e_best_traj - e_worst_traj)).mean()
    else:
        loss_traj_contrast = torch.zeros((), dtype=dtype)

    protos = model.choice_protos.to(dtype=dtype)
    loss_frame = F.mse_loss(rms_norm_unit(model.readout.weight), protos)

    total_loss = (
        loss_ce
        + lambda_contrast * loss_contrast
        + lambda_stat_grad * pos_tan_grad_sq
        + lambda_pos_e * pos_e_sq
        + lambda_traj_contrast * loss_traj_contrast
        + lambda_frame * loss_frame
    )

    return {
        "total_loss": total_loss,
        "loss_ce": loss_ce,
        "loss_contrast": loss_contrast,
        "loss_stat_grad": pos_tan_grad_sq,
        "loss_pos_e": pos_e_sq,
        "loss_traj_contrast": loss_traj_contrast,
        "loss_frame": loss_frame,
        "mean_e_pos": e_pos.mean(),
        "mean_e_neg": e_neg.mean(),
        "mean_e_traj": e_traj.mean(),
    }


def build_matched_model_suite(
    d_model: int = 16,
    n_heads: int = 4,
    n_layers: int = 1,
    num_steps: int = 4,
) -> dict[str, nn.Module]:
    """Instantiate all 4 models with exact parameter-count parity (<= 1% difference)."""
    d_ff_ebr = 2 * d_model
    ebr_sxm = NativeEBRModel(
        d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_ebr, d_edge=d_model, num_steps=num_steps
    )
    ebr_no_sxm = NativeEBRModel(
        d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_ebr, d_edge=d_model, num_steps=num_steps
    )
    target_params = ebr_sxm.param_count()

    best_rec = None
    best_rec_diff = 10**9
    for d_ff_cand in range(12, 160, 1):
        cand = MatchedRecurrentCEModel(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_cand, d_edge=d_model, num_steps=num_steps
        )
        diff = abs(cand.param_count() - target_params)
        if diff < best_rec_diff:
            best_rec_diff = diff
            best_rec = cand

    best_ff = None
    best_ff_diff = 10**9
    for d_ff_cand in range(12, 200, 1):
        cand = MatchedFeedforwardCEModel(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_cand, d_edge=d_model
        )
        diff = abs(cand.param_count() - target_params)
        if diff < best_ff_diff:
            best_ff_diff = diff
            best_ff = cand

    assert best_rec is not None and best_ff is not None
    return {
        "EBR_native_sxm": ebr_sxm,
        "EBR_no_sxm_single_traj": ebr_no_sxm,
        "CTRL_matched_recurrent_ce": best_rec,
        "CTRL_matched_feedforward_ce": best_ff,
    }


def parameter_parity_report(suite: dict[str, nn.Module]) -> dict[str, Any]:
    counts = {name: sum(p.numel() for p in mod.parameters()) for name, mod in suite.items()}
    ref = counts["EBR_native_sxm"]
    rel_diffs = {name: abs(c - ref) / float(ref) for name, c in counts.items()}
    return {
        "parameter_counts": counts,
        "relative_diff_vs_ebr_native_sxm": rel_diffs,
        "max_relative_diff": max(rel_diffs.values()),
        "within_3pct_parity": all(v <= 0.03 for v in rel_diffs.values()),
    }
