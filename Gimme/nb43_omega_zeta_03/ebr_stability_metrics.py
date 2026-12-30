"""Exact BPD #468 / TGR #10 / BPD #459 stability audit & positive-scalar gate substitution for DataGoblin EBR grafts.

Implements:
  1. Zero-retraining gate substitution on banked `InterPassEBRModule` checkpoints:
       - `signed_native`: exact trained per-channel signed gate `tanh(gamma_gate)` in `(-1, 1)^d`.
       - `pos_scalar_iso`: exact BPD #468 Stage-3 fix — isotropic positive scalar
         `g_iso = mean(|tanh(gamma_gate)|)` broadcast across all `d` channels (0% negative channels).
       - `pos_diag_abs`: diagnostic intermediate — positive diagonal `|tanh(gamma_gate)|`
         (strips negative signs while retaining per-channel magnitudes).
  2. Trainable positive-scalar gate module `PositiveScalarInterPassEBR` (`g = tanh(p_eps(gamma))`,
     `p_eps(gamma) = 0.5 * (gamma + sqrt(gamma^2 + 4 * eps^2))`, `eps = 2e-4`, matching BPD `nb-ebr-posgate-ab-01`).
  3. Exact vectorized analytic forward-mode JVP (verified `< 1e-12` vs `torch.func.jvp` in `float64`),
     projected `k=32` real Schur non-normality (`Henrici`, `rShD`, `asymD`, `rho`, `||J||_2`,
     finite-horizon Kreiss overshoot `1 <= t <= 12`, contractive fraction), and 8-step outer orbit
     discrete `p`-curvature (`Psi_8^amb`) + outer Lyapunov energy descent / rebound tracking.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg as sp_linalg

from Gimme.nb43_dg_curation_01.interpass_graft import (
    RMS_EPS,
    InterPassEBRModule,
    project_tangent_rms_sphere,
    retract_rms_sphere,
    rms_normalize,
)

POS_GATE_EPS: float = 2e-4
GATE_MODES_EVAL: tuple[str, ...] = ("signed_native", "pos_scalar_iso", "pos_diag_abs")


def smooth_positive_ramp(gamma: torch.Tensor, eps: float = POS_GATE_EPS) -> torch.Tensor:
    """Cancellation-free smooth hyperbolic positive ramp `0.5 * (gamma + sqrt(gamma^2 + 4 eps^2))`."""
    return 0.5 * (gamma + torch.sqrt(gamma.pow(2) + 4.0 * (eps * eps)))


def invert_positive_scalar_gate(target_g: float, eps: float = POS_GATE_EPS) -> float:
    """Exact inverse of `g = tanh(p_eps(gamma))` for `target_g in (0, 1)`."""
    t = max(min(float(target_g), 1.0 - 1e-6), 1e-6)
    y = math.atanh(t)
    # p_eps(gamma) = y  <=>  gamma = y - eps^2 / y
    return y - (eps * eps) / max(y, 1e-9)


def compute_gate_vector(gamma_gate: torch.Tensor, gate_mode: str) -> torch.Tensor:
    """Return the `(d_model,)` residual gate vector for `signed_native`, `pos_scalar_iso`, or `pos_diag_abs`."""
    raw = torch.tanh(gamma_gate)
    if gate_mode == "signed_native":
        return raw
    if gate_mode == "pos_scalar_iso":
        mean_abs = float(raw.abs().mean().item())
        return torch.full_like(raw, mean_abs)
    if gate_mode == "pos_diag_abs":
        return raw.abs()
    raise ValueError(f"Unsupported gate_mode: {gate_mode}")


def apply_zero_shot_gate_substitution(
    mod: InterPassEBRModule,
    gate_mode: str,
) -> tuple[InterPassEBRModule, dict[str, float]]:
    """Return a deep-copied `InterPassEBRModule` with `gamma_gate` substituted without retraining.

    Because `InterPassEBRModule.forward` applies `torch.tanh(self.gamma_gate)`, replacing
    `gamma_gate` by `atanh(g_sub)` executes the EXACT substituted residual map through the
    unmodified `CoupledNanbeige43Graft` inference & KV-cache stack.
    """
    sub = copy.deepcopy(mod)
    with torch.no_grad():
        g_orig = torch.tanh(mod.gamma_gate.detach().float())
        g_new = compute_gate_vector(mod.gamma_gate.detach().float(), gate_mode).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sub.gamma_gate.copy_(torch.atanh(g_new).to(sub.gamma_gate.dtype))
        g_check = torch.tanh(sub.gamma_gate.detach().float())
        info = {
            "orig_neg_frac": round(float((g_orig < 0).float().mean().item()), 6),
            "orig_mean_abs": round(float(g_orig.abs().mean().item()), 6),
            "orig_rms": round(float(g_orig.pow(2).mean().sqrt().item()), 6),
            "sub_neg_frac": round(float((g_check < 0).float().mean().item()), 6),
            "sub_mean": round(float(g_check.mean().item()), 6),
            "sub_mean_abs": round(float(g_check.abs().mean().item()), 6),
            "sub_rms": round(float(g_check.pow(2).mean().sqrt().item()), 6),
            "sub_min": round(float(g_check.min().item()), 6),
            "sub_max": round(float(g_check.max().item()), 6),
        }
    return sub, info


class PositiveScalarInterPassEBR(nn.Module):
    """Trainable `InterPassEBRModule` variant using BPD #468's positive isotropic scalar gate."""

    arm_id = "arm2b_ebr_lm_only_pos_scalar"

    def __init__(
        self,
        d_model: int,
        d_energy: int = 384,
        num_steps: int = 3,
        step_size_init: float = 0.25,
        init_gate_val: float | None = None,
    ) -> None:
        super().__init__()
        base = InterPassEBRModule(
            d_model=d_model, d_energy=d_energy, num_steps=num_steps, step_size_init=step_size_init
        )
        self.d_model = d_model
        self.d_energy = d_energy
        self.num_steps = num_steps
        self.energy_net = base.energy_net
        self.raw_step_sizes = base.raw_step_sizes
        gamma0 = 0.0 if init_gate_val is None else invert_positive_scalar_gate(init_gate_val)
        self.gamma_scalar = nn.Parameter(torch.tensor(gamma0, dtype=torch.float32))

    @classmethod
    def from_signed_state_dict(
        cls,
        state_dict: dict[str, torch.Tensor],
        *,
        d_model: int = 3072,
        d_energy: int = 384,
        num_steps: int = 3,
    ) -> PositiveScalarInterPassEBR:
        mean_abs = float(torch.tanh(state_dict["gamma_gate"].float()).abs().mean().item())
        mod = cls(d_model=d_model, d_energy=d_energy, num_steps=num_steps, init_gate_val=mean_abs)
        filtered = {k: v for k, v in state_dict.items() if k != "gamma_gate"}
        mod.load_state_dict(filtered, strict=False)
        return mod

    def effective_gate_scalar(self) -> torch.Tensor:
        return torch.tanh(smooth_positive_ramp(self.gamma_scalar, POS_GATE_EPS))

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        z = z0
        e0: torch.Tensor | None = None
        alphas = F.softplus(self.raw_step_sizes)
        for k in range(self.num_steps):
            e_k, grad_eucl = self.energy_net.energy_and_grad_analytic(z, u_hat)
            if k == 0:
                e0 = e_k
            grad_riem = float(self.d_model) * grad_eucl
            g_tan = project_tangent_rms_sphere(grad_riem, z)
            g_scale = torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            z = retract_rms_sphere(z, -alphas[k] * (g_tan / g_scale))

        assert e0 is not None
        e_final = self.energy_net.forward_energy(z, u_hat)
        delta_e = e_final - e0
        cos_shift = (z * z0).mean(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta_graft = torch.acos(cos_shift)

        g_pos = self.effective_gate_scalar()
        delta_h = torch.zeros_like(h1_f) if disable_gate else g_pos * r1 * (z - z0)
        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)
        return h1_prime, {
            "e0": e0,
            "e_final": e_final,
            "delta_e": delta_e,
            "theta_graft": theta_graft,
            "rel_delta_h": rel_dh,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Exact Vectorized Analytic Forward-Mode JVP (matches BPD #468 to < 1e-12)
# ---------------------------------------------------------------------------


def _silu_prime_and_second(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.sigmoid(x)
    s1 = s * (1.0 - s)
    sp = s + x * s1
    spp = s1 * (2.0 + x * (1.0 - 2.0 * s))
    return sp, spp


def _rms_norm_jvp(
    x: torch.Tensor, vx: torch.Tensor, eps: float = RMS_EPS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ms = x.pow(2).mean(dim=-1, keepdim=True) + eps
    rms = torch.sqrt(ms)
    z = x / rms
    dot = (vx * x.unsqueeze(1)).mean(dim=-1, keepdim=True)
    v_rms = dot / rms.unsqueeze(1)
    vz = (vx - z.unsqueeze(1) * v_rms) / rms.unsqueeze(1)
    return z, rms, vz, v_rms


def _proj_tangent_jvp(
    g: torch.Tensor, vg: torch.Tensor, z: torch.Tensor, vz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    inner = (g * z).mean(dim=-1, keepdim=True)
    out = g - inner * z
    v_inner = (vg * z.unsqueeze(1) + g.unsqueeze(1) * vz).mean(dim=-1, keepdim=True)
    v_out = vg - v_inner * z.unsqueeze(1) - inner.unsqueeze(1) * vz
    return out, v_out


def _soft_bound_jvp(g: torch.Tensor, vg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ms1 = g.pow(2).mean(dim=-1, keepdim=True) + 1.0
    sc = torch.sqrt(ms1)
    out = g / sc
    dot = (vg * g.unsqueeze(1)).mean(dim=-1, keepdim=True)
    v_sc = dot / sc.unsqueeze(1)
    v_out = (vg - out.unsqueeze(1) * v_sc) / sc.unsqueeze(1)
    return out, v_out


def _mm2d(x3d: torch.Tensor, w2d: torch.Tensor) -> torch.Tensor:
    b, k, d_in = x3d.shape
    return torch.mm(x3d.reshape(b * k, d_in), w2d).view(b, k, w2d.shape[1])


@torch.no_grad()
def exact_ebr_forward_and_jvp(
    mod: InterPassEBRModule | PositiveScalarInterPassEBR,
    h: torch.Tensor,
    u_hat: torch.Tensor,
    V: torch.Tensor,
    *,
    gate_mode: str = "signed_native",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact analytic forward pass and batched JVP for `InterPassEBRModule` / `PositiveScalarInterPassEBR`."""
    net = mod.energy_net
    w_z = net.proj_z.weight
    w_z_t = w_z.T
    w_h = net.hidden.weight
    w_h_t = w_h.T
    w_out = net.out_head.weight.squeeze(0) * net._scale
    u_term = F.linear(u_hat, net.proj_u.weight)
    alphas = F.softplus(mod.raw_step_sizes)

    z0, r1, vz0, vr1 = _rms_norm_jvp(h, V, eps=RMS_EPS)
    z, vz = z0, vz0
    e0: torch.Tensor | None = None

    for k in range(mod.num_steps):
        a = F.linear(z, w_z, net.proj_z.bias) + u_term
        va = _mm2d(vz, w_z_t)
        sp_a, spp_a = _silu_prime_and_second(a)
        ha = F.silu(a)
        vha = va * sp_a.unsqueeze(1)

        b = F.linear(ha, w_h, net.hidden.bias)
        vb = _mm2d(vha, w_h_t)
        sp_b, spp_b = _silu_prime_and_second(b)
        hb = F.silu(b)
        e_k = torch.mv(hb, w_out)
        if k == 0:
            e0 = e_k

        # Analytic gradient dE/dz and its exact JVP (Hessian-vector product)
        d_e_db = w_out * sp_b
        vd_e_db = (w_out * spp_b).unsqueeze(1) * vb

        proj_b = torch.mm(d_e_db, w_h)
        vproj_b = _mm2d(vd_e_db, w_h)

        d_e_da = proj_b * sp_a
        vd_e_da = vproj_b * sp_a.unsqueeze(1) + (proj_b * spp_a).unsqueeze(1) * va

        grad_eucl = torch.mm(d_e_da, w_z)
        vgrad_eucl = _mm2d(vd_e_da, w_z)

        grad_riem = float(mod.d_model) * grad_eucl
        vgrad_riem = float(mod.d_model) * vgrad_eucl

        g_tan, vg_tan = _proj_tangent_jvp(grad_riem, vgrad_riem, z, vz)
        g_bnd, vg_bnd = _soft_bound_jvp(g_tan, vg_tan)

        step = -alphas[k] * g_bnd
        vstep = -alphas[k] * vg_bnd
        z, _, vz, _ = _rms_norm_jvp(z + step, vz + vstep, eps=RMS_EPS)

    assert e0 is not None
    e_final = net.forward_energy(z, u_hat)
    cos_shift = (z * z0).mean(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta_graft = torch.acos(cos_shift)
    stats = {"e0": e0, "e_final": e_final, "delta_e": e_final - e0, "theta_graft": theta_graft}

    if gate_mode == "inner_sphere":
        return z, vz, stats

    if isinstance(mod, PositiveScalarInterPassEBR):
        g_val = float(mod.effective_gate_scalar().detach().item())
        gate = torch.full((mod.d_model,), g_val, dtype=h.dtype, device=h.device)
    else:
        gate = compute_gate_vector(mod.gamma_gate.to(h.dtype), gate_mode)

    out = h + gate * r1 * (z - z0)
    v_out = V + gate.view(1, 1, -1) * (vr1 * (z - z0).unsqueeze(1) + r1.unsqueeze(1) * (vz - vz0))
    return out, v_out, stats


def analyze_projected_jacobians(
    J_batch: np.ndarray,
    *,
    horizon: int = 12,
) -> dict[str, float]:
    """Compute exact BPD #468 / TGR #10 real Schur non-normality & Kreiss overshoot summaries."""
    n_samples, k_sub, _ = J_batch.shape
    eye_k = np.eye(k_sub, dtype=np.float64)

    rho = np.zeros(n_samples)
    op_norm = np.zeros(n_samples)
    henrici = np.zeros(n_samples)
    rel_schur_shear = np.zeros(n_samples)
    rshd = np.zeros(n_samples)
    asymd = np.zeros(n_samples)
    max_jt = np.zeros(n_samples)
    overshoot = np.zeros(n_samples)
    contractive = np.zeros(n_samples)

    for i in range(n_samples):
        m_mat = J_batch[i]
        m_delta = m_mat - eye_k
        t_mat, _ = sp_linalg.schur(m_mat, output="real")
        d_mat = np.zeros_like(t_mat)
        idx = 0
        while idx < k_sub:
            if idx + 1 < k_sub and abs(t_mat[idx + 1, idx]) > 1e-10:
                d_mat[idx : idx + 2, idx : idx + 2] = t_mat[idx : idx + 2, idx : idx + 2]
                idx += 2
            else:
                d_mat[idx, idx] = t_mat[idx, idx]
                idx += 1
        n_mat = t_mat - d_mat

        eigs = np.linalg.eigvals(m_mat)
        r_i = float(np.max(np.abs(eigs)))
        frob_sq = float(np.sum(m_mat**2))
        eig_sq = float(np.sum(np.abs(eigs) ** 2))
        hen_i = math.sqrt(max(0.0, frob_sq - eig_sq))
        nf_i = float(np.linalg.norm(n_mat, ord="fro"))
        mf_i = float(np.linalg.norm(m_mat, ord="fro"))
        mdf_i = float(np.linalg.norm(m_delta, ord="fro"))
        asym_i = float(np.linalg.norm(m_delta - m_delta.T, ord="fro") / (2.0 * max(mdf_i, 1e-12)))

        cur = eye_k.copy()
        best_nrm = 0.0
        best_ov = 0.0
        op1 = 0.0
        for t_step in range(1, horizon + 1):
            cur = cur @ m_mat
            s0 = float(np.linalg.svd(cur, compute_uv=False)[0])
            if t_step == 1:
                op1 = s0
            best_nrm = max(best_nrm, s0)
            best_ov = max(best_ov, s0 / max(1.0, r_i**t_step))

        rho[i] = r_i
        op_norm[i] = op1
        henrici[i] = hen_i
        rel_schur_shear[i] = nf_i / max(mf_i, 1e-12)
        rshd[i] = nf_i / max(mdf_i, 1e-12)
        asymd[i] = asym_i
        max_jt[i] = best_nrm
        overshoot[i] = best_ov
        contractive[i] = 1.0 if r_i < 1.0 else 0.0

    return {
        "n_states": int(n_samples),
        "k_sub": int(k_sub),
        "rho_mean": round(float(np.mean(rho)), 6),
        "op_norm_mean": round(float(np.mean(op_norm)), 6),
        "henrici_mean": round(float(np.mean(henrici)), 6),
        "rel_schur_shear_mean": round(float(np.mean(rel_schur_shear)), 6),
        "rShD_mean": round(float(np.mean(rshd)), 6),
        "asymD_mean": round(float(np.mean(asymd)), 6),
        "max_Jt_norm_1_12_mean": round(float(np.mean(max_jt)), 6),
        "overshoot_clamped_mean": round(float(np.mean(overshoot)), 6),
        "contractive_frac": round(float(np.mean(contractive)), 4),
    }


@torch.no_grad()
def compute_ebr_stability_suite(
    mod: InterPassEBRModule | PositiveScalarInterPassEBR,
    h_states: torch.Tensor,
    h_mid_states: torch.Tensor,
    U_basis: torch.Tensor,
    *,
    gate_mode: str = "signed_native",
    horizon: int = 12,
    orbit_steps: int = 8,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run exact BPD #468 Jacobian non-normality + 8-step outer orbit curvature/energy audit."""
    mod_f64 = copy.deepcopy(mod).to(dtype=torch.float64, device="cpu").eval()
    h = h_states.to(dtype=torch.float64, device="cpu")
    u_hat, _ = rms_normalize(h_mid_states.to(dtype=torch.float64, device="cpu"))
    u_mat = U_basis.to(dtype=torch.float64, device="cpu")
    u_t = u_mat.T
    n_samples = int(h.shape[0])
    k_sub = int(u_mat.shape[1])

    # 1. Exact projected Jacobian J_k(h) = U_k^T DF(h) U_k
    j_batch = np.zeros((n_samples, k_sub, k_sub), dtype=np.float64)
    rel_dhs: list[np.ndarray] = []
    thetas: list[np.ndarray] = []
    for start in range(0, n_samples, batch_size):
        end = min(n_samples, start + batch_size)
        hb = h[start:end]
        ub = u_hat[start:end]
        vb = u_t.unsqueeze(0).expand(end - start, -1, -1)
        ob, jvb, st_b = exact_ebr_forward_and_jvp(mod_f64, hb, ub, vb, gate_mode=gate_mode)
        j_batch[start:end] = _mm2d(jvb, u_mat).transpose(1, 2).numpy()
        dh = ob - hb if gate_mode != "inner_sphere" else ob - rms_normalize(hb)[0]
        base_nrm = torch.linalg.norm(hb, dim=-1).clamp_min(1e-6) if gate_mode != "inner_sphere" else 1.0
        rel_dhs.append((torch.linalg.norm(dh, dim=-1) / base_nrm).numpy())
        thetas.append(st_b["theta_graft"].numpy())

    jac_metrics = analyze_projected_jacobians(j_batch, horizon=horizon)
    jac_metrics["mean_rel_dh"] = round(float(np.mean(np.concatenate(rel_dhs))), 6)
    jac_metrics["mean_theta_graft"] = round(float(np.mean(np.concatenate(thetas))), 6)

    # 2. 8-step iterated outer orbit: discrete p-curvature Psi_8^amb + outer Lyapunov energy trajectory
    cur_h = h.clone() if gate_mode != "inner_sphere" else rms_normalize(h)[0]
    energies = np.zeros((n_samples, orbit_steps + 1), dtype=np.float64)
    step_norms = np.zeros((n_samples, orbit_steps), dtype=np.float64)
    energies[:, 0] = mod_f64.energy_net.forward_energy(rms_normalize(cur_h)[0], u_hat).numpy()

    # Exact linear Taylor forecast h_lin(p) = h_0 + sum_{j=0}^{p-1} DF(h_0)^j (F(h_0) - h_0)
    h1_first: torch.Tensor | None = None
    v_lin: torch.Tensor | None = None
    h_lin = cur_h.clone()

    for t in range(orbit_steps):
        if t == 0:
            # Need exact 1-step delta d0 = F(h_0) - h_0
            dummy_v = torch.zeros((n_samples, 1, h.shape[1]), dtype=torch.float64)
            nxt, _, _ = exact_ebr_forward_and_jvp(mod_f64, cur_h, u_hat, dummy_v, gate_mode=gate_mode)
            h1_first = nxt - cur_h
            v_lin = h1_first.clone()
            h_lin = h_lin + v_lin
        else:
            assert v_lin is not None
            # Advance linear term via exact JVP DF(h_0) v_lin, and advance nonlinear orbit F(cur_h)
            _, jv_lin, _ = exact_ebr_forward_and_jvp(
                mod_f64,
                h if gate_mode != "inner_sphere" else rms_normalize(h)[0],
                u_hat,
                v_lin.unsqueeze(1),
                gate_mode=gate_mode,
            )
            v_lin = jv_lin[:, 0, :]
            h_lin = h_lin + v_lin
            dummy_v = torch.zeros((n_samples, 1, h.shape[1]), dtype=torch.float64)
            nxt, _, _ = exact_ebr_forward_and_jvp(mod_f64, cur_h, u_hat, dummy_v, gate_mode=gate_mode)

        step_norms[:, t] = torch.linalg.norm(nxt - cur_h, dim=-1).numpy()
        cur_h = nxt
        energies[:, t + 1] = mod_f64.energy_net.forward_energy(rms_normalize(cur_h)[0], u_hat).numpy()

    assert h1_first is not None
    d0_norm = torch.linalg.norm(h1_first, dim=-1).numpy() + 1e-12
    psi_8_amb = torch.linalg.norm(cur_h - h_lin, dim=-1).numpy() / d0_norm
    mono_drop = np.all(np.diff(energies, axis=1) <= 1e-9, axis=1).astype(np.float64)
    rebound = (energies[:, -1] > energies[:, 1] + 1e-9).astype(np.float64)
    climb = (energies[:, -1] > energies[:, 0] + 1e-9).astype(np.float64)
    step_contract = step_norms[:, -1] / (step_norms[:, 0] + 1e-12)

    orbit_metrics = {
        "orbit_steps": int(orbit_steps),
        "psi_8_amb_mean": round(float(np.mean(psi_8_amb)), 6),
        "delta_e_step1_mean": round(float(np.mean(energies[:, 1] - energies[:, 0])), 6),
        "delta_e_step8_mean": round(float(np.mean(energies[:, -1] - energies[:, 0])), 6),
        "outer_monotone_drop_frac": round(float(np.mean(mono_drop)), 4),
        "outer_rebound_t8_gt_t1_frac": round(float(np.mean(rebound)), 4),
        "outer_climb_t8_gt_t0_frac": round(float(np.mean(climb)), 4),
        "step_contraction_8_mean": round(float(np.mean(step_contract)), 6),
    }

    if isinstance(mod, PositiveScalarInterPassEBR):
        g_val = float(mod.effective_gate_scalar().detach().item())
        gate_info = {"gate_mode": "pos_scalar_trainable", "neg_frac": 0.0, "mean_abs": round(g_val, 6)}
    elif gate_mode == "inner_sphere":
        gate_info = {"gate_mode": "inner_sphere", "neg_frac": 0.0, "mean_abs": 1.0}
    else:
        gv = compute_gate_vector(mod.gamma_gate.detach().float(), gate_mode)
        gate_info = {
            "gate_mode": gate_mode,
            "neg_frac": round(float((gv < 0).float().mean().item()), 4),
            "mean_abs": round(float(gv.abs().mean().item()), 6),
            "rms": round(float(gv.pow(2).mean().sqrt().item()), 6),
        }

    return {"gate": gate_info, "jacobian_k32": jac_metrics, "orbit_p8": orbit_metrics}


def fit_pca_basis(h_train: torch.Tensor, k_sub: int = 32) -> torch.Tensor:
    """Fit orthonormal top-`k_sub` right singular subspace on train Pass-0 states (float64)."""
    x = h_train.to(dtype=torch.float64, device="cpu")
    x_c = x - x.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(x_c, full_matrices=False)
    return vh[:k_sub].T.contiguous()
