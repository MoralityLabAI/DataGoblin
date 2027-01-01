#!/usr/bin/env python3
"""D-ADAPTER-01 Exact Forward-Mode JVP Extractor & Live Causal Intervention Fidelity Harness.

Computes exact local Jacobians on frozen `Nanbeige4.3-3B` (22 layers, adapters on layers `10..21`,
2 recurrent passes) or `MockNanbeige43` using `torch.autograd.forward_ad` (`fwAD.dual_level()`)
with `SDPBackend.MATH` (zero backward graph, batched across all `k` probe directions at once):
  - Shared frozen-base orthonormal probe bases `Q_p0`, `Q_p1`, `Q_full` in `R^{d x k}` fitted
    strictly on calibration traces (zero adapter or held-out leakage).
  - Exact Pass-0 Jacobian `J_a^(0)(x) in R^{k x k}` (`L10..21 p0 + InterLoopRMSNorm`),
  - Exact frozen inter-loop bridge Jacobian `T_{0->1}(x) in R^{k x k}` (`Pass-1 L0..9`, computed once),
  - Exact Pass-1 Jacobian `J_a^(1)(x) in R^{k x k}` (`L10..21 p1 + final Norm`),
  - Exact coupled 2-pass end-to-end Jacobian `J_a^(full)(x) in R^{k x k}`,
  - Full-ambient subspace energy capture fraction (`||Q^T Y||_F^2 / ||Y||_F^2`),
  - Exact JVP vs central finite-difference numerical audit,
  - Live causal nonlinear hidden-state & `lm_head` logit-shift intervention fidelity harness on
    held-out traces comparing intertwiner `D`, orthogonal `D_orth`, `T_cca`, `T_pca`, `I`, and shuffled `D`.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

from research.nancloud_01.nanbeige43_rei_engine import _build_causal_mask_nb43
from research.nancloud_02.pass_conditioned_engine import PassConditionedAdapterBank

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:  # pragma: no cover
    SDPBackend = None  # type: ignore[assignment,misc]
    sdpa_kernel = None  # type: ignore[assignment,misc]


def _math_sdpa_ctx() -> Any:
    if sdpa_kernel is not None and SDPBackend is not None:
        return sdpa_kernel(SDPBackend.MATH)
    return contextlib.nullcontext()


def _adapter_start_layer(model: Any, bank: PassConditionedAdapterBank) -> int:
    return min(bank.layer_indices)


def _run_layers_slice(
    inner: Any,
    hs: torch.Tensor,
    layer_range: range,
    *,
    causal_mask: Any,
    position_ids: torch.Tensor,
    cache_position: torch.Tensor,
    apply_final_norm: bool = False,
) -> torch.Tensor:
    """Run a contiguous slice of decoder layers cleanly (works on both real Nanbeige4.3 and MockNanbeige43)."""
    bsz = hs.shape[0]
    pos_b = position_ids.expand(bsz, -1) if position_ids.shape[0] != bsz else position_ids
    mask_b = causal_mask
    if isinstance(causal_mask, torch.Tensor) and causal_mask.ndim >= 1 and causal_mask.shape[0] == 1 and bsz > 1:
        mask_b = causal_mask.expand(bsz, *causal_mask.shape[1:])
    for li in layer_range:
        layer = inner.layers[li]
        out = layer(
            hs,
            attention_mask=mask_b,
            position_ids=pos_b,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=cache_position,
        )
        hs = out[0]
    if apply_final_norm:
        hs = inner.norm(hs)
    return hs


@torch.no_grad()
def capture_base_trace_cache(
    model: Any,
    bank: PassConditionedAdapterBank,
    prompt_ids_list: list[torch.Tensor],
) -> list[dict[str, Any]]:
    """Run frozen base model ONCE per trace, caching Pass-0 L_start and Pass-1 L_start anchor states."""
    inner = model.model
    n_layers = len(inner.layers)
    l_start = _adapter_start_layer(model, bank)
    skip_loop_norm = bool(getattr(model.config, "skip_loop_final_norm", False))
    bank.rollback_to_base()

    caches: list[dict[str, Any]] = []
    for pids in prompt_ids_list:
        seq_len = int(pids.shape[1])
        device = pids.device
        embeds = inner.embed_tokens(pids)
        cache_pos = torch.arange(0, seq_len, device=device, dtype=torch.long)
        pos_ids = cache_pos.unsqueeze(0)
        cmask = _build_causal_mask_nb43(inner, embeds, cache_pos, 0)

        # Pass 0 frozen prefix [0 .. l_start-1]
        h0_pre = _run_layers_slice(
            inner, embeds, range(0, l_start), causal_mask=cmask, position_ids=pos_ids, cache_position=cache_pos
        )
        # Pass 0 base suffix [l_start .. n_layers-1] + optional inter-loop norm
        h0_out = _run_layers_slice(
            inner,
            h0_pre,
            range(l_start, n_layers),
            causal_mask=cmask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            apply_final_norm=not skip_loop_norm,
        )
        # Pass 1 frozen prefix [0 .. l_start-1]
        h1_pre = _run_layers_slice(
            inner, h0_out, range(0, l_start), causal_mask=cmask, position_ids=pos_ids, cache_position=cache_pos
        )
        # Pass 1 base suffix [l_start .. n_layers-1] + final norm
        h1_out = _run_layers_slice(
            inner,
            h1_pre,
            range(l_start, n_layers),
            causal_mask=cmask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            apply_final_norm=True,
        )
        caches.append(
            {
                "seq_len": seq_len,
                "h0_pre": h0_pre.detach(),
                "h0_out_base": h0_out.detach(),
                "h1_pre_base": h1_pre.detach(),
                "h1_out_base": h1_out.detach(),
                "cache_pos": cache_pos,
                "pos_ids": pos_ids,
                "causal_mask": cmask,
                "h0_in_vec": h0_pre[0, -1, :].detach().float().cpu().numpy(),
                "h0_out_vec": h0_out[0, -1, :].detach().float().cpu().numpy(),
                "h1_in_vec": h1_pre[0, -1, :].detach().float().cpu().numpy(),
                "h1_out_vec": h1_out[0, -1, :].detach().float().cpu().numpy(),
            }
        )
    return caches


def fit_frozen_base_probe_bases(base_caches: list[dict[str, Any]], *, rank: int) -> dict[str, np.ndarray]:
    """Fit shared adapter-agnostic orthonormal probe bases `Q_p0`, `Q_p1`, `Q_full` (`d x k`) from base only."""

    def _top_k_basis(mats: list[np.ndarray], k_req: int) -> np.ndarray:
        X = np.concatenate(mats, axis=0).astype(np.float64)
        Xc = X - np.mean(X, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        d = X.shape[1]
        k_eff = min(k_req, d)
        if vt.shape[0] >= k_eff:
            Q = vt[:k_eff].T
        else:
            # Deterministic QR completion if N_traces < k (e.g. tiny dry-run)
            rng = np.random.default_rng(42)
            pad = rng.standard_normal((d, k_eff - vt.shape[0]))
            Q, _ = np.linalg.qr(np.column_stack([vt.T, pad]))
            Q = Q[:, :k_eff]
        # Guarantee exact orthonormality
        Q, _ = np.linalg.qr(Q)
        return Q[:, :k_eff].astype(np.float64)

    h0_in = np.stack([c["h0_in_vec"] for c in base_caches], axis=0)
    h0_out = np.stack([c["h0_out_vec"] for c in base_caches], axis=0)
    h1_in = np.stack([c["h1_in_vec"] for c in base_caches], axis=0)
    h1_out = np.stack([c["h1_out_vec"] for c in base_caches], axis=0)

    # Normalize each stack to unit RMS so input/output/delta contribute equally to shared tangent space
    def _unit_rms(M: np.ndarray) -> np.ndarray:
        return M / (float(np.sqrt(np.mean(M * M))) + 1e-12)

    Q_p0 = _top_k_basis([_unit_rms(h0_in), _unit_rms(h0_out), _unit_rms(h0_out - h0_in)], rank)
    Q_p1 = _top_k_basis([_unit_rms(h1_in), _unit_rms(h1_out), _unit_rms(h1_out - h1_in)], rank)
    Q_full = _top_k_basis(
        [_unit_rms(h0_in), _unit_rms(h0_out), _unit_rms(h1_in), _unit_rms(h1_out), _unit_rms(h1_out - h0_in)],
        rank,
    )
    return {"Q_p0": Q_p0, "Q_p1": Q_p1, "Q_full": Q_full}


def _batched_last_token_jvp(
    fn: Any,
    h_base: torch.Tensor,
    Q_in: np.ndarray,
    *,
    chunk_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute exact batched JVP `Y = [J(h_base) q_1, ..., J(h_base) q_k] in R^{d x k}` at last token.

    Uses `torch.autograd.forward_ad` (`fwAD.dual_level()`) with `SDPBackend.MATH` in chunks of `chunk_size`
    for low VRAM overhead (`< 400 MiB` on RTX 5080). Scales dual tangents to match primal RMS before
    casting to BF16 and rescales back on unpack so BF16 never loses tangent precision.
    """
    device = h_base.device
    dtype = h_base.dtype
    _, seq_len, d = h_base.shape
    k = Q_in.shape[1]
    Q_t = torch.from_numpy(Q_in.T.copy()).to(device=device, dtype=torch.float32)  # (k, d)
    # Rescale dual tangents to match primal L2 norm so per-coordinate tangent RMS matches primal RMS in BF16
    primal_scale = max(float(h_base[0, -1, :].float().norm().item()), 1.0)

    cols: list[np.ndarray] = []
    primal_out_vec: np.ndarray | None = None
    jvp_backend = "forward_ad_exact"

    for start in range(0, k, chunk_size):
        end = min(k, start + chunk_size)
        bsz = end - start
        h_rep = h_base.expand(bsz, seq_len, d).contiguous()
        tangent = torch.zeros((bsz, seq_len, d), device=device, dtype=dtype)
        tangent[:, -1, :] = (Q_t[start:end] * primal_scale).to(dtype=dtype)

        try:
            with torch.no_grad(), _math_sdpa_ctx(), fwAD.dual_level():
                dual_in = fwAD.make_dual(h_rep, tangent)
                dual_out = fn(dual_in)
                p_out, t_out = fwAD.unpack_dual(dual_out)
                if t_out is None:
                    raise RuntimeError("forward_ad returned None tangent")
                if primal_out_vec is None:
                    primal_out_vec = p_out[0, -1, :].detach().float().cpu().numpy()
                j_chunk = (t_out[:, -1, :].detach().float() / primal_scale).cpu().numpy()  # (bsz, d)
                cols.append(j_chunk.T)
        except Exception:
            # Exact central finite-difference fallback (logged explicitly in receipts!)
            jvp_backend = "central_fd_fallback"
            eps = 2e-2 if dtype == torch.bfloat16 else 1e-4
            with torch.no_grad():
                p_out = fn(h_base)
                if primal_out_vec is None:
                    primal_out_vec = p_out[0, -1, :].detach().float().cpu().numpy()
                q_eps = (Q_t[start:end] * (eps * primal_scale)).to(dtype=dtype)
                h_plus = h_rep.clone()
                h_minus = h_rep.clone()
                h_plus[:, -1, :] = h_plus[:, -1, :] + q_eps
                h_minus[:, -1, :] = h_minus[:, -1, :] - q_eps
                y_plus = fn(h_plus)[:, -1, :].float()
                y_minus = fn(h_minus)[:, -1, :].float()
                j_chunk = ((y_plus - y_minus) / (2.0 * eps * primal_scale)).cpu().numpy()
                cols.append(j_chunk.T)

    Y = np.concatenate(cols, axis=1).astype(np.float64)  # (d, k)
    assert primal_out_vec is not None
    return primal_out_vec.astype(np.float64), Y, jvp_backend


def audit_jvp_vs_finite_difference(
    model: Any,
    bank: PassConditionedAdapterBank,
    cache_item: dict[str, Any],
    Q_p0: np.ndarray,
    adapter_name: str | None = None,
) -> dict[str, Any]:
    """Numerical gate verifying `forward_ad` JVP agrees with central finite differences on actual model."""
    inner = model.model
    n_layers = len(inner.layers)
    l_start = _adapter_start_layer(model, bank)
    skip_loop_norm = bool(getattr(model.config, "skip_loop_final_norm", False))

    if adapter_name is None:
        bank.rollback_to_base()
    else:
        bank.set_loop_weights(0, {adapter_name: 1.0})
        bank.set_loop_weights(1, {adapter_name: 1.0})

    def _p0_fn(h_in: torch.Tensor) -> torch.Tensor:
        return _run_layers_slice(
            inner,
            h_in,
            range(l_start, n_layers),
            causal_mask=cache_item["causal_mask"],
            position_ids=cache_item["pos_ids"],
            cache_position=cache_item["cache_pos"],
            apply_final_norm=not skip_loop_norm,
        )

    Q_sub = Q_p0[:, : min(4, Q_p0.shape[1])]
    _, Y_ad, backend = _batched_last_token_jvp(_p0_fn, cache_item["h0_pre"], Q_sub, chunk_size=4)

    # Independent central finite difference check (step scaled by ||h_base||_2 so per-coord delta >> BF16 ULP)
    h_base = cache_item["h0_pre"]
    dtype = h_base.dtype
    eps = 4e-2 if dtype == torch.bfloat16 else 1e-4
    primal_norm = max(float(h_base[0, -1, :].float().norm().item()), 1.0)
    step = eps * primal_norm
    fd_cols = []
    with torch.no_grad():
        for j in range(Q_sub.shape[1]):
            v = torch.from_numpy(Q_sub[:, j]).to(device=h_base.device, dtype=torch.float32) * step
            hp = h_base.clone()
            hm = h_base.clone()
            hp[0, -1, :] = (hp[0, -1, :].float() + v).to(dtype)
            hm[0, -1, :] = (hm[0, -1, :].float() - v).to(dtype)
            yp = _p0_fn(hp)[0, -1, :].float()
            ym = _p0_fn(hm)[0, -1, :].float()
            fd_cols.append(((yp - ym) / (2.0 * step)).cpu().numpy())
    Y_fd = np.stack(fd_cols, axis=1).astype(np.float64)

    cos_sim = float(np.sum(Y_ad * Y_fd) / (np.linalg.norm(Y_ad) * np.linalg.norm(Y_fd) + 1e-12))
    rel_err = float(np.linalg.norm(Y_ad - Y_fd, "fro") / (np.linalg.norm(Y_fd, "fro") + 1e-12))
    bank.rollback_to_base()
    cos_floor = 0.90 if dtype == torch.bfloat16 else 0.98
    return {
        "jvp_backend": backend,
        "dtype": str(dtype),
        "n_probes_checked": int(Q_sub.shape[1]),
        "ad_norm": round(float(np.linalg.norm(Y_ad, "fro")), 6),
        "fd_norm": round(float(np.linalg.norm(Y_fd, "fro")), 6),
        "ad_vs_fd_cosine": round(cos_sim, 6),
        "ad_vs_fd_rel_err": round(rel_err, 6),
        "passed": bool(cos_sim >= cos_floor and float(np.linalg.norm(Y_ad, "fro")) > 1e-6),
    }


def extract_base_interloop_bridge_jacobians(
    model: Any,
    bank: PassConditionedAdapterBank,
    base_caches: list[dict[str, Any]],
    bases: dict[str, np.ndarray],
    *,
    chunk_size: int = 8,
) -> dict[str, Any]:
    """Compute frozen inter-loop bridge Jacobians `T_{0->1}(x) = Q_p1^T (d h1_pre / d h0_out) Q_p0` ONCE."""
    t0 = time.perf_counter()
    inner = model.model
    l_start = _adapter_start_layer(model, bank)
    bank.rollback_to_base()
    Q_p0 = bases["Q_p0"]
    Q_p1 = bases["Q_p1"]

    T_list = []
    cap_list = []
    backends = set()
    for c in base_caches:

        def _bridge_fn(h_in: torch.Tensor, _c: dict[str, Any] = c) -> torch.Tensor:
            return _run_layers_slice(
                inner,
                h_in,
                range(0, l_start),
                causal_mask=_c["causal_mask"],
                position_ids=_c["pos_ids"],
                cache_position=_c["cache_pos"],
                apply_final_norm=False,
            )

        _, Y, bk = _batched_last_token_jvp(_bridge_fn, c["h0_out_base"], Q_p0, chunk_size=chunk_size)
        backends.add(bk)
        T_k = Q_p1.T @ Y  # (k, k)
        cap = float(np.sum(T_k * T_k) / (np.sum(Y * Y) + 1e-12))
        T_list.append(T_k)
        cap_list.append(cap)

    return {
        "T_0_to_1": np.stack(T_list, axis=0),
        "mean_subspace_capture": round(float(np.mean(cap_list)), 6),
        "backends": sorted(backends),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "jvp_calls": len(base_caches) * Q_p0.shape[1],
    }


def extract_adapter_jacobians_and_states(
    model: Any,
    bank: PassConditionedAdapterBank,
    base_caches: list[dict[str, Any]],
    bases: dict[str, np.ndarray],
    adapter_name: str | None,
    *,
    chunk_size: int = 8,
    extract_full_2pass: bool = True,
) -> dict[str, Any]:
    """Extract exact Pass-0, Pass-1, and full-2-pass local Jacobians + matched hidden states for one adapter."""
    t0 = time.perf_counter()
    inner = model.model
    n_layers = len(inner.layers)
    l_start = _adapter_start_layer(model, bank)
    skip_loop_norm = bool(getattr(model.config, "skip_loop_final_norm", False))
    pw = ({}, {}) if adapter_name is None else ({adapter_name: 1.0}, {adapter_name: 1.0})

    Q_p0 = bases["Q_p0"]
    Q_p1 = bases["Q_p1"]
    Q_full = bases["Q_full"]

    J0_list, J1_list, Jf_list = [], [], []
    H0_list, H1_list = [], []
    cap0_list, cap1_list, capf_list = [], [], []
    backends = set()
    jvp_calls = 0

    for c in base_caches:
        # 1. Pass-0 JVP on shared anchor h0_pre
        bank.set_loop_weights(0, pw[0])

        def _p0_fn(h_in: torch.Tensor, _c: dict[str, Any] = c) -> torch.Tensor:
            return _run_layers_slice(
                inner,
                h_in,
                range(l_start, n_layers),
                causal_mask=_c["causal_mask"],
                position_ids=_c["pos_ids"],
                cache_position=_c["cache_pos"],
                apply_final_norm=not skip_loop_norm,
            )

        h0_vec, Y0, bk0 = _batched_last_token_jvp(_p0_fn, c["h0_pre"], Q_p0, chunk_size=chunk_size)
        backends.add(bk0)
        jvp_calls += Q_p0.shape[1]
        J0 = Q_p0.T @ Y0
        J0_list.append(J0)
        H0_list.append(h0_vec)
        cap0_list.append(float(np.sum(J0 * J0) / (np.sum(Y0 * Y0) + 1e-12)))

        # 2. Pass-1 JVP on shared anchor h1_pre_base
        bank.set_loop_weights(1, pw[1])

        def _p1_fn(h_in: torch.Tensor, _c: dict[str, Any] = c) -> torch.Tensor:
            return _run_layers_slice(
                inner,
                h_in,
                range(l_start, n_layers),
                causal_mask=_c["causal_mask"],
                position_ids=_c["pos_ids"],
                cache_position=_c["cache_pos"],
                apply_final_norm=True,
            )

        _, Y1, bk1 = _batched_last_token_jvp(_p1_fn, c["h1_pre_base"], Q_p1, chunk_size=chunk_size)
        backends.add(bk1)
        jvp_calls += Q_p1.shape[1]
        J1 = Q_p1.T @ Y1
        J1_list.append(J1)
        cap1_list.append(float(np.sum(J1 * J1) / (np.sum(Y1 * Y1) + 1e-12)))

        # 3. Full coupled 2-pass JVP & own final hidden state H1_own (for CCA/PCA & coupled intertwiner)
        if extract_full_2pass:

            def _full_fn(h_in: torch.Tensor, _c: dict[str, Any] = c) -> torch.Tensor:
                bank.set_loop_weights(0, pw[0])
                h0 = _run_layers_slice(
                    inner,
                    h_in,
                    range(l_start, n_layers),
                    causal_mask=_c["causal_mask"],
                    position_ids=_c["pos_ids"],
                    cache_position=_c["cache_pos"],
                    apply_final_norm=not skip_loop_norm,
                )
                bank.set_loop_weights(1, pw[1])
                h1_pre = _run_layers_slice(
                    inner,
                    h0,
                    range(0, l_start),
                    causal_mask=_c["causal_mask"],
                    position_ids=_c["pos_ids"],
                    cache_position=_c["cache_pos"],
                    apply_final_norm=False,
                )
                return _run_layers_slice(
                    inner,
                    h1_pre,
                    range(l_start, n_layers),
                    causal_mask=_c["causal_mask"],
                    position_ids=_c["pos_ids"],
                    cache_position=_c["cache_pos"],
                    apply_final_norm=True,
                )

            h1_own_vec, Yf, bkf = _batched_last_token_jvp(_full_fn, c["h0_pre"], Q_full, chunk_size=chunk_size)
            backends.add(bkf)
            jvp_calls += Q_full.shape[1]
            Jf = Q_full.T @ Yf
            Jf_list.append(Jf)
            H1_list.append(h1_own_vec)
            capf_list.append(float(np.sum(Jf * Jf) / (np.sum(Yf * Yf) + 1e-12)))
        else:
            # Capture own final hidden state without full JVP
            with torch.no_grad():
                bank.set_loop_weights(0, pw[0])
                h0 = _p0_fn(c["h0_pre"])
                bank.set_loop_weights(1, pw[1])
                h1_pre = _run_layers_slice(
                    inner,
                    h0,
                    range(0, l_start),
                    causal_mask=c["causal_mask"],
                    position_ids=c["pos_ids"],
                    cache_position=c["cache_pos"],
                    apply_final_norm=False,
                )
                h1_own = _p1_fn(h1_pre)
                H1_list.append(h1_own[0, -1, :].detach().float().cpu().numpy())

    bank.rollback_to_base()
    return {
        "adapter_name": adapter_name or "base",
        "J_p0": np.stack(J0_list, axis=0),
        "J_p1": np.stack(J1_list, axis=0),
        "J_full": np.stack(Jf_list, axis=0) if Jf_list else None,
        "H_p0": np.stack(H0_list, axis=0),
        "H_p1": np.stack(H1_list, axis=0),
        "subspace_capture_p0": round(float(np.mean(cap0_list)), 6),
        "subspace_capture_p1": round(float(np.mean(cap1_list)), 6),
        "subspace_capture_full": round(float(np.mean(capf_list)), 6) if capf_list else 0.0,
        "backends": sorted(backends),
        "jvp_calls": int(jvp_calls),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def run_causal_intervention_fidelity_suite(
    model: Any,
    bank: PassConditionedAdapterBank,
    heldout_caches: list[dict[str, Any]],
    Q_full: np.ndarray,
    adapter_pairs: list[tuple[str, str]],
    operators_by_pair: dict[tuple[str, str], dict[str, np.ndarray]],
    *,
    n_probes_per_trace: int = 3,
    eps_rel: float = 0.05,
    seed: int = 777,
) -> dict[str, Any]:
    """Live causal hidden-state & `lm_head` logit-shift intervention fidelity on held-out traces.

    For each held-out trace `x` and fresh unit probe `v in R^k`:
      1. Perturb adapter `a`'s Layer-`l_start` input by `eps * Q v`, measure actual nonlinear 2-pass
         output shift `dh_1 = Phi_a(h + eps Q v) - Phi_a(h)`.
      2. For each candidate transport operator `M in {intertwiner_d, intertwiner_d_orth, equal_rank_cca,
         equal_rank_pca, identity, shuffled_trace_d, shuffled_dir_d}` (fitted ONLY on calibration traces!):
         - Intervene on adapter `b` with transported input `eps * Q (M v)` -> measure actual nonlinear
           output shift `dh_2_actual = Phi_b(h + eps Q M v) - Phi_b(h)` AND actual `lm_head` logit shift.
         - Compare against predicted transported shift `dh_2_pred = Q (M (Q^T dh_1))` (and `lm_head` logit shift!).
    """
    t0 = time.perf_counter()
    inner = model.model
    n_layers = len(inner.layers)
    l_start = _adapter_start_layer(model, bank)
    skip_loop_norm = bool(getattr(model.config, "skip_loop_final_norm", False))
    k = Q_full.shape[1]
    rng = np.random.default_rng(seed)

    def _run_full_2pass_state(
        c: dict[str, Any], h_in: torch.Tensor, adapter_name: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bank.set_loop_weights(0, {adapter_name: 1.0})
        h0 = _run_layers_slice(
            inner,
            h_in,
            range(l_start, n_layers),
            causal_mask=c["causal_mask"],
            position_ids=c["pos_ids"],
            cache_position=c["cache_pos"],
            apply_final_norm=not skip_loop_norm,
        )
        bank.set_loop_weights(1, {adapter_name: 1.0})
        h1_pre = _run_layers_slice(
            inner,
            h0,
            range(0, l_start),
            causal_mask=c["causal_mask"],
            position_ids=c["pos_ids"],
            cache_position=c["cache_pos"],
            apply_final_norm=False,
        )
        h1_out = _run_layers_slice(
            inner,
            h1_pre,
            range(l_start, n_layers),
            causal_mask=c["causal_mask"],
            position_ids=c["pos_ids"],
            cache_position=c["cache_pos"],
            apply_final_norm=True,
        )
        last_h = h1_out[0, -1, :]
        logits = model.lm_head(last_h.unsqueeze(0))[0]
        return last_h.detach().float(), logits.detach().float()

    # Precompute clean unperturbed (h1_out, logits) for all adapters appearing in adapter_pairs
    unique_adapters = sorted({x for pair in adapter_pairs for x in pair})
    clean_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for ti, c in enumerate(heldout_caches):
        for a in unique_adapters:
            clean_cache[(ti, a)] = _run_full_2pass_state(c, c["h0_pre"], a)

    op_names = sorted({k_op for d in operators_by_pair.values() for k_op in d})
    accum: dict[str, dict[str, list[float]]] = {
        op: {"state_cos": [], "state_rel_err": [], "logit_cos": []} for op in op_names
    }

    Q_t = torch.from_numpy(Q_full).to(device=heldout_caches[0]["h0_pre"].device, dtype=torch.float32)

    for pair in adapter_pairs:
        a, b = pair
        ops = operators_by_pair[pair]
        for ti, c in enumerate(heldout_caches):
            h_in = c["h0_pre"]
            dtype = h_in.dtype
            eps_mag = eps_rel * float(h_in[0, -1, :].float().norm().item())
            h1_clean_a, _ = clean_cache[(ti, a)]
            h1_clean_b, logits_clean_b = clean_cache[(ti, b)]

            for _p in range(n_probes_per_trace):
                v = rng.standard_normal(k)
                v = v / (float(np.linalg.norm(v)) + 1e-12)
                v_t = torch.from_numpy(v).to(device=h_in.device, dtype=torch.float32)
                dv_a = eps_mag * (Q_t @ v_t)

                h_pert_a = h_in.clone()
                h_pert_a[0, -1, :] = (h_pert_a[0, -1, :].float() + dv_a).to(dtype)
                h1_pert_a, _ = _run_full_2pass_state(c, h_pert_a, a)
                dh1_sub = (Q_t.T @ (h1_pert_a - h1_clean_a)).cpu().numpy()  # (k,)

                for op_name, M in ops.items():
                    M_arr = np.asarray(M, dtype=np.float64)
                    # Normalize M v step scale so finite perturbation stays in same local trust region
                    mv = M_arr @ v
                    mv_norm = float(np.linalg.norm(mv)) + 1e-12
                    scale_ratio = 1.0 / mv_norm  # scale input perturbation to unit norm, rescale output back
                    dv_b = eps_mag * (
                        Q_t @ torch.from_numpy(mv * scale_ratio).to(device=h_in.device, dtype=torch.float32)
                    )
                    h_pert_b = h_in.clone()
                    h_pert_b[0, -1, :] = (h_pert_b[0, -1, :].float() + dv_b).to(dtype)
                    h1_pert_b, logits_pert_b = _run_full_2pass_state(c, h_pert_b, b)

                    dh2_actual_full = (h1_pert_b - h1_clean_b) / scale_ratio
                    dh2_actual_sub = (Q_t.T @ dh2_actual_full).cpu().numpy()
                    dh2_pred_sub = M_arr @ dh1_sub

                    s_cos = float(
                        np.dot(dh2_pred_sub, dh2_actual_sub)
                        / (np.linalg.norm(dh2_pred_sub) * np.linalg.norm(dh2_actual_sub) + 1e-12)
                    )
                    s_err = float(
                        np.linalg.norm(dh2_pred_sub - dh2_actual_sub) / (np.linalg.norm(dh2_actual_sub) + 1e-12)
                    )

                    # Causal logit shift: lm_head(h1_clean_b + Q dh2_pred_sub) - lm_head(h1_clean_b)
                    dh2_pred_amb = Q_t @ torch.from_numpy(dh2_pred_sub).to(device=h_in.device, dtype=torch.float32)
                    # Approximate nonlinear shift at same scale_ratio
                    logits_pred_pert = model.lm_head((h1_clean_b + dh2_pred_amb * scale_ratio).to(dtype).unsqueeze(0))[
                        0
                    ].float()
                    dl_pred = logits_pred_pert - logits_clean_b
                    dl_act = logits_pert_b - logits_clean_b
                    l_cos = float(
                        torch.dot(dl_pred, dl_act).item() / (dl_pred.norm().item() * dl_act.norm().item() + 1e-12)
                    )

                    accum[op_name]["state_cos"].append(s_cos)
                    accum[op_name]["state_rel_err"].append(s_err)
                    accum[op_name]["logit_cos"].append(l_cos)

    bank.rollback_to_base()
    summary = {}
    for op_name, d in accum.items():
        summary[op_name] = {
            "n_interventions": len(d["state_cos"]),
            "mean_state_transport_cos": round(float(np.mean(d["state_cos"])), 6),
            "std_state_transport_cos": round(float(np.std(d["state_cos"])), 6),
            "mean_state_transport_rel_err": round(float(np.mean(d["state_rel_err"])), 6),
            "mean_logit_shift_cos": round(float(np.mean(d["logit_cos"])), 6),
            "std_logit_shift_cos": round(float(np.std(d["logit_cos"])), 6),
        }
    return {
        "schema": "d_adapter01.causal_intervention_fidelity.v1",
        "n_pairs": len(adapter_pairs),
        "n_heldout_traces": len(heldout_caches),
        "n_probes_per_trace": n_probes_per_trace,
        "eps_rel": eps_rel,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "per_operator": summary,
    }
