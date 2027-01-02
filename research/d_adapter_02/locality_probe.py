#!/usr/bin/env python3
"""D-ADAPTER-02A Per-Layer / Per-Visit Locality Energy Curves & Live Single-Layer Causal Logit Patching.

For every wrapped adapter layer `L in bank.layer_indices` (layers 10..21 on Nanbeige4.3-3B) and both
recurrent visits `p in {0, 1}` (24 total `(visit, layer)` sites), measures:
  1. Activation-shift SVD energy curves `E_act(p, L; r)` for `r in {4, 8, 16, 32, 64}` across all
     adapters and matched traces (`Delta h_a^(p, L) = h_out_a^(p, L) - h_out_base^(p, L)`).
  2. Single-layer exact `forward_ad_exact` JVP energy curves `E_jvp_full(p, L; r)` and **adapter-delta
     JVP energy curves** `E_jvp_delta(p, L; r)` (`Delta J_a = J_a - J_base`) for `r in {4, 8, 16, 32}`
     using each site's local orthonormal subspace `Q^(p, L)` (fitted strictly on calibration traces).
  3. **Live Single-Layer Causal Logit Patching** across `r in {4, 8, 16, 32, 64}` (batched `B = 5`!):
     Replaces ONLY layer `(p, L)`'s adapter output shift with its top-`r` projected shift `P_r(dh)`,
     propagates cleanly through remaining layers to `lm_head`, and computes exact cosine & variance
     captured of the full single-layer causal logit shift `dl_full`!
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from research.d_adapter_01.jvp_extractor import _batched_last_token_jvp, _run_layers_slice
from research.nancloud_01.nanbeige43_rei_engine import _build_causal_mask_nb43
from research.nancloud_02.pass_conditioned_engine import PassConditionedAdapterBank

from . import JVP_LOCALITY_RANKS, LOCALITY_RANKS


def _site_key(visit: int, layer: int) -> str:
    return f"p{visit}_L{layer:02d}"


@torch.no_grad()
def capture_per_layer_base_states(
    model: Any,
    bank: PassConditionedAdapterBank,
    prompt_ids_list: list[torch.Tensor],
) -> list[dict[str, Any]]:
    """Capture frozen base hidden state BEFORE every wrapped adapter layer on both visits."""
    inner = model.model
    n_layers = len(inner.layers)
    skip_loop_norm = bool(getattr(model.config, "skip_loop_final_norm", False))
    target_set = set(bank.layer_indices)
    bank.rollback_to_base()

    caches: list[dict[str, Any]] = []
    for pids in prompt_ids_list:
        seq_len = int(pids.shape[1])
        device = pids.device
        embeds = inner.embed_tokens(pids)
        cache_pos = torch.arange(0, seq_len, device=device, dtype=torch.long)
        pos_ids = cache_pos.unsqueeze(0)
        cmask = _build_causal_mask_nb43(inner, embeds, cache_pos, 0)

        h_in_map: dict[str, torch.Tensor] = {}
        h_out_map: dict[str, torch.Tensor] = {}
        hs = embeds
        for visit in (0, 1):
            for li in range(n_layers):
                if li in target_set:
                    h_in_map[_site_key(visit, li)] = hs.detach().cpu()
                hs = _run_layers_slice(
                    inner,
                    hs,
                    range(li, li + 1),
                    causal_mask=cmask,
                    position_ids=pos_ids,
                    cache_position=cache_pos,
                    apply_final_norm=False,
                )
                if li in target_set:
                    h_out_map[_site_key(visit, li)] = hs.detach().cpu()
            if (visit == 0 and not skip_loop_norm) or visit == 1:
                hs = inner.norm(hs)
        base_logits = model.lm_head(hs[:, -1, :])[0].detach().float()
        caches.append(
            {
                "seq_len": seq_len,
                "cache_pos": cache_pos,
                "pos_ids": pos_ids,
                "causal_mask": cmask,
                "h_in": h_in_map,
                "h_out": h_out_map,
                "base_logits": base_logits,
            }
        )
    return caches


@torch.no_grad()
def _propagate_from_site_to_logits(
    model: Any,
    hs_after_layer: torch.Tensor,
    *,
    visit: int,
    layer: int,
    cache_item: dict[str, Any],
) -> torch.Tensor:
    """Propagate a batched hidden state `hs_after_layer` (`B, S, d`) from after `(visit, layer)` to `lm_head`."""
    inner = model.model
    n_layers = len(inner.layers)
    skip_loop_norm = bool(getattr(model.config, "skip_loop_final_norm", False))
    hs = hs_after_layer

    if visit == 0:
        if layer + 1 < n_layers:
            hs = _run_layers_slice(
                inner,
                hs,
                range(layer + 1, n_layers),
                causal_mask=cache_item["causal_mask"],
                position_ids=cache_item["pos_ids"],
                cache_position=cache_item["cache_pos"],
                apply_final_norm=not skip_loop_norm,
            )
        elif not skip_loop_norm:
            hs = inner.norm(hs)
        hs = _run_layers_slice(
            inner,
            hs,
            range(0, n_layers),
            causal_mask=cache_item["causal_mask"],
            position_ids=cache_item["pos_ids"],
            cache_position=cache_item["cache_pos"],
            apply_final_norm=True,
        )
    else:
        if layer + 1 < n_layers:
            hs = _run_layers_slice(
                inner,
                hs,
                range(layer + 1, n_layers),
                causal_mask=cache_item["causal_mask"],
                position_ids=cache_item["pos_ids"],
                cache_position=cache_item["cache_pos"],
                apply_final_norm=True,
            )
        else:
            hs = inner.norm(hs)

    return model.lm_head(hs[:, -1, :]).detach().float()


def _orthonormal_svd_basis(X: np.ndarray, max_rank: int) -> tuple[np.ndarray, dict[str, float]]:
    """Top-`max_rank` orthonormal right-singular basis of row matrix `X` (`N x d`) + exact cumulative energy curve.

    Uses exact Gram eigendecomposition (`X_c X_c^T` when `N <= d`, `X_c^T X_c` otherwise) + thin QR to avoid
    multi-second Windows OpenMP bidiagonal SVD stalls on wide `(N << d)` matrices while matching exact singular
    energies and orthonormal right-singular subspaces to ~1e-15.
    """
    Xf = np.asarray(X, dtype=np.float64)
    n, d = Xf.shape
    Xc = Xf - np.mean(Xf, axis=0, keepdims=True)
    k_eff = min(max_rank, d)

    if n <= d:
        gram = Xc @ Xc.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        lam = np.maximum(eigvals[order], 0.0)
        U_left = eigvecs[:, order]
        s = np.sqrt(lam)
        k_pos = int(np.sum(s > 1e-12))
        k_take = min(k_eff, k_pos)
        V_top = (Xc.T @ U_left[:, :k_take]) / s[:k_take] if k_take > 0 else np.empty((d, 0), dtype=np.float64)
    else:
        gram = Xc.T @ Xc
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        lam = np.maximum(eigvals[order], 0.0)
        s = np.sqrt(lam)
        k_pos = int(np.sum(s > 1e-12))
        k_take = min(k_eff, k_pos)
        V_top = eigvecs[:, order[:k_take]]

    tot_e = float(np.sum(lam)) + 1e-12
    if V_top.shape[1] < k_eff:
        rng = np.random.default_rng(101)
        pad = rng.standard_normal((d, k_eff - V_top.shape[1]))
        raw = np.column_stack([V_top, pad]) if V_top.shape[1] > 0 else pad
        U, _ = np.linalg.qr(raw)
        U = U[:, :k_eff]
    else:
        U, _ = np.linalg.qr(V_top)
        U = U[:, :k_eff]

    energy_by_rank: dict[str, float] = {}
    for r in LOCALITY_RANKS:
        r_use = min(r, len(lam))
        energy_by_rank[str(r)] = round(float(np.sum(lam[:r_use]) / tot_e), 6)
    return U.astype(np.float64), energy_by_rank


def probe_per_layer_per_visit_locality(
    model: Any,
    bank: PassConditionedAdapterBank,
    calib_prompt_ids: list[torch.Tensor],
    heldout_prompt_ids: list[torch.Tensor],
    adapter_names: list[str],
    *,
    causal_patch_adapters: list[str] | None = None,
    jvp_max_rank: int = 32,
    chunk_size: int = 8,
) -> dict[str, Any]:
    """Run full per-layer / per-visit locality curve & live causal logit-patching sweep across all 24 sites."""
    t0 = time.perf_counter()
    inner = model.model
    d_model = int(inner.embed_tokens.weight.shape[1])
    jvp_r_cap = min(jvp_max_rank, d_model)
    patch_adapters = list(causal_patch_adapters or adapter_names[:4])

    cal_caches = capture_per_layer_base_states(model, bank, calib_prompt_ids)
    ho_caches = capture_per_layer_base_states(model, bank, heldout_prompt_ids)
    sites = [(visit, li) for visit in (0, 1) for li in bank.layer_indices]
    print(
        f"  [Locality] Base states cached: cal={len(cal_caches)} ho={len(ho_caches)} sites={len(sites)} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # Step 1: Collect single-layer adapter output shifts `dh_a^(p, L)` on calib traces (1 single-layer pass/site)
    t_s1 = time.perf_counter()
    device = next(model.parameters()).device
    dh_by_site: dict[str, list[np.ndarray]] = {_site_key(v, li): [] for v, li in sites}
    base_state_by_site: dict[str, list[np.ndarray]] = {_site_key(v, li): [] for v, li in sites}
    with torch.no_grad():
        for v, li in sites:
            sk = _site_key(v, li)
            for c in cal_caches:
                base_state_by_site[sk].append(c["h_in"][sk][0, -1, :].float().numpy())
                base_state_by_site[sk].append(c["h_out"][sk][0, -1, :].float().numpy())
            for a in adapter_names:
                bank.set_loop_weights(v, {a: 1.0})
                for c in cal_caches:
                    y_a = _run_layers_slice(
                        inner,
                        c["h_in"][sk].to(device, non_blocking=True),
                        range(li, li + 1),
                        causal_mask=c["causal_mask"],
                        position_ids=c["pos_ids"],
                        cache_position=c["cache_pos"],
                        apply_final_norm=False,
                    )
                    dh = (y_a[0, -1, :].float().cpu() - c["h_out"][sk][0, -1, :].float()).numpy()
                    dh_by_site[sk].append(dh)
    bank.rollback_to_base()
    s1_secs = round(time.perf_counter() - t_s1, 2)
    print(f"  [Locality] Step 1 activation shifts done ({s1_secs:.1f}s); fitting per-site SVD bases...", flush=True)

    # Fit local activation-shift subspace U_act^(p, L) (<= r64) and local JVP probe basis Q^(p, L) (<= r32)
    U_act_by_site: dict[str, np.ndarray] = {}
    act_energy_by_site: dict[str, dict[str, float]] = {}
    Q_local_by_site: dict[str, np.ndarray] = {}
    for v, li in sites:
        sk = _site_key(v, li)
        dh_mat = np.stack(dh_by_site[sk], axis=0)
        U_act, e_act = _orthonormal_svd_basis(dh_mat, max_rank=min(64, d_model))
        U_act_by_site[sk] = U_act
        act_energy_by_site[sk] = e_act

        # Local JVP basis Q^(p, L): spans top activation shifts + local base residual directions (unit-RMS balanced)
        b_mat = np.stack(base_state_by_site[sk], axis=0)
        b_unit = b_mat / (float(np.sqrt(np.mean(b_mat * b_mat))) + 1e-12)
        dh_unit = dh_mat / (float(np.sqrt(np.mean(dh_mat * dh_mat))) + 1e-12)
        Q_loc, _ = _orthonormal_svd_basis(np.concatenate([dh_unit, b_unit], axis=0), max_rank=jvp_r_cap)
        Q_local_by_site[sk] = Q_loc

    # Step 2: Live Single-Layer Causal Logit Patching across ALL 24 sites x ranks {4, 8, 16, 32, 64} (batched B=5!)
    print(f"  [Locality] Per-site SVD bases done ({time.perf_counter() - t0:.1f}s); starting Step 2...", flush=True)
    t_s2 = time.perf_counter()
    ranks_avail = [r for r in LOCALITY_RANKS if r <= U_act_by_site[_site_key(0, bank.layer_indices[0])].shape[1]]
    patch_traces = ho_caches[: min(6, len(ho_caches))]

    causal_cos_by_site: dict[str, dict[str, float]] = {}
    causal_var_by_site: dict[str, dict[str, float]] = {}
    full_dlogit_norm_by_site: dict[str, float] = {}

    with torch.no_grad():
        for v, li in sites:
            sk = _site_key(v, li)
            U_t = torch.from_numpy(U_act_by_site[sk]).to(device=device, dtype=torch.float32)  # (d, r_max)
            cos_acc: dict[int, list[float]] = {r: [] for r in ranks_avail}
            var_acc: dict[int, list[float]] = {r: [] for r in ranks_avail}
            norm_acc: list[float] = []

            for a in patch_adapters:
                for c in patch_traces:
                    h_in = c["h_in"][sk].to(device, non_blocking=True)
                    h_out_base = c["h_out"][sk].to(device, non_blocking=True)
                    dtype = h_out_base.dtype
                    # Full single-layer adapter output at site (v, li) ONLY
                    bank.set_loop_weights(v, {a: 1.0})
                    h_out_full = _run_layers_slice(
                        inner,
                        h_in,
                        range(li, li + 1),
                        causal_mask=c["causal_mask"],
                        position_ids=c["pos_ids"],
                        cache_position=c["cache_pos"],
                        apply_final_norm=False,
                    )
                    bank.rollback_to_base()
                    dh_last = h_out_full[0, -1, :].float() - h_out_base[0, -1, :].float()  # (d,)
                    dh_full_seq = h_out_full - h_out_base  # (1, S, d)

                    # Batch [full, rank_r1, rank_r2, ...] on last token (keeping earlier tokens at base for crisp
                    # local last-token causal patching — compare directly against last-token-only full patch too!)
                    # Construct B = 1 + len(ranks_avail): slot 0 = unprojected last-token dh, slots 1.. = rank-r proj
                    bsz = 1 + len(ranks_avail)
                    hs_batch = h_out_base.expand(bsz, -1, -1).clone()
                    # Isolate last-token causal effect directly (matching last-token JVP probe)
                    _ = dh_full_seq
                    hs_batch[0, -1, :] = (h_out_base[0, -1, :].float() + dh_last).to(dtype)
                    coeffs = U_t.T @ dh_last  # (r_max,)
                    for idx_r, r in enumerate(ranks_avail, 1):
                        proj_r = U_t[:, :r] @ coeffs[:r]
                        hs_batch[idx_r, -1, :] = (h_out_base[0, -1, :].float() + proj_r).to(dtype)

                    logits_batch = _propagate_from_site_to_logits(model, hs_batch, visit=v, layer=li, cache_item=c)
                    base_l = c["base_logits"]
                    dl_full = logits_batch[0] - base_l
                    full_norm = float(dl_full.norm().item())
                    norm_acc.append(full_norm)
                    if full_norm < 1e-6:
                        continue
                    full_norm2 = full_norm * full_norm
                    for idx_r, r in enumerate(ranks_avail, 1):
                        dl_r = logits_batch[idx_r] - base_l
                        cos_r = float(torch.dot(dl_r, dl_full).item() / (dl_r.norm().item() * full_norm + 1e-12))
                        var_r = 1.0 - float((dl_r - dl_full).pow(2).sum().item()) / (full_norm2 + 1e-12)
                        cos_acc[r].append(cos_r)
                        var_acc[r].append(var_r)

            causal_cos_by_site[sk] = {
                str(r): round(float(np.mean(cos_acc[r])) if cos_acc[r] else 0.0, 6) for r in ranks_avail
            }
            causal_var_by_site[sk] = {
                str(r): round(float(np.mean(var_acc[r])) if var_acc[r] else 0.0, 6) for r in ranks_avail
            }
            full_dlogit_norm_by_site[sk] = round(float(np.mean(norm_acc)) if norm_acc else 0.0, 6)
    s2_secs = round(time.perf_counter() - t_s2, 2)
    print(
        f"  [Locality] Step 2 live single-layer causal logit patching done ({s2_secs:.1f}s); starting Step 3 JVPs...",
        flush=True,
    )

    # Step 3: Single-Layer Exact Forward-Mode JVP Curves (full J & adapter-delta dJ = J_a - J_base) across ALL 24 sites!
    t_s3 = time.perf_counter()
    jvp_cal_traces = cal_caches[: min(12, len(cal_caches))]
    jvp_ho_traces = ho_caches[: min(6, len(ho_caches))]
    jvp_ranks_avail = [r for r in JVP_LOCALITY_RANKS if r <= jvp_r_cap]

    local_jvp_cal: dict[str, dict[str, np.ndarray]] = {}
    local_jvp_ho: dict[str, dict[str, np.ndarray]] = {}
    site_curves: dict[str, dict[str, Any]] = {}
    total_jvp_calls = 0
    backends_seen: set[str] = set()

    for v, li in sites:
        sk = _site_key(v, li)
        Q_loc = Q_local_by_site[sk]  # (d, jvp_r_cap)
        local_jvp_cal[sk] = {}
        local_jvp_ho[sk] = {}

        def _extract_site_y(
            traces_sub: list[dict[str, Any]],
            adp: str | None,
            *,
            _v: int = v,
            _li: int = li,
            _sk: str = sk,
            _q: np.ndarray = Q_loc,
        ) -> tuple[list[np.ndarray], np.ndarray]:
            nonlocal total_jvp_calls
            if adp is None:
                bank.rollback_to_base()
            else:
                bank.set_loop_weights(_v, {adp: 1.0})
            Y_list: list[np.ndarray] = []
            J_list: list[np.ndarray] = []
            for c in traces_sub:

                def _layer_fn(h_in: torch.Tensor, _c: dict[str, Any] = c, _layer_i: int = _li) -> torch.Tensor:
                    return _run_layers_slice(
                        inner,
                        h_in,
                        range(_layer_i, _layer_i + 1),
                        causal_mask=_c["causal_mask"],
                        position_ids=_c["pos_ids"],
                        cache_position=_c["cache_pos"],
                        apply_final_norm=False,
                    )

                _, Y, bk = _batched_last_token_jvp(
                    _layer_fn, c["h_in"][_sk].to(device, non_blocking=True), _q, chunk_size=chunk_size
                )
                backends_seen.add(bk)
                total_jvp_calls += _q.shape[1]
                Y_list.append(Y)
                J_list.append(_q.T @ Y)
            bank.rollback_to_base()
            return Y_list, np.stack(J_list, axis=0)

        Y_base_cal, J_base_cal = _extract_site_y(jvp_cal_traces, None)
        _, J_base_ho = _extract_site_y(jvp_ho_traces, None)
        local_jvp_cal[sk]["base"] = J_base_cal
        local_jvp_ho[sk]["base"] = J_base_ho

        full_cap_acc: dict[int, list[float]] = {r: [] for r in jvp_ranks_avail}
        delta_cap_acc: dict[int, list[float]] = {r: [] for r in jvp_ranks_avail}
        delta_rel_norm_acc: list[float] = []

        for a in adapter_names:
            Y_a_cal, J_a_cal = _extract_site_y(jvp_cal_traces, a)
            _, J_a_ho = _extract_site_y(jvp_ho_traces, a)
            local_jvp_cal[sk][a] = J_a_cal
            local_jvp_ho[sk][a] = J_a_ho

            for n_idx in range(len(jvp_cal_traces)):
                Y_a = Y_a_cal[n_idx]  # (d, r_max)
                dY = Y_a - Y_base_cal[n_idx]  # exact adapter-delta JVP (d, r_max)
                delta_rel_norm_acc.append(
                    float(np.linalg.norm(dY, "fro") / (np.linalg.norm(Y_base_cal[n_idx], "fro") + 1e-12))
                )
                for r in jvp_ranks_avail:
                    Q_r = Q_loc[:, :r]
                    Y_sub = Y_a[:, :r]
                    dY_sub = dY[:, :r]
                    # Energy of J_a Q_r captured inside Q_r (symmetric endomorphism closure at rank r)
                    proj_full = Q_r.T @ Y_sub
                    proj_delta = Q_r.T @ dY_sub
                    full_cap_acc[r].append(float(np.sum(proj_full**2) / (np.sum(Y_sub**2) + 1e-12)))
                    delta_cap_acc[r].append(float(np.sum(proj_delta**2) / (np.sum(dY_sub**2) + 1e-12)))

        site_curves[sk] = {
            "visit": v,
            "layer": li,
            "act_shift_energy_by_rank": act_energy_by_site[sk],
            "jvp_full_capture_by_rank": {str(r): round(float(np.mean(full_cap_acc[r])), 6) for r in jvp_ranks_avail},
            "jvp_delta_capture_by_rank": {str(r): round(float(np.mean(delta_cap_acc[r])), 6) for r in jvp_ranks_avail},
            "mean_jvp_delta_over_base_norm": round(float(np.mean(delta_rel_norm_acc)), 6),
            "causal_logit_cos_by_rank": causal_cos_by_site[sk],
            "causal_logit_var_captured_by_rank": causal_var_by_site[sk],
            "mean_full_delta_logit_norm": full_dlogit_norm_by_site[sk],
        }
        r16_k = str(min(16, jvp_r_cap))
        r32_k = str(min(32, jvp_r_cap))
        print(
            f"  [Locality {sk}] act(16/32)="
            f"{site_curves[sk]['act_shift_energy_by_rank'].get(r16_k, 0):.3f}/"
            f"{site_curves[sk]['act_shift_energy_by_rank'].get(r32_k, 0):.3f} | "
            f"jvp_full(16/32)={site_curves[sk]['jvp_full_capture_by_rank'].get(r16_k, 0):.3f}/"
            f"{site_curves[sk]['jvp_full_capture_by_rank'].get(r32_k, 0):.3f} | "
            f"jvp_delta(16/32)={site_curves[sk]['jvp_delta_capture_by_rank'].get(r16_k, 0):.3f}/"
            f"{site_curves[sk]['jvp_delta_capture_by_rank'].get(r32_k, 0):.3f} | "
            f"causal_var(16/32)={site_curves[sk]['causal_logit_var_captured_by_rank'].get(r16_k, 0):.3f}/"
            f"{site_curves[sk]['causal_logit_var_captured_by_rank'].get(r32_k, 0):.3f}",
            flush=True,
        )

    s3_secs = round(time.perf_counter() - t_s3, 2)
    return {
        "site_curves": site_curves,
        "local_jvp_cal": local_jvp_cal,
        "local_jvp_ho": local_jvp_ho,
        "jvp_backends": sorted(backends_seen),
        "total_jvp_calls": int(total_jvp_calls),
        "timing_seconds": {
            "step1_act_shifts": s1_secs,
            "step2_causal_patching": s2_secs,
            "step3_single_layer_jvps": s3_secs,
            "total": round(time.perf_counter() - t0, 2),
        },
    }
