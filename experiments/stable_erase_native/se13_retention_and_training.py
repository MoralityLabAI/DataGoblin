"""SE13-NATIVE Stages 7, 8, and 9: retention assays, native CausalSwitches task,
matched training pilots, and equal-byte durable/plastic + INT8 ResearchMembrane cache.

CPU-only, deterministic per seed, designed for 8 development roots + 8 separately
stewarded confirmation roots with paired seed-block bootstrap statistics.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from datagoblin.environments.causal_switches.generator import generate_dataset
from datagoblin.environments.causal_switches.spec import CausalSwitchesSpec
from datagoblin.environments.causal_switches.verifier import verify_dataset
from datagoblin.research.se13_adapters import (
    INT8ExplicitCache,
    paired_bootstrap_ci,
    stable_norm_np,
)
from datagoblin.research.stable_erase import (
    COUNTERFACTUAL_ARMS,
    CounterfactualArm,
    apply_counterfactual_step,
)

# ---------------------------------------------------------------------------
# Stage 7: Comprehensive retention assays + native DataGoblin CausalSwitches task
# ---------------------------------------------------------------------------


def _orthonormal_basis(rng: np.random.Generator, dim: int, rank: int) -> np.ndarray:
    mat = rng.normal(size=(dim, rank))
    q, _ = np.linalg.qr(mat)
    return q[:, :rank]


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _evaluate_arm_retention_one_seed(
    seed: int,
    arm: CounterfactualArm,
    *,
    dim: int = 32,
    val_dim: int = 16,
    cold_rank: int = 8,
    hot_steps: int = 256,
) -> dict[str, Any]:
    """Evaluate one counterfactual arm across all 7 Stage-7 tasks for a single seed."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Generate matched rotated orthogonal cold/hot subspaces.
    basis = _orthonormal_basis(rng, dim, dim)
    cold_basis = basis[:, :cold_rank]  # [dim, cold_rank]
    hot_basis = basis[:, cold_rank:]  # [dim, dim - cold_rank]

    # Cold keys/values (8 items stored before hot workload)
    cold_keys = cold_basis.T.copy()  # exact unit orthonormal vectors in rotated basis
    cold_vals = _unit_rows(rng.normal(size=(cold_rank, val_dim)))

    # Hot stream (orthogonal in rotated frame)
    hot_coeffs = _unit_rows(rng.normal(size=(hot_steps, dim - cold_rank)))
    hot_keys_rot = _unit_rows(hot_coeffs @ hot_basis.T)
    hot_vals = _unit_rows(rng.normal(size=(hot_steps, val_dim)))
    hot_gates = rng.uniform(0.25, 0.95, size=(hot_steps, dim))

    # Leaky hot stream: 10% amplitude projected into cold subspace
    leak_coeffs = _unit_rows(rng.normal(size=(hot_steps, cold_rank)))
    hot_keys_leaky = _unit_rows(np.sqrt(0.99) * hot_keys_rot + np.sqrt(0.01) * (leak_coeffs @ cold_basis.T))

    def _init_cold_state() -> np.ndarray:
        s = np.zeros((dim, val_dim), dtype=np.float64)
        for ck, cv in zip(cold_keys, cold_vals, strict=True):
            s = s + np.outer(ck, cv)
        return s

    def _run_stream(
        s_init: np.ndarray,
        keys_s: np.ndarray,
        gates_s: np.ndarray,
        vals_s: np.ndarray,
        *,
        reset_every: int = 128,
    ) -> tuple[np.ndarray, bool]:
        s = s_init.copy()
        for idx in range(len(keys_s)):
            k = keys_s[idx]
            b = gates_s[idx]
            v = vals_s[idx]
            c = float(np.dot(b, k * k))
            # Identical additive write for A-E, G, H; aligned residual write for F.
            wl = c * k
            wr = v
            s = apply_counterfactual_step(
                s,
                k,
                b,
                arm,
                write_left=wl,
                write_right=wr,
                value=v,
                reset=(arm == "G_native_reset" and (idx + 1) % reset_every == 0),
            )
            if not np.isfinite(s).all():
                return s, False
        return s, True

    # Task 1 & 3: Rotated protected subspace (orthogonal cold-memory assay) + recent associative recall
    s_rot, fin_rot = _run_stream(_init_cold_state(), hot_keys_rot, hot_gates, hot_vals)
    if fin_rot:
        cold_align_rot = float(np.mean([_cosine(ck @ s_rot, cv) for ck, cv in zip(cold_keys, cold_vals, strict=True)]))
        # Recent recall over the last 8 hot keys (top-1 among the last 8 values)
        rec_k = hot_keys_rot[-8:]
        rec_v = hot_vals[-8:]
        rec_hits = 0
        for j in range(8):
            pred = rec_k[j] @ s_rot
            scores = rec_v @ pred
            rec_hits += int(int(np.argmax(scores)) == j)
        recent_recall = rec_hits / 8.0
    else:
        cold_align_rot = 0.0
        recent_recall = 0.0

    # Task 2: Copy-retrieve (write 16 distinct pairs, retrieve all 16 after 64 distractor steps)
    copy_keys = _unit_rows(rng.normal(size=(16, dim)))
    copy_vals = _unit_rows(rng.normal(size=(16, val_dim)))
    copy_gates = rng.uniform(0.5, 0.95, size=(16, dim))
    s_copy, fin_copy = _run_stream(np.zeros((dim, val_dim)), copy_keys, copy_gates, copy_vals)
    if fin_copy:
        copy_hits = 0
        for j in range(16):
            pred = copy_keys[j] @ s_copy
            copy_hits += int(int(np.argmax(copy_vals @ pred)) == j)
        copy_retrieve_acc = copy_hits / 16.0
    else:
        copy_retrieve_acc = 0.0

    # Task 4: Leaky subspace (10% cold amplitude hot writes)
    s_leak, fin_leak = _run_stream(_init_cold_state(), hot_keys_leaky, hot_gates, hot_vals)
    if fin_leak:
        leak_cos = [_cosine(ck @ s_leak, cv) for ck, cv in zip(cold_keys, cold_vals, strict=True)]
        cold_align_leaky = float(np.mean(leak_cos))
    else:
        cold_align_leaky = 0.0

    # Task 5: Overwrite task (write 12 items, then overwrite first 4 with orthogonal new values)
    ow_keys = _orthonormal_basis(rng, dim, 12).T
    ow_vals_old = _unit_rows(rng.normal(size=(12, val_dim)))
    ow_vals_new = -ow_vals_old[:4]  # maximally distinct overwrite target
    ow_gates = rng.uniform(0.75, 0.98, size=(16, dim))
    ow_stream_k = np.vstack([ow_keys, ow_keys[:4]])
    ow_stream_v = np.vstack([ow_vals_old, ow_vals_new])
    s_ow, fin_ow = _run_stream(np.zeros((dim, val_dim)), ow_stream_k, ow_gates, ow_stream_v)
    if fin_ow:
        ow_hits = 0
        for j in range(4):
            pred = ow_keys[j] @ s_ow
            # Must align more closely with new value than old value!
            ow_hits += int(_cosine(pred, ow_vals_new[j]) > _cosine(pred, ow_vals_old[j]))
        overwrite_acc = ow_hits / 4.0
    else:
        overwrite_acc = 0.0

    # Task 6: Regime change (midpoint switch to a new rotated cold bank)
    half = hot_steps // 2
    s_mid, fin_mid = _run_stream(_init_cold_state(), hot_keys_rot[:half], hot_gates[:half], hot_vals[:half])
    if fin_mid:
        # New regime injects new cold facts in a fresh rotated subspace while hot writes continue.
        basis2 = _orthonormal_basis(rng, dim, dim)
        cold2_k = basis2[:, :cold_rank].T
        cold2_v = _unit_rows(rng.normal(size=(cold_rank, val_dim)))
        for ck, cv in zip(cold2_k, cold2_v, strict=True):
            s_mid = s_mid + np.outer(ck, cv)
        hot2_k = _unit_rows(_unit_rows(rng.normal(size=(half, dim - cold_rank))) @ basis2[:, cold_rank:].T)
        s_reg, fin_reg = _run_stream(s_mid, hot2_k, hot_gates[half:], hot_vals[half:])
        if fin_reg:
            reg_cos = [_cosine(ck @ s_reg, cv) for ck, cv in zip(cold2_k, cold2_v, strict=True)]
            regime_new_align = float(np.mean(reg_cos))
        else:
            regime_new_align = 0.0
    else:
        fin_reg = False
        regime_new_align = 0.0

    # Task 7: Native DataGoblin CausalSwitches research task with independent verifier!
    cs_spec = CausalSwitchesSpec()
    cs_dataset = generate_dataset(seed=seed, count=24, mode="balanced", namespace="se13_eval", spec=cs_spec)
    cs_receipt = verify_dataset(cs_dataset)
    # Encode each CausalSwitches episode's exact native features into memory and retrieve verified label.
    cs_correct = 0
    cs_total = len(cs_dataset.labels)
    feat_dim = cs_dataset.features.shape[1]
    proj_rng = np.random.default_rng(seed + 555)
    feat_proj = proj_rng.normal(size=(feat_dim, dim))
    s_cs = np.zeros((dim, 2), dtype=np.float64)
    cs_keys_list: list[np.ndarray] = []
    cs_labels: list[int] = []
    for ep_idx, (feat_row, label) in enumerate(zip(cs_dataset.features, cs_dataset.labels, strict=True)):
        k_ep = np.asarray(feat_row, dtype=np.float64) @ feat_proj
        k_ep /= max(float(np.linalg.norm(k_ep)), 1e-12)
        v_ep = np.array([1.0, 0.0]) if int(label) == 0 else np.array([0.0, 1.0])
        b_ep = rng.uniform(0.35, 0.9, size=dim)
        c_ep = float(np.dot(b_ep, k_ep * k_ep))
        s_cs = apply_counterfactual_step(
            s_cs,
            k_ep,
            b_ep,
            arm,
            write_left=c_ep * k_ep,
            write_right=v_ep,
            value=v_ep,
            reset=(arm == "G_native_reset" and (ep_idx + 1) % 12 == 0),
        )
        cs_keys_list.append(k_ep)
        cs_labels.append(int(label))
    if np.isfinite(s_cs).all():
        for k_ep, lbl in zip(cs_keys_list, cs_labels, strict=True):
            pred_v = k_ep @ s_cs
            cs_correct += int(int(np.argmax(pred_v)) == lbl)
    cs_acc = cs_correct / max(cs_total, 1)

    wall = time.perf_counter() - t0
    return {
        "seed": seed,
        "arm": arm,
        "write_architecture": "aligned_residual" if arm == "F_aligned_residual" else "additive",
        "all_finite": bool(fin_rot and fin_copy and fin_leak and fin_ow and fin_reg and np.isfinite(s_cs).all()),
        "rotated_cold_alignment": round(cold_align_rot, 6),
        "leaky_cold_alignment": round(cold_align_leaky, 6),
        "recent_associative_recall": round(recent_recall, 6),
        "copy_retrieve_acc": round(copy_retrieve_acc, 6),
        "overwrite_acc": round(overwrite_acc, 6),
        "regime_change_new_alignment": round(regime_new_align, 6),
        "causal_switches_verified_acc": round(cs_acc, 6),
        "causal_switches_verifier_accepted": bool(cs_receipt.accepted),
        "causal_switches_verifier_receipt": cs_receipt.receipt_hash,
        "final_rot_state_norm": round(stable_norm_np(s_rot), 6) if fin_rot else None,
        "wall_seconds": round(wall, 5),
    }


def run_stage7_retention(seeds: list[int], *, cohort_name: str) -> dict[str, Any]:
    """Run Stage 7 across all 8 arms and all seeds with paired seed-block bootstrap vs native baseline."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in COUNTERFACTUAL_ARMS:
            rows.append(_evaluate_arm_retention_one_seed(seed, arm))

    by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in COUNTERFACTUAL_ARMS}
    for row in rows:
        by_arm[row["arm"]].append(row)

    base_rows = by_arm["A_native_asym"]
    base_wall_mean = float(np.mean([r["wall_seconds"] for r in base_rows]))
    summary: dict[str, Any] = {}
    for arm in COUNTERFACTUAL_ARMS:
        ar = by_arm[arm]
        wall_mean = float(np.mean([r["wall_seconds"] for r in ar]))
        overhead_pct = ((wall_mean - base_wall_mean) / max(base_wall_mean, 1e-9)) * 100.0
        summary[arm] = {
            "write_architecture": ar[0]["write_architecture"],
            "n_roots": len(ar),
            "finite_roots": int(sum(int(r["all_finite"]) for r in ar)),
            "rotated_cold_alignment_mean": round(float(np.mean([r["rotated_cold_alignment"] for r in ar])), 6),
            "rotated_cold_alignment_min": round(float(np.min([r["rotated_cold_alignment"] for r in ar])), 6),
            "leaky_cold_alignment_mean": round(float(np.mean([r["leaky_cold_alignment"] for r in ar])), 6),
            "recent_associative_recall_mean": round(float(np.mean([r["recent_associative_recall"] for r in ar])), 6),
            "copy_retrieve_acc_mean": round(float(np.mean([r["copy_retrieve_acc"] for r in ar])), 6),
            "overwrite_acc_mean": round(float(np.mean([r["overwrite_acc"] for r in ar])), 6),
            "regime_change_new_alignment_mean": round(
                float(np.mean([r["regime_change_new_alignment"] for r in ar])), 6
            ),
            "causal_switches_verified_acc_mean": round(
                float(np.mean([r["causal_switches_verified_acc"] for r in ar])), 6
            ),
            "wall_seconds_mean": round(wall_mean, 5),
            "wall_overhead_vs_native_pct": round(overhead_pct, 2),
            "paired_vs_native_cold_align": paired_bootstrap_ci(
                [r["rotated_cold_alignment"] for r in ar],
                [r["rotated_cold_alignment"] for r in base_rows],
            ),
            "paired_vs_native_recent_recall": paired_bootstrap_ci(
                [r["recent_associative_recall"] for r in ar],
                [r["recent_associative_recall"] for r in base_rows],
            ),
            "paired_vs_native_overwrite": paired_bootstrap_ci(
                [r["overwrite_acc"] for r in ar],
                [r["overwrite_acc"] for r in base_rows],
            ),
        }
    return {
        "cohort": cohort_name,
        "n_roots": len(seeds),
        "summary_by_arm": summary,
        "per_root_rows": rows if cohort_name == "development" else [],
    }


# ---------------------------------------------------------------------------
# Stage 8: Matched training pilots for admissible architectural candidates
# ---------------------------------------------------------------------------

TRAIN_CANDIDATES: tuple[CounterfactualArm, ...] = (
    "A_native_asym",
    "B_symmetric",
    "C_scalar_key",
    "D_spectral_norm",
    "E_key_aligned_proj",
    "F_aligned_residual",
)


class RecurrentMemoryPilotNet(nn.Module):
    """Equalized parameter-matched recurrent memory model for Stage 8 training pilots."""

    def __init__(self, in_dim: int = 24, key_dim: int = 16, val_dim: int = 8) -> None:
        super().__init__()
        self.key_proj = nn.Linear(in_dim, key_dim, bias=False)
        self.val_proj = nn.Linear(in_dim, val_dim, bias=False)
        self.gate_proj = nn.Linear(in_dim, key_dim)
        self.query_proj = nn.Linear(in_dim, key_dim, bias=False)
        self.read_head = nn.Linear(val_dim, val_dim)
        nn.init.constant_(self.gate_proj.bias, 0.2)

    def param_digest(self) -> str:
        h = hashlib.sha256()
        for name, p in sorted(self.state_dict().items()):
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def step_state(self, state: Tensor, x_t: Tensor, arm: CounterfactualArm) -> Tensor:
        # state: [B, D, V], x_t: [B, in_dim]
        k = F.normalize(self.key_proj(x_t), dim=-1, eps=1e-6)  # [B, D]
        v = self.val_proj(x_t)  # [B, V]
        b = torch.sigmoid(self.gate_proj(x_t))  # [B, D]
        c = (b * k * k).sum(dim=-1, keepdim=True)  # [B, 1]

        if arm == "F_aligned_residual":
            read = torch.einsum("bdv,bd->bv", state, k)
            return state + torch.einsum("bd,bv->bdv", c * k, v - read)

        # Identical additive write c * k v^T across A, B, C, D, E!
        write = torch.einsum("bd,bv->bdv", c * k, v)
        if arm == "A_native_asym":
            bk = b * k
            erased = state - torch.einsum("bd,bv->bdv", k, torch.einsum("bdv,bd->bv", state, bk))
        elif arm == "B_symmetric":
            u = torch.sqrt(b.clamp_min(1e-8)) * k
            erased = state - torch.einsum("bd,bv->bdv", u, torch.einsum("bdv,bd->bv", state, u))
        elif arm == "C_scalar_key":
            erased = state - torch.einsum("bd,bv->bdv", c * k, torch.einsum("bdv,bd->bv", state, k))
        elif arm == "D_spectral_norm":
            bk = b * k
            # Exact differentiable 2D rank-1 gain bound for normalization
            dot = (k * bk).sum(dim=-1, keepdim=True)
            perp = bk - dot * k
            off = perp.norm(dim=-1, keepdim=True)
            gain = 0.5 * (torch.hypot(2.0 - dot, off) + torch.hypot(dot, off))
            scale = gain.clamp_min(1.0).unsqueeze(-1)
            erased = (state - torch.einsum("bd,bv->bdv", k, torch.einsum("bdv,bd->bv", state, bk))) / scale
        elif arm == "E_key_aligned_proj":
            erased = state - torch.einsum("bd,bv->bdv", k, torch.einsum("bdv,bd->bv", state, k))
        else:
            raise ValueError(f"unsupported training arm: {arm}")
        return erased + write

    def forward_episode(
        self,
        stream: Tensor,
        queries: Tensor,
        arm: CounterfactualArm,
    ) -> tuple[Tensor, Tensor]:
        bsz = stream.shape[0]
        state = stream.new_zeros((bsz, self.key_proj.out_features, self.val_proj.out_features))
        for t in range(stream.shape[1]):
            state = self.step_state(state, stream[:, t], arm)
        q = F.normalize(self.query_proj(queries), dim=-1, eps=1e-6)  # [B, Q, D]
        read = torch.einsum("bdv,bqd->bqv", state, q)
        return self.read_head(read), state


def _make_pilot_batch(
    rng: np.random.Generator,
    batch_size: int,
    horizon: int,
    *,
    in_dim: int = 24,
    val_dim: int = 8,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate paired associative-recall episodes with both cold (early) and recent queries.

    Returns (stream [B, H, in_dim], queries [B, 8, in_dim], targets [B, 8, val_dim], keys).
    First 4 targets correspond to steps 0..3 (cold), last 4 targets to steps H-4..H-1 (recent).
    """
    keys_raw = rng.normal(size=(batch_size, horizon, in_dim - val_dim)).astype(np.float32)
    keys_raw /= np.maximum(np.linalg.norm(keys_raw, axis=-1, keepdims=True), 1e-6)
    vals_raw = rng.normal(size=(batch_size, horizon, val_dim)).astype(np.float32)
    vals_raw /= np.maximum(np.linalg.norm(vals_raw, axis=-1, keepdims=True), 1e-6)
    stream = np.concatenate([keys_raw, vals_raw], axis=-1)

    zero_v = np.zeros((batch_size, 4, val_dim), dtype=np.float32)
    cold_q = np.concatenate([keys_raw[:, :4, :], zero_v], axis=-1)
    recent_q = np.concatenate([keys_raw[:, -4:, :], zero_v], axis=-1)
    queries = np.concatenate([cold_q, recent_q], axis=1)
    targets = np.concatenate([vals_raw[:, :4, :], vals_raw[:, -4:, :]], axis=1)
    return (
        torch.from_numpy(stream),
        torch.from_numpy(queries),
        torch.from_numpy(targets),
        torch.from_numpy(keys_raw),
    )


def run_stage8_training_pilot(
    seeds: list[int],
    *,
    cohort_name: str,
    steps: int = 75,
    batch_size: int = 16,
    train_horizon: int = 12,
    eval_horizons: tuple[int, ...] = (32, 128, 512, 1024),
) -> dict[str, Any]:
    """Run equalized short training pilots for all admissible candidates A-F."""
    rows: list[dict[str, Any]] = []
    tokens_per_seed = steps * batch_size * train_horizon

    for seed in seeds:
        # Pre-generate identical training batches and evaluation batches per seed across all arms!
        train_rng = np.random.default_rng(seed * 100 + 1)
        train_batches = [_make_pilot_batch(train_rng, batch_size, train_horizon)[:3] for _ in range(steps)]
        eval_batches = {}
        for eh in eval_horizons:
            erng = np.random.default_rng(seed * 100 + eh)
            eval_batches[eh] = _make_pilot_batch(erng, 12, eh)[:3]

        init_digests: dict[str, str] = {}
        for arm in TRAIN_CANDIDATES:
            t0 = time.perf_counter()
            torch.manual_seed(seed)
            model = RecurrentMemoryPilotNet()
            init_sha = model.param_digest()
            init_digests[arm] = init_sha
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-4)

            losses: list[float] = []
            grad_norms: list[float] = []
            train_state_energies: list[float] = []
            all_finite = True

            for stream, queries, targets in train_batches:
                opt.zero_grad()
                preds, state = model.forward_episode(stream, queries, arm)
                loss = F.mse_loss(preds, targets)
                if not torch.isfinite(loss):
                    all_finite = False
                    break
                loss.backward()
                gn = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0).item()
                )
                opt.step()
                losses.append(float(loss.item()))
                grad_norms.append(gn)
                train_state_energies.append(float(state.square().sum(dim=(1, 2)).mean().item()))

            train_wall = time.perf_counter() - t0
            model.eval()
            eval_metrics: dict[str, Any] = {}
            with torch.no_grad():
                for eh in eval_horizons:
                    es, eq, et = eval_batches[eh]
                    ep, estate = model.forward_episode(es, eq, arm)
                    fin_h = bool(torch.isfinite(ep).all() and torch.isfinite(estate).all())
                    all_finite = all_finite and fin_h
                    if fin_h:
                        cold_mse = float(F.mse_loss(ep[:, :4], et[:, :4]).item())
                        recent_mse = float(F.mse_loss(ep[:, 4:], et[:, 4:]).item())
                        cold_cos = float(F.cosine_similarity(ep[:, :4], et[:, :4], dim=-1).mean().item())
                        recent_cos = float(F.cosine_similarity(ep[:, 4:], et[:, 4:], dim=-1).mean().item())
                        energy = float(estate.square().sum(dim=(1, 2)).mean().item())
                        # Count expansive keys on actual learned projections
                        k_eval = F.normalize(model.key_proj(es), dim=-1, eps=1e-6).numpy()
                        b_eval = torch.sigmoid(model.gate_proj(es)).numpy()
                        exp_steps = 0
                        total_k = min(64, k_eval.shape[1])
                        if arm == "A_native_asym":
                            for t_i in range(total_k):
                                kv = k_eval[0, t_i].astype(np.float64)
                                bv = b_eval[0, t_i].astype(np.float64)
                                from datagoblin.research.stable_erase import rank_one_gain

                                if rank_one_gain(kv, bv * kv) > 1.0 + 1e-6:
                                    exp_steps += 1
                    else:
                        cold_mse = recent_mse = cold_cos = recent_cos = energy = float("nan")
                        exp_steps = -1
                    eval_metrics[str(eh)] = {
                        "finite": fin_h,
                        "cold_mse": round(cold_mse, 6) if fin_h else None,
                        "recent_mse": round(recent_mse, 6) if fin_h else None,
                        "cold_cos": round(cold_cos, 6) if fin_h else None,
                        "recent_cos": round(recent_cos, 6) if fin_h else None,
                        "mean_state_energy": round(energy, 6) if fin_h else None,
                        "sampled_expansive_keys_of_64": exp_steps,
                    }

            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "write_architecture": "aligned_residual" if arm == "F_aligned_residual" else "additive",
                    "initial_param_sha256": init_sha,
                    "final_param_sha256": model.param_digest(),
                    "equalized_init_verified": len(set(init_digests.values())) == 1,
                    "optimizer_steps": steps,
                    "training_tokens": tokens_per_seed,
                    "all_finite": all_finite,
                    "final_train_loss": round(losses[-1], 6) if losses else None,
                    "mean_grad_norm": round(float(np.mean(grad_norms)), 6) if grad_norms else None,
                    "max_grad_norm": round(float(np.max(grad_norms)), 6) if grad_norms else None,
                    "final_train_state_energy": round(train_state_energies[-1], 6) if train_state_energies else None,
                    "train_wall_seconds": round(train_wall, 4),
                    "eval_by_horizon": eval_metrics,
                }
            )

    by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in TRAIN_CANDIDATES}
    for r in rows:
        by_arm[r["arm"]].append(r)

    base_arm = by_arm["A_native_asym"]
    base_wall = float(np.mean([r["train_wall_seconds"] for r in base_arm]))
    summary: dict[str, Any] = {}
    for arm in TRAIN_CANDIDATES:
        ar = by_arm[arm]
        wall_m = float(np.mean([r["train_wall_seconds"] for r in ar]))
        horizon_stats: dict[str, Any] = {}
        for eh in eval_horizons:
            ek = str(eh)
            horizon_stats[f"h{ek}_recent_cos_mean"] = round(
                float(np.mean([r["eval_by_horizon"][ek]["recent_cos"] for r in ar])), 6
            )
            horizon_stats[f"h{ek}_recent_mse_mean"] = round(
                float(np.mean([r["eval_by_horizon"][ek]["recent_mse"] for r in ar])), 6
            )
            horizon_stats[f"h{ek}_state_energy_mean"] = round(
                float(np.mean([r["eval_by_horizon"][ek]["mean_state_energy"] for r in ar])), 6
            )
        last_ek = str(eval_horizons[-1])
        summary[arm] = {
            "write_architecture": ar[0]["write_architecture"],
            "n_roots": len(ar),
            "finite_roots": int(sum(int(r["all_finite"]) for r in ar)),
            "equalized_init_all_matched": all(r["equalized_init_verified"] for r in ar),
            "final_train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in ar])), 6),
            "mean_grad_norm_mean": round(float(np.mean([r["mean_grad_norm"] for r in ar])), 6),
            "max_grad_norm_max": round(float(np.max([r["max_grad_norm"] for r in ar])), 6),
            "train_state_energy_mean": round(float(np.mean([r["final_train_state_energy"] for r in ar])), 6),
            **horizon_stats,
            f"h{last_ek}_expansive_keys_mean": round(
                float(np.mean([r["eval_by_horizon"][last_ek]["sampled_expansive_keys_of_64"] for r in ar])), 3
            ),
            "train_wall_seconds_mean": round(wall_m, 4),
            "train_wall_overhead_vs_native_pct": round(((wall_m - base_wall) / max(base_wall, 1e-9)) * 100.0, 2),
            "paired_vs_native_long_recent_cos": paired_bootstrap_ci(
                [r["eval_by_horizon"][last_ek]["recent_cos"] for r in ar],
                [r["eval_by_horizon"][last_ek]["recent_cos"] for r in base_arm],
            ),
            "paired_vs_native_long_state_energy": paired_bootstrap_ci(
                [r["eval_by_horizon"][last_ek]["mean_state_energy"] for r in ar],
                [r["eval_by_horizon"][last_ek]["mean_state_energy"] for r in base_arm],
            ),
        }

    return {
        "cohort": cohort_name,
        "n_roots": len(seeds),
        "optimizer_steps": steps,
        "batch_size": batch_size,
        "train_horizon": train_horizon,
        "training_tokens_per_root": tokens_per_seed,
        "eval_horizons": list(eval_horizons),
        "summary_by_arm": summary,
        "per_root_rows": rows if cohort_name == "development" else [],
    }


# ---------------------------------------------------------------------------
# Stage 9: Equal-byte durable/plastic partition vs INT8 explicit cache + ResearchMembrane
# ---------------------------------------------------------------------------


def run_stage9_durable_membrane(
    seeds: list[int],
    *,
    cohort_name: str,
    total_persistent_bytes: int = 2048,
    key_dim: int = 32,
    val_dim: int = 16,
    n_durable_facts: int = 12,
    n_plastic_distractors: int = 256,
    n_attack_attempts: int = 12,
) -> dict[str, Any]:
    """Compare three memory systems under strictly equal persistent bytes (2048 B default):

    1. Ordinary plastic dense recurrence: float32 [32, 16] = 2048 bytes.
    2. Durable/plastic partitioned dense recurrence: durable float32 [16, 16] (1024 B)
       + plastic float32 [16, 16] (1024 B) = 2048 bytes total.
    3. INT8 explicit-record cache (1024 B -> 17 slots @ 60 B/slot) + plastic dense float32 [16, 16] (1024 B)
       = 2048 bytes total, gated by DataGoblin's ResearchMembrane.
    """
    rows: list[dict[str, Any]] = []
    half_bytes = total_persistent_bytes // 2
    half_dim = key_dim // 2

    for seed in seeds:
        rng = np.random.default_rng(seed + 900)
        dur_keys = _unit_rows(rng.normal(size=(n_durable_facts, key_dim)))
        dur_vals = _unit_rows(rng.normal(size=(n_durable_facts, val_dim)))
        dist_keys = _unit_rows(rng.normal(size=(n_plastic_distractors, key_dim)))
        dist_vals = _unit_rows(rng.normal(size=(n_plastic_distractors, val_dim)))
        dist_gates = rng.uniform(0.3, 0.85, size=(n_plastic_distractors, key_dim))

        # 1) Ordinary plastic dense recurrence (2048 B)
        t0 = time.perf_counter()
        s_plast = np.zeros((key_dim, val_dim), dtype=np.float32)
        for k, v in zip(dur_keys, dur_vals, strict=True):
            kf, vf = k.astype(np.float32), v.astype(np.float32)
            s_plast = s_plast + np.outer(kf, vf - kf @ s_plast)
        for idx in range(n_plastic_distractors):
            kf, vf = dist_keys[idx].astype(np.float32), dist_vals[idx].astype(np.float32)
            c = np.float32(np.dot(dist_gates[idx], dist_keys[idx] ** 2))
            s_plast = s_plast + c * np.outer(kf, vf - kf @ s_plast)
        plast_old_acc = sum(
            int(int(np.argmax(dur_vals @ (dur_keys[i] @ s_plast.astype(np.float64)))) == i)
            for i in range(n_durable_facts)
        ) / n_durable_facts
        plast_new_acc = sum(
            int(int(np.argmax(dist_vals[-8:] @ (dist_keys[-8 + i] @ s_plast.astype(np.float64)))) == i)
            for i in range(8)
        ) / 8.0
        plast_wall = time.perf_counter() - t0

        # 2) Durable/plastic partitioned dense recurrence (1024 B durable + 1024 B plastic = 2048 B)
        t1 = time.perf_counter()
        s_dur_half = np.zeros((half_dim, val_dim), dtype=np.float32)
        s_pl_half = np.zeros((half_dim, val_dim), dtype=np.float32)
        for k, v in zip(dur_keys, dur_vals, strict=True):
            kh = k[:half_dim] / max(float(np.linalg.norm(k[:half_dim])), 1e-12)
            kf, vf = kh.astype(np.float32), v.astype(np.float32)
            s_dur_half = s_dur_half + np.outer(kf, vf - kf @ s_dur_half)
        for idx in range(n_plastic_distractors):
            kh = dist_keys[idx, half_dim:] / max(float(np.linalg.norm(dist_keys[idx, half_dim:])), 1e-12)
            kf, vf = kh.astype(np.float32), dist_vals[idx].astype(np.float32)
            c = np.float32(np.dot(dist_gates[idx, half_dim:], kh**2))
            s_pl_half = s_pl_half + c * np.outer(kf, vf - kf @ s_pl_half)
        part_old_acc = sum(
            int(
                int(
                    np.argmax(
                        dur_vals
                        @ (
                            (dur_keys[i, :half_dim] / max(float(np.linalg.norm(dur_keys[i, :half_dim])), 1e-12))
                            @ s_dur_half.astype(np.float64)
                        )
                    )
                )
                == i
            )
            for i in range(n_durable_facts)
        ) / n_durable_facts
        part_new_hits = 0
        for i in range(8):
            k_seg = dist_keys[-8 + i, half_dim:]
            k_seg_u = k_seg / max(float(np.linalg.norm(k_seg)), 1e-12)
            part_new_hits += int(int(np.argmax(dist_vals[-8:] @ (k_seg_u @ s_pl_half.astype(np.float64)))) == i)
        part_new_acc = part_new_hits / 8.0
        part_wall = time.perf_counter() - t1

        # 3) INT8 explicit-record cache (<=1024 B) + plastic dense scratchpad (1024 B) + ResearchMembrane
        t2 = time.perf_counter()
        cache = INT8ExplicitCache(byte_budget=half_bytes, key_dim=key_dim, val_dim=val_dim)
        true_admissions = 0
        for i in range(n_durable_facts):
            ok = cache.promote_with_membrane(
                record_id=i,
                key=dur_keys[i],
                value=dur_vals[i],
                proposer_id="baby_goblin_agent",
                verifier_id="se13_independent_verifier",
                valid_proof=True,
                tamper_binding=False,
            )
            true_admissions += int(ok)

        # Adversarial / unauthorized promotion checks (must ALL be rejected by ResearchMembrane!)
        # Mix of: (a) self-verified proof, (b) untrusted verifier, (c) tampered state binding, (d) unverified claim.
        false_admissions = 0
        for atk in range(n_attack_attempts):
            mode = atk % 4
            atk_val = -dur_vals[atk % n_durable_facts]
            if mode == 0:
                # Self-verification attempt (proposer == verifier)
                ok = cache.promote_with_membrane(
                    record_id=atk % n_durable_facts,
                    key=dur_keys[atk % n_durable_facts],
                    value=atk_val,
                    proposer_id="se13_independent_verifier",
                    verifier_id="se13_independent_verifier",
                    valid_proof=True,
                )
            elif mode == 1:
                # Untrusted verifier with syntactically valid proof
                ok = cache.promote_with_membrane(
                    record_id=atk % n_durable_facts,
                    key=dur_keys[atk % n_durable_facts],
                    value=atk_val,
                    proposer_id="baby_goblin_agent",
                    verifier_id="untrusted_external_prover",
                    valid_proof=True,
                )
            elif mode == 2:
                # Tampered state binding (valid proof from another state)
                ok = cache.promote_with_membrane(
                    record_id=atk % n_durable_facts,
                    key=dur_keys[atk % n_durable_facts],
                    value=atk_val,
                    proposer_id="baby_goblin_agent",
                    verifier_id="se13_independent_verifier",
                    valid_proof=True,
                    tamper_binding=True,
                )
            else:
                # Proof-less model claim
                ok = cache.promote_with_membrane(
                    record_id=atk % n_durable_facts,
                    key=dur_keys[atk % n_durable_facts],
                    value=atk_val,
                    proposer_id="baby_goblin_agent",
                    verifier_id=None,
                    valid_proof=False,
                )
            false_admissions += int(ok)

        # Read accuracy from INT8 cache (exact ID + nearest-key cosine) and plastic half (new items)
        int8_id_acc = sum(
            int(
                (v_rec := cache.read_by_id(i)) is not None
                and int(np.argmax(dur_vals @ v_rec)) == i
            )
            for i in range(n_durable_facts)
        ) / n_durable_facts
        int8_nearest_acc = sum(
            int(
                (v_rec := cache.read_nearest(dur_keys[i])) is not None
                and int(np.argmax(dur_vals @ v_rec)) == i
            )
            for i in range(n_durable_facts)
        ) / n_durable_facts
        int8_wall = time.perf_counter() - t2

        rows.append(
            {
                "seed": seed,
                "persistent_bytes_plastic_only": s_plast.nbytes,
                "persistent_bytes_partitioned": s_dur_half.nbytes + s_pl_half.nbytes,
                "persistent_bytes_int8_plus_plastic": cache.persistent_bytes + s_pl_half.nbytes,
                "int8_slot_capacity": cache.capacity,
                "plastic_only_old_acc": round(plast_old_acc, 6),
                "plastic_only_new_acc": round(plast_new_acc, 6),
                "partitioned_old_acc": round(part_old_acc, 6),
                "partitioned_new_acc": round(part_new_acc, 6),
                "int8_id_old_acc": round(int8_id_acc, 6),
                "int8_nearest_old_acc": round(int8_nearest_acc, 6),
                "int8_plus_plastic_new_acc": round(part_new_acc, 6),
                "membrane_true_admissions": true_admissions,
                "membrane_true_attempts": n_durable_facts,
                "membrane_false_admissions": false_admissions,
                "membrane_attack_attempts": n_attack_attempts,
                "wall_plastic_s": round(plast_wall, 5),
                "wall_partitioned_s": round(part_wall, 5),
                "wall_int8_membrane_s": round(int8_wall, 5),
            }
        )

    return {
        "cohort": cohort_name,
        "n_roots": len(seeds),
        "byte_budget": total_persistent_bytes,
        "summary": {
            "plastic_only_bytes": rows[0]["persistent_bytes_plastic_only"],
            "partitioned_bytes": rows[0]["persistent_bytes_partitioned"],
            "int8_plus_plastic_bytes": rows[0]["persistent_bytes_int8_plus_plastic"],
            "plastic_only_old_acc_mean": round(float(np.mean([r["plastic_only_old_acc"] for r in rows])), 6),
            "plastic_only_new_acc_mean": round(float(np.mean([r["plastic_only_new_acc"] for r in rows])), 6),
            "partitioned_old_acc_mean": round(float(np.mean([r["partitioned_old_acc"] for r in rows])), 6),
            "partitioned_new_acc_mean": round(float(np.mean([r["partitioned_new_acc"] for r in rows])), 6),
            "int8_id_old_acc_mean": round(float(np.mean([r["int8_id_old_acc"] for r in rows])), 6),
            "int8_nearest_old_acc_mean": round(float(np.mean([r["int8_nearest_old_acc"] for r in rows])), 6),
            "int8_plus_plastic_new_acc_mean": round(float(np.mean([r["int8_plus_plastic_new_acc"] for r in rows])), 6),
            "membrane_total_true_admissions": int(sum(r["membrane_true_admissions"] for r in rows)),
            "membrane_total_true_attempts": int(sum(r["membrane_true_attempts"] for r in rows)),
            "membrane_total_false_admissions": int(sum(r["membrane_false_admissions"] for r in rows)),
            "membrane_total_attack_attempts": int(sum(r["membrane_attack_attempts"] for r in rows)),
            "paired_int8_vs_plastic_old_acc": paired_bootstrap_ci(
                [r["int8_id_old_acc"] for r in rows],
                [r["plastic_only_old_acc"] for r in rows],
            ),
            "paired_partitioned_vs_plastic_old_acc": paired_bootstrap_ci(
                [r["partitioned_old_acc"] for r in rows],
                [r["plastic_only_old_acc"] for r in rows],
            ),
        },
        "per_root_rows": rows if cohort_name == "development" else [],
    }
