"""Reusable Agonist BPD-assisted adaptive looped inference backend (BPD-INFER-01).

Supports immutable 999,352,320-parameter native Aleph Direct-A safetensors (CPU BF16/FP32
with RAM watchdog and strict SHA-256 verification) as well as tiny native Aleph fixtures
for fast hosted CI verification.

Every execution path explicitly tags whether it is an EXACT_EXECUTION optimization
(verified against ordinary native logits & greedy outputs) or an APPROXIMATE_MODIFICATION
(evaluated separately with matched random, shuffled, and ordinary-SVD controls).
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from .algebra import (
    LoopScheduleAlgebra,
    OptimizationClass,
    StateSpaceSpec,
)
from .watchdog import RAMWatchdog

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts" / "research_v2") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "research_v2"))

from local_worker import AlephNativeModel  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class BPDCalibrationArtifact:
    """Mechanistic subspaces, epistemic gate, and Delta-V predictor fit ONLY on calibration roots."""

    width: int
    rank: int
    # [width, rank] orthonormal columns
    bpd_basis: Tensor
    svd_basis: Tensor
    random_basis: Tensor
    # [width] steering direction (unit norm) + matched random control
    bpd_steer_dir: Tensor
    random_steer_dir: Tensor
    # Epistemic damping parameters (fit on calibration)
    epistemic_damping_slope: float = 1.0
    epistemic_drift_center: float = 0.5
    # Confidence halting threshold (fit on calibration)
    confidence_margin_threshold: float = 1.5
    # Prospective Delta V_k linear predictor weights on standardized BPD features
    delta_v_weights: list[float] = field(default_factory=list)
    delta_v_bias: float = 0.0
    delta_v_feat_mean: list[float] = field(default_factory=list)
    delta_v_feat_std: list[float] = field(default_factory=list)
    # Logit-only Delta V_k predictor weights (baseline)
    logit_dv_weights: list[float] = field(default_factory=list)
    logit_dv_bias: float = 0.0
    logit_dv_feat_mean: list[float] = field(default_factory=list)
    logit_dv_feat_std: list[float] = field(default_factory=list)
    # Floodgates BPD adapter direction [width, rank] for shallow K=1 -> K=2 alignment
    floodgates_u: Tensor | None = None
    floodgates_v: Tensor | None = None
    floodgates_rand_u: Tensor | None = None
    floodgates_rand_v: Tensor | None = None
    calibration_root_count: int = 0

    def extract_bpd_features(self, loop_tel: dict[str, Any]) -> list[float]:
        return [
            float(loop_tel["k"]),
            float(loop_tel["hidden_norm"]),
            float(loop_tel["delta_norm"]),
            float(loop_tel["rel_delta"]),
            float(loop_tel["bpd_energy_frac"]),
            float(loop_tel["bpd_delta_align"]),
            float(loop_tel["top2_margin"]),
            float(loop_tel["entropy"]),
        ]

    def extract_logit_features(self, loop_tel: dict[str, Any]) -> list[float]:
        return [
            float(loop_tel["k"]),
            float(loop_tel["top2_margin"]),
            float(loop_tel["entropy"]),
            float(loop_tel["top1_prob"]),
        ]

    def predict_delta_v(self, loop_tel: dict[str, Any], *, use_bpd: bool = True) -> float:
        if use_bpd and self.delta_v_weights:
            feats = self.extract_bpd_features(loop_tel)
            means, stds, ws, b = self.delta_v_feat_mean, self.delta_v_feat_std, self.delta_v_weights, self.delta_v_bias
        elif self.logit_dv_weights:
            feats = self.extract_logit_features(loop_tel)
            means, stds, ws, b = (
                self.logit_dv_feat_mean,
                self.logit_dv_feat_std,
                self.logit_dv_weights,
                self.logit_dv_bias,
            )
        else:
            return 0.0
        z = [(x - m) / (s if s > 1e-8 else 1.0) for x, m, s in zip(feats, means, stds, strict=False)]
        return float(b + sum(w * v for w, v in zip(ws, z, strict=False)))


def _ridge_fit(
    xs: list[list[float]], ys: list[float], l2: float = 1.0
) -> tuple[list[float], float, list[float], list[float]]:
    if not xs:
        return [], 0.0, [], []
    X = torch.tensor(xs, dtype=torch.float64)
    y = torch.tensor(ys, dtype=torch.float64)
    mean = X.mean(dim=0)
    std = X.std(dim=0, unbiased=False).clamp_min(1e-6)
    Xn = (X - mean) / std
    n, d = Xn.shape
    ones = torch.ones((n, 1), dtype=torch.float64)
    A = torch.cat([Xn, ones], dim=1)
    reg = torch.eye(d + 1, dtype=torch.float64) * l2
    reg[-1, -1] = 1e-6
    sol = torch.linalg.solve(A.T @ A + reg, A.T @ y)
    w = sol[:-1].tolist()
    b = float(sol[-1].item())
    return w, b, mean.tolist(), std.tolist()


def _orthonormal_columns(mat: Tensor, rank: int, generator: torch.Generator | None = None) -> Tensor:
    """Return [width, rank] float32 orthonormal columns via SVD."""
    w = mat.shape[0]
    r = min(rank, w)
    if mat.ndim == 2 and mat.shape[1] >= 1 and float(mat.float().norm().item()) > 1e-10:
        u, _, _ = torch.linalg.svd(mat.float(), full_matrices=False)
        if u.shape[1] >= r:
            return u[:, :r].contiguous()
    rand = torch.randn((w, r), generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(rand)
    return q[:, :r].contiguous()


def _logit_stats(logits_1d: Tensor) -> dict[str, Any]:
    lf = logits_1d.float()
    probs = torch.softmax(lf, dim=-1)
    top2 = torch.topk(lf, k=min(2, lf.numel()))
    top1_id = int(top2.indices[0].item())
    top1_val = float(top2.values[0].item())
    top2_val = float(top2.values[1].item()) if top2.values.numel() > 1 else top1_val
    margin = top1_val - top2_val
    top1_prob = float(probs[top1_id].item())
    entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
    return {
        "top1_id": top1_id,
        "top1_logit": top1_val,
        "top2_margin": margin,
        "top1_prob": top1_prob,
        "entropy": entropy,
    }


def load_native_aleph_checkpoint(
    weights_path: Path,
    *,
    expected_sha256: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    watchdog: RAMWatchdog | None = None,
) -> tuple[AlephNativeModel, str]:
    """Load immutable 999,352,320-param native Aleph checkpoint strictly via meta device."""
    from safetensors import safe_open

    if watchdog is not None:
        watchdog.check("before_sha256")
    actual_sha = file_sha256(weights_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}")
    if watchdog is not None:
        watchdog.check("before_meta_load")

    with torch.device("meta"):
        model = AlephNativeModel()
    expected = model.state_dict()
    state: dict[str, Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as src:
        if set(src.keys()) != set(expected):
            raise ValueError("Native Aleph checkpoint key mismatch")
        for name, ref in expected.items():
            t = src.get_tensor(name)
            if tuple(t.shape) != tuple(ref.shape):
                raise ValueError(f"Shape mismatch on {name}: {tuple(t.shape)} != {tuple(ref.shape)}")
            state[name] = t.to(dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 999_352_320:
        raise ValueError(f"Expected 999,352,320 parameters, got {n_params}")
    model.eval()
    if watchdog is not None:
        watchdog.check("after_load_checkpoint")
    return model, actual_sha


def build_tiny_native_aleph(
    *,
    width: int = 64,
    vocab: int = 256,
    heads: int = 4,
    kv: int = 2,
    core_ff: int = 256,
    dtype: torch.dtype = torch.float32,
    seed: int = 101,
) -> AlephNativeModel:
    """Deterministic tiny native Aleph (same 14-block [0,(1..10)^K,11..13] topology)."""
    torch.manual_seed(seed)
    model = AlephNativeModel(width=width, vocab=vocab, heads=heads, kv=kv, core_ff=core_ff)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.mul_(0.35)
    return model.to(dtype=dtype).eval()


class AgonistBPDInferenceBackend:
    """Reusable Agonist inference engine implementing A = (S, Phi, w, rho, g, sigma, pi)."""

    def __init__(
        self,
        model: AlephNativeModel,
        spec: StateSpaceSpec,
        *,
        dtype: torch.dtype = torch.bfloat16,
        watchdog: RAMWatchdog | None = None,
    ) -> None:
        self.model = model.eval()
        self.spec = spec
        self.dtype = dtype
        self.watchdog = watchdog
        self.device = next(model.parameters()).device

    def _readout_logits(self, h_last: Tensor) -> Tensor:
        """Apply final RMSNorm + tied embed readout to [1, 1, d] or [1, d] hidden state."""
        h_in = h_last if h_last.ndim == 2 else h_last[:, -1, :]
        return F.linear(self.model.norm(h_in), self.model.embed.weight)[0].float()

    def _run_exit_shell(
        self,
        h_core: Tensor,
        *,
        start_pos: int = 0,
        exit_caches: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        x = h_core
        new_exit: list[tuple[Tensor, Tensor]] = []
        for idx, blk_id in enumerate(range(self.spec.core_end, self.spec.num_physical_blocks)):
            c = None if exit_caches is None else exit_caches[idx]
            x, c_new = self.model.blocks[blk_id](x, start_pos=start_pos, kv_cache=c)
            new_exit.append(c_new)
        return x, new_exit

    def _run_block_exact(
        self,
        blk: Any,
        x: Tensor,
        *,
        start_pos: int,
        kv_cache: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Run one AlephBlock with exact causal masking even for chunked append (t>1, kv_cache!=None)."""
        b, t, d = x.shape
        if t <= 1 or kv_cache is None:
            return blk(x, start_pos=start_pos, kv_cache=kv_cache)
        z = blk.n1(x)
        q = blk.rope(blk.q(z).view(b, t, blk.h, blk.k).transpose(1, 2), start_pos)
        k = blk.rope(blk.kp(z).view(b, t, blk.kv, blk.k).transpose(1, 2), start_pos)
        v = blk.v(z).view(b, t, blk.kv, blk.k).transpose(1, 2)
        past = kv_cache[0].shape[2]
        k = torch.cat((kv_cache[0], k), dim=2)
        v = torch.cat((kv_cache[1], v), dim=2)
        new_cache = (k, v)
        k_exp = k.repeat_interleave(blk.h // blk.kv, dim=1)
        v_exp = v.repeat_interleave(blk.h // blk.kv, dim=1)
        q_idx = torch.arange(past, past + t, device=x.device)[:, None]
        k_idx = torch.arange(0, past + t, device=x.device)[None, :]
        causal_mask = k_idx <= q_idx
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=causal_mask)
        x = x + blk.o(attn.transpose(1, 2).reshape(b, t, d))
        z = blk.n2(x)
        x = x + blk.down(F.silu(blk.gate(z)) * blk.up(z))
        return x, new_cache

    @torch.inference_mode()
    def forward_cold_k(
        self,
        token_ids: Sequence[int],
        k: int,
        *,
        start_pos: int = 0,
        caches: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]], dict[str, Any]]:
        """Ordinary native fixed-depth forward at depth K with independent per-visit KV."""
        sched = self.spec.schedule_for_k(k)
        t0 = time.perf_counter()
        x = self.model.embed(torch.tensor([list(token_ids)], dtype=torch.long, device=self.device))
        new_caches: list[tuple[Tensor, Tensor]] = []
        for visit_idx, phys in enumerate(sched):
            c = None if caches is None else caches[visit_idx]
            x, c_new = self._run_block_exact(self.model.blocks[phys], x, start_pos=start_pos, kv_cache=c)
            new_caches.append(c_new)
        logits = self._readout_logits(x)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        kv_bytes = sum(
            int(k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()) for k_t, v_t in new_caches
        )
        stats = {
            "K": k,
            "optimization_class": OptimizationClass.EXACT_EXECUTION.value,
            "tokens": len(token_ids),
            "executed_blocks_per_token": len(sched),
            "actual_block_token_visits": len(token_ids) * len(sched),
            "kv_cache_bytes": kv_bytes,
            "wall_ms": wall_ms,
        }
        return logits, new_caches, stats

    @torch.inference_mode()
    def forward_incremental_depths(
        self,
        token_ids: Sequence[int],
        depths: Sequence[int] = (1, 2, 3, 4, 6, 8),
        *,
        calibration: BPDCalibrationArtifact | None = None,
        algebra: LoopScheduleAlgebra | None = None,
        donor_gates: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Execute shared entry block 0 + incremental core loops 1..max(depths).

        When algebra is None or exact (w=none, g=unconditional, rho=dense), this is an
        EXACT_EXECUTION optimization producing bitwise-identical logits to cold K.
        When w or g is active, it applies the specified approximate mechanistic intervention.
        """
        depths_sorted = tuple(sorted(set(int(d) for d in depths)))
        max_k = depths_sorted[-1]
        n_tok = len(token_ids)
        t0 = time.perf_counter()

        x = self.model.embed(torch.tensor([list(token_ids)], dtype=torch.long, device=self.device))
        # Entry shell (block 0) — shared across all depths!
        for blk_id in range(0, self.spec.core_start):
            x, _ = self.model.blocks[blk_id](x, start_pos=0, kv_cache=None)

        block_token_visits = n_tok * self.spec.core_start
        per_loop_logits: dict[int, Tensor] = {}
        per_loop_telemetry: list[dict[str, Any]] = []
        per_loop_hidden: dict[int, Tensor] = {}
        per_loop_deltas: dict[int, Tensor] = {}

        w_mode = algebra.w.mode if algebra is not None else "none"
        w_alpha = algebra.w.alpha if algebra is not None else 0.0
        g_mode = algebra.g.mode if algebra is not None else "unconditional"
        g_damp = algebra.g.damping if algebra is not None else 1.0
        g_steer = algebra.g.steering_scale if algebra is not None else 0.0

        h_prev = x
        prev_delta_last: Tensor | None = None

        for k in range(1, max_k + 1):
            t_loop = time.perf_counter()
            h_in = h_prev
            x_cur = h_in
            for phys in range(self.spec.core_start, self.spec.core_end):
                x_cur, _ = self.model.blocks[phys](x_cur, start_pos=0, kv_cache=None)
            block_token_visits += n_tok * self.spec.core_block_count

            delta = x_cur - h_in
            eff_gate = 1.0
            modified = False

            # --- w: Component-selective recurrence (approximate modification) ---
            if w_mode != "none" and calibration is not None and w_alpha != 0.0:
                if w_mode == "bpd_selective":
                    basis = calibration.bpd_basis.to(device=delta.device, dtype=torch.float32)
                elif w_mode == "ordinary_svd":
                    basis = calibration.svd_basis.to(device=delta.device, dtype=torch.float32)
                elif w_mode == "random_subspace":
                    basis = calibration.random_basis.to(device=delta.device, dtype=torch.float32)
                elif w_mode == "shuffled_mask":
                    # Permute basis rows deterministically as a matched shuffled control
                    perm = torch.roll(torch.arange(calibration.bpd_basis.shape[0]), shifts=k * 17)
                    basis = calibration.bpd_basis[perm].to(device=delta.device, dtype=torch.float32)
                else:
                    basis = None
                if basis is not None:
                    df = delta.float()
                    proj = (df @ basis) @ basis.T
                    perp = df - proj
                    # Selectively amplify BPD-aligned component and damp orthogonal remainder
                    delta = ((1.0 + w_alpha) * proj + (1.0 - 0.5 * abs(w_alpha)) * perp).to(delta.dtype)
                    modified = True

            # --- g: Epistemically gated updates & low-rank residual steering ---
            if g_mode == "constant_damping":
                eff_gate = float(g_damp)
                delta = (delta.float() * eff_gate).to(delta.dtype)
                modified = True
            elif g_mode == "epistemic_gate" and calibration is not None:
                # State-dependent damping: damp updates with low BPD alignment / high relative drift
                d_last = delta[0, -1, :].float()
                h_last_f = h_in[0, -1, :].float()
                basis = calibration.bpd_basis.to(device=delta.device, dtype=torch.float32)
                d_norm = float(d_last.norm().item())
                bpd_frac = float(((d_last @ basis).norm().item() / max(d_norm, 1e-8)) ** 2)
                rel_d = d_norm / max(float(h_last_f.norm().item()), 1e-8)
                # Higher gate when aligned with BPD support & moderate drift; lower gate on late drift
                raw_score = calibration.epistemic_damping_slope * (bpd_frac - 0.25 * rel_d - 0.1 * (k - 1))
                eff_gate = float(1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, raw_score + 1.0)))))
                delta = (delta.float() * eff_gate).to(delta.dtype)
                modified = True
            elif g_mode == "shuffled_gate":
                eff_gate = float(donor_gates[k - 1]) if donor_gates is not None and k - 1 < len(donor_gates) else 0.5
                delta = (delta.float() * eff_gate).to(delta.dtype)
                modified = True
            elif g_mode == "bpd_steering" and calibration is not None and g_steer != 0.0:
                sdir = calibration.bpd_steer_dir.to(device=delta.device, dtype=torch.float32)
                scale = g_steer * float(delta[0, -1, :].float().norm().item())
                delta = (delta.float() + scale * sdir.view(1, 1, -1)).to(delta.dtype)
                modified = True
            elif g_mode == "random_steering" and calibration is not None and g_steer != 0.0:
                sdir = calibration.random_steer_dir.to(device=delta.device, dtype=torch.float32)
                scale = g_steer * float(delta[0, -1, :].float().norm().item())
                delta = (delta.float() + scale * sdir.view(1, 1, -1)).to(delta.dtype)
                modified = True

            h_next = (h_in + delta) if modified else x_cur
            h_last = h_next[0, -1, :].float()
            d_last = delta[0, -1, :].float()
            h_norm = float(h_last.norm().item())
            d_norm = float(d_last.norm().item())
            rel_delta = d_norm / max(float(h_in[0, -1, :].float().norm().item()), 1e-8)
            cos_prev = (
                float(F.cosine_similarity(d_last.unsqueeze(0), prev_delta_last.unsqueeze(0)).item())
                if prev_delta_last is not None and d_norm > 1e-10 and float(prev_delta_last.norm().item()) > 1e-10
                else 0.0
            )
            prev_delta_last = d_last

            bpd_energy_frac = 0.0
            bpd_delta_align = 0.0
            if calibration is not None:
                basis = calibration.bpd_basis.to(device=delta.device, dtype=torch.float32)
                bpd_energy_frac = float(((h_last @ basis).norm().item() / max(h_norm, 1e-8)) ** 2)
                bpd_delta_align = float(((d_last @ basis).norm().item() / max(d_norm, 1e-8)) ** 2)

            if k in depths_sorted:
                x_exit, _ = self._run_exit_shell(h_next, start_pos=0, exit_caches=None)
                logits_k = self._readout_logits(x_exit)
                lstats = _logit_stats(logits_k)
                per_loop_logits[k] = logits_k
                per_loop_hidden[k] = h_last.detach().cpu()
                per_loop_deltas[k] = d_last.detach().cpu()
                per_loop_telemetry.append(
                    {
                        "k": k,
                        "hidden_norm": round(h_norm, 5),
                        "delta_norm": round(d_norm, 5),
                        "rel_delta": round(rel_delta, 5),
                        "delta_cos_prev": round(cos_prev, 5),
                        "effective_gate": round(eff_gate, 5),
                        "bpd_energy_frac": round(bpd_energy_frac, 5),
                        "bpd_delta_align": round(bpd_delta_align, 5),
                        "loop_ms": round((time.perf_counter() - t_loop) * 1000.0, 3),
                        "cumulative_core_visits": block_token_visits,
                        "single_depth_block_token_visits": n_tok * len(self.spec.schedule_for_k(k)),
                        **lstats,
                    }
                )
            h_prev = h_next

        total_ms = (time.perf_counter() - t0) * 1000.0
        if self.watchdog is not None:
            self.watchdog.check(f"incremental_k_max{max_k}")
        return {
            "depths": list(depths_sorted),
            "logits": per_loop_logits,
            "telemetry": per_loop_telemetry,
            "hidden_last": per_loop_hidden,
            "delta_last": per_loop_deltas,
            "total_ms": total_ms,
            "shared_block_token_visits": block_token_visits + n_tok * self.spec.shell_block_count * len(depths_sorted),
            "optimization_class": (
                algebra.optimization_class().value if algebra is not None else OptimizationClass.EXACT_EXECUTION.value
            ),
        }

    @torch.inference_mode()
    def fit_bpd_calibration(
        self,
        calibration_items: Sequence[dict[str, Any]],
        *,
        depths: Sequence[int] = (1, 2, 3, 4),
        rank: int = 8,
        loop_cost: float = 0.01,
        seed: int = 1401,
    ) -> BPDCalibrationArtifact:
        """Fit BPD read/write subspace, steering vector, Floodgates adapter, & Delta-V predictor.

        STRICTLY consumes calibration_items only (independent of held-out evaluation roots).
        Each item must have keys: 'token_ids', 'option_tokens', 'optimal_option_indices'.
        """
        gen = torch.Generator().manual_seed(seed)
        deltas_weighted: list[Tensor] = []
        raw_hiddens: list[Tensor] = []
        pos_deltas: list[Tensor] = []
        neg_deltas: list[Tensor] = []
        h1_list: list[Tensor] = []
        h2_list: list[Tensor] = []
        trajectories: list[tuple[list[dict[str, Any]], list[float]]] = []

        # Collect hidden trajectories on calibration items (exact native execution)
        for item in calibration_items:
            out = self.forward_incremental_depths(item["token_ids"], depths=depths)
            tels = out["telemetry"]
            opt_toks: list[int] = item["option_tokens"]
            good_idx: set[int] = set(item.get("optimal_indices", item.get("optimal_option_indices", [])))

            vals: list[float] = []
            for tel in tels:
                k = tel["k"]
                logits = out["logits"][k]
                sel = torch.tensor([float(logits[t].item()) for t in opt_toks], dtype=torch.float64)
                probs = torch.softmax(sel, dim=0)
                opt_mass = float(sum(float(probs[i].item()) for i in good_idx))
                vals.append(opt_mass)
                raw_hiddens.append(out["hidden_last"][k].float())

            if 1 in out["hidden_last"] and 2 in out["hidden_last"]:
                h1_list.append(out["hidden_last"][1].float())
                h2_list.append(out["hidden_last"][2].float())

            for idx in range(len(tels) - 1):
                dv = vals[idx + 1] - vals[idx]
                k_next = tels[idx + 1]["k"]
                dvec = out["delta_last"][k_next].float()
                deltas_weighted.append(dvec * max(abs(dv), 1e-3))
                if dv > 0.0:
                    pos_deltas.append(dvec)
                elif dv < 0.0:
                    neg_deltas.append(dvec)
            trajectories.append((tels, vals, out["hidden_last"], out["delta_last"]))

        width = self.spec.width
        mat_bpd = torch.stack(deltas_weighted, dim=1) if deltas_weighted else torch.randn((width, rank), generator=gen)
        mat_svd = torch.stack(raw_hiddens, dim=1) if raw_hiddens else torch.randn((width, rank), generator=gen)
        bpd_basis = _orthonormal_columns(mat_bpd, rank=rank, generator=gen)
        svd_basis = _orthonormal_columns(mat_svd, rank=rank, generator=gen)
        rand_basis = _orthonormal_columns(torch.randn((width, rank), generator=gen), rank=rank, generator=gen)

        # BPD steering direction: contrast helpful-loop deltas minus harmful-loop deltas projected onto BPD basis
        if pos_deltas and neg_deltas:
            raw_dir = torch.stack(pos_deltas).mean(dim=0) - torch.stack(neg_deltas).mean(dim=0)
        elif pos_deltas:
            raw_dir = torch.stack(pos_deltas).mean(dim=0)
        else:
            raw_dir = bpd_basis[:, 0].clone()
        raw_dir = bpd_basis @ (bpd_basis.T @ raw_dir)
        bpd_steer_dir = raw_dir / raw_dir.norm().clamp_min(1e-8)
        rdir = torch.randn(width, generator=gen)
        random_steer_dir = rdir / rdir.norm().clamp_min(1e-8)

        # Floodgates BPD-selected adapter direction mapping K=1 hidden -> (K=2 - K=1) refinement
        fg_rank = min(4, rank, width)
        fg_u = bpd_basis[:, :fg_rank].contiguous()
        if h1_list and h2_list:
            H1 = torch.stack(h1_list, dim=0)  # [N, d]
            D12 = torch.stack(h2_list, dim=0) - H1  # [N, d]
            # Project target delta into BPD rank-r subspace and ridge-solve H1 @ fg_v ~ D12 @ fg_u
            target_low = D12 @ fg_u  # [N, r]
            # Solve in low-rank coordinates to stay O(N*d*r) even at d=2048
            H1_proj = H1 @ fg_u  # [N, r]
            A = H1_proj.T @ H1_proj + 1.0 * torch.eye(fg_rank)
            W_low = torch.linalg.solve(A, H1_proj.T @ target_low)  # [r, r]
            fg_v = (fg_u @ W_low).contiguous()  # [d, r], update = (h @ fg_v) @ fg_u.T
        else:
            fg_v = torch.zeros_like(fg_u)
        fg_rand_u = rand_basis[:, :fg_rank].contiguous()
        fg_rand_v = torch.randn(fg_v.shape, dtype=fg_v.dtype, device=fg_v.device, generator=gen)
        if float(fg_v.norm().item()) > 0:
            fg_rand_v = fg_rand_v * (fg_v.norm() / fg_rand_v.norm().clamp_min(1e-8))

        # Recompute BPD features on cached calibration trajectories & fit Delta V_k predictors
        bpd_xs: list[list[float]] = []
        logit_xs: list[list[float]] = []
        dv_ys: list[float] = []
        margins_when_good: list[float] = []

        for tels, vals, h_map, d_map in trajectories:
            for idx in range(len(tels) - 1):
                k = tels[idx]["k"]
                k_next = tels[idx + 1]["k"]
                h_last = h_map[k].float()
                d_last = d_map[k].float()
                tel_aug = dict(tels[idx])
                tel_aug["bpd_energy_frac"] = float(
                    ((h_last @ bpd_basis).norm().item() / max(float(h_last.norm().item()), 1e-8)) ** 2
                )
                tel_aug["bpd_delta_align"] = float(
                    ((d_last @ bpd_basis).norm().item() / max(float(d_last.norm().item()), 1e-8)) ** 2
                )
                dv_target = (vals[idx + 1] - vals[idx]) - loop_cost * (k_next - k)
                bpd_xs.append(
                    [
                        float(tel_aug["k"]),
                        float(tel_aug["hidden_norm"]),
                        float(tel_aug["delta_norm"]),
                        float(tel_aug["rel_delta"]),
                        float(tel_aug["bpd_energy_frac"]),
                        float(tel_aug["bpd_delta_align"]),
                        float(tel_aug["top2_margin"]),
                        float(tel_aug["entropy"]),
                    ]
                )
                logit_xs.append(
                    [
                        float(tel_aug["k"]),
                        float(tel_aug["top2_margin"]),
                        float(tel_aug["entropy"]),
                        float(tel_aug["top1_prob"]),
                    ]
                )
                dv_ys.append(dv_target)
                if dv_target <= 0.0:
                    margins_when_good.append(float(tel_aug["top2_margin"]))

        bpd_w, bpd_b, bpd_m, bpd_s = _ridge_fit(bpd_xs, dv_ys, l2=2.0)
        log_w, log_b, log_m, log_s = _ridge_fit(logit_xs, dv_ys, l2=2.0)
        conf_thresh = float(torch.tensor(margins_when_good).median().item()) if margins_when_good else 1.5

        return BPDCalibrationArtifact(
            width=width,
            rank=rank,
            bpd_basis=bpd_basis,
            svd_basis=svd_basis,
            random_basis=rand_basis,
            bpd_steer_dir=bpd_steer_dir,
            random_steer_dir=random_steer_dir,
            epistemic_damping_slope=2.0,
            epistemic_drift_center=0.5,
            confidence_margin_threshold=conf_thresh,
            delta_v_weights=bpd_w,
            delta_v_bias=bpd_b,
            delta_v_feat_mean=bpd_m,
            delta_v_feat_std=bpd_s,
            logit_dv_weights=log_w,
            logit_dv_bias=log_b,
            logit_dv_feat_mean=log_m,
            logit_dv_feat_std=log_s,
            floodgates_u=fg_u,
            floodgates_v=fg_v,
            floodgates_rand_u=fg_rand_u,
            floodgates_rand_v=fg_rand_v,
            calibration_root_count=len(calibration_items),
        )

    @torch.inference_mode()
    def greedy_decode_serial(
        self,
        prompt_ids: Sequence[int],
        *,
        k: int = 2,
        max_new_tokens: int = 8,
    ) -> dict[str, Any]:
        """Exact serial native greedy decode with per-visit KV cache."""
        t0 = time.perf_counter()
        logits, caches, st0 = self.forward_cold_k(prompt_ids, k, start_pos=0, caches=None)
        pos = len(prompt_ids)
        visits = st0["actual_block_token_visits"]
        generated: list[int] = []
        for _ in range(max_new_tokens):
            nxt = int(torch.argmax(logits).item())
            generated.append(nxt)
            if len(generated) < max_new_tokens:
                logits, caches, st = self.forward_cold_k([nxt], k, start_pos=pos, caches=caches)
                pos += 1
                visits += st["actual_block_token_visits"]
        return {
            "policy": "serial",
            "optimization_class": OptimizationClass.EXACT_EXECUTION.value,
            "generated_ids": generated,
            "verifier_calls": max_new_tokens,
            "draft_calls": 0,
            "accepted": 0,
            "drafted": 0,
            "actual_block_token_visits": visits,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }

    @torch.inference_mode()
    def _draft_step(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int,
        caches: list[tuple[Tensor, Tensor]] | None,
        draft_k: int,
        adapter_u: Tensor | None = None,
        adapter_v: Tensor | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]], int]:
        """Shallow K=draft_k pass with optional rank-r BPD adapter residual before exit shell."""
        x = self.model.embed(torch.tensor([list(token_ids)], dtype=torch.long, device=self.device))
        new_caches: list[tuple[Tensor, Tensor]] = []
        v_idx = 0
        # Entry block
        for blk_id in range(0, self.spec.core_start):
            c = None if caches is None else caches[v_idx]
            x, c_new = self._run_block_exact(self.model.blocks[blk_id], x, start_pos=start_pos, kv_cache=c)
            new_caches.append(c_new)
            v_idx += 1
        # Core draft_k passes
        for _ in range(draft_k):
            for blk_id in range(self.spec.core_start, self.spec.core_end):
                c = None if caches is None else caches[v_idx]
                x, c_new = self._run_block_exact(self.model.blocks[blk_id], x, start_pos=start_pos, kv_cache=c)
                new_caches.append(c_new)
                v_idx += 1
        # Optional low-rank BPD adapter residual steering before exit shell
        if adapter_u is not None and adapter_v is not None:
            au = adapter_u.to(device=x.device, dtype=torch.float32)
            av = adapter_v.to(device=x.device, dtype=torch.float32)
            x = (x.float() + (x.float() @ av) @ au.T).to(x.dtype)
        # Exit shell
        for blk_id in range(self.spec.core_end, self.spec.num_physical_blocks):
            c = None if caches is None else caches[v_idx]
            x, c_new = self._run_block_exact(self.model.blocks[blk_id], x, start_pos=start_pos, kv_cache=c)
            new_caches.append(c_new)
            v_idx += 1
        logits = self._readout_logits(x)
        return logits, new_caches, len(token_ids) * v_idx

    @staticmethod
    def _truncate_caches(caches: list[tuple[Tensor, Tensor]], length: int) -> list[tuple[Tensor, Tensor]]:
        return [(k[:, :, :length, :].contiguous(), v[:, :, :length, :].contiguous()) for k, v in caches]

    @torch.inference_mode()
    def speculative_decode_floodgates(
        self,
        prompt_ids: Sequence[int],
        *,
        verify_k: int = 2,
        draft_k: int = 1,
        draft_tokens: int = 4,
        max_new_tokens: int = 8,
        mode: str = "floodgates_bpd",
        calibration: BPDCalibrationArtifact | None = None,
    ) -> dict[str, Any]:
        """Exact Floodgates speculative decoding with BPD-selected adapter directions.

        Target verifier executes exact K=verify_k chunked verification with KV rollback;
        output is guaranteed to match serial greedy decoding 100% identically.
        """
        t0 = time.perf_counter()
        target_logits, target_caches, st0 = self.forward_cold_k(prompt_ids, verify_k, start_pos=0, caches=None)
        pos = len(prompt_ids)
        visits = st0["actual_block_token_visits"]
        verifier_calls = 1
        draft_calls = 0
        accepted_total = 0
        drafted_total = 0
        generated: list[int] = [int(torch.argmax(target_logits).item())]

        au = av = None
        if mode == "floodgates_bpd" and calibration is not None:
            au, av = calibration.floodgates_u, calibration.floodgates_v
        elif mode == "floodgates_random" and calibration is not None:
            au, av = calibration.floodgates_rand_u, calibration.floodgates_rand_v

        draft_caches: list[tuple[Tensor, Tensor]] | None = None
        draft_pos = 0
        if mode != "suffix_repeat":
            _, draft_caches, dv = self._draft_step(
                prompt_ids, start_pos=0, caches=None, draft_k=draft_k, adapter_u=au, adapter_v=av
            )
            draft_pos = len(prompt_ids)
            visits += dv
            draft_calls += 1

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            n_prop = min(draft_tokens, rem)

            # 1. Propose n_prop draft tokens
            draft_seq: list[int] = []
            if mode == "suffix_repeat":
                last_tok = generated[-1]
                draft_seq = [last_tok] * n_prop
            else:
                # Sync draft cache with all committed tokens up to generated[-1]
                commit_prefix = list(prompt_ids) + generated
                if draft_pos > len(commit_prefix):
                    draft_caches = self._truncate_caches(draft_caches, len(commit_prefix))
                    draft_pos = len(commit_prefix)
                if draft_pos < len(commit_prefix):
                    d_logits, draft_caches, dv = self._draft_step(
                        commit_prefix[draft_pos:],
                        start_pos=draft_pos,
                        caches=draft_caches,
                        draft_k=draft_k,
                        adapter_u=au,
                        adapter_v=av,
                    )
                    draft_pos = len(commit_prefix)
                    visits += dv
                    draft_calls += 1
                else:
                    d_logits, draft_caches, dv = self._draft_step(
                        [generated[-1]],
                        start_pos=draft_pos - 1,
                        caches=self._truncate_caches(draft_caches, draft_pos - 1),
                        draft_k=draft_k,
                        adapter_u=au,
                        adapter_v=av,
                    )
                    visits += dv
                    draft_calls += 1

                cur_tok = int(torch.argmax(d_logits).item())
                draft_seq.append(cur_tok)
                for _ in range(1, n_prop):
                    d_logits, draft_caches, dv = self._draft_step(
                        [cur_tok],
                        start_pos=draft_pos,
                        caches=draft_caches,
                        draft_k=draft_k,
                        adapter_u=au,
                        adapter_v=av,
                    )
                    draft_pos += 1
                    visits += dv
                    draft_calls += 1
                    cur_tok = int(torch.argmax(d_logits).item())
                    draft_seq.append(cur_tok)

            drafted_total += len(draft_seq)

            # 2. Exact chunked target verification of [last_committed] + draft_seq[:-1] (or all)
            # We verify tokens starting at `pos` with [generated[-1], *draft_seq] so position i
            # yields target's exact prediction for draft_seq[i] AND bonus token after draft_seq[-1].
            verify_input = [generated[-1], *draft_seq]
            # Run exact multi-token forward returning logits at every position in verify_input
            sched = self.spec.schedule_for_k(verify_k)
            x = self.model.embed(torch.tensor([verify_input], dtype=torch.long, device=self.device))
            new_caches: list[tuple[Tensor, Tensor]] = []
            for v_idx, phys in enumerate(sched):
                x, c_new = self._run_block_exact(
                    self.model.blocks[phys], x, start_pos=pos, kv_cache=target_caches[v_idx]
                )
                new_caches.append(c_new)
            all_logits = F.linear(self.model.norm(x), self.model.embed.weight)[0].float()  # [1 + n_prop, V]
            visits += len(verify_input) * len(sched)
            verifier_calls += 1

            n_acc = 0
            bonus_tok: int | None = None
            for i, d_tok in enumerate(draft_seq):
                tgt_tok = int(torch.argmax(all_logits[i]).item())
                if tgt_tok == d_tok:
                    generated.append(d_tok)
                    n_acc += 1
                    if len(generated) >= max_new_tokens:
                        break
                else:
                    generated.append(tgt_tok)
                    break
            else:
                if len(generated) < max_new_tokens:
                    bonus_tok = int(torch.argmax(all_logits[len(draft_seq)]).item())
                    generated.append(bonus_tok)

            accepted_total += n_acc
            # Commit exact target KV up to (pos + 1 + n_acc) — rolling back rejected draft positions!
            new_committed_len = pos + 1 + n_acc
            target_caches = self._truncate_caches(new_caches, new_committed_len)
            pos = new_committed_len
            if draft_caches is not None and draft_pos > len(prompt_ids) + len(generated):
                draft_caches = self._truncate_caches(draft_caches, len(prompt_ids) + len(generated))
                draft_pos = len(prompt_ids) + len(generated)

        return {
            "policy": mode,
            "optimization_class": OptimizationClass.EXACT_EXECUTION.value,
            "generated_ids": generated[:max_new_tokens],
            "verifier_calls": verifier_calls,
            "draft_calls": draft_calls,
            "accepted": accepted_total,
            "drafted": drafted_total,
            "acceptance_rate": round(accepted_total / max(drafted_total, 1), 4),
            "tokens_per_verifier_call": round(max_new_tokens / max(verifier_calls, 1), 4),
            "actual_block_token_visits": visits,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }
