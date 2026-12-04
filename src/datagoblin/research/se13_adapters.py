"""SE13-NATIVE architecture adapters, durable membrane memory, and trajectory Jacobian probes.

All routines are CPU-only, read-only with respect to external checkpoints, and
designed to stay strictly inside a 2 GiB incremental RAM budget by streaming
individual layers/blocks via ``safetensors.safe_open`` when reading large checkpoints.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import struct
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - optional neural extra
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc, assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from datagoblin.domain.evidence import EvidenceClaim, EvidenceType
from datagoblin.domain.experiments import LifecycleStatus
from datagoblin.research.membrane import (
    EvidenceVerification,
    ProposalAction,
    ResearchMembrane,
    ResearchProposal,
)
from datagoblin.research.stable_erase import (
    COUNTERFACTUAL_ARMS,
    CounterfactualArm,
    rank_one_gain,
)
from datagoblin.research.state import ResearchState, TransitionAuthority

HORIZONS: tuple[int, ...] = (256, 1024, 4096, 8192, 16384, 32768, 65536)


# ---------------------------------------------------------------------------
# Resource & hashing helpers
# ---------------------------------------------------------------------------


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def memory_usage_mib() -> dict[str, float]:
    """Return current and peak RSS in MiB without third-party dependencies."""
    if sys.platform == "win32":
        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCountersEx),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return {
                "rss_mib": round(counters.WorkingSetSize / (1024**2), 2),
                "peak_rss_mib": round(counters.PeakWorkingSetSize / (1024**2), 2),
                "private_mib": round(counters.PrivateUsage / (1024**2), 2),
            }
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        scale = 1024.0 if sys.platform == "darwin" else 1.0
        peak_mib = usage.ru_maxrss / (1024.0 * scale)
        return {"rss_mib": round(peak_mib, 2), "peak_rss_mib": round(peak_mib, 2), "private_mib": 0.0}
    except Exception:
        return {"rss_mib": 0.0, "peak_rss_mib": 0.0, "private_mib": 0.0}


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_norm_np(arr: np.ndarray) -> float:
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return float("inf")
    return float(scale * np.linalg.norm(arr.astype(np.float64) / scale))


_ST_DTYPE_MAP: dict[str, tuple[Any, int]] = (
    {
        "F32": (torch.float32, 4),
        "F16": (torch.float16, 2),
        "BF16": (torch.bfloat16, 2),
        "F64": (torch.float64, 8),
        "I64": (torch.int64, 8),
        "I32": (torch.int32, 4),
    }
    if torch is not None
    else {}
)


class ZeroMmapSafetensors:
    """Zero-mmap streaming safetensors reader using seek/read to stay strictly inside 2 GiB RAM."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        header_len = struct.unpack("<Q", self._fh.read(8))[0]
        self.header: dict[str, Any] = json.loads(self._fh.read(header_len))
        self.data_offset = 8 + header_len

    def __enter__(self) -> ZeroMmapSafetensors:
        return self

    def __exit__(self, *exc: Any) -> None:
        self._fh.close()

    def keys(self) -> list[str]:
        return [k for k in self.header if k != "__metadata__"]

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(int(x) for x in self.header[key]["shape"])

    def get_tensor(self, key: str) -> Tensor:
        meta = self.header[key]
        dtype, _ = _ST_DTYPE_MAP[meta["dtype"]]
        start, end = meta["data_offsets"]
        self._fh.seek(self.data_offset + start)
        raw = bytearray(self._fh.read(end - start))
        return torch.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).clone()

    def get_rows(self, key: str, row_indices: list[int]) -> Tensor:
        meta = self.header[key]
        dtype, elem_bytes = _ST_DTYPE_MAP[meta["dtype"]]
        cols = int(meta["shape"][1])
        row_bytes = cols * elem_bytes
        base = self.data_offset + int(meta["data_offsets"][0])
        rows = []
        for idx in row_indices:
            self._fh.seek(base + idx * row_bytes)
            raw = bytearray(self._fh.read(row_bytes))
            rows.append(torch.frombuffer(raw, dtype=dtype).clone())
        return torch.stack(rows, dim=0)

    def get_row_range(self, key: str, start_row: int, end_row: int) -> Tensor:
        meta = self.header[key]
        dtype, elem_bytes = _ST_DTYPE_MAP[meta["dtype"]]
        cols = int(meta["shape"][1])
        row_bytes = cols * elem_bytes
        base = self.data_offset + int(meta["data_offsets"][0])
        self._fh.seek(base + start_row * row_bytes)
        raw = bytearray(self._fh.read((end_row - start_row) * row_bytes))
        return torch.frombuffer(raw, dtype=dtype).reshape(end_row - start_row, cols).clone()


# ---------------------------------------------------------------------------
# 1. Aleph / Baby Goblin 1B streaming adapter (no rank-1 erase; depth-looped)
# ---------------------------------------------------------------------------


def _aleph_rms(x: Tensor, weight: Tensor) -> Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps) * weight.float()


def _aleph_rotary(dim: int, start: int, length: int) -> tuple[Tensor, Tensor]:
    inv_freq = 10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    phase = torch.arange(start, start + length, dtype=torch.float32)[:, None] * inv_freq
    return phase.cos(), phase.sin()


def _aleph_rope(x: Tensor, table: tuple[Tensor, Tensor]) -> Tensor:
    c, s = (v.to(x.dtype) for v in table)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


def aleph_schedule(reasoning: int = 2, answer: int = 1) -> tuple[int, ...]:
    core = tuple(range(1, 11)) * reasoning
    return (0, *core, *((11, 12) * answer), 13)


class AlephStreamingAdapter:
    """Streaming single-block native evaluator for real Aleph / Baby Goblin 1B safetensors.

    Keeps at most one physical block (~280 MiB FP32) resident in memory at once.
    Explicitly reports that Aleph/Baby Goblin lacks a rank-one channel erase operator
    and instead investigates its true depth-recurrent residual trajectory.
    """

    has_rank_one_erase: bool = False
    recurrence_kind: str = "depth_weight_tied_looped_transformer"
    sequence_state_kind: str = "append_only_per_visit_gqa_kv_cache"
    heads: int = 16
    kv_heads: int = 4
    width: int = 2048
    head_dim: int = 128

    def __init__(self, safetensors_path: Path) -> None:
        self.path = Path(safetensors_path)

    def _run_block(
        self,
        f_handle: Any,
        block_idx: int,
        x: Tensor,
        table: tuple[Tensor, Tensor],
        *,
        compute_dtype: Any = None,
    ) -> Tensor:
        if compute_dtype is None:
            compute_dtype = torch.float32
        b, t, d = x.shape
        prefix = f"blocks.{block_idx}."
        n1_w = f_handle.get_tensor(prefix + "n1.weight")
        n2_w = f_handle.get_tensor(prefix + "n2.weight")
        q_w = f_handle.get_tensor(prefix + "q.weight").to(compute_dtype)
        kp_w = f_handle.get_tensor(prefix + "kp.weight").to(compute_dtype)
        v_w = f_handle.get_tensor(prefix + "v.weight").to(compute_dtype)
        o_w = f_handle.get_tensor(prefix + "o.weight").to(compute_dtype)

        z = _aleph_rms(x, n1_w).to(compute_dtype)
        q = _aleph_rope(F.linear(z, q_w).view(b, t, self.heads, self.head_dim).transpose(1, 2), table)
        k = _aleph_rope(F.linear(z, kp_w).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2), table)
        v = F.linear(z, v_w).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        k_exp = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v_exp = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        x = x + F.linear(attn.transpose(1, 2).reshape(b, t, d), o_w).float()
        del q_w, kp_w, v_w, o_w, q, k, v, k_exp, v_exp, attn

        gate_w = f_handle.get_tensor(prefix + "gate.weight").to(compute_dtype)
        up_w = f_handle.get_tensor(prefix + "up.weight").to(compute_dtype)
        down_w = f_handle.get_tensor(prefix + "down.weight").to(compute_dtype)
        z2 = _aleph_rms(x, n2_w).to(compute_dtype)
        ff = F.linear(F.silu(F.linear(z2, gate_w)) * F.linear(z2, up_w), down_w).float()
        del gate_w, up_w, down_w, z2
        return x + ff

    def forward_logits_and_trajectory(
        self,
        token_ids: list[int],
        *,
        reasoning: int = 2,
        answer: int = 1,
        compute_dtype: Any = None,
        return_logits: bool = True,
    ) -> dict[str, Any]:
        """Execute exact streaming native forward pass and record pass-level hidden norms."""
        if compute_dtype is None:
            compute_dtype = torch.float32
        ids = torch.tensor([token_ids], dtype=torch.long)
        t_len = ids.shape[1]
        table = _aleph_rotary(self.head_dim, 0, t_len)
        visits = aleph_schedule(reasoning=reasoning, answer=answer)
        pass_states: list[Tensor] = []

        with torch.no_grad(), ZeroMmapSafetensors(self.path) as f:
            x = f.get_rows("embed.weight", [int(tok) for tok in token_ids]).unsqueeze(0).float()
            # Prelude block 0
            x = self._run_block(f, 0, x, table, compute_dtype=compute_dtype)
            pass_states.append(x.clone())
            # Core passes 1..reasoning
            for _r in range(reasoning):
                for p in range(1, 11):
                    x = self._run_block(f, p, x, table, compute_dtype=compute_dtype)
                pass_states.append(x.clone())
            # Coda blocks
            for _a in range(answer):
                x = self._run_block(f, 11, x, table, compute_dtype=compute_dtype)
                x = self._run_block(f, 12, x, table, compute_dtype=compute_dtype)
            x = self._run_block(f, 13, x, table, compute_dtype=compute_dtype)
            norm_w = f.get_tensor("norm.weight")
            h_final = _aleph_rms(x, norm_w)

            top1_id: int | None = None
            last_logits: Tensor | None = None
            if return_logits:
                # Stream lm_head in vocabulary chunks to stay strictly inside 2 GiB RAM.
                vocab_size = f.shape("embed.weight")[0]
                h_last = h_final[0, -1].float()
                logits_chunks = []
                step_v = 8192
                for start in range(0, vocab_size, step_v):
                    end = min(vocab_size, start + step_v)
                    w_chunk = f.get_row_range("embed.weight", start, end).to(compute_dtype).float()
                    logits_chunks.append(w_chunk @ h_last)
                last_logits = torch.cat(logits_chunks, dim=0)
                top1_id = int(last_logits.argmax().item())

        pass_norms = [float(s[0, -1].norm().item()) for s in pass_states]
        pass_cosines = []
        for idx in range(1, len(pass_states)):
            c = float(F.cosine_similarity(pass_states[idx - 1][0, -1:], pass_states[idx][0, -1:]).item())
            pass_cosines.append(c)

        return {
            "visits": len(visits),
            "reasoning_passes": reasoning,
            "top1_id": top1_id,
            "last_logits": last_logits,
            "pass_last_token_norms": pass_norms,
            "pass_adjacent_cosines": pass_cosines,
            "pass_states": pass_states,
            "all_finite": all(bool(torch.isfinite(s).all()) for s in pass_states),
        }

    def estimate_core_pass_jacobian_gains(
        self,
        token_ids: list[int],
        *,
        max_passes: int = 4,
        n_directions: int = 4,
        eps: float = 1e-3,
        seed: int = 101,
    ) -> dict[str, Any]:
        """Estimate cumulative core-trajectory directional Jacobian gains across passes 1..max_passes.

        Uses central finite-difference directional derivatives (JVP equivalent without storing
        all 10 blocks simultaneously in autograd RAM) along the exact FP32 trajectory, keeping
        peak incremental RAM below 450 MiB.
        """
        t_len = len(token_ids)
        table = _aleph_rotary(self.head_dim, 0, t_len)
        rng = torch.Generator().manual_seed(seed)

        with torch.no_grad(), ZeroMmapSafetensors(self.path) as f:
            x0 = f.get_rows("embed.weight", [int(tok) for tok in token_ids]).unsqueeze(0).float()
            h0 = self._run_block(f, 0, x0, table, compute_dtype=torch.float32)

            # Build unit perturbation directions on the last token residual stream.
            dirs = torch.randn((n_directions, 1, t_len, self.width), generator=rng)
            dirs = dirs / dirs.flatten(1).norm(dim=1, keepdim=True).view(n_directions, 1, 1, 1)

            # Batch base trajectory + positive/negative perturbations together: [1 + 2*n_dir, T, D]
            pos_list = [h0 + eps * dirs[i] for i in range(n_directions)]
            neg_list = [h0 - eps * dirs[i] for i in range(n_directions)]
            batch = torch.cat([h0, *pos_list, *neg_list], dim=0)
            cur = batch
            per_pass: list[dict[str, Any]] = []
            prev_j = dirs.squeeze(1)  # [n_dir, T, D]
            for r in range(1, max_passes + 1):
                for p in range(1, 11):
                    cur = self._run_block(f, p, cur, table, compute_dtype=torch.float32)
                base_r = cur[0:1]
                pos_r = cur[1 : 1 + n_directions]
                neg_r = cur[1 + n_directions :]
                jv = (pos_r - neg_r) / (2.0 * eps)  # J_{0->r} v_i
                cum_norms = jv.flatten(1).norm(dim=1)
                step_ratios = cum_norms / prev_j.flatten(1).norm(dim=1).clamp_min(1e-12)
                prev_j = jv
                per_pass.append(
                    {
                        "pass_index": r,
                        "base_state_norm": float(base_r.flatten().norm().item()),
                        "base_last_token_norm": float(base_r[0, -1].norm().item()),
                        "cumulative_jvp_gain_mean": float(cum_norms.mean().item()),
                        "cumulative_jvp_gain_max": float(cum_norms.max().item()),
                        "incremental_pass_gain_mean": float(step_ratios.mean().item()),
                        "incremental_pass_gain_max": float(step_ratios.max().item()),
                        "all_finite": bool(torch.isfinite(cur).all()),
                    }
                )
        return {
            "n_tokens": t_len,
            "max_passes": max_passes,
            "n_directions": n_directions,
            "eps": eps,
            "passes": per_pass,
        }


# ---------------------------------------------------------------------------
# 2. Qwen3.5-4B real Gated DeltaNet layer adapter (streams single layer)
# ---------------------------------------------------------------------------


class Qwen35LinearAttnAdapter:
    """Streaming single-layer native Gated DeltaNet adapter for Qwen3.5-4B.

    Native recurrence verified directly from safetensors tensor shapes:
      - linear_num_key_heads = 16, linear_num_value_heads = 32, d_k = 128, d_v = 128
      - in_proj_a: [32, 2560], in_proj_b: [32, 2560] -> SCALAR per-head alpha_t, beta_t!
      - S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
    """

    has_rank_one_erase: bool = True
    native_erase_is_channel_asymmetric: bool = False
    recurrence_kind: str = "scalar_gated_deltanet"
    num_k_heads: int = 16
    num_v_heads: int = 32
    head_k_dim: int = 128
    head_v_dim: int = 128

    def __init__(self, model_dir: Path, layer_idx: int = 0) -> None:
        self.model_dir = Path(model_dir)
        self.layer_idx = layer_idx
        self.weights = self._load_layer_weights(layer_idx)

    def _find_shard(self, key_name: str) -> Path:
        for shard in sorted(self.model_dir.glob("model.safetensors-*.safetensors")):
            with ZeroMmapSafetensors(shard) as f:
                if key_name in f.header:
                    return shard
        single = self.model_dir / "model.safetensors"
        if single.exists():
            return single
        raise FileNotFoundError(f"tensor {key_name} not found in {self.model_dir}")

    def _load_layer_weights(self, layer_idx: int) -> dict[str, Tensor]:
        prefix = f"model.language_model.layers.{layer_idx}."
        needed = [
            "input_layernorm.weight",
            "linear_attn.A_log",
            "linear_attn.dt_bias",
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.conv1d.weight",
            "linear_attn.norm.weight",
            "linear_attn.out_proj.weight",
        ]
        shard = self._find_shard(prefix + needed[0])
        out: dict[str, Tensor] = {}
        with ZeroMmapSafetensors(shard) as f:
            for suffix in needed:
                out[suffix] = f.get_tensor(prefix + suffix).float()
        return out

    def embed_tokens(self, token_ids: list[int]) -> Tensor:
        key = "model.language_model.embed_tokens.weight"
        shard = self._find_shard(key)
        with ZeroMmapSafetensors(shard) as f:
            return f.get_rows(key, [int(tok) for tok in token_ids]).float()

    def extract_layer_factors(self, hidden: Tensor) -> dict[str, Tensor]:
        """Compute native Q, K (unit-norm), V, decay alpha, scalar gate beta, and z-gate."""
        w = self.weights
        # Qwen3.5 RMSNorm uses (1 + weight) scaling on BF16/FP32 weights.
        rms = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-6)
        x = rms * (1.0 + w["input_layernorm.weight"])

        qkv = F.linear(x, w["linear_attn.in_proj_qkv.weight"])  # [T, 8192]
        # Causal depthwise conv1d, kernel=4
        conv_w = w["linear_attn.conv1d.weight"]  # [8192, 1, 4]
        qkv_c = F.conv1d(F.pad(qkv.T.unsqueeze(0), (3, 0)), conv_w, groups=conv_w.shape[0])[0].T
        qkv_c = F.silu(qkv_c)

        qk_dim = self.num_k_heads * self.head_k_dim  # 2048
        v_dim = self.num_v_heads * self.head_v_dim  # 4096
        q_raw = qkv_c[:, :qk_dim].view(-1, self.num_k_heads, self.head_k_dim)
        k_raw = qkv_c[:, qk_dim : 2 * qk_dim].view(-1, self.num_k_heads, self.head_k_dim)
        v_raw = qkv_c[:, 2 * qk_dim : 2 * qk_dim + v_dim].view(-1, self.num_v_heads, self.head_v_dim)

        q = F.normalize(q_raw, p=2, dim=-1, eps=1e-6).repeat_interleave(2, dim=1)  # [T, 32, 128]
        k = F.normalize(k_raw, p=2, dim=-1, eps=1e-6).repeat_interleave(2, dim=1)  # [T, 32, 128]

        a_proj = F.linear(x, w["linear_attn.in_proj_a.weight"])  # [T, 32]
        b_proj = F.linear(x, w["linear_attn.in_proj_b.weight"])  # [T, 32]
        g_log = -torch.exp(w["linear_attn.A_log"]) * F.softplus(a_proj + w["linear_attn.dt_bias"])
        alpha = torch.exp(g_log).clamp(0.0, 1.0)  # [T, 32]
        beta = torch.sigmoid(b_proj)  # [T, 32]
        z_proj = F.linear(x, w["linear_attn.in_proj_z.weight"])
        z_gate = torch.sigmoid(z_proj.view(-1, self.num_v_heads, self.head_v_dim))
        return {"q": q, "k": k, "v": v_raw, "alpha": alpha, "beta": beta, "z_gate": z_gate}

    def check_native_parity(self, token_ids: list[int], *, head_idx: int = 0) -> dict[str, Any]:
        """Verify explicit matrix recurrence vs vectorized native Gated DeltaNet step."""
        with torch.no_grad():
            hidden = self.embed_tokens(token_ids)
            fac = self.extract_layer_factors(hidden)
        k = fac["k"][:, head_idx].numpy().astype(np.float64)
        v = fac["v"][:, head_idx].numpy().astype(np.float64)
        alpha = fac["alpha"][:, head_idx].numpy().astype(np.float64)
        beta = fac["beta"][:, head_idx].numpy().astype(np.float64)

        d_k, d_v = k.shape[1], v.shape[1]
        s_ref = np.zeros((d_k, d_v), dtype=np.float64)
        s_fast = np.zeros((d_k, d_v), dtype=np.float64)
        s_f32 = np.zeros((d_k, d_v), dtype=np.float32)

        one_step_f64 = 0.0
        chained_f64 = 0.0
        chained_f32 = 0.0
        max_step_gain = 0.0
        eye = np.eye(d_k, dtype=np.float64)

        for t in range(len(token_ids)):
            kt, vt, at, bt = k[t], v[t], float(alpha[t]), float(beta[t])
            # Explicit matrix reference: S' = alpha * (I - beta k k^T) S + beta k v^T
            mat = at * (eye - bt * np.outer(kt, kt))
            next_ref = mat @ s_ref + bt * np.outer(kt, vt)
            # Vectorized residual form: S' = alpha S + beta k (v - alpha k^T S)^T
            pred_one = at * s_ref + bt * np.outer(kt, vt - at * (kt @ s_ref))
            s_fast = at * s_fast + bt * np.outer(kt, vt - at * (kt @ s_fast))
            # Native FP32 state accumulation
            kt32, vt32 = kt.astype(np.float32), vt.astype(np.float32)
            at32, bt32 = np.float32(at), np.float32(bt)
            s_f32 = at32 * s_f32 + bt32 * np.outer(kt32, vt32 - at32 * (kt32 @ s_f32))

            scale = max(1.0, stable_norm_np(next_ref))
            one_step_f64 = max(one_step_f64, stable_norm_np(pred_one - next_ref) / scale)
            chained_f64 = max(chained_f64, stable_norm_np(s_fast - next_ref) / scale)
            chained_f32 = max(chained_f32, stable_norm_np(s_f32.astype(np.float64) - next_ref) / scale)
            max_step_gain = max(max_step_gain, at * rank_one_gain(bt * kt, kt))
            s_ref = next_ref

        return {
            "architecture": "qwen3_5_4b_linear_attn",
            "layer_idx": self.layer_idx,
            "head_idx": head_idx,
            "steps": len(token_ids),
            "state_shape": [d_k, d_v],
            "native_equation": "S' = alpha_t * (I - beta_t k_t k_t^T) S + beta_t k_t v_t^T",
            "native_gate_type": "per_head_scalar_alpha_beta",
            "fp64_one_step_max_rel_err": one_step_f64,
            "fp64_chained_max_rel_err": chained_f64,
            "fp32_chained_max_rel_err": chained_f32,
            "max_native_step_gain": max_step_gain,
            "alpha_mean": float(alpha.mean()),
            "alpha_min": float(alpha.min()),
            "alpha_max": float(alpha.max()),
            "beta_mean": float(beta.mean()),
            "beta_min": float(beta.min()),
            "beta_max": float(beta.max()),
            "passed": chained_f32 <= 2e-5 and chained_f64 <= 1e-10,
        }


# ---------------------------------------------------------------------------
# 3. DG-MEM-02 native fast-weight delta adapter (state-dependent scalar gate)
# ---------------------------------------------------------------------------


_NN_MODULE_BASE: Any = nn.Module if nn is not None else object


class DGMem02Cell(_NN_MODULE_BASE):
    """Exact DG-MEM-02 trainable delta-memory cell (aligned residual write)."""

    def __init__(self, width: int, rank: int = 32, values: int = 8, gated: bool = True) -> None:
        if torch is None or nn is None:
            raise ImportError("DGMem02Cell requires optional 'torch' dependency")
        super().__init__()
        self.width = width
        self.rank = rank
        self.values = values
        self.gated = gated
        self.key = nn.Linear(width, rank, bias=False)
        self.query = nn.Linear(width, rank, bias=False)
        self.value = nn.Linear(width, values, bias=False)
        self.gate = nn.Linear(width + 2, 1)
        self.refine = nn.Linear(values, rank, bias=False)
        self.head = nn.Linear(values, values + 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        nn.init.zeros_(self.refine.weight)

    def write_step(
        self,
        state: Tensor,
        x: Tensor,
        *,
        suppress_write: bool = False,
        fixed_eta: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        k = F.normalize(self.key(x), dim=-1)
        v = self.value(x)
        old = torch.einsum("bkv,bk->bv", state, k)
        residual = -old if suppress_write else (v - old)
        if fixed_eta is not None:
            eta = fixed_eta
        elif self.gated:
            feats = torch.cat(
                (x, old.norm(dim=-1, keepdim=True), residual.norm(dim=-1, keepdim=True)),
                dim=-1,
            )
            eta = torch.sigmoid(self.gate(feats))
        else:
            eta = torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)
        next_state = state + torch.einsum("bk,bv->bkv", k, residual * eta)
        return next_state, k, eta, v


# ---------------------------------------------------------------------------
# 4. Stage 4-6: Unified 64-warm + post-warm replay & free-running engine
# ---------------------------------------------------------------------------


def run_erase_replay_suite(
    warm_keys: np.ndarray,
    warm_gates: np.ndarray,
    warm_values: np.ndarray,
    post_keys: np.ndarray,
    post_gates: np.ndarray,
    *,
    post_decays: np.ndarray | None = None,
    arms: tuple[CounterfactualArm, ...] = COUNTERFACTUAL_ARMS,
    horizons: tuple[int, ...] = HORIZONS,
    mode: str = "frozen_trace",
    state_gate_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    reset_period: int = 256,
) -> list[dict[str, Any]]:
    """Run 64 genuine warm writes, then suppress writes and evaluate arms A-H across horizons.

    Records raw FP32/FP64 nonfinite events separately from scaled FP64 mathematical amplification.
    When ``mode == "free_running"`` and ``state_gate_fn`` is supplied, gates are recomputed
    dynamically from the evolving state at every post-warm step.
    """
    n_warm = len(warm_keys)
    n_post = len(post_keys)
    d_k = warm_keys.shape[1]
    d_v = warm_values.shape[1]
    decays = np.ones(n_post, dtype=np.float64) if post_decays is None else np.asarray(post_decays, dtype=np.float64)

    # Upfront vectorized input validation (mathematically identical to per-step checks).
    wk64 = np.asarray(warm_keys, dtype=np.float64)
    wg64 = np.asarray(warm_gates, dtype=np.float64)
    wv64 = np.asarray(warm_values, dtype=np.float64)
    pk64 = np.asarray(post_keys, dtype=np.float64)
    pg64 = np.asarray(post_gates, dtype=np.float64)
    for arr in (wk64, wg64, wv64, pk64, pg64, decays):
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite input in erase replay suite")
    if np.any((wg64 < 0.0) | (wg64 > 1.0)) or np.any((pg64 < 0.0) | (pg64 > 1.0)):
        raise ValueError("gates must lie in [0, 1]")
    if np.any((decays < 0.0) | (decays > 1.0)):
        raise ValueError("decays must lie in [0, 1]")
    if not (
        np.allclose(np.linalg.norm(wk64, axis=-1), 1.0, atol=1e-5, rtol=0.0)
        and np.allclose(np.linalg.norm(pk64, axis=-1), 1.0, atol=1e-5, rtol=0.0)
    ):
        raise ValueError("keys must be unit norm")

    # Build genuine warm state using exact native aligned-residual writes.
    warm_state = np.zeros((d_k, d_v), dtype=np.float64)
    for t in range(n_warm):
        kt = wk64[t]
        bt = wg64[t]
        vt = wv64[t]
        c = float(np.dot(bt, kt * kt))
        warm_state = warm_state + c * np.outer(kt, vt - kt @ warm_state)
    warm_norm = stable_norm_np(warm_state)
    if warm_norm == 0.0:
        raise ValueError("zero warm state")

    valid_horizons = tuple(h for h in horizons if h <= n_post)
    if not valid_horizons:
        valid_horizons = (n_post,)
    max_h = max(valid_horizons)
    rows: list[dict[str, Any]] = []

    def _vec_factors_and_gains(
        ks_arr: np.ndarray,
        bs_arr: np.ndarray,
        dec_arr: np.ndarray,
        arm: CounterfactualArm,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized precomputation of (left, right, scale_alpha, step_gains) for frozen_trace."""
        n_steps = len(ks_arr)
        if arm == "G_native_reset":
            z = np.zeros_like(ks_arr)
            return z, z, dec_arr, np.zeros(n_steps, dtype=np.float64)
        if arm == "H_erase_disabled":
            z = np.zeros_like(ks_arr)
            return z, z, dec_arr, dec_arr.copy()
        if arm == "A_native_asym":
            left_v, right_v = ks_arr, bs_arr * ks_arr
            dot = np.sum(left_v * right_v, axis=-1)
            perp = right_v - dot[:, None] * left_v
            off = np.linalg.norm(perp, axis=-1)
            gs = dec_arr * 0.5 * (np.hypot(2.0 - dot, off) + np.hypot(dot, off))
            return left_v, right_v, dec_arr, gs
        if arm == "B_symmetric":
            u = np.sqrt(bs_arr) * ks_arr
            return u, u, dec_arr, dec_arr.copy()
        if arm in ("C_scalar_key", "F_aligned_residual"):
            c = np.sum(bs_arr * ks_arr * ks_arr, axis=-1)
            return c[:, None] * ks_arr, ks_arr, dec_arr, dec_arr.copy()
        if arm == "D_spectral_norm":
            left_v, right_v = ks_arr, bs_arr * ks_arr
            dot = np.sum(left_v * right_v, axis=-1)
            perp = right_v - dot[:, None] * left_v
            off = np.linalg.norm(perp, axis=-1)
            g_raw = 0.5 * (np.hypot(2.0 - dot, off) + np.hypot(dot, off))
            scale = dec_arr / np.maximum(1.0, g_raw)
            return left_v, right_v, scale, scale * g_raw
        if arm == "E_key_aligned_proj":
            return ks_arr, ks_arr, dec_arr, dec_arr.copy()
        raise ValueError(f"unknown arm: {arm}")

    def _fast_norm(arr: np.ndarray) -> float:
        sq = float(np.einsum("ij,ij->", arr, arr))
        if 1e-200 < sq < 1e200:
            return math.sqrt(sq)
        return stable_norm_np(arr)

    def _fast_gain(kt: np.ndarray, bt: np.ndarray, arm: CounterfactualArm, at: float) -> float:
        if arm == "G_native_reset":
            return 0.0
        if arm in ("H_erase_disabled", "B_symmetric", "C_scalar_key", "E_key_aligned_proj", "F_aligned_residual"):
            return at
        bk = bt * kt
        dot = float(kt @ bk)
        perp = bk - dot * kt
        off = float(math.sqrt(float(perp @ perp)))
        g_raw = 0.5 * (math.hypot(2.0 - dot, off) + math.hypot(dot, off))
        return at * g_raw / max(1.0, g_raw) if arm == "D_spectral_norm" else at * g_raw

    for arm in arms:
        # 1) Scaled FP64 mathematical amplification trajectory
        s_scaled = warm_state / warm_norm
        log10_ratio = 0.0
        max_log10 = 0.0
        annihilated = False
        scaled_checkpoints: dict[int, float | None] = {}

        if mode == "frozen_trace" or state_gate_fn is None:
            l_all, r_all, sc_all, gs_all = _vec_factors_and_gains(pk64[:max_h], pg64[:max_h], decays[:max_h], arm)
            max_gain = float(gs_all.max())
            expansive = int((gs_all > 1.0 + 1e-6).sum())
            is_trivial = arm in ("G_native_reset", "H_erase_disabled")
            for step_idx in range(1, max_h + 1):
                if not annihilated:
                    at = float(sc_all[step_idx - 1])
                    if arm == "G_native_reset" and step_idx % reset_period == 0:
                        s_scaled.fill(0.0)
                        annihilated = True
                    elif is_trivial:
                        if at == 0.0:
                            s_scaled.fill(0.0)
                            annihilated = True
                        elif at != 1.0:
                            log10_ratio += math.log10(at)
                            if log10_ratio > max_log10:
                                max_log10 = log10_ratio
                    else:
                        li = l_all[step_idx - 1]
                        ri = r_all[step_idx - 1]
                        s_scaled -= np.outer(li, ri @ s_scaled)
                        if at != 1.0:
                            s_scaled *= at
                        nrm = _fast_norm(s_scaled)
                        if nrm == 0.0:
                            annihilated = True
                        else:
                            log10_ratio += math.log10(nrm)
                            if log10_ratio > max_log10:
                                max_log10 = log10_ratio
                            s_scaled /= nrm
                if step_idx in valid_horizons:
                    scaled_checkpoints[step_idx] = None if annihilated else round(log10_ratio, 6)
        else:
            max_gain = 0.0
            expansive = 0
            for step_idx in range(1, max_h + 1):
                kt = pk64[step_idx - 1]
                bt_base = pg64[step_idx - 1]
                at = float(decays[step_idx - 1])
                if not annihilated:
                    scale_est = 10.0 ** min(max(log10_ratio, -20.0), 20.0) * warm_norm
                    bt = state_gate_fn(s_scaled * scale_est, kt, bt_base)
                else:
                    bt = bt_base
                g = _fast_gain(kt, bt, arm, at)
                if g > max_gain:
                    max_gain = g
                if g > 1.0 + 1e-6:
                    expansive += 1
                if not annihilated:
                    if arm == "A_native_asym":
                        s_scaled -= np.outer(kt, (bt * kt) @ s_scaled)
                        if at != 1.0:
                            s_scaled *= at
                    elif arm == "B_symmetric":
                        u = np.sqrt(bt) * kt
                        s_scaled -= np.outer(u, u @ s_scaled)
                        if at != 1.0:
                            s_scaled *= at
                    elif arm in ("C_scalar_key", "F_aligned_residual"):
                        c = float(bt @ (kt * kt))
                        s_scaled -= np.outer(c * kt, kt @ s_scaled)
                        if at != 1.0:
                            s_scaled *= at
                    elif arm == "D_spectral_norm":
                        bk = bt * kt
                        dot = float(kt @ bk)
                        perp = bk - dot * kt
                        off = math.sqrt(float(perp @ perp))
                        g_raw = 0.5 * (math.hypot(2.0 - dot, off) + math.hypot(dot, off))
                        s_scaled -= np.outer(kt, bk @ s_scaled)
                        s_scaled *= at / max(1.0, g_raw)
                    elif arm == "E_key_aligned_proj":
                        s_scaled -= np.outer(kt, kt @ s_scaled)
                        if at != 1.0:
                            s_scaled *= at
                    elif arm == "G_native_reset":
                        if step_idx % reset_period == 0:
                            s_scaled.fill(0.0)
                        elif at != 1.0:
                            s_scaled *= at
                    elif arm == "H_erase_disabled" and at != 1.0:
                        s_scaled *= at
                    nrm = _fast_norm(s_scaled)
                    if nrm == 0.0:
                        annihilated = True
                    else:
                        log10_ratio += math.log10(nrm)
                        if log10_ratio > max_log10:
                            max_log10 = log10_ratio
                        s_scaled /= nrm
                if step_idx in valid_horizons:
                    scaled_checkpoints[step_idx] = None if annihilated else round(log10_ratio, 6)

        # 2) Raw FP32 & FP64 execution (tracking first nonfinite separately from scaled math)
        raw_receipts: list[dict[str, Any]] = []
        for dt_name, np_dt in (("float32", np.float32), ("float64", np.float64)):
            s_raw = warm_state.astype(np_dt)
            first_nonfinite: int | None = None
            first_zero: int | None = None
            max_sampled_norm = stable_norm_np(s_raw)
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                if mode == "frozen_trace" or state_gate_fn is None:
                    l_dt = l_all.astype(np_dt)
                    r_dt = r_all.astype(np_dt)
                    sc_dt = sc_all.astype(np_dt)
                    is_triv = arm in ("G_native_reset", "H_erase_disabled")
                    for step_idx in range(1, max_h + 1):
                        at = sc_dt[step_idx - 1]
                        if arm == "G_native_reset" and step_idx % reset_period == 0:
                            s_raw.fill(np_dt(0.0))
                            if first_zero is None:
                                first_zero = n_warm + step_idx
                            break
                        if is_triv:
                            s_raw *= at
                        else:
                            s_raw -= np.outer(l_dt[step_idx - 1], r_dt[step_idx - 1] @ s_raw)
                            if at != np_dt(1.0):
                                s_raw *= at
                        if not np.isfinite(s_raw).all():
                            first_nonfinite = n_warm + step_idx
                            break
                        if first_zero is None and not np.any(s_raw):
                            first_zero = n_warm + step_idx
                            break
                        if step_idx % 256 == 0 or step_idx == max_h:
                            nrm_now = _fast_norm(s_raw.astype(np.float64))
                            if math.isfinite(nrm_now) and nrm_now > max_sampled_norm:
                                max_sampled_norm = nrm_now
                else:
                    pk_dt = pk64[:max_h].astype(np_dt)
                    dec_dt = decays[:max_h].astype(np_dt)
                    for step_idx in range(1, max_h + 1):
                        kt = pk_dt[step_idx - 1]
                        at = dec_dt[step_idx - 1]
                        if arm == "G_native_reset" and step_idx % reset_period == 0:
                            s_raw.fill(np_dt(0.0))
                            if first_zero is None:
                                first_zero = n_warm + step_idx
                            break
                        bt = state_gate_fn(
                            s_raw.astype(np.float64), pk64[step_idx - 1], pg64[step_idx - 1]
                        ).astype(np_dt)
                        if arm == "A_native_asym":
                            s_raw -= np.outer(kt, (bt * kt) @ s_raw)
                            if at != np_dt(1.0):
                                s_raw *= at
                        elif arm == "B_symmetric":
                            u = np.sqrt(bt) * kt
                            s_raw -= np.outer(u, u @ s_raw)
                            if at != np_dt(1.0):
                                s_raw *= at
                        elif arm in ("C_scalar_key", "F_aligned_residual"):
                            c = np_dt(bt @ (kt * kt))
                            s_raw -= np.outer(c * kt, kt @ s_raw)
                            if at != np_dt(1.0):
                                s_raw *= at
                        elif arm == "D_spectral_norm":
                            k64 = pk64[step_idx - 1]
                            bk64 = bt.astype(np.float64) * k64
                            dot = float(k64 @ bk64)
                            perp = bk64 - dot * k64
                            off = math.sqrt(float(perp @ perp))
                            g_raw = 0.5 * (math.hypot(2.0 - dot, off) + math.hypot(dot, off))
                            s_raw -= np.outer(kt, (bt * kt) @ s_raw)
                            s_raw *= np_dt(float(at) / max(1.0, g_raw))
                        elif arm == "E_key_aligned_proj":
                            s_raw -= np.outer(kt, kt @ s_raw)
                            if at != np_dt(1.0):
                                s_raw *= at
                        elif arm == "H_erase_disabled":
                            s_raw *= at
                        if not np.isfinite(s_raw).all():
                            first_nonfinite = n_warm + step_idx
                            break
                        if first_zero is None and not np.any(s_raw):
                            first_zero = n_warm + step_idx
                            break
                        if step_idx % 256 == 0 or step_idx == max_h:
                            nrm_now = _fast_norm(s_raw.astype(np.float64))
                            if math.isfinite(nrm_now) and nrm_now > max_sampled_norm:
                                max_sampled_norm = nrm_now
            end_norm = stable_norm_np(s_raw) if first_nonfinite is None else None
            raw_receipts.append(
                {
                    "dtype": dt_name,
                    "first_nonfinite_absolute_step": first_nonfinite,
                    "first_zero_absolute_step": first_zero,
                    "final_norm": end_norm if end_norm is None or math.isfinite(end_norm) else None,
                    "max_sampled_norm": max_sampled_norm if math.isfinite(max_sampled_norm) else None,
                }
            )

        rows.append(
            {
                "arm": arm,
                "write_architecture": "aligned_residual" if arm == "F_aligned_residual" else "additive",
                "mode": mode,
                "warm_writes": n_warm,
                "post_warm_steps": max_h,
                "initial_warm_norm": round(warm_norm, 6),
                "max_step_gain": round(max_gain, 6),
                "expansive_steps": expansive,
                "max_log10_ratio": round(max_log10, 6),
                "final_log10_ratio": None if annihilated else round(log10_ratio, 6),
                "annihilated": annihilated,
                "horizon_log10_ratios": {str(k): v for k, v in scaled_checkpoints.items()},
                "raw": raw_receipts,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Stage 9: Durable/plastic partition & INT8 explicit-record cache + ResearchMembrane
# ---------------------------------------------------------------------------


@dataclass
class INT8RecordSlot:
    record_id: int
    key_q: np.ndarray  # int8
    key_scale: float
    val_q: np.ndarray  # int8
    val_scale: float
    receipt_hash: str


class INT8ExplicitCache:
    """Fixed-byte INT8 explicit-record cache gated by DataGoblin's ResearchMembrane.

    Proof validity alone is NOT write authorization: every durable promotion must pass
    ``ResearchMembrane.apply()`` with an ``EvidenceVerification`` bound to the exact
    ``ResearchState`` and ``ResearchProposal`` from an independent trusted verifier.
    """

    def __init__(self, byte_budget: int, key_dim: int, val_dim: int) -> None:
        self.byte_budget = byte_budget
        self.key_dim = key_dim
        self.val_dim = val_dim
        # Bytes per record: key_q (key_dim) + val_q (val_dim) + 2*float32 scales (8) + int32 id (4)
        self.bytes_per_record = key_dim + val_dim + 12
        self.capacity = max(1, byte_budget // self.bytes_per_record)
        self.records: dict[int, INT8RecordSlot] = {}
        self.order: list[int] = []
        self.membrane = ResearchMembrane(
            verification_authorities={
                "se13_independent_verifier": frozenset({EvidenceType.INDEPENDENT_HARNESS}),
            }
        )
        self.state = ResearchState(
            state_id="se13_durable_cache",
            lifecycle_status=LifecycleStatus.DRAFT,
            candidate_hypothesis_ids=(),
            frozen_evaluation_hash=None,
            public_payload={},
        )
        self.rejected_unauthorized = 0
        self.accepted_authorized = 0

    @property
    def persistent_bytes(self) -> int:
        return self.capacity * self.bytes_per_record

    def _quantize_int8(self, vec: np.ndarray) -> tuple[np.ndarray, float]:
        max_abs = float(np.max(np.abs(vec)))
        scale = max_abs / 127.0 if max_abs > 0 else 1.0
        q = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
        return q, scale

    def promote_with_membrane(
        self,
        record_id: int,
        key: np.ndarray,
        value: np.ndarray,
        *,
        proposer_id: str,
        verifier_id: str | None,
        valid_proof: bool,
        tamper_binding: bool = False,
    ) -> bool:
        """Attempt durable promotion through DataGoblin's ResearchMembrane."""
        proposal = ResearchProposal(
            action=ProposalAction.PROPOSE_HYPOTHESIS,
            payload={"record_id": int(record_id), "slot_budget": self.capacity},
            claimed_evidence=EvidenceClaim(
                evidence_type=EvidenceType.INDEPENDENT_HARNESS if valid_proof else EvidenceType.MODEL_INFERRED,
                source_component="se13_int8_cache",
                artifact_refs=(f"se13://record/{record_id}",),
                asserted_by=proposer_id,
                note=f"durable_record_{record_id}",
            ),
            requested_status=None,
        )
        verification: EvidenceVerification | None = None
        if valid_proof and verifier_id is not None:
            target_state = (
                ResearchState(
                    state_id="wrong_state",
                    lifecycle_status=LifecycleStatus.DRAFT,
                    candidate_hypothesis_ids=(),
                    frozen_evaluation_hash=None,
                    public_payload={},
                )
                if tamper_binding
                else self.state
            )
            verification = EvidenceVerification.issue(
                target_state,
                proposal,
                evidence_type=EvidenceType.INDEPENDENT_HARNESS,
                verifier_id=verifier_id,
                artifact_refs=(f"se13://record/{record_id}",),
            )

        decision = self.membrane.apply(
            self.state,
            proposal,
            verification=verification,
            authority=TransitionAuthority.ENVIRONMENT if verification else TransitionAuthority.MODEL,
        )
        # Strict membrane invariant: durable promotion requires BOTH decision.accepted AND a bound verification receipt.
        if not decision.accepted or decision.verification_receipt_hash is None:
            self.rejected_unauthorized += 1
            return False

        self.state = decision.after
        kq, ks = self._quantize_int8(key)
        vq, vs = self._quantize_int8(value)
        if record_id not in self.records and len(self.order) >= self.capacity:
            evict = self.order.pop(0)
            self.records.pop(evict, None)
        if record_id not in self.records:
            self.order.append(record_id)
        self.records[record_id] = INT8RecordSlot(record_id, kq, ks, vq, vs, decision.verification_receipt_hash)
        self.accepted_authorized += 1
        return True

    def read_by_id(self, record_id: int) -> np.ndarray | None:
        slot = self.records.get(record_id)
        if slot is None:
            return None
        return slot.val_q.astype(np.float64) * slot.val_scale

    def read_nearest(self, query_key: np.ndarray, *, min_cos: float = 0.5) -> np.ndarray | None:
        if not self.records:
            return None
        q = query_key / max(float(np.linalg.norm(query_key)), 1e-12)
        best_score = -2.0
        best_slot: INT8RecordSlot | None = None
        for slot in self.records.values():
            k_rec = slot.key_q.astype(np.float64) * slot.key_scale
            k_rec /= max(float(np.linalg.norm(k_rec)), 1e-12)
            score = float(np.dot(q, k_rec))
            if score > best_score:
                best_score = score
                best_slot = slot
        if best_slot is None or best_score < min_cos:
            return None
        return best_slot.val_q.astype(np.float64) * best_slot.val_scale


# ---------------------------------------------------------------------------
# 6. Stage 10: JVP/VJP Cumulative Trajectory Jacobian Gains & BPD Router
# ---------------------------------------------------------------------------


def jvp_vjp_spectral_gain(
    fn: Callable[[Tensor], Tensor],
    x0: Tensor,
    *,
    power_iters: int = 12,
    n_restarts: int = 3,
    seed: int = 0,
) -> float:
    """Estimate largest singular value of dfn/dx at x0 using exact JVP + VJP power iteration.

    Uses ``torch.func.jvp`` and ``torch.func.vjp`` with O(state_dim) memory and
    multiple deterministic restarts (taking max over restarts, which is a lower bound on sigma_max).
    """
    from torch.func import jvp, vjp

    x = x0.detach().clone()
    _, vjp_fn = vjp(fn, x)
    best_sigma = 0.0
    for restart in range(max(1, n_restarts)):
        gen = torch.Generator().manual_seed(seed + 997 * restart)
        v = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        v = v / v.norm().clamp_min(1e-12)
        sigma = 0.0
        for _ in range(power_iters):
            _, u = jvp(fn, (x,), (v,))
            sigma = float(u.norm().item())
            if sigma <= 1e-12:
                break
            u_unit = u / sigma
            (w,) = vjp_fn(u_unit)
            w_norm = float(w.norm().item())
            if w_norm <= 1e-12:
                break
            v = w / w_norm
        best_sigma = max(best_sigma, sigma)
    return best_sigma


def explicit_jacobian_spectral_gain(fn: Callable[[Tensor], Tensor], x0: Tensor) -> float:
    """Exact small-state Jacobian spectral norm via ``torch.func.jacrev`` for validation."""
    from torch.func import jacrev

    jac = jacrev(fn)(x0.detach().clone())
    mat = jac.reshape(x0.numel(), x0.numel())
    return float(torch.linalg.matrix_norm(mat, ord=2).item())


class MiniLoopedBlock(_NN_MODULE_BASE):
    """Differentiable weight-tied looped residual Transformer-like block for JVP/VJP & BPD routing."""

    def __init__(self, dim: int, num_components: int = 8, *, seed: int = 0) -> None:
        if torch is None or nn is None:
            raise ImportError("MiniLoopedBlock requires optional 'torch' dependency")
        super().__init__()
        torch.manual_seed(seed)
        self.dim = dim
        self.num_components = num_components
        self.u_proj = nn.Parameter(torch.randn(num_components, dim, dim) * (0.45 / math.sqrt(dim)))
        self.v_proj = nn.Parameter(torch.randn(num_components, dim, dim) * (0.45 / math.sqrt(dim)))
        # Deliberately include a mix of contractive and mildly expansive components for routing tests.
        scales = torch.linspace(0.35, 1.35, num_components)
        self.register_buffer("comp_scales", scales)

    def component_step(self, h: Tensor, comp_idx: int) -> Tensor:
        normed = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        hidden = torch.tanh(normed @ self.u_proj[comp_idx].T)
        delta = hidden @ self.v_proj[comp_idx].T
        return self.comp_scales[comp_idx] * delta

    def step(self, h: Tensor, mask: Tensor | None = None) -> Tensor:
        weights = torch.ones(self.num_components, dtype=h.dtype) / self.num_components if mask is None else mask
        total = torch.zeros_like(h)
        for idx in range(self.num_components):
            if float(weights[idx].item()) != 0.0:
                total = total + weights[idx] * self.component_step(h, idx)
        return h + total

    def rollout(self, h0: Tensor, passes: int, mask: Tensor | None = None) -> Tensor:
        h = h0
        for _ in range(passes):
            h = self.step(h, mask=mask)
        return h


def evaluate_bpd_stability_routing(
    seeds: list[int],
    *,
    dim: int = 16,
    num_components: int = 8,
    top_k: int = 4,
    passes: int = 4,
) -> dict[str, Any]:
    """Compare source-only stability-aware routing vs uniform, shuffled, and gradient selectors.

    All four routers activate exactly ``top_k`` of ``num_components`` components per pass
    (strictly equal forward compute). Evaluates trajectory stability (cumulative Jacobian gain
    at passes 3 and 4) and cold-memory alignment / task MSE.
    """
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        block = MiniLoopedBlock(dim=dim, num_components=num_components, seed=seed)
        torch.manual_seed(seed + 100)
        x0 = F.normalize(torch.randn(dim), dim=0)
        # Task target aligns with a protected subspace encoded in the more contractive components.
        target_mask = torch.zeros(num_components)
        target_mask[:top_k] = 1.0 / top_k
        with torch.no_grad():
            target = block.rollout(x0, passes=passes, mask=target_mask)

        # 1) Source-only component Jacobian gains (computed at x0, zero label leakage!)
        comp_gains = []
        for idx in range(num_components):
            m = torch.zeros(num_components)
            m[idx] = 1.0
            g = jvp_vjp_spectral_gain(
                lambda z, m=m, b=block: b.step(z, mask=m), x0, power_iters=10, n_restarts=1, seed=seed + idx
            )
            comp_gains.append(g)

        # 2) Gradient-based selector scores (norm of d||rollout(x0)||^2 / d mask_i)
        m_grad = torch.full((num_components,), 1.0 / num_components, requires_grad=True)
        out_g = block.rollout(x0, passes=passes, mask=m_grad)
        loss_g = F.mse_loss(out_g, target)
        loss_g.backward()
        grad_scores = m_grad.grad.detach().abs().numpy()

        # Selectors with strictly equal top_k active components (normalized weights summing to 1):
        # - stability_aware: picks lowest source-only Jacobian gain components
        stab_idx = np.argsort(comp_gains)[:top_k]
        # - uniform: deterministic evenly spaced top_k components
        unif_idx = np.linspace(0, num_components - 1, top_k, dtype=int)
        # - shuffled: random permutation of top_k components
        shuf_idx = rng.permutation(num_components)[:top_k]
        # - gradient_based: picks highest |dL/dm_i| components
        grad_idx = np.argsort(-grad_scores)[:top_k]

        routers = {
            "stability_aware": stab_idx,
            "uniform": unif_idx,
            "shuffled": shuf_idx,
            "gradient_based": grad_idx,
        }
        seed_row: dict[str, Any] = {"seed": seed, "component_gains": [round(g, 5) for g in comp_gains], "routers": {}}
        for rname, indices in routers.items():
            t0 = time.perf_counter()
            mask = torch.zeros(num_components)
            mask[indices.tolist()] = 1.0 / top_k
            gain_p3 = jvp_vjp_spectral_gain(
                lambda z, m=mask, b=block: b.rollout(z, passes=3, mask=m),
                x0,
                power_iters=12,
                n_restarts=1,
                seed=seed + 30,
            )
            gain_p4 = jvp_vjp_spectral_gain(
                lambda z, m=mask, b=block: b.rollout(z, passes=4, mask=m),
                x0,
                power_iters=12,
                n_restarts=1,
                seed=seed + 40,
            )
            with torch.no_grad():
                out4 = block.rollout(x0, passes=4, mask=mask)
                mse = float(F.mse_loss(out4, target).item())
                cos_align = float(F.cosine_similarity(out4.unsqueeze(0), target.unsqueeze(0)).item())
            seed_row["routers"][rname] = {
                "selected_components": [int(i) for i in sorted(indices)],
                "active_components": top_k,
                "pass3_jacobian_gain": round(gain_p3, 6),
                "pass4_jacobian_gain": round(gain_p4, 6),
                "pass4_to_pass3_ratio": round(gain_p4 / max(gain_p3, 1e-12), 6),
                "task_mse": round(mse, 6),
                "cosine_alignment": round(cos_align, 6),
                "wall_seconds": round(time.perf_counter() - t0, 5),
            }
        per_seed.append(seed_row)

    summary: dict[str, Any] = {}
    for rname in ("stability_aware", "uniform", "shuffled", "gradient_based"):
        p3 = [r["routers"][rname]["pass3_jacobian_gain"] for r in per_seed]
        p4 = [r["routers"][rname]["pass4_jacobian_gain"] for r in per_seed]
        mses = [r["routers"][rname]["task_mse"] for r in per_seed]
        coss = [r["routers"][rname]["cosine_alignment"] for r in per_seed]
        summary[rname] = {
            "pass3_gain_mean": round(float(np.mean(p3)), 6),
            "pass4_gain_mean": round(float(np.mean(p4)), 6),
            "pass4_gain_max": round(float(np.max(p4)), 6),
            "task_mse_mean": round(float(np.mean(mses)), 6),
            "cosine_alignment_mean": round(float(np.mean(coss)), 6),
        }
    return {"seeds": seeds, "top_k": top_k, "num_components": num_components, "summary": summary, "per_seed": per_seed}


def paired_bootstrap_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, float]:
    """Paired seed-block bootstrap 95% CI for mean(a - b)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("matched non-empty 1D seed arrays required")
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diffs.mean()), 6),
        "ci95_low": round(float(np.percentile(means, 2.5)), 6),
        "ci95_high": round(float(np.percentile(means, 97.5)), 6),
        "n_seeds": len(diffs),
        "wins": int(np.sum(diffs > 0)),
        "ties": int(np.sum(diffs == 0)),
        "losses": int(np.sum(diffs < 0)),
    }
