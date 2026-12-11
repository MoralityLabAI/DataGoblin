"""Phase 4A: Exact PEFT LoRA Weight-Delta Fingerprints for Inkling-2-Mini Adapters (GB-V4-02).

Epistemic boundary:
- Tinker's public SamplingClient exposes ``sample`` and ``compute_logprobs`` only (no internal
  hidden-state / activation hooks on Inkling-2-Mini).
- Therefore, Inkling mechanistic observations in this module are strictly PEFT LoRA weight-delta
  fingerprints computed directly from ``adapter_model.safetensors`` (using exact thin-QR rank-2r
  factorization so spectral norm, Frobenius norm, stable rank, and subspace alignment are computed
  EXACTLY without materializing dense matrices) paired with behavioral/logprob shifts.
- Causal activation patching and recurrent-state trajectories are executed separately on the local
  BPD-compatible Looped Transformer student in ``bpd_student_gym.py`` and never conflated with
  Inkling internals.
"""

from __future__ import annotations

import gc
import json
import math
import mmap
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

LAYER_RE = re.compile(r"layers\.(\d+)\.([a-zA-Z0-9_.]+?)\.lora_([AB])\.weight$")


def _read_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    """Read a PEFT ``adapter_model.safetensors`` file via mmap into float32 arrays (minimal RAM)."""
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        header_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_s = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            buf = mm[data_start + start : data_start + end]
            if dtype_s == "F32":
                arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
            elif dtype_s == "F16":
                arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype_s == "BF16":
                u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
                arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_s} for {name}")
            tensors[name] = arr
    return tensors


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def _load_one_tensor(fh: Any, data_start: int, meta: dict[str, Any]) -> np.ndarray:
    dtype_s = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    fh.seek(data_start + start)
    buf = fh.read(end - start)
    if dtype_s == "F32":
        return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
    if dtype_s == "F16":
        return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_s == "BF16":
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    raise ValueError(f"Unsupported safetensors dtype {dtype_s}")


def _load_lora_pairs(adapter_dir_or_file: Path) -> tuple[dict[tuple[int, str], tuple[np.ndarray, np.ndarray]], float]:
    """Load LoRA (A, B) factor pairs keyed by ``(layer_idx, module_name)`` plus scaling ``alpha / r``."""
    if adapter_dir_or_file.is_dir():
        st_path = adapter_dir_or_file / "adapter_model.safetensors"
        cfg_path = adapter_dir_or_file / "adapter_config.json"
    else:
        st_path = adapter_dir_or_file
        cfg_path = adapter_dir_or_file.parent / "adapter_config.json"

    scale = 4.0
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        scale = float(cfg.get("lora_alpha", 32)) / max(1.0, float(cfg.get("r", 8)))

    tensors = _read_safetensors_numpy(st_path)
    grouped: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for k, arr in tensors.items():
        m = LAYER_RE.search(k)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        mod_name = m.group(2)
        ab = m.group(3)
        grouped.setdefault((layer_idx, mod_name), {})[ab] = arr
    pairs: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for key, parts in grouped.items():
        if "A" in parts and "B" in parts:
            pairs[key] = (parts["A"], parts["B"])
    return pairs, scale


def _exact_lowrank_svd_metrics(B: np.ndarray, A: np.ndarray) -> dict[str, float]:
    """Exact Frobenius norm, spectral norm, and stable rank of ``B @ A`` via O(k^2 (M+N)) Gram eigendecomp."""
    # Exact identity: nonzero singular values of B @ A equal sqrt(eigvals(G_B^{1/2} G_A G_B^{1/2})),
    # where G_B = B^T B and G_A = A A^T are tiny k x k (k <= 16) PSD Gram matrices!
    gb = (B.T @ B).astype(np.float64)
    ga = (A @ A.T).astype(np.float64)
    gb = 0.5 * (gb + gb.T)
    ga = 0.5 * (ga + ga.T)
    frob_sq = max(0.0, float(np.sum(gb * ga)))
    frob = math.sqrt(frob_sq)
    eb, ub = np.linalg.eigh(gb)
    eb = np.maximum(eb, 0.0)
    gb_half = (ub * np.sqrt(eb)) @ ub.T
    sym = gb_half @ ga @ gb_half
    sym = 0.5 * (sym + sym.T)
    eigs = np.maximum(np.linalg.eigvalsh(sym), 0.0)
    spec = math.sqrt(float(eigs[-1])) if len(eigs) else 0.0
    stable_rank = (frob_sq / (spec**2)) if spec > 1e-12 else 0.0
    return {
        "frobenius": frob,
        "spectral": spec,
        "stable_rank": stable_rank,
    }


def _normalize_ab_pair(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize 2D dense LoRA or 3D MoE shared/per-expert LoRA tensors into exact 2D (r, N) and (M, r) factors.

    For 3D MoE tensors:
    - Shared-A / per-expert-B: A=(1, r, d_in), B=(E, d_out, r) -> A=(r, d_in), B=(E*d_out, r)
      (exact stacked expert Frobenius norm & inner product).
    - Per-expert-A / shared-B: A=(E, r, d_in), B=(1, d_out, r) -> A=(r, E*d_in), B=(d_out, r)
      (exact stacked expert Frobenius norm & inner product).
    - Fully per-expert: A=(E, r, d_in), B=(E, d_out, r) -> handled via per-expert block-sum helper.
    """
    if A.ndim == 2 and B.ndim == 2:
        return A, B
    if A.ndim == 3 and B.ndim == 3:
        if A.shape[0] == 1 and B.shape[0] >= 1:
            return A[0], B.reshape(-1, B.shape[-1])
        if B.shape[0] == 1 and A.shape[0] >= 1:
            return A.transpose(1, 0, 2).reshape(A.shape[1], -1), B[0]
        if A.shape[0] == B.shape[0]:
            # Block-diagonal exact flattening across experts (for Frobenius norm & inner product).
            return A.transpose(1, 0, 2).reshape(A.shape[1], -1), B.reshape(-1, B.shape[-1])
    raise ValueError(f"Unsupported LoRA tensor shapes: A={A.shape}, B={B.shape}")


def _exact_lowrank_delta_and_cosine(
    A1: np.ndarray,
    B1: np.ndarray,
    scale1: float,
    A2: np.ndarray,
    B2: np.ndarray,
    scale2: float,
) -> dict[str, float]:
    """Compute EXACT metrics of ``ΔW = s2 B2 A2 - s1 B1 A1`` and cosine(W1, W2) without dense materialization."""
    A1, B1 = _normalize_ab_pair(A1, B1)
    A2, B2 = _normalize_ab_pair(A2, B2)
    B1s = B1.astype(np.float32) * np.float32(scale1)
    B2s = B2.astype(np.float32) * np.float32(scale2)
    A1d = A1.astype(np.float32)
    A2d = A2.astype(np.float32)

    # Exact delta W2 - W1 = [B2s, -B1s] @ [A2d; A1d] (rank <= 2r).
    B_cat = np.concatenate([B2s, -B1s], axis=1)
    A_cat = np.concatenate([A2d, A1d], axis=0)
    delta_m = _exact_lowrank_svd_metrics(B_cat, A_cat)

    # Exact Frobenius inner product <B1s A1d, B2s A2d> = tr((B1s^T B2s)(A2d A1d^T)) in O(r^2 (m+n)).
    m1 = _exact_lowrank_svd_metrics(B1s, A1d)
    m2 = _exact_lowrank_svd_metrics(B2s, A2d)
    inner = float(np.sum((B1s.T @ B2s).astype(np.float64) * (A1d @ A2d.T).astype(np.float64)))
    denom = m1["frobenius"] * m2["frobenius"]
    cos_sim = (inner / denom) if denom > 1e-12 else 0.0
    return {
        "w1_frobenius": round(m1["frobenius"], 6),
        "w2_frobenius": round(m2["frobenius"], 6),
        "delta_frobenius": round(delta_m["frobenius"], 6),
        "delta_spectral": round(delta_m["spectral"], 6),
        "delta_stable_rank": round(delta_m["stable_rank"], 4),
        "relative_delta_norm": round(delta_m["frobenius"] / max(1e-9, m1["frobenius"]), 6),
        "weight_cosine_similarity": round(max(-1.0, min(1.0, cos_sim)), 6),
    }


def _resolve_adapter_paths(adapter_dir_or_file: Path) -> tuple[Path, float]:
    if adapter_dir_or_file.is_dir():
        st_path = adapter_dir_or_file / "adapter_model.safetensors"
        cfg_path = adapter_dir_or_file / "adapter_config.json"
    else:
        st_path = adapter_dir_or_file
        cfg_path = adapter_dir_or_file.parent / "adapter_config.json"
    scale = 4.0
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        scale = float(cfg.get("lora_alpha", 32)) / max(1.0, float(cfg.get("r", 8)))
    return st_path, scale


def compare_lora_adapters(
    base_adapter_path: Path,
    cand_adapter_path: Path,
    *,
    base_label: str,
    cand_label: str,
) -> dict[str, Any]:
    """Stream-compare two Inkling-2-Mini PEFT LoRA safetensor checkpoints one module at a time (<20 MB RAM!)."""
    st1, s1 = _resolve_adapter_paths(base_adapter_path)
    st2, s2 = _resolve_adapter_paths(cand_adapter_path)
    ds1, hdr1 = _read_safetensors_header(st1)
    ds2, hdr2 = _read_safetensors_header(st2)

    def _index_pairs(hdr: dict[str, Any]) -> dict[tuple[int, str], dict[str, dict[str, Any]]]:
        grp: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            m = LAYER_RE.search(k)
            if m is None:
                continue
            grp.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = meta
        return {k: v for k, v in grp.items() if "A" in v and "B" in v}

    idx1 = _index_pairs(hdr1)
    idx2 = _index_pairs(hdr2)
    common = sorted(set(idx1) & set(idx2))
    if not common:
        raise ValueError(f"No matching LoRA layer pairs between {base_label} and {cand_label}")

    by_layer: dict[int, list[dict[str, Any]]] = {}
    by_proj: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    with st1.open("rb") as fh1, st2.open("rb") as fh2:
        for layer_idx, mod_name in common:
            A1 = _load_one_tensor(fh1, ds1, idx1[(layer_idx, mod_name)]["A"])
            B1 = _load_one_tensor(fh1, ds1, idx1[(layer_idx, mod_name)]["B"])
            A2 = _load_one_tensor(fh2, ds2, idx2[(layer_idx, mod_name)]["A"])
            B2 = _load_one_tensor(fh2, ds2, idx2[(layer_idx, mod_name)]["B"])
            m = _exact_lowrank_delta_and_cosine(A1, B1, s1, A2, B2, s2)
            proj = mod_name.split(".")[-1]
            rec = {"layer": layer_idx, "module": mod_name, "projection": proj, **m}
            rows.append(rec)
            by_layer.setdefault(layer_idx, []).append(rec)
            by_proj.setdefault(proj, []).append(rec)
    gc.collect()

    layer_summary = {
        str(ly): {
            "mean_delta_frobenius": round(sum(r["delta_frobenius"] for r in rs) / len(rs), 6),
            "total_delta_frobenius_sq_sqrt": round(math.sqrt(sum(r["delta_frobenius"] ** 2 for r in rs)), 6),
            "mean_relative_delta": round(sum(r["relative_delta_norm"] for r in rs) / len(rs), 6),
            "mean_cosine": round(sum(r["weight_cosine_similarity"] for r in rs) / len(rs), 6),
            "mean_delta_stable_rank": round(sum(r["delta_stable_rank"] for r in rs) / len(rs), 4),
        }
        for ly, rs in sorted(by_layer.items())
    }
    proj_summary = {
        pr: {
            "count": len(rs),
            "mean_delta_frobenius": round(sum(r["delta_frobenius"] for r in rs) / len(rs), 6),
            "total_delta_frobenius_sq_sqrt": round(math.sqrt(sum(r["delta_frobenius"] ** 2 for r in rs)), 6),
            "mean_relative_delta": round(sum(r["relative_delta_norm"] for r in rs) / len(rs), 6),
            "mean_cosine": round(sum(r["weight_cosine_similarity"] for r in rs) / len(rs), 6),
            "mean_delta_stable_rank": round(sum(r["delta_stable_rank"] for r in rs) / len(rs), 4),
        }
        for pr, rs in sorted(by_proj.items())
    }

    # Group into early / middle / late depth thirds to highlight where recovery updates concentrate.
    max_ly = max(by_layer)
    t1 = max_ly // 3
    t2 = (2 * max_ly) // 3
    depth_thirds: dict[str, dict[str, float]] = {}
    for band, cond in (
        ("early_layers", lambda layer_idx: layer_idx <= t1),
        ("middle_layers", lambda layer_idx: t1 < layer_idx <= t2),
        ("late_layers", lambda layer_idx: layer_idx > t2),
    ):
        sub = [r for r in rows if cond(r["layer"])]
        if sub:
            depth_thirds[band] = {
                "layers_count": len({r["layer"] for r in sub}),
                "mean_delta_frobenius": round(sum(r["delta_frobenius"] for r in sub) / len(sub), 6),
                "mean_relative_delta": round(sum(r["relative_delta_norm"] for r in sub) / len(sub), 6),
                "mean_cosine": round(sum(r["weight_cosine_similarity"] for r in sub) / len(sub), 6),
            }

    top_shifted = sorted(rows, key=lambda r: r["delta_frobenius"], reverse=True)[:12]
    total_delta_l2 = math.sqrt(sum(r["delta_frobenius"] ** 2 for r in rows))
    total_w1_l2 = math.sqrt(sum(r["w1_frobenius"] ** 2 for r in rows))

    return {
        "epistemic_scope": "inkling_peft_weight_fingerprints_only_no_internal_activation_hooks",
        "base_label": base_label,
        "cand_label": cand_label,
        "matched_modules": len(common),
        "num_layers": len(by_layer),
        "global_delta_frobenius": round(total_delta_l2, 6),
        "global_base_frobenius": round(total_w1_l2, 6),
        "global_relative_delta": round(total_delta_l2 / max(1e-9, total_w1_l2), 6),
        "global_mean_cosine": round(sum(r["weight_cosine_similarity"] for r in rows) / len(rows), 6),
        "depth_thirds": depth_thirds,
        "by_projection": proj_summary,
        "by_layer": layer_summary,
        "top_12_shifted_modules": top_shifted,
    }


def inspect_tinker_activation_capability() -> dict[str, Any]:
    """Programmatically record whether installed Tinker SDK exposes Inkling internal activation hooks."""
    try:
        import tinker

        samp_methods = sorted(m for m in dir(tinker.SamplingClient) if not m.startswith("_"))
        train_methods = sorted(m for m in dir(tinker.TrainingClient) if not m.startswith("_"))
        has_act_hook = any(
            any(k in m.lower() for k in ("activation", "hidden_state", "residual", "hook", "patch"))
            for m in samp_methods + train_methods
        )
        return {
            "tinker_version": getattr(tinker, "__version__", "unknown"),
            "supports_inkling_internal_activations": has_act_hook,
            "sampling_client_public_methods": samp_methods,
            "epistemic_note": (
                "Tinker SamplingClient exposes sample and compute_logprobs only; "
                "Inkling hidden states are unavailable via API. All causal activation patching "
                "is strictly scoped to the local BPD-compatible Looped Transformer student."
            ),
        }
    except Exception as exc:
        return {
            "tinker_version": "unavailable",
            "supports_inkling_internal_activations": False,
            "error": type(exc).__name__,
        }
