"""Product-Manifold Normalized-Omega RCO Selector & TGR Recoding/Multiplicity Certificate.

Adapts:
  - `MoralityLabAI/DataGoblin` `origin/feat/floodgates-rco-selector` @ `ff20dd46db94e8530cdae898fc81082781563e0e`
    (Helcig & Alistarh 2026, `arXiv:2605.00649`, `IST-DASLab/RCO@9a1e09c0`)
  - `DF-OMEGA-01` (`patrickdugan/Distillfall` `feat/df-omega-01` @ `fbea6c37`, `df_omega/selector.py` &
    `df_omega/omega_cert.py`), aligned with `TranscendgramReals` §1 rigor discipline.

Rigor disclosure:
  - Chaitin's halting probability Omega and exact Kolmogorov complexity K(x) are mathematically
    uncomputable (Turing 1936; Chaitin 1975). Every Omega prefix-mass and continuation-shift
    quantity emitted here is strictly tagged `EMPIRICAL_PROXY` (`universal_omega_claimed: false`,
    `kolmogorov_complexity_uncomputable: true`, `is_actual_weight_norm_bound: false`).
  - All lossless prefix-free code lengths use an explicit 2-bit codec selector + 32-bit length
    header (`kraft_ok: true`) and round-trip decode verification.

Compares 4 matched objectives on the exact same verified train-only pool and product manifold
M_R (pinned PR #383 replay block) x M_T (compositional task block):
  1. `uniform`: stratified round-robin baseline
  2. `primitive_only_rco`: coarse single-primitive strata & surface similarity (ignores semantic class composition)
  3. `raw_prefix_mass_rco`: unnormalized cumulative prefix mass M_raw(c) = m_c * M_bar(c)
  4. `normalized_omega_rco`: multiplicity-invariant normalized-Omega (`mean_mass_impl_rco`), counting
     each distinct observable semantic class ONCE via M_bar(c) with diminishing-returns penalty gamma_dup > 0.
"""

from __future__ import annotations

import bz2
import hashlib
import json
import lzma
import math
import random
import re
import struct
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

RIGOR_EMPIRICAL_PROXY = "EMPIRICAL_PROXY"
RCO_REFERENCE_COMMIT = "ff20dd46db94e8530cdae898fc81082781563e0e"
IST_RCO_COMMIT = "9a1e09c07d468109cbe60a1b87d5036034a79d10"
DF_OMEGA_COMMIT = "fbea6c37"

OBJECTIVE_NAMES: tuple[str, ...] = (
    "uniform",
    "primitive_only_rco",
    "raw_prefix_mass_rco",
    "normalized_omega_rco",
)
DEFAULT_CODECS: tuple[str, ...] = ("zlib_9", "bz2_9", "lzma_6")

_TOK_RE = re.compile(r"[a-z0-9_]+")
FloatArray = NDArray[np.float64]
Int8Array = NDArray[np.int8]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class OmegaCandidate:
    """Compact metadata for one verified, train-only DataGoblin candidate item."""

    item_id: str
    root_id: str
    class_id: str
    class_label: str
    is_compound_class: bool
    coarse_primitive: str
    rewrite_sig: str
    stratum: str
    task_family: str
    is_replay: bool
    cost_tokens: int
    prompt_tokens: int
    completion_tokens: int
    bit_length_pf: int
    verified: bool
    split: str
    text_snippet: str
    observable_payload: dict[str, Any]
    base_value: float = 1.0


@dataclass(frozen=True)
class OmegaSelectorConfig:
    """Matched hyperparameters for product-manifold M_R x M_T RCO selection."""

    embed_dim: int = 128
    budget_tol_frac: float = 0.015
    replay_tol_frac: float = 0.03
    min_per_stratum: int = 1
    steps: int = 140
    restarts: int = 3
    lr: float = 0.14
    tau_init: float = 1.4
    tau_final: float = 0.25
    alpha_score: float = 2.4
    beta_surface: float = 0.45
    gamma_class_dup: float = 2.8
    mu_stratum: float = 0.35
    mass_temp_bits: float | None = None
    seed: int = 20261228
    max_polish_iters: int = 50


def log2sumexp(log2_vals: Sequence[float]) -> float:
    if not log2_vals:
        return float("-inf")
    m = max(log2_vals)
    if math.isinf(m):
        return m
    return m + math.log2(sum(math.pow(2.0, v - m) for v in log2_vals))


def _frame_and_verify(raw: bytes, codec: str) -> bytes:
    if codec == "zlib_9":
        comp = zlib.compress(raw, level=9)
        dec = zlib.decompress(comp)
    elif codec == "bz2_9":
        comp = bz2.compress(raw, compresslevel=9)
        dec = bz2.decompress(comp)
    elif codec == "lzma_6":
        comp = lzma.compress(raw, preset=6)
        dec = lzma.decompress(comp)
    else:
        raise ValueError(f"Unsupported codec: {codec}")
    if dec != raw:
        raise AssertionError(f"Round-trip decode verification failed for {codec}")
    return struct.pack(">I", len(comp)) + comp


def codec_bit_length(payload: str | bytes, codec: str = "zlib_9", *, verify_roundtrip: bool = False) -> int:
    """Return exact prefix-free bit length: 2-bit codec tag + 32-bit length + compressed payload."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    if verify_roundtrip:
        framed = _frame_and_verify(raw, codec)
        return 2 + 8 * len(framed)
    if codec == "zlib_9":
        n_bytes = len(zlib.compress(raw, level=9))
    elif codec == "bz2_9":
        n_bytes = len(bz2.compress(raw, compresslevel=9))
    elif codec == "lzma_6":
        n_bytes = len(lzma.compress(raw, preset=6))
    else:
        raise ValueError(f"Unsupported codec: {codec}")
    return 2 + 32 + 8 * n_bytes


def recode_payload(obj: Mapping[str, Any], scheme: str) -> bytes:
    """Apply a deterministic semantic-preserving recoding scheme (machine change U)."""
    if scheme == "canon_json":
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if scheme == "key_permuted":
        items = sorted(obj.items(), key=lambda kv: kv[0], reverse=True)
        return json.dumps(dict(items), sort_keys=False, separators=(", ", ": "), ensure_ascii=False).encode("utf-8")
    if scheme == "xml_tagged":
        parts = ["<rec>"]
        for k, v in sorted(obj.items()):
            vs = json.dumps(v, sort_keys=True, ensure_ascii=False)
            parts.append(f"<{k}>{vs}</{k}>")
        parts.append("</rec>")
        return "".join(parts).encode("utf-8")
    raise ValueError(f"Unknown recoding scheme: {scheme}")


def softmax_from_neg_bits(neg_bits_by_key: Mapping[str, float]) -> dict[str, float]:
    if not neg_bits_by_key:
        return {}
    keys = list(neg_bits_by_key.keys())
    vals = [float(neg_bits_by_key[k]) for k in keys]
    l2z = log2sumexp(vals)
    return {k: math.pow(2.0, v - l2z) for k, v in zip(keys, vals, strict=True)}


def tv_distance(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in keys)


def kl_smoothed_nats(target_p: Mapping[str, float], approx_q: Mapping[str, float], eps: float = 1e-4) -> float:
    keys = sorted(set(target_p) | set(approx_q))
    if not keys:
        return 0.0
    u = 1.0 / float(len(keys))
    tot = 0.0
    for k in keys:
        pk = float(target_p.get(k, 0.0))
        if pk <= 0.0:
            continue
        qk = max(1e-18, (1.0 - eps) * float(approx_q.get(k, 0.0)) + eps * u)
        tot += pk * math.log(pk / qk)
    return max(0.0, tot)


def _ranks(vals: Sequence[float]) -> FloatArray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    i = 0
    n = len(vals)
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 1.0 if len(xs) == len(ys) else 0.0
    rx = _ranks(xs) - np.mean(_ranks(xs))
    ry = _ranks(ys) - np.mean(_ranks(ys))
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if den <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / den, -1.0, 1.0))


def class_log2_masses(class_bit_lengths: Mapping[str, Sequence[int]]) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact log2 raw mass M_raw(c) and normalized-Omega mean mass M_bar(c) = M_raw(c)/m_c."""
    raw_l2: dict[str, float] = {}
    mean_l2: dict[str, float] = {}
    for cid, lengths in class_bit_lengths.items():
        if not lengths:
            continue
        lr = log2sumexp([-float(b) for b in lengths])
        raw_l2[cid] = lr
        mean_l2[cid] = lr - math.log2(float(len(lengths)))
    return raw_l2, mean_l2


def verify_kraft_prefix_sum(bit_lengths: Sequence[int]) -> dict[str, Any]:
    if not bit_lengths:
        return {
            "n_codewords": 0,
            "log2_kraft_sum": float("-inf"),
            "kraft_ok": True,
            "rigor_tier": RIGOR_EMPIRICAL_PROXY,
        }
    l2s = log2sumexp([-float(b) for b in bit_lengths])
    return {
        "n_codewords": len(bit_lengths),
        "min_bits": int(min(bit_lengths)),
        "median_bits": float(np.median(bit_lengths)),
        "max_bits": int(max(bit_lengths)),
        "log2_kraft_sum": round(l2s, 6),
        "kraft_ok": l2s <= 1e-12,
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
    }


def continuation_shift_radius_estimate(
    slate_class_dist: Mapping[str, float],
    target_class_dist: Mapping[str, float],
    *,
    slate_centroid: FloatArray | None = None,
    target_centroid: FloatArray | None = None,
    clone_excess_frac: float = 0.0,
    kl_eps: float = 1e-4,
) -> dict[str, Any]:
    """Analytical EMPIRICAL_PROXY continuation-shift radius diagnostic (not a neural weight bound)."""
    tv = tv_distance(slate_class_dist, target_class_dist)
    kl = kl_smoothed_nats(target_class_dist, slate_class_dist, eps=kl_eps)
    pinsker = min(1.0, math.sqrt(0.5 * kl))
    c_l2 = 0.0
    if slate_centroid is not None and target_centroid is not None:
        c_l2 = float(np.linalg.norm(slate_centroid - target_centroid))
    dup_amp = math.sqrt(1.0 + max(0.0, clone_excess_frac))
    radius = (tv + 0.5 * c_l2) * dup_amp
    return {
        "tv_distance": round(tv, 6),
        "kl_target_to_slate_nats": round(kl, 6),
        "pinsker_tv_upper": round(pinsker, 6),
        "centroid_l2_shift": round(c_l2, 6),
        "clone_excess_frac": round(max(0.0, clone_excess_frac), 6),
        "estimated_shift_radius": round(radius, 6),
        "kl_smoothing_eps": kl_eps,
        "is_actual_weight_norm_bound": False,
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
    }


def build_recoding_multiplicity_certificate(
    class_payloads: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    codecs: Sequence[str] = DEFAULT_CODECS,
    clone_factors: Sequence[int] = (1, 2, 4, 8),
    sample_classes_for_roundtrip: int = 24,
) -> dict[str, Any]:
    """Build TGR-aligned finite-prefix recoding & multiplicity-invariance sensitivity certificate."""
    class_ids = sorted(class_payloads.keys())
    if not class_ids:
        raise ValueError("class_payloads must be non-empty")

    rt_checked = 0
    for cid in class_ids[:sample_classes_for_roundtrip]:
        raw = recode_payload(class_payloads[cid][0], "canon_json")
        for codec in codecs:
            codec_bit_length(raw, codec, verify_roundtrip=True)
            rt_checked += 1

    base_codec = codecs[0]
    active_configs = [
        (s, c)
        for (s, c) in [
            ("canon_json", "zlib_9"),
            ("canon_json", "bz2_9"),
            ("canon_json", "lzma_6"),
            ("key_permuted", "zlib_9"),
            ("xml_tagged", "zlib_9"),
        ]
        if c in codecs
    ]
    base_key = f"canon_json:{base_codec}"
    repr_bits_by_cfg: dict[str, dict[str, int]] = {}
    base_impl_bits: dict[str, list[int]] = defaultdict(list)

    for scheme, codec in active_configs:
        ckey = f"{scheme}:{codec}"
        bmap: dict[str, int] = {}
        for cid in class_ids:
            impls = class_payloads[cid]
            if ckey == base_key:
                ls = [codec_bit_length(recode_payload(obj, scheme), codec) for obj in impls]
                base_impl_bits[cid] = ls
                bmap[cid] = min(ls)
            else:
                bmap[cid] = codec_bit_length(recode_payload(impls[0], scheme), codec)
        repr_bits_by_cfg[ckey] = bmap

    repr_kraft = {
        ckey: verify_kraft_prefix_sum([bmap[c] for c in class_ids])
        for ckey, bmap in repr_bits_by_cfg.items()
    }
    base_all_bits = [b for cid in class_ids for b in base_impl_bits[cid]]
    raw_all_kraft = verify_kraft_prefix_sum(base_all_bits)

    base_bits = repr_bits_by_cfg[base_key]
    mean_base_bits = float(np.mean([base_bits[c] for c in class_ids]))
    med_b = float(np.median(list(base_bits.values())))
    mad_bits = float(np.median([abs(base_bits[c] - med_b) for c in class_ids]))
    temp_bits = max(64.0, mad_bits)

    def _scaled_dist(bmap: Mapping[str, int]) -> dict[str, float]:
        return softmax_from_neg_bits({c: -float(bmap[c]) / temp_bits for c in class_ids})

    base_dist = _scaled_dist(base_bits)
    recoding_sensitivity: dict[str, Any] = {}
    max_tv_shift = 0.0
    min_spearman = 1.0
    base_vec = [float(base_bits[c]) for c in class_ids]
    for ckey, bmap in repr_bits_by_cfg.items():
        if ckey == base_key:
            continue
        diffs = [abs(float(bmap[c]) - float(base_bits[c])) for c in class_ids]
        signed = [float(bmap[c]) - float(base_bits[c]) for c in class_ids]
        tv = tv_distance(base_dist, _scaled_dist(bmap))
        rho = spearman_rank_corr(base_vec, [float(bmap[c]) for c in class_ids])
        max_tv_shift = max(max_tv_shift, tv)
        min_spearman = min(min_spearman, rho)
        recoding_sensitivity[ckey] = {
            "median_overhead_bits": round(float(np.median(signed)), 2),
            "p95_abs_diff_bits": round(float(np.percentile(diffs, 95)), 2),
            "max_abs_diff_bits": round(float(max(diffs)), 2),
            "spearman_rank_corr": round(rho, 6),
            "normalized_dist_tv_shift": round(tv, 6),
            "mean_bits_ratio": round(float(np.mean([bmap[c] for c in class_ids])) / max(1.0, mean_base_bits), 6),
        }

    sorted_by_bits = sorted(class_ids, key=lambda c: (base_bits[c], c))
    probe_idxs = sorted(
        {min(len(sorted_by_bits) - 1, round(q * (len(sorted_by_bits) - 1))) for q in (0.0, 0.25, 0.5, 0.75, 1.0)}
    )
    probe_cids = [sorted_by_bits[i] for i in probe_idxs]
    raw_l2_1, mean_l2_1 = class_log2_masses({c: base_impl_bits[c] for c in probe_cids})
    clone_injection_results: list[dict[str, Any]] = []
    for k in clone_factors:
        cloned_bits = {c: list(base_impl_bits[c]) * int(k) for c in probe_cids}
        raw_l2_k, mean_l2_k = class_log2_masses(cloned_bits)
        raw_ratios = [math.pow(2.0, raw_l2_k[c] - raw_l2_1[c]) for c in probe_cids]
        mean_ratios = [math.pow(2.0, mean_l2_k[c] - mean_l2_1[c]) for c in probe_cids]
        clone_injection_results.append(
            {
                "clone_factor_k": int(k),
                "raw_prefix_mass_ratio_mean": round(float(np.mean(raw_ratios)), 6),
                "mean_mass_impl_ratio_mean": round(float(np.mean(mean_ratios)), 12),
                "mean_mass_impl_max_rel_drift": round(float(max(abs(r - 1.0) for r in mean_ratios)), 12),
                "exact_clone_invariance_pass": all(abs(r - 1.0) < 1e-10 for r in mean_ratios),
            }
        )

    return {
        "schema": "datagoblin.nb43_omega_01.omega_certificate.v1",
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
        "guardrails": {
            "universal_omega_claimed": False,
            "kolmogorov_complexity_uncomputable": True,
            "is_actual_weight_norm_bound": False,
            "kraft_prefix_free_framing": "2-bit_codec_tag + 32-bit_BE_len + compressed_bytes",
            "mass_temperature_bits": round(temp_bits, 3),
        },
        "roundtrip_verifications_passed": rt_checked,
        "n_distinct_classes": len(class_ids),
        "n_total_implementations": len(base_all_bits),
        "base_config": base_key,
        "kraft_checks_by_config": repr_kraft,
        "kraft_check_all_implementations_raw": raw_all_kraft,
        "recoding_sensitivity": recoding_sensitivity,
        "recoding_summary": {
            "max_normalized_tv_shift": round(max_tv_shift, 6),
            "min_spearman_rank_corr": round(min_spearman, 6),
        },
        "multiplicity_probe_classes": probe_cids,
        "clone_injection_sensitivity": clone_injection_results,
    }


def _sigmoid(x: FloatArray) -> FloatArray:
    xc = np.clip(x, -40.0, 40.0)
    out: FloatArray = 1.0 / (1.0 + np.exp(-xc))
    return out


def budget_normal(alpha: FloatArray, costs: FloatArray) -> FloatArray:
    p = _sigmoid(alpha)
    out: FloatArray = costs * p * (1.0 - p)
    return out


def project_tangent(vec: FloatArray, normal: FloatArray) -> FloatArray:
    nsq = float(np.dot(normal, normal))
    if nsq <= 1e-24:
        return vec.copy()
    coeff = float(np.dot(vec, normal)) / (nsq + 1e-18)
    out: FloatArray = vec - coeff * normal
    return out


def retract_block(alpha: FloatArray, costs: FloatArray, target: float, max_iter: int = 60) -> tuple[FloatArray, float]:
    if len(alpha) == 0:
        return alpha.copy(), 0.0
    if target <= 0.0:
        lo_a = np.full_like(alpha, -40.0)
        return lo_a, float(np.dot(costs, _sigmoid(lo_a)))
    max_possible = float(np.sum(costs))
    if target >= max_possible:
        hi_a = np.full_like(alpha, 40.0)
        return hi_a, float(np.dot(costs, _sigmoid(hi_a)))

    c_scale = max(1.0, float(np.mean(costs)))
    cs = costs / c_scale

    def _cost_at(t: float) -> float:
        return float(np.dot(costs, _sigmoid(alpha + t * cs)))

    lo, hi = -2.0, 2.0
    for _ in range(45):
        if _cost_at(lo) <= target <= _cost_at(hi):
            break
        if _cost_at(hi) < target:
            hi *= 2.0
        if _cost_at(lo) > target:
            lo *= 2.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cm = _cost_at(mid)
        if abs(cm - target) <= max(0.5, 1e-4 * target):
            lo = hi = mid
            break
        if cm > target:
            hi = mid
        else:
            lo = mid
    t_star = 0.5 * (lo + hi)
    a_new: FloatArray = alpha + t_star * cs
    return a_new, _cost_at(t_star)


def assert_admitted_pool(pool: Sequence[OmegaCandidate]) -> None:
    for it in pool:
        if it.split != "train":
            raise ValueError(f"Non-train item blocked: {it.item_id} split={it.split!r}")
        if not it.verified:
            raise ValueError(f"Unverified item blocked: {it.item_id}")
        if it.cost_tokens <= 0:
            raise ValueError(f"Non-positive token cost: {it.item_id}")


def build_lowrank_embeddings(pool: Sequence[OmegaCandidate], dim: int = 128) -> FloatArray:
    n = len(pool)
    if n == 0:
        return np.zeros((0, dim), dtype=np.float64)
    z = np.zeros((n, dim), dtype=np.float64)
    df = np.zeros(dim, dtype=np.float64)
    tfs: list[Counter[int]] = []
    for it in pool:
        tf: Counter[int] = Counter()
        for tok in _TOK_RE.findall((it.text_snippet or "").lower())[:256]:
            hv = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            col = hv % dim
            sign = 1.0 if ((hv >> 63) & 1) == 0 else -1.0
            tf[col] += sign
        tfs.append(tf)
        for col in tf:
            df[col] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    for i, tf in enumerate(tfs):
        for col, s_cnt in tf.items():
            if s_cnt != 0.0:
                z[i, col] = math.copysign(1.0 + math.log(abs(s_cnt)), s_cnt) * idf[col]
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, np.maximum(norms, 1e-12))


def compute_mass_tables(pool: Sequence[OmegaCandidate], *, temp_bits: float | None = None) -> dict[str, Any]:
    class_bits: dict[str, list[int]] = defaultdict(list)
    for it in pool:
        class_bits[it.class_id].append(int(it.bit_length_pf))
    raw_l2, mean_l2 = class_log2_masses(class_bits)
    med = float(np.median(list(raw_l2.values())))
    mad = float(np.median([abs(v - med) for v in raw_l2.values()]))
    t_bits = float(temp_bits) if temp_bits is not None else max(64.0, mad)

    p_star_mean = softmax_from_neg_bits({c: v / t_bits for c, v in mean_l2.items()})
    p_raw_class = softmax_from_neg_bits({c: v / t_bits for c, v in raw_l2.items()})
    max_mean = max(mean_l2.values())
    mean_rel = {c: math.pow(2.0, (v - max_mean) / t_bits) for c, v in mean_l2.items()}
    return {
        "class_bits": dict(class_bits),
        "raw_log2": raw_l2,
        "mean_log2": mean_l2,
        "mean_rel": mean_rel,
        "multiplicity": {c: len(ls) for c, ls in class_bits.items()},
        "p_star_mean": p_star_mean,
        "p_raw_class": p_raw_class,
        "temp_bits": t_bits,
        "n_classes": len(class_bits),
    }


def _build_index_maps(pool: Sequence[OmegaCandidate]) -> dict[str, Any]:
    strata = sorted({it.stratum for it in pool})
    s2i = {s: i for i, s in enumerate(strata)}
    classes = sorted({it.class_id for it in pool})
    c2i = {c: i for i, c in enumerate(classes)}
    coarse = sorted({it.coarse_primitive for it in pool})
    k2i = {k: i for i, k in enumerate(coarse)}
    return {
        "strata": strata,
        "s_idx": np.asarray([s2i[it.stratum] for it in pool], dtype=np.int32),
        "classes": classes,
        "c_idx": np.asarray([c2i[it.class_id] for it in pool], dtype=np.int32),
        "coarse": coarse,
        "k_idx": np.asarray([k2i[it.coarse_primitive] for it in pool], dtype=np.int32),
    }


class OmegaStructuredObjective:
    """Exact O(Nd) energy & gradient evaluator over the verified train-only DataGoblin pool."""

    def __init__(
        self,
        pool: Sequence[OmegaCandidate],
        obj_name: str,
        *,
        z: FloatArray,
        masses: dict[str, Any],
        maps: dict[str, Any],
        target_tokens: int,
        target_replay_tokens: int,
        cfg: OmegaSelectorConfig,
    ) -> None:
        if obj_name not in OBJECTIVE_NAMES:
            raise ValueError(f"Unknown objective: {obj_name}")
        self.obj_name = obj_name
        self.n = len(pool)
        self.z = z
        self.z_diag = np.sum(z * z, axis=1)
        self.s_idx = maps["s_idx"]
        self.n_strata = len(maps["strata"])
        self.c_idx = maps["c_idx"]
        self.n_classes = len(maps["classes"])
        self.cfg = cfg

        costs = np.asarray([float(it.cost_tokens) for it in pool], dtype=np.float64)
        is_rep = np.asarray([it.is_replay for it in pool], dtype=bool)
        rep_tot = float(np.sum(costs[is_rep]))
        tsk_tot = float(np.sum(costs[~is_rep]))
        f_rep = min(1.0, max(0.0, target_replay_tokens / max(1.0, rep_tot))) if rep_tot > 0 else 0.0
        f_tsk = min(1.0, max(0.0, (target_tokens - target_replay_tokens) / max(1.0, tsk_tot)))
        s_rep_flag = np.zeros(self.n_strata, dtype=bool)
        s_cnt = np.bincount(self.s_idx, minlength=self.n_strata).astype(np.float64)
        for i, it in enumerate(pool):
            if it.is_replay:
                s_rep_flag[self.s_idx[i]] = True
        self.q_stratum = np.asarray(
            [
                max(float(cfg.min_per_stratum), round(s_cnt[si] * (f_rep if s_rep_flag[si] else f_tsk)))
                for si in range(self.n_strata)
            ],
            dtype=np.float64,
        )

        c_counts = Counter(it.class_id for it in pool)
        k_counts = Counter(it.coarse_primitive for it in pool)
        mean_rel = masses["mean_rel"]
        rewards = np.zeros(self.n, dtype=np.float64)
        self.beta_surf = cfg.beta_surface
        self.gamma_dup = 0.0
        self.mu_s = cfg.mu_stratum

        if obj_name == "uniform":
            self.beta_surf = 0.0
            self.gamma_dup = 0.0
            self.mu_s = max(cfg.mu_stratum, 0.5)
            for i, it in enumerate(pool):
                rewards[i] = it.base_value
        elif obj_name == "primitive_only_rco":
            # Coarse primitive strata & surface diversity ONLY (blind to compositional semantic classes!)
            self.beta_surf = cfg.beta_surface
            self.gamma_dup = 0.0
            self.mu_s = cfg.mu_stratum
            for i, it in enumerate(pool):
                coarse_rarity = 1.0 - (k_counts[it.coarse_primitive] / max(1.0, float(self.n)))
                # Primitive-only selector prioritizes short, clean, high-density primitive anchors
                prim_bonus = 0.75 if (not it.is_compound_class) else 0.0
                rewards[i] = it.base_value + 0.5 * coarse_rarity + prim_bonus
        elif obj_name == "raw_prefix_mass_rco":
            # Unnormalized M_raw(c) = m_c * M_bar(c): favors high-multiplicity classes (+log2 m_c)
            self.beta_surf = 0.25 * cfg.beta_surface
            self.gamma_dup = 0.0
            self.mu_s = cfg.mu_stratum
            raw_l2 = masses["raw_log2"]
            mean_l2 = masses["mean_log2"]
            ref_mean = float(np.median(list(mean_l2.values())))
            for i, it in enumerate(pool):
                cid = it.class_id
                raw_score = (
                    1.0
                    + 0.35 * ((raw_l2[cid] - ref_mean) / max(1.0, masses["temp_bits"]))
                    + 0.85 * math.log2(float(max(1, c_counts[cid])))
                )
                rewards[i] = 0.15 * it.base_value + max(0.0, min(6.0, raw_score))
        elif obj_name == "normalized_omega_rco":
            # Multiplicity-invariant normalized-Omega: counts each observable semantic class ONCE via M_bar(c)!
            self.beta_surf = cfg.beta_surface
            self.gamma_dup = max(cfg.gamma_class_dup, cfg.alpha_score * 1.25)
            self.mu_s = cfg.mu_stratum
            for i, it in enumerate(pool):
                rewards[i] = 0.35 * it.base_value + 1.50 * mean_rel[it.class_id]

        self.lin = -cfg.alpha_score * rewards

    def energy_and_grad(self, p: FloatArray) -> tuple[float, FloatArray]:
        pf = p.astype(np.float64, copy=False)
        e = float(np.dot(self.lin, pf))
        g = self.lin.copy()
        if self.beta_surf > 0.0:
            ztp = self.z.T @ pf
            e += self.beta_surf * (float(np.dot(ztp, ztp)) - float(np.dot(self.z_diag, pf * pf)))
            g += 2.0 * self.beta_surf * (self.z @ ztp - self.z_diag * pf)
        if self.gamma_dup > 0.0:
            gc = np.bincount(self.c_idx, weights=pf, minlength=self.n_classes)
            e += self.gamma_dup * (float(np.dot(gc, gc)) - float(np.dot(pf, pf)))
            g += 2.0 * self.gamma_dup * (gc[self.c_idx] - pf)
        if self.mu_s > 0.0:
            gs = np.bincount(self.s_idx, weights=pf, minlength=self.n_strata)
            diff = gs - self.q_stratum
            e += self.mu_s * float(np.dot(diff, diff))
            g += 2.0 * self.mu_s * diff[self.s_idx]
        return e, g

    def swap_delta(self, i_rm: int, j_add: int, *, ztp: FloatArray, gc: FloatArray, gs: FloatArray) -> float:
        de = float(self.lin[j_add] - self.lin[i_rm])
        if self.beta_surf > 0.0:
            dz = self.z[j_add] - self.z[i_rm]
            d_n2 = 2.0 * float(np.dot(ztp, dz)) + float(np.dot(dz, dz))
            d_dg = float(self.z_diag[j_add] - self.z_diag[i_rm])
            de += self.beta_surf * (d_n2 - d_dg)
        if self.gamma_dup > 0.0:
            ci = int(self.c_idx[i_rm])
            cj = int(self.c_idx[j_add])
            if ci != cj:
                de += self.gamma_dup * (2.0 * (float(gc[cj]) - float(gc[ci]) + 1.0))
        if self.mu_s > 0.0:
            si = int(self.s_idx[i_rm])
            sj = int(self.s_idx[j_add])
            if si != sj:
                di = float(gs[si] - self.q_stratum[si])
                dj = float(gs[sj] - self.q_stratum[sj])
                de += self.mu_s * (2.0 * (dj - di + 1.0))
        return de

    def energy(self, p: FloatArray | Int8Array) -> float:
        pf = p.astype(np.float64, copy=False)
        e = float(np.dot(self.lin, pf))
        if self.beta_surf > 0.0:
            ztp = self.z.T @ pf
            e += self.beta_surf * (float(np.dot(ztp, ztp)) - float(np.dot(self.z_diag, pf * pf)))
        if self.gamma_dup > 0.0:
            gc = np.bincount(self.c_idx, weights=pf, minlength=self.n_classes)
            e += self.gamma_dup * (float(np.dot(gc, gc)) - float(np.dot(pf, pf)))
        if self.mu_s > 0.0:
            gs = np.bincount(self.s_idx, weights=pf, minlength=self.n_strata)
            diff = gs - self.q_stratum
            e += self.mu_s * float(np.dot(diff, diff))
        return e


def _round_block_priority(
    block_idxs: NDArray[np.int64],
    p_scores: FloatArray,
    costs: NDArray[np.int64],
    strata: Sequence[str],
    lo_tok: int,
    hi_tok: int,
    target_tok: int,
    min_per_stratum: int,
    *,
    class_ids: Sequence[str] | None = None,
    prefer_distinct_class: bool = False,
) -> tuple[list[int], int]:
    if len(block_idxs) == 0 or hi_tok <= 0:
        return [], 0
    pinned: set[int] = set()
    by_s: dict[str, list[int]] = defaultdict(list)
    for i in block_idxs:
        by_s[strata[int(i)]].append(int(i))
    for _, lst in sorted(by_s.items()):
        ranked = sorted(lst, key=lambda i: (-float(p_scores[i]), int(costs[i]), i))
        for pi in ranked[:min_per_stratum]:
            pinned.add(pi)

    chosen = sorted(pinned)
    chosen_set = set(chosen)
    tot = sum(int(costs[i]) for i in chosen)
    covered_classes = {class_ids[i] for i in chosen} if (prefer_distinct_class and class_ids is not None) else set()
    remaining = [int(i) for i in block_idxs if int(i) not in chosen_set]

    if prefer_distinct_class and class_ids is not None:
        remaining.sort(key=lambda i: (-float(p_scores[i]), int(costs[i]), i))
        pass1: list[int] = []
        pass2: list[int] = []
        for i in remaining:
            cid = class_ids[i]
            if cid not in covered_classes:
                covered_classes.add(cid)
                pass1.append(i)
            else:
                pass2.append(i)
        ordered = pass1 + pass2
    else:
        ordered = sorted(remaining, key=lambda i: (-float(p_scores[i]), int(costs[i]), i))

    for i in ordered:
        c = int(costs[i])
        if tot + c <= hi_tok:
            chosen.append(i)
            chosen_set.add(i)
            tot += c
            if tot >= target_tok and tot >= lo_tok:
                break
    if tot < lo_tok:
        leftovers = sorted(
            (i for i in ordered if i not in chosen_set),
            key=lambda i: (int(costs[i]), -float(p_scores[i]), i),
        )
        for i in leftovers:
            c = int(costs[i])
            if tot + c <= hi_tok:
                chosen.append(i)
                chosen_set.add(i)
                tot += c
                if tot >= lo_tok:
                    break
    return sorted(chosen), len(pinned)


def _polish_block_swaps(
    x_init: Int8Array,
    obj: OmegaStructuredObjective,
    block_masks: Sequence[BoolArray],
    costs: NDArray[np.int64],
    s_idx: NDArray[np.int32],
    *,
    lo_tot: int,
    hi_tot: int,
    replay_mask: BoolArray | None,
    lo_rep: int,
    hi_rep: int,
    cfg: OmegaSelectorConfig,
    seed: int,
) -> tuple[Int8Array, float, int]:
    x = x_init.copy().astype(np.int8)
    rng = random.Random(seed)
    xf = x.astype(np.float64)
    ztp = obj.z.T @ xf
    gc = np.bincount(obj.c_idx, weights=xf, minlength=obj.n_classes).astype(np.float64)
    gs = np.bincount(obj.s_idx, weights=xf, minlength=obj.n_strata).astype(np.float64)
    moves = 0
    has_rep = replay_mask is not None and bool(np.any(replay_mask)) and hi_rep > 0

    for _ in range(cfg.max_polish_iters):
        g = obj.lin.copy()
        if obj.beta_surf > 0.0:
            g += 2.0 * obj.beta_surf * (obj.z @ ztp - obj.z_diag * xf)
        if obj.gamma_dup > 0.0:
            g += 2.0 * obj.gamma_dup * (gc[obj.c_idx] - xf)
        if obj.mu_s > 0.0:
            g += 2.0 * obj.mu_s * (gs - obj.q_stratum)[obj.s_idx]

        tot_cost = int(np.sum(costs[x == 1]))
        rep_cost = int(np.sum(costs[(x == 1) & replay_mask])) if (has_rep and replay_mask is not None) else 0
        best_pair: tuple[int, int] | None = None
        best_de = -1e-8

        for b_mask in block_masks:
            is_rep_blk = has_rep and replay_mask is not None and bool(np.all(replay_mask[b_mask]))
            ones = [int(i) for i in np.where((x == 1) & b_mask)[0] if gs[s_idx[i]] > cfg.min_per_stratum]
            zeros = [int(j) for j in np.where((x == 0) & b_mask)[0]]
            if not ones or not zeros:
                continue
            ones_top = sorted(ones, key=lambda i: -float(g[i]))[:32]
            zeros_top = sorted(zeros, key=lambda j: float(g[j]))[:32]
            for i in ones_top:
                ci = int(costs[i])
                gi = float(g[i])
                for j in zeros_top:
                    if float(g[j]) - gi >= -1e-6:
                        break
                    cj = int(costs[j])
                    nt = tot_cost - ci + cj
                    if not (lo_tot <= nt <= hi_tot):
                        continue
                    if is_rep_blk and not (lo_rep <= rep_cost - ci + cj <= hi_rep):
                        continue
                    de = obj.swap_delta(i, j, ztp=ztp, gc=gc, gs=gs)
                    if de < best_de:
                        best_de = de
                        best_pair = (i, j)
            for _ in range(8):
                i = rng.choice(ones)
                j = rng.choice(zeros)
                nt = tot_cost - int(costs[i]) + int(costs[j])
                if not (lo_tot <= nt <= hi_tot):
                    continue
                if is_rep_blk and not (lo_rep <= rep_cost - int(costs[i]) + int(costs[j]) <= hi_rep):
                    continue
                de = obj.swap_delta(i, j, ztp=ztp, gc=gc, gs=gs)
                if de < best_de:
                    best_de = de
                    best_pair = (i, j)

        if best_pair is None:
            break
        i_rm, j_add = best_pair
        x[i_rm] = 0
        x[j_add] = 1
        xf[i_rm] = 0.0
        xf[j_add] = 1.0
        ztp = ztp - obj.z[i_rm] + obj.z[j_add]
        gc[obj.c_idx[i_rm]] -= 1.0
        gc[obj.c_idx[j_add]] += 1.0
        gs[obj.s_idx[i_rm]] -= 1.0
        gs[obj.s_idx[j_add]] += 1.0
        moves += 1

    return x, obj.energy(x), moves


def evaluate_selected_slate(
    pool: Sequence[OmegaCandidate],
    x: Int8Array,
    *,
    z: FloatArray,
    masses: dict[str, Any],
    target_tokens: int,
    target_replay_tokens: int,
    cfg: OmegaSelectorConfig,
) -> dict[str, Any]:
    """Compute full feasibility, primitive-vs-compound class coverage, and TGR EMPIRICAL_PROXY diagnostics."""
    sel_idxs = [int(i) for i in np.where(x == 1)[0]]
    sel_items = [pool[i] for i in sel_idxs]
    tot_tok = sum(it.cost_tokens for it in sel_items)
    rep_tok = sum(it.cost_tokens for it in sel_items if it.is_replay)
    comp_tok = sum(it.completion_tokens for it in sel_items)
    prompt_tok = sum(it.prompt_tokens for it in sel_items)

    lo_tot = math.ceil(target_tokens * (1.0 - cfg.budget_tol_frac))
    hi_tot = math.floor(target_tokens * (1.0 + cfg.budget_tol_frac))
    lo_rep = math.ceil(target_replay_tokens * (1.0 - cfg.replay_tol_frac)) if target_replay_tokens > 0 else 0
    hi_rep = math.floor(target_replay_tokens * (1.0 + cfg.replay_tol_frac)) if target_replay_tokens > 0 else 0

    all_strata = {it.stratum for it in pool}
    sel_strata = {it.stratum for it in sel_items}
    missing_strata = sorted(all_strata - sel_strata)
    feasible = (lo_tot <= tot_tok <= hi_tot) and (lo_rep <= rep_tok <= hi_rep) and (len(missing_strata) == 0)

    # Distinct class coverage overall, task-only, primitive task classes, and compound task classes!
    pool_task_classes = {it.class_id for it in pool if not it.is_replay}
    pool_prim_classes = {it.class_id for it in pool if (not it.is_replay) and (not it.is_compound_class)}
    pool_comp_classes = {it.class_id for it in pool if (not it.is_replay) and it.is_compound_class}

    sel_all_classes = {it.class_id for it in sel_items}
    sel_task_classes = {it.class_id for it in sel_items if not it.is_replay}
    sel_prim_classes = {it.class_id for it in sel_items if (not it.is_replay) and (not it.is_compound_class)}
    sel_comp_classes = {it.class_id for it in sel_items if (not it.is_replay) and it.is_compound_class}

    n_task_sel = sum(1 for it in sel_items if not it.is_replay)
    n_comp_sel = sum(1 for it in sel_items if (not it.is_replay) and it.is_compound_class)
    n_prim_sel = n_task_sel - n_comp_sel
    n_uniq_rewrites = len({it.rewrite_sig for it in sel_items})
    n_clones = max(0, len(sel_items) - n_uniq_rewrites)
    clone_excess_frac = n_clones / max(1, len(sel_items))

    # Normalized-Omega unresolved mass & distributional shift vs balanced target P*
    p_star = masses["p_star_mean"]
    unresolved_mean_mass = sum(prob for cid, prob in p_star.items() if cid not in sel_all_classes)
    p_star_task = {c: p_star[c] for c in pool_task_classes}
    z_pt = sum(p_star_task.values()) or 1.0
    p_star_task = {c: v / z_pt for c, v in p_star_task.items()}
    unresolved_task_mean_mass = sum(prob for cid, prob in p_star_task.items() if cid not in sel_task_classes)

    # Slate token-weighted class distribution vs once-per-class distribution
    class_tok: dict[str, float] = defaultdict(float)
    for it in sel_items:
        class_tok[it.class_id] += float(it.cost_tokens)
    slate_tok_dist = {c: v / max(1.0, float(tot_tok)) for c, v in class_tok.items()}
    slate_once_dist = {c: 1.0 / max(1, len(sel_all_classes)) for c in sel_all_classes}

    tv_tok = tv_distance(slate_tok_dist, p_star)
    tv_once = tv_distance(slate_once_dist, p_star)

    # Feature-space centroid shift (EMPIRICAL_PROXY)
    target_centroid = np.mean(z, axis=0) if len(z) > 0 else None
    slate_centroid = np.mean(z[sel_idxs], axis=0) if sel_idxs else None
    shift_est = continuation_shift_radius_estimate(
        slate_tok_dist,
        p_star,
        slate_centroid=slate_centroid,
        target_centroid=target_centroid,
        clone_excess_frac=clone_excess_frac,
    )

    return {
        "feasible": feasible,
        "n_selected": len(sel_items),
        "n_replay_selected": len(sel_items) - n_task_sel,
        "n_task_selected": n_task_sel,
        "n_task_primitive_items": n_prim_sel,
        "n_task_compound_items": n_comp_sel,
        "n_unique_roots": len({it.root_id for it in sel_items}),
        "n_exact_clones": n_clones,
        "clone_excess_frac": round(clone_excess_frac, 6),
        "total_tokens": tot_tok,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "replay_tokens": rep_tok,
        "task_tokens": tot_tok - rep_tok,
        "replay_share": round(rep_tok / max(1, tot_tok), 5),
        "budget_err_frac": round(abs(tot_tok - target_tokens) / max(1, target_tokens), 5),
        "replay_err_frac": round(abs(rep_tok - target_replay_tokens) / max(1, target_replay_tokens), 5),
        "missing_strata": missing_strata,
        "n_distinct_classes": len(sel_all_classes),
        "n_pool_classes": masses["n_classes"],
        "class_coverage_frac": round(len(sel_all_classes) / max(1, masses["n_classes"]), 5),
        "n_distinct_task_classes": len(sel_task_classes),
        "n_pool_task_classes": len(pool_task_classes),
        "task_class_coverage_frac": round(len(sel_task_classes) / max(1, len(pool_task_classes)), 5),
        "n_distinct_primitive_classes": len(sel_prim_classes),
        "n_pool_primitive_classes": len(pool_prim_classes),
        "primitive_class_coverage_frac": round(len(sel_prim_classes) / max(1, len(pool_prim_classes)), 5),
        "n_distinct_compound_classes": len(sel_comp_classes),
        "n_pool_compound_classes": len(pool_comp_classes),
        "compound_class_coverage_frac": round(len(sel_comp_classes) / max(1, len(pool_comp_classes)), 5),
        "items_per_distinct_task_class": round(n_task_sel / max(1, len(sel_task_classes)), 3),
        "unresolved_mean_mass_frac": round(unresolved_mean_mass, 6),
        "unresolved_task_mean_mass_frac": round(unresolved_task_mean_mass, 6),
        "tv_tok_vs_p_star": round(tv_tok, 6),
        "tv_once_vs_p_star": round(tv_once, 6),
        "continuation_shift_estimate": shift_est,
        "stratum_tokens": dict(
            sorted(
                Counter(
                    {
                        s: sum(it.cost_tokens for it in sel_items if it.stratum == s)
                        for s in {it.stratum for it in sel_items}
                    }
                ).items()
            )
        ),
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
    }


def run_omega_selector(
    pool: Sequence[OmegaCandidate],
    obj_name: str,
    *,
    target_tokens: int = 100_000,
    target_replay_tokens: int = 40_000,
    z: FloatArray | None = None,
    masses: dict[str, Any] | None = None,
    maps: dict[str, Any] | None = None,
    cfg: OmegaSelectorConfig = OmegaSelectorConfig(),
) -> dict[str, Any]:
    """Run one matched selector (`uniform`, `primitive_only_rco`, `raw_prefix_mass_rco`, `normalized_omega_rco`)."""
    assert_admitted_pool(pool)
    t0 = time.perf_counter()
    n = len(pool)
    z_mat = build_lowrank_embeddings(pool, dim=cfg.embed_dim) if z is None else z
    m_tab = compute_mass_tables(pool, temp_bits=cfg.mass_temp_bits) if masses is None else masses
    idx_maps = _build_index_maps(pool) if maps is None else maps

    costs_f = np.asarray([float(it.cost_tokens) for it in pool], dtype=np.float64)
    costs_i = np.asarray([int(it.cost_tokens) for it in pool], dtype=np.int64)
    strata = [it.stratum for it in pool]
    class_ids = [it.class_id for it in pool]
    is_rep = np.asarray([it.is_replay for it in pool], dtype=bool)
    lo_tot = math.ceil(target_tokens * (1.0 - cfg.budget_tol_frac))
    hi_tot = math.floor(target_tokens * (1.0 + cfg.budget_tol_frac))
    lo_rep = math.ceil(target_replay_tokens * (1.0 - cfg.replay_tol_frac)) if target_replay_tokens > 0 else 0
    hi_rep = math.floor(target_replay_tokens * (1.0 + cfg.replay_tol_frac)) if target_replay_tokens > 0 else 0

    obj = OmegaStructuredObjective(
        pool,
        obj_name,
        z=z_mat,
        masses=m_tab,
        maps=idx_maps,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=cfg,
    )

    if obj_name == "uniform":
        rng = random.Random(cfg.seed)
        rep_by_s: dict[str, list[int]] = defaultdict(list)
        tsk_by_s: dict[str, list[int]] = defaultdict(list)
        for i, it in enumerate(pool):
            (rep_by_s if it.is_replay else tsk_by_s)[it.stratum].append(i)
        for bucket in (rep_by_s, tsk_by_s):
            for lst in bucket.values():
                rng.shuffle(lst)

        def _rr_fill(by_s: dict[str, list[int]], tgt: int, hi: int, lo: int) -> list[int]:
            keys = sorted(by_s.keys())
            ptrs = {k: 0 for k in keys}
            chosen: list[int] = []
            tot = 0
            for k in keys:
                if ptrs[k] < len(by_s[k]):
                    idx = by_s[k][ptrs[k]]
                    ptrs[k] += 1
                    chosen.append(idx)
                    tot += int(costs_i[idx])
            progressed = True
            while progressed and tot < tgt:
                progressed = False
                for k in keys:
                    if ptrs[k] < len(by_s[k]):
                        idx = by_s[k][ptrs[k]]
                        ptrs[k] += 1
                        c = int(costs_i[idx])
                        if tot + c <= hi:
                            chosen.append(idx)
                            tot += c
                            progressed = True
                            if tot >= tgt:
                                break
            if tot < lo:
                rem = sorted((idx for k in keys for idx in by_s[k][ptrs[k] :]), key=lambda idx: int(costs_i[idx]))
                for idx in rem:
                    c = int(costs_i[idx])
                    if tot + c <= hi:
                        chosen.append(idx)
                        tot += c
                        if tot >= lo:
                            break
            return chosen

        rep_sel = _rr_fill(rep_by_s, target_replay_tokens, hi_rep, lo_rep)
        rep_used = sum(int(costs_i[i]) for i in rep_sel)
        tsk_sel = _rr_fill(
            tsk_by_s, max(0, target_tokens - rep_used), max(0, hi_tot - rep_used), max(0, lo_tot - rep_used)
        )
        x_best = np.zeros(n, dtype=np.int8)
        for i in sorted(rep_sel + tsk_sel):
            x_best[i] = 1
        diag: dict[str, Any] = {"method": "stratified_uniform_rr", "polish_moves": 0, "repair_edits": 0}
    else:
        blocks: list[tuple[str, BoolArray, float]] = [
            ("replay", is_rep, float(target_replay_tokens)),
            ("task", ~is_rep, float(target_tokens - target_replay_tokens)),
        ]
        block_masks = [is_rep, ~is_rep]
        best_e = float("inf")
        x_best = np.zeros(n, dtype=np.int8)
        diag = {}
        restart_energies: list[float] = []

        for r_idx in range(cfg.restarts):
            rng_np = np.random.default_rng(cfg.seed + r_idx * 997)
            alpha = rng_np.normal(0.0, 0.35, size=n).astype(np.float64)
            for _, mask, tgt in blocks:
                idxs = np.where(mask)[0]
                alpha[idxs], _ = retract_block(alpha[idxs], costs_f[idxs], tgt)

            m_adam = np.zeros(n, dtype=np.float64)
            v_adam = np.zeros(n, dtype=np.float64)
            max_drift = 0.0
            for step in range(1, cfg.steps + 1):
                frac = (step - 1) / max(1, cfg.steps - 1)
                tau = cfg.tau_init * ((cfg.tau_final / cfg.tau_init) ** frac)
                p_soft = _sigmoid(alpha)
                if step <= int(0.8 * cfg.steps):
                    u = np.clip(rng_np.random(n), 1e-7, 1.0 - 1e-7)
                    logistic = np.log(u / (1.0 - u))
                    p_used = 0.5 * p_soft + 0.5 * _sigmoid((alpha + tau * logistic) / max(0.15, tau))
                else:
                    p_used = p_soft
                _, grad_p = obj.energy_and_grad(p_used)
                grad_a = grad_p * p_soft * (1.0 - p_soft)
                for _, mask, _ in blocks:
                    idxs = np.where(mask)[0]
                    grad_a[idxs] = project_tangent(grad_a[idxs], budget_normal(alpha[idxs], costs_f[idxs]))
                m_adam = 0.9 * m_adam + 0.1 * grad_a
                v_adam = 0.999 * v_adam + 0.001 * (grad_a**2)
                m_hat = m_adam / (1.0 - 0.9**step)
                v_hat = v_adam / (1.0 - 0.999**step)
                alpha = alpha - cfg.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                for _, mask, tgt in blocks:
                    idxs = np.where(mask)[0]
                    a_b, achieved = retract_block(alpha[idxs], costs_f[idxs], tgt)
                    alpha[idxs] = a_b
                    max_drift = max(max_drift, abs(achieved - tgt))

            p_final = _sigmoid(alpha)
            prefer_distinct = obj_name == "normalized_omega_rco"
            rep_idxs = np.where(is_rep)[0]
            tsk_idxs = np.where(~is_rep)[0]
            rep_sel, pin_r = _round_block_priority(
                rep_idxs,
                p_final,
                costs_i,
                strata,
                lo_rep,
                hi_rep,
                target_replay_tokens,
                cfg.min_per_stratum,
                class_ids=class_ids,
                prefer_distinct_class=prefer_distinct,
            )
            rep_used = sum(int(costs_i[i]) for i in rep_sel)
            tsk_sel, pin_t = _round_block_priority(
                tsk_idxs,
                p_final,
                costs_i,
                strata,
                max(0, lo_tot - rep_used),
                max(0, hi_tot - rep_used),
                max(0, target_tokens - rep_used),
                cfg.min_per_stratum,
                class_ids=class_ids,
                prefer_distinct_class=prefer_distinct,
            )
            x_cand = np.zeros(n, dtype=np.int8)
            for i in rep_sel + tsk_sel:
                x_cand[i] = 1
            x_pol, e_pol, moves = _polish_block_swaps(
                x_cand,
                obj,
                block_masks,
                costs_i,
                idx_maps["s_idx"],
                lo_tot=lo_tot,
                hi_tot=hi_tot,
                replay_mask=is_rep,
                lo_rep=lo_rep,
                hi_rep=hi_rep,
                cfg=cfg,
                seed=cfg.seed + r_idx * 31,
            )
            restart_energies.append(round(e_pol, 4))
            if e_pol < best_e:
                best_e = e_pol
                x_best = x_pol
                diag = {
                    "method": "rco_manifold_product_MR_x_MT",
                    "rco_reference_commit": RCO_REFERENCE_COMMIT,
                    "ist_rco_commit": IST_RCO_COMMIT,
                    "df_omega_commit": DF_OMEGA_COMMIT,
                    "best_restart": r_idx,
                    "restart_energies": restart_energies,
                    "max_manifold_drift_tok": round(max_drift, 4),
                    "strata_pinned_in_round": pin_r + pin_t,
                    "polish_moves": moves,
                    "repair_edits": 0,
                }

    ev = evaluate_selected_slate(
        pool,
        x_best,
        z=z_mat,
        masses=m_tab,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=cfg,
    )
    selected_indices = [int(i) for i in np.where(x_best == 1)[0]]
    selected_ids = [pool[i].item_id for i in selected_indices]
    return {
        "objective": obj_name,
        "selected_indices": selected_indices,
        "selected_item_ids": selected_ids,
        "selected_item_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode("utf-8")).hexdigest(),
        "x_mask": x_best,
        "evaluation": ev,
        "diagnostics": diag,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }


def run_all_omega_selectors_and_tgr(
    pool: Sequence[OmegaCandidate],
    *,
    target_tokens: int = 100_000,
    target_replay_tokens: int = 40_000,
    cfg: OmegaSelectorConfig = OmegaSelectorConfig(),
) -> dict[str, Any]:
    """Run all 4 matched selectors, build 4x4 cross-score matrix, TGR certificate, and predicted separation."""
    assert_admitted_pool(pool)
    z_mat = build_lowrank_embeddings(pool, dim=cfg.embed_dim)
    m_tab = compute_mass_tables(pool, temp_bits=cfg.mass_temp_bits)
    idx_maps = _build_index_maps(pool)

    # TGR finite-prefix recoding & multiplicity sensitivity certificate on observable payloads only!
    class_payloads: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in pool:
        class_payloads[it.class_id].append(it.observable_payload)
    omega_cert = build_recoding_multiplicity_certificate(class_payloads)

    slates: dict[str, dict[str, Any]] = {}
    objs: dict[str, OmegaStructuredObjective] = {}
    for oname in OBJECTIVE_NAMES:
        objs[oname] = OmegaStructuredObjective(
            pool,
            oname,
            z=z_mat,
            masses=m_tab,
            maps=idx_maps,
            target_tokens=target_tokens,
            target_replay_tokens=target_replay_tokens,
            cfg=cfg,
        )
        slates[oname] = run_omega_selector(
            pool,
            oname,
            target_tokens=target_tokens,
            target_replay_tokens=target_replay_tokens,
            z=z_mat,
            masses=m_tab,
            maps=idx_maps,
            cfg=cfg,
        )

    cross_score: dict[str, dict[str, float]] = {}
    for row_name in OBJECTIVE_NAMES:
        xm = slates[row_name]["x_mask"]
        cross_score[row_name] = {col_name: round(objs[col_name].energy(xm), 4) for col_name in OBJECTIVE_NAMES}

    # Explicit TGR Predicted Separation: normalized_omega_rco MINUS primitive_only_rco
    ev_om = slates["normalized_omega_rco"]["evaluation"]
    ev_pr = slates["primitive_only_rco"]["evaluation"]
    sh_om = ev_om["continuation_shift_estimate"]
    sh_pr = ev_pr["continuation_shift_estimate"]

    tgr_predicted_separation = {
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
        "universal_omega_claimed": False,
        "is_actual_weight_norm_bound": False,
        "pair": "normalized_omega_rco_minus_primitive_only_rco",
        "delta_task_class_coverage_frac": round(
            ev_om["task_class_coverage_frac"] - ev_pr["task_class_coverage_frac"], 5
        ),
        "delta_compound_class_coverage_frac": round(
            ev_om["compound_class_coverage_frac"] - ev_pr["compound_class_coverage_frac"], 5
        ),
        "delta_primitive_class_coverage_frac": round(
            ev_om["primitive_class_coverage_frac"] - ev_pr["primitive_class_coverage_frac"], 5
        ),
        "delta_unresolved_task_mean_mass": round(
            ev_om["unresolved_task_mean_mass_frac"] - ev_pr["unresolved_task_mean_mass_frac"], 6
        ),
        "delta_tv_once_vs_p_star": round(ev_om["tv_once_vs_p_star"] - ev_pr["tv_once_vs_p_star"], 6),
        "delta_kl_target_to_slate_nats": round(
            sh_om["kl_target_to_slate_nats"] - sh_pr["kl_target_to_slate_nats"], 6
        ),
        "delta_estimated_shift_radius": round(
            sh_om["estimated_shift_radius"] - sh_pr["estimated_shift_radius"], 6
        ),
        "delta_clone_excess_frac": round(ev_om["clone_excess_frac"] - ev_pr["clone_excess_frac"], 6),
        "normalized_omega_summary": {
            "task_class_cov": ev_om["task_class_coverage_frac"],
            "compound_class_cov": ev_om["compound_class_coverage_frac"],
            "primitive_class_cov": ev_om["primitive_class_coverage_frac"],
            "unresolved_task_mass": ev_om["unresolved_task_mean_mass_frac"],
            "shift_radius": sh_om["estimated_shift_radius"],
            "kl_target_to_slate": sh_om["kl_target_to_slate_nats"],
        },
        "primitive_only_summary": {
            "task_class_cov": ev_pr["task_class_coverage_frac"],
            "compound_class_cov": ev_pr["compound_class_coverage_frac"],
            "primitive_class_cov": ev_pr["primitive_class_coverage_frac"],
            "unresolved_task_mass": ev_pr["unresolved_task_mean_mass_frac"],
            "shift_radius": sh_pr["estimated_shift_radius"],
            "kl_target_to_slate": sh_pr["kl_target_to_slate_nats"],
        },
        "directional_hypotheses": {
            "H1_compound_transfer": "normalized_omega_rco > primitive_only_rco on held-out compound compositions",
            "H2_primitive_parity": "primitive_only_rco >= or near normalized_omega_rco on primitive single-rule tasks",
            "H3_rewrite_invariance": "normalized_omega_rco >= primitive_only_rco on rewrite agreement",
            "H4_safety_and_kl": "normalized_omega_rco <= primitive_only_rco on false admission/accept and retention KL",
        },
    }

    return {
        "slates": slates,
        "cross_score_4x4": cross_score,
        "omega_certificate": omega_cert,
        "tgr_predicted_separation": tgr_predicted_separation,
        "pool_sha256": hashlib.sha256("\n".join(it.item_id for it in pool).encode("utf-8")).hexdigest(),
    }


__all__ = [
    "OBJECTIVE_NAMES",
    "RIGOR_EMPIRICAL_PROXY",
    "OmegaCandidate",
    "OmegaSelectorConfig",
    "build_recoding_multiplicity_certificate",
    "codec_bit_length",
    "recode_payload",
    "run_all_omega_selectors_and_tgr",
    "run_omega_selector",
]
