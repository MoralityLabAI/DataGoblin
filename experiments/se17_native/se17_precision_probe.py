"""SE17-NATIVE Stage B: Standalone Exact Numerical Postconditions Probe.

Reproduces and certifies the Stage B precision probe receipt (note: no pre-existing
se17_precision_probe.py file was present in the base commit 33925fcd, so this clean
reference probe implements the full SE17 Stage B specification):
  - Fixed canonical key k and target v across all precision arms
  - Separates arithmetic (compute) precision from storage precision
  - Compares FP64, FP32, FP16, BF16, INT8 (tensor & per-row), and packed INT4 (per-row)
  - Verifies every decoded stored-state residual with exact dyadic arithmetic (Fraction)
  - Evaluates precision escalation & explicit rejection/abstention when the cap fails
  - Measures actual stored bytes, fallback frequency, cumulative rounding error,
    verification cost, and error propagation across H = 1024, 8192, and 65536
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.research.se13_adapters import memory_usage_mib, sha256_file  # noqa: E402
from datagoblin.research.se17_precision_memory import (  # noqa: E402
    certified_escalating_write,
    compute_update_in_precision,
    decode_state_storage,
    encode_state_storage,
    norm_corrected_retention_np,
    verify_exact_dyadic_residual_cap,
)


def run_precision_probe(seed: int = 1702) -> dict[str, Any]:
    """Run single-step fixed-(k, v) exact dyadic matrix + escalation + H=1024/8192/65536 drift."""
    rng = np.random.default_rng(seed)
    d, m = 16, 8
    alpha, gamma, tau = 1.0, 0.5, 0.5  # exact cap = 0.25

    # Fixed canonical state, non-unit key, and large-residual target shared across ALL arms
    s_init = rng.normal(size=(d, m)).astype(np.float64)
    k_canon = rng.normal(size=d).astype(np.float64)
    k_canon = (k_canon / np.linalg.norm(k_canon)) * 1.35  # non-unit canonical key!
    v_canon = rng.normal(size=m).astype(np.float64) * 50.0
    s_ref_fp64, _, _ = norm_corrected_retention_np(s_init, k_canon, v_canon, alpha=alpha, gamma=gamma, tau=tau)

    # 1) Arithmetic precision x Storage precision exact dyadic postcondition matrix
    arms = [
        ("fp64", "fp64"),
        ("fp32", "fp32"),
        ("fp32", "fp16"),
        ("fp32", "bf16"),
        ("fp32", "int8_tensor"),
        ("fp32", "int8_row"),
        ("fp32", "int4_row"),
        ("fp16", "fp16"),
        ("bf16", "bf16"),
        ("fp64", "int8_row"),
        ("fp64", "int4_row"),
    ]
    arm_rows: list[dict[str, Any]] = []
    for c_prec, s_fmt in arms:
        cand = compute_update_in_precision(
            s_init, k_canon, v_canon, compute_prec=c_prec, alpha=alpha, gamma=gamma, tau=tau
        )
        blob = encode_state_storage(cand, s_fmt)
        dec = decode_state_storage(blob)
        chk = verify_exact_dyadic_residual_cap(dec, k_canon, v_canon, gamma=gamma, tau=tau)
        arm_rows.append(
            {
                "compute_precision": c_prec,
                "storage_format": s_fmt,
                "stored_bytes": blob.stored_bytes,
                "exact_dyadic_passed": chk["exact_dyadic_passed"],
                "r_post_norm_exact_dyadic": chk["r_post_norm_from_exact_dyadic"],
                "exact_excess_over_0_25": chk["exact_excess"],
                "state_fro_error_vs_fp64": round(float(np.linalg.norm(dec - s_ref_fp64)), 8),
                "verify_wall_s": chk["verify_wall_s"],
            }
        )

    # 2) Escalation & Rejection evaluation over 64 mixed-magnitude writes
    esc_counts: dict[str, int] = {}
    fallbacks_total = 0
    verify_time_total = 0.0
    accepted_count = 0
    tight_budget_abstentions = 0
    s_cur = s_init.copy()
    for step in range(64):
        ks = rng.normal(size=d)
        ks = (ks / np.linalg.norm(ks)) * float(rng.uniform(0.5, 2.0))
        scale_v = 1.0 if (step % 4 == 0) else (10.0 if step % 4 == 1 else (50.0 if step % 4 == 2 else 200.0))
        vs = rng.normal(size=m) * scale_v
        out = certified_escalating_write(s_cur, ks, vs, alpha=0.99, gamma=gamma, tau=tau)
        fallbacks_total += out["fallbacks"]
        verify_time_total += out["verify_wall_s"]
        if out["accepted"]:
            accepted_count += 1
            fmt = out["selected_format"]
            esc_counts[fmt] = esc_counts.get(fmt, 0) + 1
            s_cur = out["decoded_state"]
        # Also test strict budget cap (160 bytes -> cannot escalate past int8_row=196B / fp16=264B!)
        out_tight = certified_escalating_write(
            s_cur, ks, vs, alpha=0.99, gamma=gamma, tau=tau, max_bytes=160
        )
        if not out_tight["accepted"]:
            tight_budget_abstentions += 1

    # 3) Multi-horizon finite-precision error propagation over H = 1024, 8192, 65536
    # Explicitly test cumulative rounding drift (do NOT infer finite-precision non-expansiveness from real theorem!)
    max_h = 65536
    horizons = (1024, 8192, 65536)
    rng_h = np.random.default_rng(seed + 100)
    k_stream = rng_h.normal(size=(max_h, d)).astype(np.float64)
    k_stream /= np.linalg.norm(k_stream, axis=1, keepdims=True)
    v_stream = rng_h.normal(size=(max_h, m)).astype(np.float64) * 2.0

    # Precompute FP64 reference trajectory and compare FP32, FP16, BF16, INT8-row stored trajectories
    s_fp64 = np.zeros((d, m), dtype=np.float64)
    s_fp32 = np.zeros((d, m), dtype=np.float32)
    s_bf16 = torch.zeros((d, m), dtype=torch.bfloat16)
    s_fp16 = torch.zeros((d, m), dtype=torch.float16)
    s_int8 = np.zeros((d, m), dtype=np.float64)

    horizon_metrics: dict[str, dict[str, Any]] = {}
    t_h0 = time.perf_counter()
    alpha_h, gamma_h, tau_h = 0.995, 0.5, 0.5
    gt_h = gamma_h * tau_h

    for t in range(max_h):
        kt = k_stream[t]
        vt = v_stream[t]
        # FP64 exact ref
        r64 = vt - alpha_h * (kt @ s_fp64)
        q64 = (gt_h / (tau_h + float(np.linalg.norm(r64)))) * r64
        s_fp64 = alpha_h * s_fp64 + np.outer(kt, r64 - q64)

        # FP32
        k32 = kt.astype(np.float32)
        v32 = vt.astype(np.float32)
        r32 = v32 - np.float32(alpha_h) * (k32 @ s_fp32)
        rn32 = np.float32(np.linalg.norm(r32))
        q32 = np.float32(gt_h / (tau_h + float(rn32))) * r32
        s_fp32 = np.float32(alpha_h) * s_fp32 + np.outer(k32 / np.float32(np.dot(k32, k32)), r32 - q32)

        # BF16 storage + FP32 compute (realistic low-bit storage arm)
        k_bf = torch.from_numpy(k32)
        v_bf = torch.from_numpy(v32)
        s_bf_f = s_bf16.float()
        r_bf = v_bf - alpha_h * (k_bf @ s_bf_f)
        q_bf = (gt_h / (tau_h + r_bf.norm())) * r_bf
        s_bf16 = (alpha_h * s_bf_f + torch.outer(k_bf / torch.dot(k_bf, k_bf), r_bf - q_bf)).to(torch.bfloat16)

        # FP16 storage + FP32 compute
        s_16_f = s_fp16.float()
        r_16 = v_bf - alpha_h * (k_bf @ s_16_f)
        q_16 = (gt_h / (tau_h + r_16.norm())) * r_16
        s_fp16 = (alpha_h * s_16_f + torch.outer(k_bf / torch.dot(k_bf, k_bf), r_16 - q_16)).to(torch.float16)

        # INT8 per-row storage + FP32 compute
        r8 = vt - alpha_h * (kt @ s_int8)
        q8 = (gt_h / (tau_h + float(np.linalg.norm(r8)))) * r8
        cand8 = alpha_h * s_int8 + np.outer(kt, r8 - q8)
        max_r = np.max(np.abs(cand8), axis=1)
        sc8 = np.where(max_r > 0.0, max_r / 127.0, 1.0).astype(np.float32)
        s_int8 = np.clip(np.round(cand8 / sc8[:, None]), -127, 127) * sc8[:, None]

        step_n = t + 1
        if step_n in horizons:
            horizon_metrics[str(step_n)] = {
                "fp64_state_norm": round(float(np.linalg.norm(s_fp64)), 6),
                "fp32_cum_err_vs_fp64": round(float(np.linalg.norm(s_fp32.astype(np.float64) - s_fp64)), 8),
                "fp16_cum_err_vs_fp64": round(float(np.linalg.norm(s_fp16.double().numpy() - s_fp64)), 8),
                "bf16_cum_err_vs_fp64": round(float(np.linalg.norm(s_bf16.double().numpy() - s_fp64)), 8),
                "int8_row_cum_err_vs_fp64": round(float(np.linalg.norm(s_int8 - s_fp64)), 8),
                "fp32_dyadic_post_pass": verify_exact_dyadic_residual_cap(
                    s_fp32.astype(np.float64), kt, vt, gamma=gamma_h, tau=tau_h
                )["exact_dyadic_passed"],
                "fp16_dyadic_post_pass": verify_exact_dyadic_residual_cap(
                    s_fp16.double().numpy(), kt, vt, gamma=gamma_h, tau=tau_h
                )["exact_dyadic_passed"],
                "bf16_dyadic_post_pass": verify_exact_dyadic_residual_cap(
                    s_bf16.double().numpy(), kt, vt, gamma=gamma_h, tau=tau_h
                )["exact_dyadic_passed"],
                "int8_row_dyadic_post_pass": verify_exact_dyadic_residual_cap(
                    s_int8, kt, vt, gamma=gamma_h, tau=tau_h
                )["exact_dyadic_passed"],
                "all_finite": bool(
                    np.isfinite(s_fp32).all()
                    and torch.isfinite(s_fp16).all().item()
                    and torch.isfinite(s_bf16).all().item()
                    and np.isfinite(s_int8).all()
                ),
            }

    return {
        "schema": "se17.precision_probe_receipt.v1",
        "supplied_probe_status": (
            "No external se17_precision_probe.py existed in base commit 33925fcd; "
            "authored and executed deterministic reference probe in experiments/se17_native/se17_precision_probe.py."
        ),
        "canonical_key_norm": round(float(np.linalg.norm(k_canon)), 6),
        "canonical_target_norm": round(float(np.linalg.norm(v_canon)), 6),
        "exact_cap_gamma_tau": 0.25,
        "arithmetic_vs_storage_matrix": arm_rows,
        "escalation_and_abstention_64writes": {
            "total_writes": 64,
            "certified_accepted": accepted_count,
            "selected_format_histogram": esc_counts,
            "total_fallbacks": fallbacks_total,
            "mean_fallbacks_per_write": round(fallbacks_total / 64.0, 4),
            "mean_dyadic_verify_ms": round(1000.0 * verify_time_total / 64.0, 4),
            "tight_160B_budget_abstentions": tight_budget_abstentions,
        },
        "horizon_error_propagation": horizon_metrics,
        "horizon_probe_wall_seconds": round(time.perf_counter() - t_h0, 4),
        "finite_precision_disclaimer": (
            "Real-arithmetic non-expansiveness does NOT imply finite-precision non-expansiveness; "
            "low-bit formats accumulate measurable state drift and require per-write exact dyadic postconditions."
        ),
        "memory_mib": memory_usage_mib(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "SE17_PRECISION_PROBE_RECEIPT.json"
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    receipt = run_precision_probe()
    receipt["probe_source_sha256"] = sha256_file(Path(__file__).resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    n_pass = sum(int(r["exact_dyadic_passed"]) for r in receipt["arithmetic_vs_storage_matrix"])
    print(
        f"[SE17 PRECISION PROBE DONE] matrix_pass={n_pass}/{len(receipt['arithmetic_vs_storage_matrix'])} "
        f"| esc_accept={receipt['escalation_and_abstention_64writes']['certified_accepted']}/64 "
        f"| H65536_finite={receipt['horizon_error_propagation']['65536']['all_finite']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
