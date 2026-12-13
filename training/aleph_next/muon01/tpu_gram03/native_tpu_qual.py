"""Bounded native TorchTPU v5e qualification for DG-TPU-MUON-03 shape buckets & short Gram.

Strictly read-only with respect to production checkpoints and trainer code:
  1. Verifies native TorchTPU scalar `prime_default` vs CPU and `prime_bucket` (B=1,2,4)
     vs native scalar across small mixed-spectrum/zero fixtures.
  2. Compiles and benchmarks ALL SIX physical Aleph 1B Muon matrix shapes (including the
     four large MLP orientations that timed out on CPU) under scalar (98 dispatches),
     B=2 (49 dispatches), B=4 (25 dispatches incl. B=2 tail), plus diagnostic-only
     last-two-iteration Gram (`1+1+1+2`) and on-device resident kernel ceilings.
  3. If the bucket numerical gate passes (per-matrix rel L2 <= 0.005, cosine >= 0.999)
     and wall budget allows, runs a matched 4-group scratch continuation (scalar vs
     winning bucket) from the immutable verified HF checkpoint with zero production
     mutations, measuring sustained positions/s, CU/shard, loss/dev parity, HBM, and
     v2 checkpoint save/restore parity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

# Ensure muon01 and sibling package imports resolve when run directly or via -m
_HERE = Path(__file__).resolve().parent
_MUON01_DIR = _HERE.parent
_REPO_ROOT = _MUON01_DIR.parents[2]
for _rel in (
    _MUON01_DIR,
    _REPO_ROOT / "training/aleph_next/continuation10b",
    _REPO_ROOT / "training/aleph_rlt_placement",
    _REPO_ROOT / "training/aleph_next/candidate01",
):
    if str(_rel) not in sys.path:
        sys.path.insert(0, str(_rel))

from muon_variants import DEFAULT_COEFFICIENTS, nesterov_input, prime_default  # noqa: E402
from prime_buckets import prime_bucket  # noqa: E402

GIB = 2**30
TPU_BILL_RATE_CU_HR = 3.43
FULL_SHARD_GROUPS = 384
GROUP_POSITIONS = 262_144

# Pinned physical Aleph 1B Muon ledger (98 matrices, 898,629,632 params)
ALEPH_LEDGER: tuple[tuple[tuple[int, int], int], ...] = (
    ((2048, 2048), 28),
    ((512, 2048), 28),
    ((8960, 2048), 20),
    ((2048, 8960), 10),
    ((8192, 2048), 8),
    ((2048, 8192), 4),
)

REL_L2_GATE = 0.005
COSINE_GATE = 0.999


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host_available_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 64 * GIB
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double()
    bf = b.double()
    denom = float(bf.norm())
    if denom == 0.0:
        return 0.0 if float(af.norm()) == 0.0 else float("inf")
    return float((af - bf).norm() / denom)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    na = float(af.norm())
    nb = float(bf.norm())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(af, bf) / (na * nb))


def prime_bucket_wide_canonical(x: torch.Tensor) -> torch.Tensor:
    """Canonicalize tall [B, r, c] (r > c) via wide [B, c, r] to avoid XLA tall-bmm reduction drift."""
    if x.shape[1] > x.shape[2]:
        return prime_bucket(x.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous()
    return prime_bucket(x)


def prime_bucket_gram_1112(x: torch.Tensor) -> torch.Tensor:
    """Diagnostic reserve arm: 3 direct Prime steps + 2-step Gram segment on rectangular shapes.

    For square matrices (r == c), stays on exact 5-step direct `prime_bucket`.
    """
    x = x.to(torch.bfloat16)
    norms = x.flatten(1).norm(dim=1).reshape(-1, 1, 1)
    x = x / (norms + 1e-8)
    r, c = x.shape[1], x.shape[2]
    if r == c:
        for a, b, c_coef in DEFAULT_COEFFICIENTS:
            xt = x.transpose(-1, -2)
            gram = torch.bmm(x, xt)
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c_coef)
            x = torch.baddbmm(x, poly, x, beta=a)
        return x

    tall = r > c
    # First 3 direct steps (1 + 1 + 1)
    for a, b, c_coef in DEFAULT_COEFFICIENTS[:3]:
        xt = x.transpose(-1, -2)
        gram = torch.bmm(xt, x) if tall else torch.bmm(x, xt)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c_coef)
        x = torch.baddbmm(x, x, poly, beta=a) if tall else torch.baddbmm(x, poly, x, beta=a)

    # Final 2-step Gram segment (2) on the smaller axis in FP32 accumulation over BF16 inputs
    small = c if tall else r
    eye = torch.eye(small, device=x.device, dtype=torch.float32).unsqueeze(0)
    xt = x.transpose(-1, -2)
    gram = torch.bmm(xt, x).float() if tall else torch.bmm(x, xt).float()

    a3, b3, c3 = DEFAULT_COEFFICIENTS[3]
    g3_bf = gram.to(torch.bfloat16)
    g3_sq = torch.bmm(g3_bf, g3_bf).float()
    q3 = a3 * eye + b3 * gram + c3 * g3_sq
    q3_bf = q3.to(torch.bfloat16)
    gram_next = torch.bmm(torch.bmm(q3_bf, g3_bf).to(torch.bfloat16), q3_bf).float()

    a4, b4, c4 = DEFAULT_COEFFICIENTS[4]
    g4_bf = gram_next.to(torch.bfloat16)
    g4_sq = torch.bmm(g4_bf, g4_bf).float()
    q4 = a4 * eye + b4 * gram_next + c4 * g4_sq
    p_bf = torch.bmm(q4.to(torch.bfloat16), q3_bf)
    if tall:
        return torch.bmm(x, p_bf.transpose(-1, -2))
    return torch.bmm(p_bf, x)


class BudgetHBMGuard:
    """Enforces 85% HBM cap, 2 GiB host reserve, and hard wall-clock budget."""

    def __init__(self, backend: Any, max_wall_s: float, hbm_frac: float = 0.85) -> None:
        self.backend = backend
        self.t0 = time.monotonic()
        self.max_wall_s = max_wall_s
        self.hbm_limit = int(backend.identity["memory_limit"])
        self.hbm_cap = int(self.hbm_limit * hbm_frac)
        self.sampled_peak_hbm = 0
        self.min_host_avail = host_available_bytes()

    def elapsed_s(self) -> float:
        return time.monotonic() - self.t0

    def remaining_s(self) -> float:
        return self.max_wall_s - self.elapsed_s()

    def sample(self) -> int:
        stats = self.backend.memory()
        keys = (
            "allocated_bytes.all.current",
            "reserved_bytes.all.current",
            "allocated_bytes.current",
            "reserved_bytes.current",
            "allocated_bytes.all.peak",
        )
        vals = [int(stats[k]) for k in keys if k in stats]
        cur = max(vals) if vals else 0
        if cur > self.sampled_peak_hbm:
            self.sampled_peak_hbm = cur
        ha = host_available_bytes()
        if ha < self.min_host_avail:
            self.min_host_avail = ha
        return cur

    def check(self, *, check_budget: bool = True) -> None:
        cur = self.sample()
        if cur > self.hbm_cap:
            raise MemoryError(
                f"Sampled HBM {cur / GIB:.2f} GiB exceeded 85% guard ({self.hbm_cap / GIB:.2f} GiB)"
            )
        if host_available_bytes() < 2 * GIB:
            raise MemoryError("Host RAM below 2 GiB reserve")
        if check_budget and self.elapsed_s() >= self.max_wall_s:
            raise TimeoutError(
                f"Reached wall budget {self.max_wall_s:.0f}s ({self.elapsed_s() / 3600 * TPU_BILL_RATE_CU_HR:.2f} CU)"
            )


def _make_mixed_batch(shape: tuple[int, int], batch: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    r, c = shape
    dense = torch.randn(shape, generator=gen)
    rank8 = torch.randn(r, 8, generator=gen) @ torch.randn(8, c, generator=gen)
    pool = [dense, dense * 0.00390625, rank8 * 16.0, torch.randn(shape, generator=gen) * 0.25]
    return torch.stack(pool[:batch]).to(torch.bfloat16).contiguous()


def run_small_fixtures(
    scalar_fn: Any,
    bucket_fn: Any,
    gram_fn: Any,
    backend: Any,
    guard: BudgetHBMGuard,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    all_pass = True
    for shape in ((64, 256), (256, 64), (64, 64)):
        r, c = shape
        gen = torch.Generator().manual_seed(20261213)
        dense = torch.randn(shape, generator=gen)
        rank8 = torch.randn(r, 8, generator=gen) @ torch.randn(8, c, generator=gen)
        inputs4 = torch.stack([dense * 1e-4, rank8 * 100.0, torch.zeros_like(dense), dense]).bfloat16()

        # Check native scalar TPU vs CPU reference first
        cpu_refs = [prime_default(x) for x in inputs4]
        tpu_refs = []
        for x in inputs4:
            u = scalar_fn(x.to(backend.device)).cpu()
            backend.sync()
            tpu_refs.append(u)

        scalar_vs_cpu_errs = [rel_l2(t, c_ref) for t, c_ref in zip(tpu_refs, cpu_refs, strict=True)]
        zero_scalar_nz = int(torch.count_nonzero(tpu_refs[2]))
        if zero_scalar_nz != 0 or any(not torch.isfinite(t).all() for t in tpu_refs):
            all_pass = False

        for b in (1, 2, 4):
            inp = inputs4[:b].contiguous()
            out_b = bucket_fn(inp.to(backend.device)).cpu()
            backend.sync()
            guard.check()
            per_mat_err = [rel_l2(out_b[i], tpu_refs[i]) for i in range(b)]
            per_mat_cos = [cosine_sim(out_b[i], tpu_refs[i]) for i in range(b)]
            zero_ok = True if b < 3 else (int(torch.count_nonzero(out_b[2])) == 0)
            finite_ok = bool(torch.isfinite(out_b).all())
            passed = (
                finite_ok
                and zero_ok
                and max(per_mat_err) <= REL_L2_GATE
                and min(per_mat_cos) >= COSINE_GATE
            )
            if not passed:
                all_pass = False
            row: dict[str, Any] = {
                "shape": list(shape),
                "batch": b,
                "scalar_vs_cpu_max_rel_l2": round(max(scalar_vs_cpu_errs[:b]), 6),
                "bucket_vs_scalar_max_rel_l2": round(max(per_mat_err), 6),
                "bucket_vs_scalar_min_cos": round(min(per_mat_cos), 6),
                "zero_preserved": zero_ok,
                "finite": finite_ok,
                "pass": passed,
            }
            if b == 2:
                out_g = gram_fn(inp.to(backend.device)).cpu()
                backend.sync()
                row["gram1112_vs_scalar_max_rel_l2"] = round(
                    max(rel_l2(out_g[i], tpu_refs[i]) for i in range(b)), 6
                )
            results.append(row)
    return {"pass": all_pass, "cases": results}


def run_physical_shape_benchmarks(
    scalar_fn: Any,
    bucket_fn: Any,
    gram_fn: Any,
    backend: Any,
    guard: BudgetHBMGuard,
    *,
    repeats: int = 5,
) -> dict[str, Any]:
    shape_reports: dict[str, Any] = {}
    b2_all_pass = True
    b4_all_pass = True

    for shape, count in ALEPH_LEDGER:
        guard.check()
        skey = f"{shape[0]}x{shape[1]}"
        print(f"[qual] Benchmarking physical shape {skey} (count={count})...", flush=True)

        x4 = _make_mixed_batch(shape, 4, seed=137 + shape[0] + shape[1])
        z2 = torch.zeros((2, *shape), dtype=torch.bfloat16)

        # 1. Compile scalar (B=1) separately
        t0 = time.perf_counter()
        ref_list = []
        for i in range(4):
            u = scalar_fn(x4[i].to(backend.device)).cpu()
            backend.sync()
            ref_list.append(u)
            if i == 0:
                scalar_compile_s = time.perf_counter() - t0
        guard.check()

        entry: dict[str, Any] = {
            "shape": list(shape),
            "count": count,
            "scalar_compile_s": round(scalar_compile_s, 3),
            "batches": {},
        }

        for b in (2, 4):
            try:
                guard.check()
                xb = x4[:b].contiguous()
                # Compile B
                tc = time.perf_counter()
                out_b = bucket_fn(xb.to(backend.device)).cpu()
                backend.sync()
                b_compile_s = time.perf_counter() - tc

                per_err = [rel_l2(out_b[i], ref_list[i]) for i in range(b)]
                per_cos = [cosine_sim(out_b[i], ref_list[i]) for i in range(b)]
                finite_ok = bool(torch.isfinite(out_b).all())

                zero_ok = True
                if b == 2:
                    oz = bucket_fn(z2.to(backend.device)).cpu()
                    backend.sync()
                    zero_ok = int(torch.count_nonzero(oz)) == 0
                    del oz

                passed = (
                    finite_ok
                    and zero_ok
                    and max(per_err) <= REL_L2_GATE
                    and min(per_cos) >= COSINE_GATE
                )

                # Alternating warm timings: synchronized round-trip (H2D+kernel+D2H)
                scalar_rt: list[float] = []
                bucket_rt: list[float] = []
                for rep in range(repeats):
                    if rep % 2 == 0:
                        ts = time.perf_counter()
                        for i in range(b):
                            _ = scalar_fn(xb[i].to(backend.device)).cpu()
                            backend.sync()
                        scalar_rt.append(time.perf_counter() - ts)

                        tb = time.perf_counter()
                        _ = bucket_fn(xb.to(backend.device)).cpu()
                        backend.sync()
                        bucket_rt.append(time.perf_counter() - tb)
                    else:
                        tb = time.perf_counter()
                        _ = bucket_fn(xb.to(backend.device)).cpu()
                        backend.sync()
                        bucket_rt.append(time.perf_counter() - tb)

                        ts = time.perf_counter()
                        for i in range(b):
                            _ = scalar_fn(xb[i].to(backend.device)).cpu()
                            backend.sync()
                        scalar_rt.append(time.perf_counter() - ts)

                # On-device resident kernel timing (no H2D/D2H)
                xb_dev = xb.to(backend.device)
                backend.sync()
                dev_scalar: list[float] = []
                dev_bucket: list[float] = []
                for _ in range(repeats):
                    ts = time.perf_counter()
                    for i in range(b):
                        _ = scalar_fn(xb_dev[i])
                    backend.sync()
                    dev_scalar.append(time.perf_counter() - ts)

                    tb = time.perf_counter()
                    _ = bucket_fn(xb_dev)
                    backend.sync()
                    dev_bucket.append(time.perf_counter() - tb)

                # Diagnostic reserve: short Gram 1+1+1+2
                gram_info: dict[str, Any] = {}
                try:
                    tg_c = time.perf_counter()
                    out_g = gram_fn(xb.to(backend.device)).cpu()
                    backend.sync()
                    g_compile_s = time.perf_counter() - tg_c
                    g_err = [rel_l2(out_g[i], ref_list[i]) for i in range(b)]
                    g_cos = [cosine_sim(out_g[i], ref_list[i]) for i in range(b)]
                    g_rt: list[float] = []
                    g_dev: list[float] = []
                    for _ in range(repeats):
                        t1 = time.perf_counter()
                        _ = gram_fn(xb.to(backend.device)).cpu()
                        backend.sync()
                        g_rt.append(time.perf_counter() - t1)

                        t2 = time.perf_counter()
                        _ = gram_fn(xb_dev)
                        backend.sync()
                        g_dev.append(time.perf_counter() - t2)
                    gram_info = {
                        "compile_s": round(g_compile_s, 3),
                        "max_rel_l2": round(max(g_err), 6),
                        "min_cos": round(min(g_cos), 6),
                        "median_rt_ms": round(sorted(g_rt)[len(g_rt) // 2] * 1000.0, 2),
                        "median_ondevice_ms": round(sorted(g_dev)[len(g_dev) // 2] * 1000.0, 2),
                    }
                    del out_g
                except Exception as exc:
                    gram_info = {"error": f"{type(exc).__name__}: {exc}"}

                del xb_dev, out_b
                gc.collect()
                sampled_hbm = guard.sample()

                s_med = sorted(scalar_rt)[len(scalar_rt) // 2]
                b_med = sorted(bucket_rt)[len(bucket_rt) // 2]
                ds_med = sorted(dev_scalar)[len(dev_scalar) // 2]
                db_med = sorted(dev_bucket)[len(dev_bucket) // 2]

                entry["batches"][f"B{b}"] = {
                    "compile_s": round(b_compile_s, 3),
                    "per_matrix_rel_l2": [round(v, 6) for v in per_err],
                    "max_rel_l2": round(max(per_err), 6),
                    "min_cos": round(min(per_cos), 6),
                    "zero_preserved": zero_ok,
                    "finite": finite_ok,
                    "pass": passed,
                    "scalar_rt_ms_for_B": round(s_med * 1000.0, 2),
                    "bucket_rt_ms_for_B": round(b_med * 1000.0, 2),
                    "rt_speedup": round(s_med / max(b_med, 1e-9), 3),
                    "scalar_ondevice_ms_for_B": round(ds_med * 1000.0, 2),
                    "bucket_ondevice_ms_for_B": round(db_med * 1000.0, 2),
                    "ondevice_speedup": round(ds_med / max(db_med, 1e-9), 3),
                    "sampled_hbm_gib": round(sampled_hbm / GIB, 3),
                    "gram_1112_diagnostic": gram_info,
                }
                if b == 2 and not passed:
                    b2_all_pass = False
                if b == 4 and not passed:
                    b4_all_pass = False
                print(
                    f"  [{skey} B={b}] pass={passed} max_rel_l2={max(per_err):.6f} "
                    f"RT: {s_med*1000:.1f}ms -> {b_med*1000:.1f}ms ({s_med/max(b_med,1e-9):.2f}x) | "
                    f"OnDev: {ds_med*1000:.1f}ms -> {db_med*1000:.1f}ms ({ds_med/max(db_med,1e-9):.2f}x) | "
                    f"HBM={sampled_hbm/GIB:.2f}GiB",
                    flush=True,
                )
            except Exception as exc:
                entry["batches"][f"B{b}"] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
                if b == 2:
                    b2_all_pass = False
                if b == 4:
                    b4_all_pass = False
                print(f"  [{skey} B={b}] FAILED: {type(exc).__name__}: {exc}", flush=True)

        shape_reports[skey] = entry
        del x4, z2, ref_list
        gc.collect()

    # Full 98-matrix ledger replay timing (H2D + kernel + D2H) using pre-built host payloads
    print("[qual] Running full 98-matrix Aleph ledger replay timings...", flush=True)
    gen = torch.Generator().manual_seed(98)
    host_payloads: dict[tuple[int, int], list[torch.Tensor]] = {}
    for shape, count in ALEPH_LEDGER:
        # Reuse 4 distinct matrices cyclically to keep host RAM tiny while exercising full 98 transfers
        base = [torch.randn(shape, generator=gen).bfloat16().contiguous() for _ in range(min(4, count))]
        host_payloads[shape] = [base[i % len(base)] for i in range(count)]

    # Always benchmark full 98-matrix ledger across scalar, B=2, B=4, and hybrid-optimal
    # (B=2 on 2048x2048 where B=4 regressed; B=4 on all rectangular shapes; canonical wide on tall)
    def _run_full_ledger(mode: str, payloads: dict[tuple[int, int], list[torch.Tensor]]) -> float:
        t_start = time.perf_counter()
        if mode == "scalar_b1":
            for shape, _ in ALEPH_LEDGER:
                for x in payloads[shape]:
                    _ = scalar_fn(x.to(backend.device)).cpu()
                    backend.sync()
        elif mode == "bucket_hybrid_wide":
            for shape, _ in ALEPH_LEDGER:
                mats = payloads[shape]
                bsize = 2 if shape == (2048, 2048) else 4
                tall = shape[0] > shape[1]
                for lo in range(0, len(mats), bsize):
                    chunk = torch.stack(mats[lo : lo + bsize])
                    if tall:
                        chunk = chunk.transpose(-1, -2)
                    out = bucket_fn(chunk.contiguous().to(backend.device)).cpu()
                    backend.sync()
                    if tall:
                        _ = out.transpose(-1, -2).contiguous()
        else:
            bsize = 2 if "b2" in mode else 4
            fn = gram_fn if "gram1112" in mode else bucket_fn
            for shape, _ in ALEPH_LEDGER:
                mats = payloads[shape]
                for lo in range(0, len(mats), bsize):
                    chunk = torch.stack(mats[lo : lo + bsize]).contiguous()
                    _ = fn(chunk.to(backend.device)).cpu()
                    backend.sync()
        return time.perf_counter() - t_start

    modes = ["scalar_b1", "bucket_b2", "bucket_b4", "bucket_hybrid_wide", "bucket_b4_gram1112"]

    ledger_times: dict[str, list[float]] = {m: [] for m in modes}
    for rep in range(3):
        order = modes if rep % 2 == 0 else list(reversed(modes))
        for m in order:
            guard.check()
            dt = _run_full_ledger(m, host_payloads)
            ledger_times[m].append(round(dt, 4))
    ledger_summary: dict[str, Any] = {}
    base_med = sorted(ledger_times["scalar_b1"])[len(ledger_times["scalar_b1"]) // 2]
    for m, ts in ledger_times.items():
        med = sorted(ts)[len(ts) // 2]
        ledger_summary[m] = {
            "runs_s": ts,
            "median_s": round(med, 4),
            "speedup_vs_scalar": round(base_med / max(med, 1e-9), 3),
            "saved_s_per_group": round(base_med - med, 4),
        }
        print(
            f"  [full-98 {m}] median={med:.3f}s ({base_med/max(med,1e-9):.2f}x, saved={base_med-med:+.3f}s/group)",
            flush=True,
        )

    # Also explicitly verify canonical-wide parity on (8960, 2048) (B=2 and B=4)
    x4_8960 = _make_mixed_batch((8960, 2048), 4, seed=137 + 8960 + 2048)
    refs_8960 = []
    for i in range(4):
        u = scalar_fn(x4_8960[i].to(backend.device)).cpu()
        backend.sync()
        refs_8960.append(u)
    wide_canon_check: dict[str, Any] = {}
    wide_canon_pass = True
    for b in (2, 4):
        xb_t = x4_8960[:b].transpose(-1, -2).contiguous()
        out_t = bucket_fn(xb_t.to(backend.device)).cpu()
        backend.sync()
        out_b = out_t.transpose(-1, -2).contiguous()
        errs = [rel_l2(out_b[i], refs_8960[i]) for i in range(b)]
        coss = [cosine_sim(out_b[i], refs_8960[i]) for i in range(b)]
        ok = bool(torch.isfinite(out_b).all()) and max(errs) <= REL_L2_GATE and min(coss) >= COSINE_GATE
        if not ok:
            wide_canon_pass = False
        wide_canon_check[f"B{b}"] = {
            "per_matrix_rel_l2": [round(v, 6) for v in errs],
            "max_rel_l2": round(max(errs), 6),
            "min_cos": round(min(coss), 6),
            "pass": ok,
        }
        print(
            f"  [8960x2048 wide-canonical B={b}] pass={ok} "
            f"max_rel_l2={max(errs):.6f} min_cos={min(coss):.6f}",
            flush=True,
        )
    del x4_8960, refs_8960
    gc.collect()

    del host_payloads
    gc.collect()
    return {
        "b2_all_pass": b2_all_pass,
        "b4_all_pass": b4_all_pass,
        "wide_canonical_8960_pass": wide_canon_pass,
        "wide_canonical_8960": wide_canon_check,
        "shapes": shape_reports,
        "full_98_ledger": ledger_summary,
    }


def make_bucketed_optimizer_cls():
    """Return an opt-in subclass of TPUHybridOptimizer without modifying production code."""
    from tpu_hybrid import TPUHybridOptimizer

    class BucketedTPUHybridOptimizer(TPUHybridOptimizer):
        def __init__(self, *args: Any, bucket_size: int = 2, bucket_fn: Any = None, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.bucket_size = int(bucket_size)
            self._bucket_fn = bucket_fn or torch.compile(
                prime_bucket, backend="tpu", fullgraph=True, dynamic=False
            )

        @torch.no_grad()
        def update(self, lr: float, *, positions_delta: int, valid_labels: int, guard=lambda: None):
            self._check()
            if (
                self.accumulated <= 0
                or not math.isfinite(lr)
                or lr <= 0
                or positions_delta <= 0
                or valid_labels <= 0
            ):
                raise ValueError("invalid native update group")
            start = time.perf_counter()
            try:
                guard()
                t = time.perf_counter()
                grads = [self.grad_acc[n].detach().to("cpu", dtype=torch.float32) for n, _ in self.named]
                self.sync()
                d2h_s = time.perf_counter() - t

                t = time.perf_counter()
                norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
                if not math.isfinite(norm):
                    raise FloatingPointError("nonfinite global gradient norm")
                clip = min(1.0, 1.0 / (norm + 1e-6))
                norm_s = time.perf_counter() - t

                adamw_step = self.adamw_step + 1
                bc1 = 1.0 - 0.9**adamw_step
                bc2 = math.sqrt(1.0 - 0.95**adamw_step)

                # Phase A: update AdamW parameters in exact original order; collect Muon Nesterov payloads
                muon_buckets: dict[tuple[int, int], list[tuple[str, torch.Tensor, torch.Tensor]]] = {}
                updated_names: set[str] = set()
                for (name, w), g in zip(self.named, grads, strict=True):
                    guard()
                    g.mul_(clip)
                    m, v = self.moments[name]
                    if self.muon[name]:
                        z = nesterov_input(m, g, self.variant).to(torch.bfloat16)
                        if not bool(torch.isfinite(m).all()):
                            raise FloatingPointError(f"nonfinite Muon momentum: {name}")
                        muon_buckets.setdefault(tuple(w.shape), []).append((name, w, z))
                    else:
                        if v is None:
                            raise ValueError("missing AdamW variance")
                        for lo in range(0, w.numel(), 2**20):
                            guard()
                            hi = lo + 2**20
                            ws, ms, vs, gs = (x.view(-1)[lo:hi] for x in (w, m, v, g))
                            ms.lerp_(gs, 0.1)
                            vs.mul_(0.95).addcmul_(gs, gs, value=0.05)
                            ws.mul_(1.0 - lr * (0.1 if w.ndim >= 2 else 0.0))
                            ws.add_((-lr / bc1) * ms / (vs.sqrt() / bc2 + 1e-8))
                            if not all(bool(torch.isfinite(x).all()) for x in (ms, vs)):
                                raise FloatingPointError(f"nonfinite AdamW moment: {name}")
                        if not bool(torch.isfinite(w).all()):
                            raise FloatingPointError(f"nonfinite master: {name}")
                        updated_names.add(name)
                del grads

                # Phase B: shape-bucketed Muon direction dispatches
                # Hybrid optimal: B=2 for (2048,2048), B=bucket_size for rectangular shapes;
                # canonicalize tall matrices to wide [B, c, r] so all 30 MLP shapes share one graph
                # and avoid XLA tall-bmm reduction drift on (8960, 2048).
                ns_s = 0.0
                dispatches = 0
                for shape, items in muon_buckets.items():
                    bsize = 2 if shape == (2048, 2048) else self.bucket_size
                    tall = shape[0] > shape[1]
                    for lo in range(0, len(items), bsize):
                        guard()
                        chunk = items[lo : lo + bsize]
                        stacked = torch.stack([z for _, _, z in chunk])
                        if tall:
                            stacked = stacked.transpose(-1, -2)
                        stacked = stacked.contiguous()
                        t_ns = time.perf_counter()
                        u_batch = self._bucket_fn(stacked.to(self.device)).cpu()
                        self.sync()
                        ns_s += time.perf_counter() - t_ns
                        if tall:
                            u_batch = u_batch.transpose(-1, -2).contiguous()
                        dispatches += 1
                        if u_batch.dtype != torch.bfloat16 or not bool(torch.isfinite(u_batch).all()):
                            raise FloatingPointError("invalid bucketed Muon direction")
                        for idx, (name, w, _z) in enumerate(chunk):
                            assert name not in updated_names, f"duplicate Muon update: {name}"
                            u = u_batch[idx]
                            w.mul_(1.0 - lr * 0.1).add_(
                                u, alpha=-lr * self.muon_lr_multiplier * 0.2 * math.sqrt(max(w.shape))
                            )
                            if not bool(torch.isfinite(w).all()):
                                raise FloatingPointError(f"nonfinite master: {name}")
                            updated_names.add(name)
                        del stacked, u_batch

                assert len(updated_names) == len(self.named), (
                    f"updated {len(updated_names)} != {len(self.named)} params"
                )
                guard()
                t = time.perf_counter()
                self.sync_weights()
                h2d_s = time.perf_counter() - t
                self.zero()
                self.sync()
                guard()
                self.global_step += 1
                self.step = self.global_step
                self.adamw_step = adamw_step
                self.muon_step += int(self.placement["muon_tensors"] > 0)
                self.absolute_positions += int(positions_delta)
                return dict(
                    grad_norm=norm,
                    clip=clip,
                    optimizer_seconds=time.perf_counter() - start,
                    norm_seconds=norm_s,
                    grad_copy_seconds=d2h_s,
                    ns_roundtrip_seconds=ns_s,
                    weight_sync_seconds=h2d_s,
                    muon_dispatches=dispatches,
                )
            except Exception:
                self.failed = True
                raise

    return BucketedTPUHybridOptimizer


def run_matched_scratch_continuation(
    *,
    backend: Any,
    guard: BudgetHBMGuard,
    scalar_fn: Any,
    bucket_fn: Any,
    bucket_size: int,
    token: str,
    groups: int = 4,
    work_dir: Path = Path("/content/gram03_scratch"),
) -> dict[str, Any]:
    from continuation_checkpoint import load_v2_checkpoint, save_v2_checkpoint
    from huggingface_hub import HfApi, snapshot_download
    from real_data_continuation import (
        FROZEN_TOKENIZER_SHA256,
        evaluate_native_dev_index,
        load_verified_replay,
        open_stage_stream,
        run_native_stage_group,
    )
    from restart import Aleph
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model
    from tpu_hybrid import TPUHybridOptimizer

    PARENT_SHA = "223ae9b5936016a1b62e2fdba13409598f59e18d52917601ec27d6ac0e68250d"
    RECIPE_SHA = "58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87"
    DEV_INDEX_SHA = "727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7"
    CKPT_REPO = "AlephFunk/aleph-10b-stage-100m-checkpoints"
    DATA_REPO = "AlephFunk/aleph-next-6b-v1"

    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    api = HfApi(token=token)

    # Pin immutable shard_45 parent + shard_46 corpus + dev_panel_gold
    files = set(api.list_repo_files(repo_id=CKPT_REPO, repo_type="model"))
    req = {"manifest.json", "state.pt"} | {f"p{i:04d}.pt" for i in range(128)}
    pat = re.compile(r"^runs/dg_cuda_overnight_01_prime_v012/shard_45/(v2_step_\d+_[0-9a-f]+)/manifest\.json$")
    s45_dirs = sorted(
        f"runs/dg_cuda_overnight_01_prime_v012/shard_45/{m.group(1)}"
        for f in files
        if (m := pat.match(f)) and all(
            f"runs/dg_cuda_overnight_01_prime_v012/shard_45/{m.group(1)}/{fn}" in files for fn in req
        )
    )
    assert s45_dirs, "Missing complete verified shard_45 checkpoint on HF"
    rel_s45 = s45_dirs[-1]

    ckpt_dl = work_dir / "hf_ckpt"
    data_dl = work_dir / "hf_data"
    dev_dl = work_dir / "hf_dev"
    snapshot_download(
        repo_id=CKPT_REPO,
        repo_type="model",
        allow_patterns=[f"{rel_s45}/*"],
        local_dir=str(ckpt_dl),
        token=token,
    )
    snapshot_download(
        repo_id=DATA_REPO,
        repo_type="dataset",
        allow_patterns=["shard_46/**"],
        local_dir=str(data_dl),
        token=token,
    )
    snapshot_download(
        repo_id="AlephFunk/aleph-10b-stage-400m-gold-v1",
        repo_type="dataset",
        allow_patterns=["dev_panel_gold/**"],
        local_dir=str(dev_dl),
        token=token,
    )
    guard.check()

    start_ckpt = ckpt_dl / rel_s45
    start_sha = sha256_file(start_ckpt / "manifest.json")
    shard_dir = data_dl / "shard_46"
    idx_path = shard_dir / "index.json"
    rep_path = shard_dir / "REPLAY.json"
    idx_sha = sha256_file(idx_path)
    rep_sha = sha256_file(rep_path)
    replay = load_verified_replay(rep_path, rep_sha, idx_sha)
    dev_base = dev_dl / "dev_panel_gold"
    assert sha256_file(dev_base / "dev_index.json") == DEV_INDEX_SHA

    recipe_path = _REPO_ROOT / "training/aleph_next/candidate01/RECIPE.json"
    assert sha256_file(recipe_path) == RECIPE_SHA
    cfg = json.loads(recipe_path.read_text(encoding="utf-8"))

    core_ident = {
        "recipe": RECIPE_SHA,
        "tokenizer": FROZEN_TOKENIZER_SHA256,
        "prior_manifest": PARENT_SHA,
        "arm": "muon",
        "migration_policy": "zero",
        "muon_variant": "prime_v012",
    }

    BucketedOpt = make_bucketed_optimizer_cls()
    arm_results: dict[str, Any] = {}

    # Shared compiled forward+backward on TPU so compile overhead is paid once
    for arm_name in ("scalar_control", f"bucket_b{bucket_size}"):
        guard.check()
        print(f"[qual-cont] Running matched {groups}-group arm={arm_name}...", flush=True)
        backend.seed(137)
        net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
        masters = [(n, w.detach()) for n, w in net.named_parameters()]
        prepare_tpu_working_model(net, backend.device)
        if arm_name == "scalar_control":
            opt = TPUHybridOptimizer(
                masters, net.named_parameters(), backend, arm="muon", direction=scalar_fn, variant="prime_v012"
            )
        else:
            opt = BucketedOpt(
                masters,
                net.named_parameters(),
                backend,
                arm="muon",
                direction=scalar_fn,
                variant="prime_v012",
                bucket_size=bucket_size,
                bucket_fn=bucket_fn,
            )
        opt.muon_lr_multiplier = 1.0
        opt.muon_variant = "prime_v012"
        fwd = make_tpu_loss_fn(net, compile_tpu=True, remat=True)

        restored = load_v2_checkpoint(
            start_ckpt,
            opt,
            expected_manifest_sha256=start_sha,
            expected_identity=core_ident,
            expected_parent_sha256=PARENT_SHA,
            restore_rng_fn=backend.set_rng,
        )
        parent_lineage = restored["manifest"]["parent_checkpoint"]
        mig_policy = restored["manifest"]["migration_policy"]
        cur_cursor = restored["state"]["cursor"]
        recs_out: list[dict[str, Any]] = []

        with ExitStack() as stack:
            stream, _mode = open_stage_stream(
                stage_base=shard_dir,
                index_path=idx_path,
                expected_index_sha256=idx_sha,
                stack=stack,
                parent_cursor=cur_cursor,
                parent_absolute_positions=opt.absolute_positions,
                allow_stage_transition=True,
            )
            for g_i in range(groups):
                guard.check()
                g = run_native_stage_group(
                    opt=opt,
                    fwd=fwd,
                    stream=stream,
                    expected_step_meta=replay["steps"][g_i],
                    cfg=cfg,
                    device=backend.device,
                    guard=guard.check,
                )
                recs_out.append(g)
                print(
                    f"  [{arm_name} g{g_i+1}/{groups}] loss={g['loss']:.4f} "
                    f"group={g['group_seconds']:.2f}s fb={g['forward_backward_seconds']:.2f}s "
                    f"opt={g['optimizer_seconds']:.2f}s ns={g.get('ns_roundtrip_seconds', 0):.2f}s "
                    f"d2h={g.get('grad_copy_seconds', 0):.2f}s h2d={g.get('weight_sync_seconds', 0):.2f}s "
                    f"pos/s={g['pos_per_s']:.1f}",
                    flush=True,
                )
            end_cursor = stream.cursor()

        # Evaluate matched dev_panel_gold (32,768 pos/lane to stay brisk within 2 CU budget)
        dev_res = evaluate_native_dev_index(
            fwd=fwd,
            dev_base=dev_base,
            dev_index_path=dev_base / "dev_index.json",
            expected_dev_index_sha256=DEV_INDEX_SHA,
            device=backend.device,
            positions_per_lane=32768,
            guard=guard.check,
        )

        # Verify v2 scratch checkpoint save + exact restore parity on bucket arm
        restore_ok = None
        if arm_name != "scalar_control":
            scratch_ck = work_dir / f"v2_check_{arm_name}"
            v2_ident = {
                **core_ident,
                "index": idx_sha,
                "replay": rep_sha,
                "momentum_convention": "prime_unnormalized",
                "backend": f"native_torch_tpu_v5e_bucket_b{bucket_size}",
            }
            v2_dir, v2_sha = save_v2_checkpoint(
                scratch_ck,
                opt,
                identity=v2_ident,
                parent_lineage=parent_lineage,
                migration_policy=mig_policy,
                stage_cursor=end_cursor,
                records=recs_out,
                rng_state=backend.get_rng(),
            )
            reloaded = load_v2_checkpoint(
                v2_dir,
                opt,
                expected_manifest_sha256=v2_sha,
                expected_identity=core_ident,
                expected_parent_sha256=PARENT_SHA,
                restore_rng_fn=backend.set_rng,
            )
            restore_ok = (
                reloaded["manifest_sha256"] == v2_sha
                and reloaded["state"]["cursor"] == end_cursor
                and opt.clocks()["global_step"] == 20488 + groups
            )
            shutil.rmtree(scratch_ck, ignore_errors=True)

        # Exclude group 0 (fwd+bwd XLA compile warmup) for sustained steady-state throughput
        steady = recs_out[1:] if len(recs_out) > 1 else recs_out
        mean_wall = sum(r["group_seconds"] for r in steady) / len(steady)
        mean_fb = sum(r["forward_backward_seconds"] for r in steady) / len(steady)
        mean_opt = sum(r["optimizer_seconds"] for r in steady) / len(steady)
        mean_ns = sum(r.get("ns_roundtrip_seconds", 0.0) for r in steady) / len(steady)
        mean_d2h = sum(r.get("grad_copy_seconds", 0.0) for r in steady) / len(steady)
        mean_norm = sum(r.get("norm_seconds", 0.0) for r in steady) / len(steady)
        mean_h2d = sum(r.get("weight_sync_seconds", 0.0) for r in steady) / len(steady)
        steady_pos_s = GROUP_POSITIONS / mean_wall
        cu_per_shard = (mean_wall * FULL_SHARD_GROUPS / 3600.0) * TPU_BILL_RATE_CU_HR

        arm_results[arm_name] = {
            "groups": recs_out,
            "steady_mean_wall_s": round(mean_wall, 3),
            "steady_mean_fwdbwd_s": round(mean_fb, 3),
            "steady_mean_opt_s": round(mean_opt, 3),
            "steady_mean_ns_s": round(mean_ns, 3),
            "steady_mean_d2h_s": round(mean_d2h, 3),
            "steady_mean_norm_s": round(mean_norm, 3),
            "steady_mean_h2d_s": round(mean_h2d, 3),
            "steady_mean_host_arith_s": round(mean_opt - mean_d2h - mean_norm - mean_ns - mean_h2d, 3),
            "steady_pos_per_s": round(steady_pos_s, 1),
            "steady_pos_per_cu": round(steady_pos_s * 3600.0 / TPU_BILL_RATE_CU_HR, 0),
            "projected_cu_per_shard": round(cu_per_shard, 2),
            "dev_overall_nll": round(float(dev_res["overall_nll"]), 6),
            "dev_per_lane": {k: round(float(v["nll"]), 6) for k, v in dev_res["per_lane"].items()},
            "clocks": opt.clocks(),
            "cursor": end_cursor,
            "v2_restore_ok": restore_ok,
            "sampled_peak_hbm_gib": round(guard.sampled_peak_hbm / GIB, 3),
        }
        del net, masters, opt, fwd
        gc.collect()

    sc = arm_results["scalar_control"]
    bk = arm_results[f"bucket_b{bucket_size}"]
    pos_gain_pct = 100.0 * (bk["steady_pos_per_s"] - sc["steady_pos_per_s"]) / sc["steady_pos_per_s"]
    max_loss_diff = max(
        abs(a["loss"] - b["loss"]) for a, b in zip(sc["groups"], bk["groups"], strict=True)
    )
    dev_diff = bk["dev_overall_nll"] - sc["dev_overall_nll"]
    return {
        "parent_checkpoint": rel_s45,
        "parent_manifest_sha256": start_sha,
        "groups_per_arm": groups,
        "bucket_size": bucket_size,
        "arms": arm_results,
        "comparison": {
            "steady_pos_per_s_gain_pct": round(pos_gain_pct, 2),
            "opt_time_saved_s_per_group": round(sc["steady_mean_opt_s"] - bk["steady_mean_opt_s"], 3),
            "ns_time_saved_s_per_group": round(sc["steady_mean_ns_s"] - bk["steady_mean_ns_s"], 3),
            "projected_cu_per_shard_scalar": sc["projected_cu_per_shard"],
            "projected_cu_per_shard_bucket": bk["projected_cu_per_shard"],
            "max_group_loss_abs_diff": round(max_loss_diff, 6),
            "dev_nll_delta_bucket_minus_scalar": round(dev_diff, 6),
            "clocks_exact_match": sc["clocks"] == bk["clocks"],
            "cursor_exact_match": sc["cursor"] == bk["cursor"],
            "v2_restore_ok": bk["v2_restore_ok"],
            "meets_5pct_promotion_target": pos_gain_pct >= 5.0 and abs(dev_diff) <= 0.005,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Bounded native TorchTPU v5e qualification for DG-TPU-MUON-03")
    ap.add_argument("--out-json", default="/content/gram03_native_tpu_results.json")
    ap.add_argument("--max-wall-seconds", type=float, default=1800.0, help="Hard wall cap (~1.72 CU at 1800s)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--continuation-groups", type=int, default=4)
    ap.add_argument("--hf-token-path", default="/content/.hf_token")
    ap.add_argument("--skip-continuation", action="store_true")
    ap.add_argument("--continuation-only", action="store_true")
    ap.add_argument("--bucket-size", type=int, default=4)
    args = ap.parse_args()

    from tpu_backend import TorchTPUBackend

    torch.set_num_threads(min(24, os.cpu_count() or 1))
    torch._dynamo.config.suppress_errors = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    backend = TorchTPUBackend()
    guard = BudgetHBMGuard(backend, max_wall_s=args.max_wall_seconds, hbm_frac=0.85)
    print(f"[qual] TPU backend identity: {backend.identity}", flush=True)

    scalar_fn = torch.compile(prime_default, backend="tpu", fullgraph=True, dynamic=False)
    bucket_fn = torch.compile(prime_bucket, backend="tpu", fullgraph=True, dynamic=False)
    gram_fn = torch.compile(prime_bucket_gram_1112, backend="tpu", fullgraph=True, dynamic=False)

    report: dict[str, Any] = {
        "utc_start": utc_now(),
        "torch_version": str(torch.__version__),
        "hardware": str(backend.identity["hardware"]),
        "memory_limit_bytes": int(backend.identity["memory_limit"]),
        "prime_buckets_sha256": sha256_file(_MUON01_DIR / "prime_buckets.py"),
        "muon_variants_sha256": sha256_file(_MUON01_DIR / "muon_variants.py"),
        "bill_rate_cu_hr": TPU_BILL_RATE_CU_HR,
        "max_wall_seconds": args.max_wall_seconds,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        report["utc_updated"] = utc_now()
        report["elapsed_seconds"] = round(guard.elapsed_s(), 2)
        report["estimated_cu_spent"] = round(guard.elapsed_s() / 3600.0 * TPU_BILL_RATE_CU_HR, 3)
        report["sampled_peak_hbm_gib"] = round(guard.sampled_peak_hbm / GIB, 3)
        report["min_host_avail_gib"] = round(guard.min_host_avail / GIB, 2)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    if args.continuation_only:
        winner_b = int(args.bucket_size)
        report["selected_bucket_size"] = winner_b
        _flush()
    else:
        # Stage 1: Small fixtures
        report["small_fixtures"] = run_small_fixtures(scalar_fn, bucket_fn, gram_fn, backend, guard)
        _flush()
        print(f"[qual] Stage 1 small_fixtures pass={report['small_fixtures']['pass']}", flush=True)

        # Stage 2: All 6 physical shapes + full 98-matrix ledger replay
        report["physical_shapes"] = run_physical_shape_benchmarks(
            scalar_fn, bucket_fn, gram_fn, backend, guard, repeats=args.repeats
        )
        _flush()

        # Select winning bucket size for Stage 3 (hybrid wide-canonical passes all 6 shapes)
        winner_b = None
        phys = report["physical_shapes"]
        non_8960_b4_pass = all(
            phys["shapes"][k]["batches"]["B4"]["pass"]
            for k in phys["shapes"]
            if k != "8960x2048"
        )
        non_8960_b2_pass = all(
            phys["shapes"][k]["batches"]["B2"]["pass"]
            for k in phys["shapes"]
            if k != "8960x2048"
        )
        if phys["wide_canonical_8960_pass"] and non_8960_b4_pass:
            winner_b = 4
        elif (phys["wide_canonical_8960_pass"] and non_8960_b2_pass) or phys["b2_all_pass"]:
            winner_b = 2
        report["selected_bucket_size"] = winner_b
        _flush()

    # Stage 3: Matched scratch continuation (only if bucket gate passed & budget permits)
    tok_p = Path(args.hf_token_path)
    if (
        not args.skip_continuation
        and winner_b is not None
        and tok_p.is_file()
        and guard.remaining_s() > 480.0
    ):
        try:
            token = tok_p.read_text(encoding="utf-8").strip()
            report["scratch_continuation"] = run_matched_scratch_continuation(
                backend=backend,
                guard=guard,
                scalar_fn=scalar_fn,
                bucket_fn=bucket_fn,
                bucket_size=winner_b,
                token=token,
                groups=args.continuation_groups,
            )
        except Exception as exc:
            report["scratch_continuation"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[qual-cont] Stopped with error: {type(exc).__name__}: {exc}", flush=True)
    else:
        report["scratch_continuation"] = {
            "skipped": True,
            "reason": "skip_flag_or_no_winner_or_insufficient_remaining_budget",
            "remaining_s": round(guard.remaining_s(), 1),
        }

    report["utc_end"] = utc_now()
    _flush()
    print(f"[qual] COMPLETE elapsed={report['elapsed_seconds']}s est_cu={report['estimated_cu_spent']}", flush=True)


if __name__ == "__main__":
    main()
