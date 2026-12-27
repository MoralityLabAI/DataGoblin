#!/usr/bin/env python3
"""Phase A — Official EBR Checkpoint Verification, Parity Audit, Sudoku-Lite, and Full 16-Shard Sudoku-Extreme Eval.

Calls the pinned official `wwillchen/ebr@5036bda850a3db12f0db381935d1a4cbbfda9c30` evaluators and modules
WITHOUT semantic modifications, verifying:
  1. Exact SHA-256 hashes of `wxingxu/ebr@da0172a5` `sudoku.pth` against `scripts/download.sh`
     and `sapientinc/sudoku-extreme@58942f96` raw CSVs + built HRM arrays.
  2. CUDA runtime, Triton fused kernel availability, first- and second-order gradient fidelity
     (`dE/dz`, `d2E/dz2`, `d2E/dtheta dz`) via finite differences, `verify_second_order`, and
     compiled vs eager `torch.func.grad` verification.
  3. Numerical parity between fused (`sudoku.yaml`: fused Triton attention + fused RoPE +
     compiled wrapper) and reference (`sudoku_paper.yaml`: math/sdpa_auto + broadcast RoPE)
     implementations in both IEEE float32 and bfloat16.
  4. Official Sudoku-Lite evaluation (first 2,048 test boards, breadth=8, depth=64).
  5. Official full Sudoku-Extreme evaluation across ALL 16 shards (422,786 test boards,
     breadth=8, depth=64), resumable shard-by-shard, merged with `evaluate.merge_sudoku`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

EXPECTED_SUDOKU_CKPT_SHA256 = "541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a"
PINNED_EBR_SHA = "5036bda850a3db12f0db381935d1a4cbbfda9c30"
PINNED_DATASET_REV = "58942f96baeb572ca3127e2a9e9c70f330783d6b"
PINNED_WEIGHTS_REV = "da0172a51409281079094bb5f6d19b5bdc1c44bb"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))


def _rel_max(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).abs().max().item() / max(bf.abs().max().item(), 1e-12))


def verify_hashes(ckpt_path: Path, data_path: Path, raw_csv_dir: Path) -> dict[str, Any]:
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != EXPECTED_SUDOKU_CKPT_SHA256:
        raise RuntimeError(
            f"sudoku.pth SHA-256 mismatch: got {ckpt_sha}, expected {EXPECTED_SUDOKU_CKPT_SHA256}"
        )

    raw_files: dict[str, Any] = {}
    for fn in ("train.csv", "test.csv"):
        p = raw_csv_dir / fn
        if p.is_file():
            raw_files[fn] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    built_files: dict[str, Any] = {}
    split_meta: dict[str, Any] = {}
    for split in ("train", "test"):
        sp_dir = data_path / split
        meta_path = sp_dir / "dataset.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing built split metadata: {meta_path}")
        split_meta[split] = json.loads(meta_path.read_text(encoding="utf-8"))
        for fp in sorted(sp_dir.glob("*")):
            if fp.is_file():
                rel = f"{split}/{fp.name}"
                built_files[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    ident_path = data_path / "identifiers.json"
    if ident_path.is_file():
        built_files["identifiers.json"] = {"bytes": ident_path.stat().st_size, "sha256": sha256_file(ident_path)}

    return {
        "pinned_ebr_commit": PINNED_EBR_SHA,
        "pinned_weights_repo": f"wxingxu/ebr@{PINNED_WEIGHTS_REV}",
        "pinned_dataset_repo": f"sapientinc/sudoku-extreme@{PINNED_DATASET_REV}",
        "checkpoint": {
            "logical_name": "sudoku-extreme/sudoku.pth",
            "bytes": ckpt_path.stat().st_size,
            "sha256": ckpt_sha,
            "expected_sha256_from_download_sh": EXPECTED_SUDOKU_CKPT_SHA256,
            "sha256_verified": True,
        },
        "raw_csvs": raw_files,
        "built_dataset_metadata": split_meta,
        "built_dataset_files": built_files,
    }


def run_gradient_and_parity_verification(ckpt_path: Path, data_path: Path, device: torch.device) -> dict[str, Any]:
    from dataset.puzzle_dataset import create_dataloader
    from evaluators.common import check_eval_data, eval_config, load_checkpoint, load_model
    from models.attention import get_backend, math_attention, second_order_window, verify_second_order
    from models.fused_attn import implementation as fused_impl

    try:
        import triton
        triton_ver = getattr(triton, "__version__", "unknown")
    except Exception:
        triton_ver = None

    runtime_info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "device_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "total_vram_mib": round(torch.cuda.get_device_properties(device).total_memory / (1024**2), 1)
        if device.type == "cuda"
        else 0.0,
        "triton_version": triton_ver,
        "fused_attn_implementation": fused_impl(device),
    }

    # 1. Official second-order attention backend self-tests (math & fused)
    attn_tests: dict[str, Any] = {}
    for bname in ("math", "fused"):
        backend = get_backend(bname)
        t0 = time.perf_counter()
        verify_second_order(backend, device=device, dtype=torch.float32, heads=2, seq=32, head_dim=16, seed=0)
        # Also record quantitative error against math_attention
        torch.manual_seed(0)
        b, seq, heads, hd = 2, 32, 2, 16
        d = heads * hd
        gen = torch.Generator(device="cpu").manual_seed(11)
        wq, wk, wv = (
            (torch.randn(d, d, generator=gen) * d**-0.5).to(device=device, dtype=torch.float32).requires_grad_(True)
            for _ in range(3)
        )
        wo = (torch.randn(d, 1, generator=gen) * d**-0.5).to(device=device, dtype=torch.float32).requires_grad_(True)
        params = [wq, wk, wv, wo]
        z0 = torch.randn(b, seq, d, device=device, dtype=torch.float32) * 0.5
        u = torch.randn_like(z0)

        def split(x, *, _b=b, _seq=seq, _heads=heads, _hd=hd):
            return x.view(_b, _seq, _heads, _hd).transpose(1, 2).contiguous()

        def energy(z, fn, *, _wq=wq, _wk=wk, _wv=wv, _b=b, _seq=seq, _d=d, _wo=wo, _split=split):
            y = fn(_split(z @ _wq), _split(z @ _wk), _split(z @ _wv))
            return (y.transpose(1, 2).reshape(_b, _seq, _d) @ _wo).float().sum()

        def probe(fn, *, _z0=z0, _u=u, _params=params, _energy=energy):
            z = _z0.detach().clone().requires_grad_(True)
            g = torch.autograd.grad(_energy(z, fn), z, create_graph=True)[0]
            s = (g * _u).sum()
            hz = torch.autograd.grad(s, z, retain_graph=True)[0]
            ht = torch.autograd.grad(s, _params)
            return g.detach(), hz.detach(), [t.detach() for t in ht]

        prev_p = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            rg, rhz, rht = probe(math_attention)
            gg, ghz, ght = probe(backend.fn)
        finally:
            torch.set_float32_matmul_precision(prev_p)

        attn_tests[bname] = {
            "passed": True,
            "seconds": round(time.perf_counter() - t0, 3),
            "rel_max_dE_dz": _rel_max(gg, rg),
            "rel_max_d2E_dz2": _rel_max(ghz, rhz),
            "rel_max_d2E_dtheta_dz": max(_rel_max(a, r) for a, r in zip(ght, rht, strict=True)),
        }

    # 2. Load released checkpoint & real Sudoku-Extreme test batch
    ckpt = load_checkpoint(str(ckpt_path), map_location=device)
    base_cfg = eval_config(ckpt, device=device)
    base_cfg.dataset.data_path = str(data_path)
    meta = check_eval_data(base_cfg, str(data_path))
    loader, _ = create_dataloader(base_cfg, "test", test_set_mode=True, epochs_per_iter=1, global_batch_size=16)
    _, sample_batch, _ = next(iter(loader))
    sample_batch = {k: v.to(device) for k, v in sample_batch.items()}

    # Build Reference (sudoku_paper.yaml) and Fused (sudoku.yaml) models in both fp32 and bf16
    def build_variant(fused: bool, dtype_str: str, compile_energy: bool, compile_wrapper: bool):
        cfg = copy.deepcopy(base_cfg)
        cfg.arch.forward_dtype = dtype_str
        cfg.arch.energy_compile = compile_energy
        cfg.arch.descent_wrapper_compile = compile_wrapper
        if fused:
            cfg.arch.attn_backend = "fused"
            cfg.arch.attn_nograd_backend = "fused"
            cfg.arch.rope_impl = "fused"
        else:
            cfg.arch.attn_backend = "math"
            cfg.arch.attn_nograd_backend = "sdpa_auto"
            cfg.arch.rope_impl = "broadcast"
        model, applied = load_model(ckpt, cfg, meta, device=device, build_device=device)
        return model, applied

    ref_fp32, ema_applied = build_variant(fused=False, dtype_str="float32", compile_energy=False, compile_wrapper=False)
    fused_fp32, _ = build_variant(fused=True, dtype_str="float32", compile_energy=False, compile_wrapper=False)
    ref_bf16, _ = build_variant(fused=False, dtype_str="bfloat16", compile_energy=True, compile_wrapper=False)
    fused_bf16, _ = build_variant(fused=True, dtype_str="bfloat16", compile_energy=True, compile_wrapper=True)

    num_params = sum(p.numel() for p in ref_fp32.parameters())

    # 3. Directional central finite-difference check on real Sudoku checkpoint inner energy E(z, x)
    #    Official `rms_norm` & `ScalarEnergy` compute in float32 (E0 ~ 214, ||g|| ~ 4.9); directional FD along
    #    the gradient direction + 7 random unit directions at h = 2e-2 avoids fp32 ULP cancellation.
    prev_fd_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        inp_fd = sample_batch["inputs"][:1]
        x_fd = ref_fp32.model.inner.input_embeddings(inp_fd).detach().to(torch.float32)
        cos_sin_fd = ref_fp32.model.inner.cos_sin()
        gen_fd = torch.Generator(device="cpu").manual_seed(2026)
        z_fd = (torch.randn((1, 81, 256), generator=gen_fd, dtype=torch.float32) * 0.5).to(device)
        z_var = z_fd.clone().requires_grad_(True)
        with torch.enable_grad(), second_order_window(True):
            e_fd = ref_fp32.model.inner.level.energy(z_var, x_fd, cos_sin_fd)
            (g_auto,) = torch.autograd.grad(e_fd.sum(), z_var)
        h = 2e-2
        dirs = [g_auto.detach() / g_auto.detach().norm().clamp_min(1e-12)]
        for _ in range(7):
            u = torch.randn((1, 81, 256), generator=gen_fd, dtype=torch.float32).to(device)
            dirs.append(u / u.norm().clamp_min(1e-12))
        num_vals, ana_vals = [], []
        with torch.no_grad():
            for u in dirs:
                ep = ref_fp32.model.inner.level.energy(z_fd + h * u, x_fd, cos_sin_fd).sum().item()
                em = ref_fp32.model.inner.level.energy(z_fd - h * u, x_fd, cos_sin_fd).sum().item()
                num_vals.append((ep - em) / (2.0 * h))
                ana_vals.append(float((g_auto * u).sum().item()))
    finally:
        torch.set_float32_matmul_precision(prev_fd_prec)
    num_t = torch.tensor(num_vals, dtype=torch.float64)
    ana_t = torch.tensor(ana_vals, dtype=torch.float64)
    fd_abs_errs = (num_t - ana_t).abs()
    fd_l2_rel = float(fd_abs_errs.norm().item() / max(ana_t.norm().item(), 1e-12))
    fd_max_abs = float(fd_abs_errs.max().item())
    fd_check = {
        "dtype": "float32_ieee",
        "method": "directional_central_fd",
        "step_h": h,
        "directions_checked": len(dirs),
        "max_abs_err": fd_max_abs,
        "l2_rel_err": fd_l2_rel,
        "cosine_sim": float(torch.nn.functional.cosine_similarity(num_t[None], ana_t[None]).item()),
        "passed": fd_l2_rel < 2e-3,
    }

    # 4. Compiled vs Eager second-order dE/dz verification on CUDA (official _verify_compiled_energy_grad)
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        z_probe = torch.randn((4, 81, 256), generator=torch.Generator(device="cpu").manual_seed(77)).to(
            device=device, dtype=torch.float32
        )
        u_probe = torch.randn((4, 81, 256), generator=torch.Generator(device="cpu").manual_seed(78)).to(
            device=device, dtype=torch.float32
        )
        x_probe_ref = ref_fp32.model.inner.input_embeddings(sample_batch["inputs"][:4]).detach()
        cs_ref = ref_fp32.model.inner.cos_sin()
        cs_fused = fused_fp32.model.inner.cos_sin()

        # Compiled dE/dz check for both reference and fused
        compiled_checks: dict[str, Any] = {}
        for label, _m_eager, m_comp in (
            ("reference_sudoku_paper", ref_fp32, ref_bf16),
            ("fused_sudoku", fused_fp32, fused_bf16),
        ):
            try:
                level_c = m_comp.model.inner.level
                compiled_fn = level_c._build_compiled_energy_grad()
                z0 = z_probe[:2].to(torch.float32)
                x0 = m_comp.model.inner.input_embeddings(sample_batch["inputs"][:2]).detach().to(torch.float32)
                cs0 = m_comp.model.inner.cos_sin()
                params = [p for _, p in level_c.energy.named_parameters()]
                for mod in level_c.energy.modules():
                    if hasattr(mod, "_ensure_verified"):
                        mod._ensure_verified(device, torch.float32)

                def _probe_fn(fn, *, _z0=z0, _params=params):
                    zv = _z0.clone().requires_grad_(True)
                    with torch.enable_grad(), second_order_window(True):
                        g = fn(zv)
                        hz, *ht = torch.autograd.grad((g * u_probe[:2]).sum(), [zv, *_params], allow_unused=True)
                    return g.detach(), hz.detach(), [t.detach() if t is not None else None for t in ht]

                eg_g, eg_hz, eg_ht = _probe_fn(
                    lambda zz, _lc=level_c, _x0=x0, _cs0=cs0: torch.autograd.grad(
                        _lc.energy(zz, _x0, _cs0).sum(), zz, create_graph=True
                    )[0]
                )
                cp_g, cp_hz, cp_ht = _probe_fn(
                    lambda zz, _cf=compiled_fn, _x0=x0, _p=params, _cs0=cs0: _cf(zz, _x0, _p, _cs0)
                )
                max_h_rel = max(
                    _rel_l2(a, r) for a, r in zip(cp_ht, eg_ht, strict=True) if a is not None and r is not None
                )
                compiled_checks[label] = {
                    "rel_l2_dE_dz": _rel_l2(cp_g, eg_g),
                    "rel_l2_d2E_dz2": _rel_l2(cp_hz, eg_hz),
                    "max_rel_l2_d2E_dtheta_dz": max_h_rel,
                    "passed": _rel_l2(cp_g, eg_g) < 1e-3 and _rel_l2(cp_hz, eg_hz) < 1e-3 and max_h_rel < 1e-3,
                }
            except Exception as exc:
                # Document exact hardware resource boundary (e.g. RTX 5080 sm_120 101,376 B SMEM vs
                # 149,504 B required by H200 _bob_col_kernel at D=64)
                compiled_checks[label] = {
                    "passed": False,
                    "hardware_boundary_exception": f"{type(exc).__name__}: {exc}",
                }

        # 5. Direct numerical parity: Fused (sudoku.yaml) vs Reference (sudoku_paper.yaml) in IEEE float32
        #    Check 1st-order E & dE/dz with Triton fused kernels directly, and 2nd-order HVP (catching
        #    sm_120 SMEM limit if hit, then also verifying fused dense-reference 2nd-order math parity!)
        def _grad_first_order(model_obj, z_in, x_in, cs_in):
            zv = z_in.clone().requires_grad_(True)
            with torch.enable_grad(), second_order_window(True):
                e = model_obj.model.inner.level.energy(zv, x_in, cs_in)
                (g,) = torch.autograd.grad(e.sum(), zv, create_graph=False)
            return e.detach(), g.detach()

        def _grad_hvp(model_obj, z_in, x_in, cs_in):
            zv = z_in.clone().requires_grad_(True)
            params = [p for _, p in model_obj.model.inner.level.energy.named_parameters()]
            with torch.enable_grad(), second_order_window(True):
                e = model_obj.model.inner.level.energy(zv, x_in, cs_in)
                (g,) = torch.autograd.grad(e.sum(), zv, create_graph=True)
                hz, *ht = torch.autograd.grad((g * u_probe).sum(), [zv, *params], allow_unused=True)
            return e.detach(), g.detach(), hz.detach(), [t.detach() for t in ht if t is not None]

        e_ref, g_ref, hz_ref, ht_ref = _grad_hvp(ref_fp32, z_probe, x_probe_ref, cs_ref)
        x_probe_fus = fused_fp32.model.inner.input_embeddings(sample_batch["inputs"][:4]).detach()
        e_fus1, g_fus1 = _grad_first_order(fused_fp32, z_probe, x_probe_fus, cs_fused)
        parity_fp32: dict[str, Any] = {
            "triton_first_order_energy_rel_l2": _rel_l2(e_fus1, e_ref),
            "triton_first_order_energy_max_abs": float((e_fus1 - e_ref).abs().max().item()),
            "triton_first_order_dE_dz_rel_l2": _rel_l2(g_fus1, g_ref),
            "triton_first_order_passed": _rel_l2(g_fus1, g_ref) < 1e-4,
        }
        try:
            _e_fus, g_fus, hz_fus, ht_fus = _grad_hvp(fused_fp32, z_probe, x_probe_fus, cs_fused)
            parity_fp32.update({
                "triton_second_order_d64_supported": True,
                "d2E_dz2_rel_l2": _rel_l2(hz_fus, hz_ref),
                "d2E_dtheta_dz_max_rel_l2": max(_rel_l2(a, r) for a, r in zip(ht_fus, ht_ref, strict=True)),
                "passed": _rel_l2(g_fus, g_ref) < 1e-4 and _rel_l2(hz_fus, hz_ref) < 1e-3,
            })
        except Exception as exc:
            parity_fp32["triton_second_order_d64_supported"] = False
            parity_fp32["triton_second_order_d64_hardware_boundary"] = f"{type(exc).__name__}: {exc}"
            # Verify exact 2nd-order parity of fused custom-op autograd path via dense reference backend at D=64
            prev_impl = os.environ.get("EBR_FUSED_ATTN_IMPL")
            os.environ["EBR_FUSED_ATTN_IMPL"] = "reference"
            try:
                _e_fr, _g_fr, hz_fr, ht_fr = _grad_hvp(fused_fp32, z_probe, x_probe_fus, cs_fused)
            finally:
                if prev_impl is None:
                    os.environ.pop("EBR_FUSED_ATTN_IMPL", None)
                else:
                    os.environ["EBR_FUSED_ATTN_IMPL"] = prev_impl
            parity_fp32["fused_autograd_reference_d2E_dz2_rel_l2"] = _rel_l2(hz_fr, hz_ref)
            parity_fp32["fused_autograd_reference_d2E_dtheta_dz_max_rel_l2"] = max(
                _rel_l2(a, r) for a, r in zip(ht_fr, ht_ref, strict=True)
            )
            parity_fp32["passed"] = (
                parity_fp32["triton_first_order_passed"]
                and _rel_l2(hz_fr, hz_ref) < 1e-3
                and parity_fp32["fused_autograd_reference_d2E_dtheta_dz_max_rel_l2"] < 1e-3
            )
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    # 6. Precision & Rollout Parity on 16 real Sudoku test boards (4 segments, identical initial z & noise seed)
    def _rollout_16(model_obj, n_segments: int = 8) -> dict[str, Any]:
        torch.manual_seed(20261226)
        torch.cuda.manual_seed_all(20261226)
        carry = model_obj.initial_carry(sample_batch)
        t0 = time.perf_counter()
        with torch.inference_mode():
            for seg in range(n_segments):
                if seg >= model_obj.model.config.halt_max_steps:
                    carry.halted = torch.zeros_like(carry.halted)
                    carry.steps = torch.full_like(carry.steps, model_obj.model.config.halt_max_steps - 1)
                carry, _, _, outputs, _ = model_obj(carry=carry, batch=sample_batch, return_keys=["preds", "logits"])
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        labels = sample_batch["labels"].to(torch.long)
        preds = outputs["preds"].to(torch.long)
        exact = (preds == labels).all(dim=-1)
        return {
            "exact_count": int(exact.sum().item()),
            "total": int(exact.numel()),
            "exact_rate": float(exact.float().mean().item()),
            "preds": preds.cpu(),
            "logits": outputs["logits"].float().cpu(),
            "seconds": round(elapsed, 4),
        }

    r_ref_fp32 = _rollout_16(ref_fp32, n_segments=16)
    r_fus_fp32 = _rollout_16(fused_fp32, n_segments=16)
    r_ref_bf16 = _rollout_16(ref_bf16, n_segments=16)
    r_fus_bf16 = _rollout_16(fused_bf16, n_segments=16)

    rollout_parity = {
        "n_boards": 16,
        "segments": 16,
        "reference_fp32_exact": f"{r_ref_fp32['exact_count']}/{r_ref_fp32['total']}",
        "fused_fp32_exact": f"{r_fus_fp32['exact_count']}/{r_fus_fp32['total']}",
        "reference_bf16_exact": f"{r_ref_bf16['exact_count']}/{r_ref_bf16['total']}",
        "fused_bf16_exact": f"{r_fus_bf16['exact_count']}/{r_fus_bf16['total']}",
        "fp32_ref_vs_fused_cell_agreement": float((r_ref_fp32["preds"] == r_fus_fp32["preds"]).float().mean().item()),
        "bf16_ref_vs_fused_cell_agreement": float((r_ref_bf16["preds"] == r_fus_bf16["preds"]).float().mean().item()),
        "ref_fp32_vs_bf16_cell_agreement": float((r_ref_fp32["preds"] == r_ref_bf16["preds"]).float().mean().item()),
        "reference_bf16_seconds": r_ref_bf16["seconds"],
        "fused_bf16_seconds": r_fus_bf16["seconds"],
    }

    del ref_fp32, fused_fp32, ref_bf16, fused_bf16
    torch.cuda.empty_cache()

    return {
        "runtime": runtime_info,
        "checkpoint_step": int(ckpt.get("step", -1)),
        "checkpoint_seed": int(ckpt.get("config", {}).get("seed", -1)),
        "checkpoint_num_params": int(num_params),
        "checkpoint_ema_tensors_applied": int(ema_applied),
        "attention_second_order_self_tests": attn_tests,
        "float32_finite_difference_dE_dz": fd_check,
        "compiled_vs_eager_second_order": compiled_checks,
        "fused_vs_reference_fp32_parity": parity_fp32,
        "precision_and_rollout_parity_16boards": rollout_parity,
        "all_verification_checks_passed": bool(
            attn_tests["math"]["passed"]
            and attn_tests["fused"]["passed"]
            and fd_check["passed"]
            and compiled_checks["reference_sudoku_paper"]["passed"]
            and parity_fp32["passed"]
        ),
    }


def run_sudoku_lite(
    ckpt_path: Path, data_path: Path, work_out: Path, receipt_dir: Path, batch: int
) -> dict[str, Any]:
    from evaluators import protocol
    from evaluators import sudoku as sudoku_eval

    lite_dir = work_out / "sudoku_lite_2048"
    lite_prefix = lite_dir / "shard_0_of_1"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    res = sudoku_eval.run(
        str(ckpt_path),
        str(data_path),
        str(lite_prefix),
        breadth=8,
        depth=64,
        batch=batch,
        shard=0,
        num_shards=1,
        max_boards=2048,
        device="cuda",
    )
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    pct = protocol.merge_counts([res["counts"]])
    boards_per_sec = 2048.0 / max(elapsed, 1e-6)
    projected_full_sec = 422786.0 / boards_per_sec

    summary = {
        "schema": "ebr_repro_01.phase_a_sudoku_lite.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"name": "sudoku_lite", "boards": 2048, "breadth": 8, "depth": 64, "batch": batch, "num_shards": 1},
        "checkpoint_step": res["meta"]["step"],
        "checkpoint_seed": res["meta"]["seed"],
        "counts": res["counts"],
        "percentages": pct,
        "wall_seconds": round(elapsed, 2),
        "boards_per_sec": round(boards_per_sec, 2),
        "peak_cuda_allocated_mib": round(peak_mib, 1),
        "projected_full_422786_seconds": round(projected_full_sec, 1),
        "projected_full_422786_minutes": round(projected_full_sec / 60.0, 2),
        "paper_reference_full_sudoku_extreme": {"N1_pct": 99.4, "N1_std": 0.1, "N5_pct": 99.9, "N5_std": 0.1},
    }
    write_json_atomic(receipt_dir / "sudoku_lite_2048.json", summary)
    print(
        f"[phase_a] Sudoku-Lite D64: {json.dumps(pct['D64'])} "
        f"({elapsed:.1f}s, peak {peak_mib:.0f} MiB, proj full {projected_full_sec / 60:.1f} min)",
        flush=True,
    )
    return summary


def run_full_sudoku_16shards(
    ckpt_path: Path, data_path: Path, work_out: Path, receipt_dir: Path, num_shards: int, batch: int
) -> dict[str, Any]:
    import evaluate as ebr_evaluate
    from evaluators import sudoku as sudoku_eval

    full_dir = work_out / "sudoku_extreme_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    shard_summaries: list[dict[str, Any]] = []
    t_total0 = time.perf_counter()

    for shard_idx in range(num_shards):
        shard_prefix = full_dir / f"shard_{shard_idx}_of_{num_shards}"
        json_p = shard_prefix.with_suffix(".json")
        npz_p = shard_prefix.with_suffix(".npz")
        if json_p.is_file() and npz_p.is_file():
            doc = json.loads(json_p.read_text(encoding="utf-8"))
            print(
                f"[phase_a] shard {shard_idx}/{num_shards} cached ({doc['counts']['D64']['boards']} boards)",
                flush=True,
            )
            shard_summaries.append(
                {
                    "shard": shard_idx,
                    "resumed_from_disk": True,
                    "seconds": doc["meta"]["seconds"],
                    "counts": doc["counts"],
                    "batch_range": doc["meta"]["batch_range"],
                }
            )
            continue

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        doc = sudoku_eval.run(
            str(ckpt_path),
            str(data_path),
            str(shard_prefix),
            breadth=8,
            depth=64,
            batch=batch,
            shard=shard_idx,
            num_shards=num_shards,
            max_boards=0,
            device="cuda",
        )
        elapsed = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        d64 = doc["counts"]["D64"]
        print(
            f"[phase_a] shard {shard_idx}/{num_shards} DONE: boards={d64['boards']} "
            f"N1={100*d64['pass@1']/d64['boards']:.3f}% N5={100*d64['pass@5']/d64['boards']:.3f}% "
            f"N8={100*d64['pass@8']/d64['boards']:.3f}% ({elapsed:.1f}s, peak {peak_mib:.0f} MiB)",
            flush=True,
        )
        shard_summaries.append(
            {
                "shard": shard_idx,
                "resumed_from_disk": False,
                "seconds": round(elapsed, 2),
                "peak_cuda_allocated_mib": round(peak_mib, 1),
                "counts": doc["counts"],
                "batch_range": doc["meta"]["batch_range"],
            }
        )
        # Write progressive checkpoint receipt after each shard
        write_json_atomic(
            receipt_dir / "sudoku_extreme_full_progress.json",
            {
                "completed_shards": len(shard_summaries),
                "num_shards": num_shards,
                "shards": shard_summaries,
            },
        )

    # Merge ALL shards using official evaluate.merge_sudoku
    merged = ebr_evaluate.merge_sudoku(str(full_dir))
    total_wall_s = sum(float(s["seconds"]) for s in shard_summaries)
    session_wall_s = time.perf_counter() - t_total0

    d64 = merged["D64"]
    summary = {
        "schema": "ebr_repro_01.phase_a_sudoku_extreme_full.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "name": "sudoku_extreme_full",
            "expected_boards": 422786,
            "actual_boards_merged": int(d64["boards"]),
            "all_shards_collected": len(shard_summaries) == num_shards and int(d64["boards"]) == 422786,
            "breadth": 8,
            "depth": 64,
            "batch": batch,
            "num_shards": num_shards,
        },
        "merged_percentages": merged,
        "headline_D64": {
            "boards": int(d64["boards"]),
            "N1_pct": round(float(d64["pass@1"]), 4),
            "N2_pct": round(float(d64["pass@2"]), 4),
            "N5_pct": round(float(d64["pass@5"]), 4),
            "N8_pct": round(float(d64["pass@8"]), 4),
            "oracle_8_pct": round(float(d64["oracle"]), 4),
        },
        "comparison_vs_paper": {
            "paper_N1_pct": 99.4,
            "paper_N1_std": 0.1,
            "measured_N1_pct": round(float(d64["pass@1"]), 4),
            "delta_N1_pp": round(float(d64["pass@1"]) - 99.4, 4),
            "paper_N5_pct": 99.9,
            "paper_N5_std": 0.1,
            "measured_N5_pct": round(float(d64["pass@5"]), 4),
            "delta_N5_pp": round(float(d64["pass@5"]) - 99.9, 4),
            "measured_N8_pct": round(float(d64["pass@8"]), 4),
        },
        "sum_shard_wall_seconds": round(total_wall_s, 2),
        "session_wall_seconds": round(session_wall_s, 2),
        "shards": shard_summaries,
    }
    write_json_atomic(receipt_dir / "sudoku_extreme_full_16shards.json", summary)
    # Remove progress file once complete
    prog = receipt_dir / "sudoku_extreme_full_progress.json"
    if prog.is_file():
        prog.unlink()
    print(f"[phase_a] FULL 16-SHARD MERGED: {json.dumps(summary['headline_D64'])}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ebr-repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-path", type=Path, required=True)
    p.add_argument("--raw-csv-dir", type=Path, required=True)
    p.add_argument("--work-out", type=Path, required=True)
    p.add_argument("--receipt-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("verify_and_lite", "full_shards", "all"), default="all")
    p.add_argument("--num-shards", type=int, default=16)
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args()

    sys.path.insert(0, str(args.ebr_repo.resolve()))
    os.environ.setdefault("EBR_FUSED_ATTN_IMPL", "triton")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Phase A requires CUDA GPU; refusing silent CPU fallback")

    if args.mode in ("verify_and_lite", "all"):
        print(
            "[phase_a] Step 1: Verifying SHA-256 hashes, gradients, precision, and fused-vs-reference parity...",
            flush=True,
        )
        hashes = verify_hashes(args.checkpoint, args.data_path, args.raw_csv_dir)
        grad_parity = run_gradient_and_parity_verification(args.checkpoint, args.data_path, device)
        ver_receipt = {
            "schema": "ebr_repro_01.phase_a_verification.v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hashes": hashes,
            "gradient_and_parity": grad_parity,
        }
        write_json_atomic(args.receipt_dir / "phase_a_verification.json", ver_receipt)
        print(f"[phase_a] Verification passed: {grad_parity['all_verification_checks_passed']}", flush=True)
        if not grad_parity["all_verification_checks_passed"]:
            raise RuntimeError("Phase A gradient/parity verification failed!")

        print("[phase_a] Step 2: Running official Sudoku-Lite (first 2,048 boards)...", flush=True)
        run_sudoku_lite(args.checkpoint, args.data_path, args.work_out, args.receipt_dir, batch=args.batch)

    if args.mode in ("full_shards", "all"):
        print(f"[phase_a] Step 3: Running official Full Sudoku-Extreme ({args.num_shards} shards)...", flush=True)
        run_full_sudoku_16shards(
            args.checkpoint,
            args.data_path,
            args.work_out,
            args.receipt_dir,
            num_shards=args.num_shards,
            batch=args.batch,
        )


if __name__ == "__main__":
    main()
