"""DG-CUDA-04F: Native rank-one residual causal steering gym for Aleph Direct-A (BPD/VPD).

Strictly inference-only post-block-output steering:
- Applies additive rank-one writes directly inside native functional Direct-A forward
  (schedule(2, 1), 24 executed visits), without mutating model weights, attention masks, or KV semantics.
- Independently verifies external Phase E basis SHA-256, keys, dimension, finiteness, and unit norm.
- Matches cumulative per-token physical displacement across single-visit and shared two-visit arms.
- Enforces causal prompt-only / explicitly-labeled eligibility masks (never future-label-gated).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from continuation_checkpoint import sha256_file
from phase_e_extraction import (
    EXPECTED_SCHEDULE,
    freeze_dev_panel_packs,
    load_inference_weights_only,
)
from real_data_continuation import FROZEN_TOKENIZER_SHA256, ROOT, _ensure_native_paths
from reasoning_gym import build_family_disjoint_gym, paired_family_bootstrap, verify_task_answer

GIB = 2**30
PRIORITY_BASIS_KEYS = (
    "bpd_core_b2_delta",
    "bpd_core_b10_delta",
    "vpd_input_shell_b0",
    "vpd_output_shell_b13",
)
FIXED_DEPTH_BLOCKS = frozenset({0, 11, 12, 13})
RECURRENT_CORE_BLOCKS = frozenset(range(1, 11))
VALID_EPSILONS = (0.0, 0.005, 0.01, 0.02)
RANDOM_SHAM_SEEDS = (20261211, 20261212, 20261213, 20261214)

# Frozen Phase E baseline residual RMS scales from 401.05M Muon-zero child on dev_panel_gold
CHILD_401M_SITE_RMS: dict[tuple[int, int], float] = {
    (0, 1): 67.068032,
    (2, 1): 109.093288,
    (2, 2): 196.127289,
    (10, 1): 180.221488,
    (10, 2): 331.258088,
    (13, 1): 472.331032,
}


@dataclass(frozen=True)
class VisitWrite:
    """One additive rank-one residual write at an exact (physical_block, visit)."""

    physical_block: int
    visit: int
    amplitude: float  # signed physical L2 write norm per eligible token
    direction: torch.Tensor  # FP32 unit vector of shape (d,)


@dataclass(frozen=True)
class InterventionPlan:
    """Validated collection of post-block-output writes with matched cumulative budget."""

    name: str
    basis_key: str
    sign: int
    epsilon: float
    total_physical_budget: float
    writes: tuple[VisitWrite, ...]

    def writes_by_key(self) -> dict[tuple[int, int], VisitWrite]:
        return {(w.physical_block, w.visit): w for w in self.writes}


def load_verified_direction_basis(
    basis_path: Path,
    *,
    expected_sha256: str,
    expected_dim: int = 2048,
    required_keys: tuple[str, ...] = PRIORITY_BASIS_KEYS,
) -> dict[str, torch.Tensor]:
    """Load and cryptographically verify an external Phase E direction basis."""
    if not expected_sha256 or len(expected_sha256) != 64:
        raise ValueError("full 64-hex independent expected_sha256 required for basis file")
    basis_path = Path(basis_path).resolve()
    if basis_path.is_relative_to(ROOT) and (ROOT / ".git").exists():
        raise ValueError(f"basis file must reside outside Git checkout: {basis_path}")
    if not basis_path.exists():
        raise FileNotFoundError(f"basis file missing: {basis_path}")
    got_sha = sha256_file(basis_path)
    if got_sha != expected_sha256:
        raise ValueError(f"basis sha256 mismatch: {got_sha} != {expected_sha256}")

    raw = torch.load(basis_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError("basis payload must be a dict[str, Tensor]")
    out: dict[str, torch.Tensor] = {}
    for k in required_keys:
        if k not in raw:
            raise ValueError(f"missing required basis key: {k}")
    for k, vec in raw.items():
        if not isinstance(vec, torch.Tensor) or vec.ndim != 1 or vec.shape[0] != expected_dim:
            raise ValueError(f"invalid direction shape for {k}: {getattr(vec, 'shape', None)} != ({expected_dim},)")
        v = vec.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(v).all()):
            raise FloatingPointError(f"nonfinite direction vector for {k}")
        norm = float(v.norm().item())
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise ValueError(f"direction vector {k} not unit norm: {norm}")
        out[k] = v / norm
    return out


def make_random_unit_direction(dim: int, *, seed: int) -> torch.Tensor:
    """Deterministic isotropic FP32 unit vector for norm-matched random sham controls."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    v = torch.randn((dim,), generator=gen, dtype=torch.float32)
    return v / v.norm().clamp(min=1e-12)


def build_intervention_plan(
    *,
    name: str,
    basis_key: str,
    physical_block: int,
    visits: tuple[int, ...],
    direction: torch.Tensor,
    epsilon: float,
    sign: int,
    baseline_scale: float,
) -> InterventionPlan:
    """Build a single-visit or shared two-visit rank-one plan with exact cumulative physical displacement."""
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError(f"invalid epsilon: {epsilon}")
    if not math.isfinite(baseline_scale) or baseline_scale <= 0.0:
        raise ValueError(f"invalid baseline_scale: {baseline_scale}")
    if not visits or len(set(visits)) != len(visits):
        raise ValueError(f"invalid or duplicate visits: {visits}")
    for v in visits:
        if physical_block in FIXED_DEPTH_BLOCKS and v != 1:
            raise ValueError(f"fixed-depth block {physical_block} only has visit 1, got visit {v}")
        if physical_block in RECURRENT_CORE_BLOCKS and v not in (1, 2):
            raise ValueError(f"core block {physical_block} only has visits 1 or 2, got visit {v}")
        if physical_block not in FIXED_DEPTH_BLOCKS and physical_block not in RECURRENT_CORE_BLOCKS:
            raise ValueError(f"physical_block {physical_block} out of range 0..13")

    d = direction.detach().to(device="cpu", dtype=torch.float32)
    if d.ndim != 1:
        raise ValueError(f"direction must be 1D, got shape {tuple(d.shape)}")
    n = float(d.norm().item())
    if not math.isfinite(n) or n <= 1e-8:
        raise ValueError("zero-norm or nonfinite direction vector rejected")
    u = d / n

    total_budget = float(epsilon * baseline_scale)
    per_visit_mag = total_budget / float(len(visits))
    writes = tuple(
        VisitWrite(
            physical_block=physical_block,
            visit=v,
            amplitude=float(sign) * per_visit_mag,
            direction=u,
        )
        for v in visits
    )
    return InterventionPlan(
        name=name,
        basis_key=basis_key,
        sign=sign,
        epsilon=epsilon,
        total_physical_budget=total_budget,
        writes=writes,
    )


def make_steered_native_forward(
    net: torch.nn.Module,
    plan: InterventionPlan | None,
    *,
    return_logits: bool = False,
) -> Any:
    """Native functional Direct-A forward with exact post-block-output rank-one steering.

    Never mutates stored parameters, attention masks, or KV semantics.
    Applies writes ONLY on tokens where `eligibility_mask` is True.
    """
    _ensure_native_paths()
    from packing import sdpa_mask
    from restart import schedule
    from tpu_backend import _tpu_block_op, _tpu_head_loss_op

    writes_map = plan.writes_by_key() if plan is not None else {}

    def _steered_fwd(
        ids: torch.Tensor,
        pos: torch.Tensor,
        seg: torch.Tensor,
        y: torch.Tensor | None,
        *,
        eligibility_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        if ids.ndim != 2:
            raise ValueError(f"ids must be 2D (B, T), got {tuple(ids.shape)}")
        b, t = ids.shape
        em = eligibility_mask.to(device=ids.device, dtype=torch.bool)
        if em.ndim == 1:
            em = em.unsqueeze(0)
        if em.shape != (b, t):
            raise ValueError(f"eligibility_mask shape {tuple(em.shape)} != (B, T) {(b, t)}")

        with torch.no_grad():
            h = net.embed(ids).float()
            mask = sdpa_mask(seg)
            visit_counts: dict[int, int] = {}
            executed: list[tuple[int, int]] = []
            applied: list[dict[str, Any]] = []
            cumulative_realized = 0.0
            max_unaffected = 0.0

            for blk_idx in schedule(2, 1):
                blk = net.blocks[blk_idx]
                h = _tpu_block_op(
                    h,
                    pos,
                    mask,
                    blk.n1,
                    blk.q.weight,
                    blk.kp.weight,
                    blk.v.weight,
                    blk.o.weight,
                    blk.n2,
                    blk.gate.weight,
                    blk.up.weight,
                    blk.down.weight,
                    blk.h,
                    blk.kv,
                    blk.k,
                )
                vis = visit_counts.get(blk_idx, 0) + 1
                visit_counts[blk_idx] = vis
                executed.append((blk_idx, vis))

                wspec = writes_map.get((blk_idx, vis))
                if wspec is not None and wspec.amplitude != 0.0:
                    if wspec.direction.shape[0] != h.shape[-1]:
                        raise ValueError(
                            f"direction dim {wspec.direction.shape[0]} != hidden dim {h.shape[-1]}"
                        )
                    h_pre = h
                    u_dev = wspec.direction.to(device=h.device, dtype=h.dtype)
                    delta = (wspec.amplitude * u_dev).view(1, 1, -1) * em.unsqueeze(-1).to(h.dtype)
                    h = h_pre + delta
                    diff = (h - h_pre).float()
                    diff_norms = diff.norm(dim=-1)
                    elig_cnt = int(em.sum().item())
                    mean_realized = float(diff_norms[em].mean().item()) if elig_cnt > 0 else 0.0
                    unaff_max = float(diff_norms[~em].max().item()) if elig_cnt < (b * t) else 0.0
                    max_unaffected = max(max_unaffected, unaff_max)
                    cumulative_realized += mean_realized
                    applied.append(
                        {
                            "physical_block": blk_idx,
                            "visit": vis,
                            "signed_amplitude": wspec.amplitude,
                            "eligible_tokens": elig_cnt,
                            "realized_mean_l2": mean_realized,
                            "max_unaffected_l2": unaff_max,
                        }
                    )

            loss_val = _tpu_head_loss_op(h, net.norm, net.embed.weight, y) if y is not None else None
            logits_val = None
            if return_logits:
                hn = net.norm(h).to(net.embed.weight.dtype)
                logits_val = torch.nn.functional.linear(hn, net.embed.weight).float()

            receipt = {
                "executed_visit_count": len(executed),
                "schedule_exact": tuple(b_ for b_, _ in executed) == EXPECTED_SCHEDULE,
                "applied_writes": applied,
                "cumulative_realized_l2": cumulative_realized,
                "max_unaffected_token_l2": max_unaffected,
            }
            return loss_val, logits_val, receipt

    return _steered_fwd


def build_f1_pilot_plans(
    basis: dict[str, torch.Tensor],
    *,
    epsilon: float = 0.01,
    site_rms: dict[tuple[int, int], float] = CHILD_401M_SITE_RMS,
) -> list[InterventionPlan]:
    """Construct the bounded Phase F1 causal NLL pilot matrix (zero, +/- primary sites, 1v vs 2v, 4 random shams)."""
    plans: list[InterventionPlan] = []
    # Zero control
    plans.append(
        build_intervention_plan(
            name="zero_control",
            basis_key="bpd_core_b2_delta",
            physical_block=2,
            visits=(1,),
            direction=basis["bpd_core_b2_delta"],
            epsilon=0.0,
            sign=1,
            baseline_scale=site_rms[(2, 1)],
        )
    )

    # Matched cumulative physical displacement for b2 arms: use b2_v1 RMS as common reference scale
    # so b2_v1, b2_v2, and b2_shared_v1v2 deliver the EXACT same cumulative per-token physical L2 norm!
    b2_scale = site_rms[(2, 1)]
    b10_scale = site_rms[(10, 1)]
    b0_scale = site_rms[(0, 1)]
    b13_scale = site_rms[(13, 1)]

    arm_defs = [
        ("b2_v1", "bpd_core_b2_delta", 2, (1,), b2_scale),
        ("b2_v2", "bpd_core_b2_delta", 2, (2,), b2_scale),
        ("b2_shared_v1v2", "bpd_core_b2_delta", 2, (1, 2), b2_scale),
        ("b10_v1", "bpd_core_b10_delta", 10, (1,), b10_scale),
        ("b10_shared_v1v2", "bpd_core_b10_delta", 10, (1, 2), b10_scale),
        ("b0_v1", "vpd_input_shell_b0", 0, (1,), b0_scale),
        ("b13_v1", "vpd_output_shell_b13", 13, (1,), b13_scale),
    ]
    for tag, bkey, blk, visits, scale in arm_defs:
        u = basis[bkey]
        for sgn, sname in ((+1, "pos"), (-1, "neg")):
            plans.append(
                build_intervention_plan(
                    name=f"{tag}_{sname}",
                    basis_key=bkey,
                    physical_block=blk,
                    visits=visits,
                    direction=u,
                    epsilon=epsilon,
                    sign=sgn,
                    baseline_scale=scale,
                )
            )
        # 4 norm-matched random shams on primary sites (b2_v1, b2_shared_v1v2, b10_v1, b0_v1, b13_v1)
        if tag in ("b2_v1", "b2_shared_v1v2", "b10_v1", "b0_v1", "b13_v1"):
            for r_i, seed in enumerate(RANDOM_SHAM_SEEDS):
                ru = make_random_unit_direction(u.shape[0], seed=seed + blk * 100 + len(visits))
                plans.append(
                    build_intervention_plan(
                        name=f"{tag}_rand{r_i}",
                        basis_key=f"random_seed_{seed}",
                        physical_block=blk,
                        visits=visits,
                        direction=ru,
                        epsilon=epsilon,
                        sign=1,
                        baseline_scale=scale,
                    )
                )
    return plans


def run_f1_pilot(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Phase F1 bounded causal NLL pilot on the 8 reserved development diagnostic packs."""
    _ensure_native_paths()
    from colab10m_xla import tensors
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from restart import Aleph
    from run_cuda02 import host_available
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model

    backend = LocalCUDABackend()
    cap = int(args.gpu_cap_gib * GIB)
    reserve = args.host_reserve_gib * GIB
    torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(min(20, os.cpu_count() or 1))

    t0 = time.monotonic()
    deadline = t0 + args.wall_seconds

    def guard() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("wall cap reached")
        h = host_available()
        if min(h["available_physical"], h.get("available_commit", float("inf"))) < reserve:
            raise MemoryError("host reserve exhausted")
        if torch.cuda.memory_reserved(0) > cap:
            raise MemoryError("CUDA allocator cap exceeded")

    basis = load_verified_direction_basis(args.basis_pt, expected_sha256=args.expected_basis_sha256)
    all_packs, panel_meta = freeze_dev_panel_packs(
        args.dev_base, args.dev_index, args.expected_dev_index_sha256, packs_per_lane=8
    )
    # Strictly use the 8 previously reserved diagnostic packs (pack_idx 6 & 7 per lane)
    diag_packs = [x for x in all_packs if x["split_role"] == "reserved_causal_holdout"]
    assert len(diag_packs) == 8, f"expected 8 diagnostic packs, got {len(diag_packs)}"

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    ckpt_meta = load_inference_weights_only(
        args.ckpt_dir,
        net,
        expected_manifest_sha256=args.expected_ckpt_sha256,
        expected_recipe_sha256=args.expected_recipe_sha256,
    )
    prepare_tpu_working_model(net, backend.device)
    net.eval()

    # Verify exact zero-write parity against uninstrumented native forward
    uninst_fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=False)
    plans = build_f1_pilot_plans(basis, epsilon=args.epsilon)

    # Pre-stage tensors for the 8 packs on device
    staged = []
    for item in diag_packs:
        ids, docpos, seg, y = tensors(item["pack"], backend.device, 2048)
        # Nonpadding causal eligibility mask (does NOT depend on future target identity)
        nonpad_mask = seg >= 0
        staged.append((item, ids, docpos, seg, y, nonpad_mask))

    uninst_losses = []
    with torch.no_grad():
        for _, ids, docpos, seg, y, _ in staged:
            uninst_losses.append(float(uninst_fwd(ids, docpos, seg, y).detach().cpu()))

    arm_results: dict[str, Any] = {}
    for plan in plans:
        guard()
        fwd = make_steered_native_forward(net, plan, return_logits=False)
        t_a = time.monotonic()
        per_pack = []
        per_lane_sum: dict[str, float] = {}
        per_lane_lbl: dict[str, int] = {}
        realized_l2s = []
        max_unaff = 0.0
        for p_i, (item, ids, docpos, seg, y, nonpad_mask) in enumerate(staged):
            loss_t, _, rec = fwd(ids, docpos, seg, y, eligibility_mask=nonpad_mask)
            assert rec["schedule_exact"] and rec["executed_visit_count"] == 24
            loss_v = float(loss_t.detach().cpu())
            if plan.name == "zero_control":
                diff = abs(loss_v - uninst_losses[p_i])
                if diff > 1e-6:
                    raise RuntimeError(f"zero-write parity failed on pack {p_i}: {diff}")
            ln = item["lane"]
            per_lane_sum[ln] = per_lane_sum.get(ln, 0.0) + loss_v
            per_lane_lbl[ln] = per_lane_lbl.get(ln, 0) + item["labels"]
            realized_l2s.append(rec["cumulative_realized_l2"])
            max_unaff = max(max_unaff, rec["max_unaffected_token_l2"])
            per_pack.append(
                {
                    "lane": ln,
                    "pack_idx": item["pack_idx"],
                    "labels": item["labels"],
                    "nll": loss_v / max(item["labels"], 1),
                }
            )
        overall_nll = sum(per_lane_sum.values()) / max(sum(per_lane_lbl.values()), 1)
        arm_results[plan.name] = {
            "basis_key": plan.basis_key,
            "sign": plan.sign,
            "epsilon": plan.epsilon,
            "target_cumulative_l2": plan.total_physical_budget,
            "realized_cumulative_l2": sum(realized_l2s) / max(len(realized_l2s), 1),
            "max_unaffected_token_l2": max_unaff,
            "overall_nll": overall_nll,
            "per_lane_nll": {ln: per_lane_sum[ln] / max(per_lane_lbl[ln], 1) for ln in sorted(per_lane_sum)},
            "per_pack": per_pack,
            "seconds": round(time.monotonic() - t_a, 3),
        }

    zero_nll = arm_results["zero_control"]["overall_nll"]
    zero_lanes = arm_results["zero_control"]["per_lane_nll"]
    for row in arm_results.values():
        row["delta_vs_zero"] = row["overall_nll"] - zero_nll
        row["max_lane_regression"] = max(row["per_lane_nll"][ln] - zero_lanes[ln] for ln in zero_lanes)
        row["passes_retention_veto_0.02"] = row["max_lane_regression"] <= 0.02
        row["passes_practical_0.005"] = (row["delta_vs_zero"] <= -0.005) and row["passes_retention_veto_0.02"]

    out = {
        "schema": "aleph.dg-cuda-04f.f1-pilot.v1",
        "diagnostic_only_not_confirmation": True,
        "checkpoint": ckpt_meta,
        "basis_sha256": args.expected_basis_sha256,
        "panel_replay_sha256": panel_meta["replay_sha256"],
        "diagnostic_pack_count": len(diag_packs),
        "epsilon": args.epsilon,
        "eligibility_mask": "nonpadding_causal_all_tokens",
        "zero_vs_uninstrumented_exact": True,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(backend.device)),
        "host_peak_rss_kib": host_peak_rss_kib(),
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "arms": arm_results,
    }
    del net
    torch.cuda.empty_cache()
    return out


def _score_candidate_logprob(
    fwd: Any,
    prompt_ids: list[int],
    cand_ids: list[int],
    device: torch.device,
) -> float:
    """Deterministic prompt-only-steered log-probability of a candidate completion (zero future-label gating)."""
    full = prompt_ids + cand_ids
    t = len(full)
    ids = torch.tensor([full], dtype=torch.long, device=device)
    pos = torch.arange(t, dtype=torch.long, device=device).unsqueeze(0)
    seg = torch.zeros((1, t), dtype=torch.long, device=device)
    # Prompt-only causal eligibility mask: ONLY prompt positions are steered
    elig = torch.zeros((1, t), dtype=torch.bool, device=device)
    elig[0, : len(prompt_ids)] = True
    _, logits, rec = fwd(ids, pos, seg, None, eligibility_mask=elig)
    assert rec["schedule_exact"] and rec["executed_visit_count"] == 24
    assert logits is not None
    logp = torch.log_softmax(logits[0], dim=-1)
    total = 0.0
    p_len = len(prompt_ids)
    for k, tok_id in enumerate(cand_ids):
        total += float(logp[p_len - 1 + k, tok_id].item())
    return total


def run_f2_dev_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Phase F2 development baseline solvability & causal sweep (confirmation split stays sealed)."""
    _ensure_native_paths()
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from restart import Aleph
    from run_cuda02 import host_available
    from tokenizers import Tokenizer
    from tpu_backend import prepare_tpu_working_model

    tok_sha = sha256_file(args.tokenizer_json)
    if tok_sha != FROZEN_TOKENIZER_SHA256:
        raise ValueError(f"tokenizer sha256 mismatch: {tok_sha} != {FROZEN_TOKENIZER_SHA256}")
    tok = Tokenizer.from_file(str(args.tokenizer_json))

    backend = LocalCUDABackend()
    cap = int(args.gpu_cap_gib * GIB)
    reserve = args.host_reserve_gib * GIB
    torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(min(20, os.cpu_count() or 1))

    t0 = time.monotonic()
    deadline = t0 + args.wall_seconds

    def guard() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("wall cap reached")
        h = host_available()
        if min(h["available_physical"], h.get("available_commit", float("inf"))) < reserve:
            raise MemoryError("host reserve exhausted")
        if torch.cuda.memory_reserved(0) > cap:
            raise MemoryError("CUDA allocator cap exceeded")

    basis = load_verified_direction_basis(args.basis_pt, expected_sha256=args.expected_basis_sha256)
    splits, gym_sha = build_family_disjoint_gym()
    dev_tasks = splits["development"]  # 36 tasks (18 disjoint families); confirmation split stays sealed

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    ckpt_meta = load_inference_weights_only(
        args.ckpt_dir,
        net,
        expected_manifest_sha256=args.expected_ckpt_sha256,
        expected_recipe_sha256=args.expected_recipe_sha256,
    )
    prepare_tpu_working_model(net, backend.device)
    net.eval()

    all_plans = build_f1_pilot_plans(basis, epsilon=args.epsilon)
    f2_keep = {
        "zero_control",
        "b2_v1_pos",
        "b2_v1_neg",
        "b2_shared_v1v2_pos",
        "b2_shared_v1v2_neg",
        "b10_v1_pos",
        "b10_v1_neg",
        "b0_v1_pos",
        "b13_v1_pos",
        "b13_v1_neg",
        "b2_v1_rand0",
        "b2_v1_rand1",
        "b2_v1_rand2",
        "b2_v1_rand3",
        "b13_v1_rand0",
        "b13_v1_rand1",
        "b13_v1_rand2",
        "b13_v1_rand3",
    }
    plans = [pl for pl in all_plans if pl.name in f2_keep]

    # Pre-tokenize development tasks once
    tok_tasks = []
    for task in dev_tasks:
        p_ids = tok.encode(task.prompt).ids
        c_map = {c: tok.encode(" " + c).ids for c in task.candidates}
        tok_tasks.append((task, p_ids, c_map))

    arm_stats: dict[str, Any] = {}
    fam_scores_by_arm: dict[str, dict[str, float]] = {}
    for plan in plans:
        guard()
        fwd = make_steered_native_forward(net, plan, return_logits=True)
        t_a = time.monotonic()
        by_type_ok: dict[str, list[int]] = {}
        by_fam_ok: dict[str, list[int]] = {}
        correct_total = 0
        for task, p_ids, c_map in tok_tasks:
            best_c = max(c_map, key=lambda c: _score_candidate_logprob(fwd, p_ids, c_map[c], backend.device))
            ok = int(verify_task_answer(task, best_c))
            correct_total += ok
            by_type_ok.setdefault(task.task_type, []).append(ok)
            by_fam_ok.setdefault(task.family_id, []).append(ok)
        fam_acc = {f: sum(v) / float(len(v)) for f, v in by_fam_ok.items()}
        fam_scores_by_arm[plan.name] = fam_acc
        arm_stats[plan.name] = {
            "accuracy": correct_total / float(len(dev_tasks)),
            "correct": correct_total,
            "total": len(dev_tasks),
            "by_task_type": {k: sum(v) / float(len(v)) for k, v in sorted(by_type_ok.items())},
            "seconds": round(time.monotonic() - t_a, 2),
        }

    zero_fam = fam_scores_by_arm["zero_control"]
    zero_acc = arm_stats["zero_control"]["accuracy"]
    for name, row in arm_stats.items():
        row["vs_zero_bootstrap"] = paired_family_bootstrap(fam_scores_by_arm[name], zero_fam)

    best_sham_name = max(
        (n for n in arm_stats if "_rand" in n),
        key=lambda n: arm_stats[n]["accuracy"],
    )
    best_real_name = max(
        (n for n in arm_stats if n != "zero_control" and "_rand" not in n),
        key=lambda n: arm_stats[n]["accuracy"],
    )
    best_vs_zero = arm_stats[best_real_name]["vs_zero_bootstrap"]
    best_vs_sham = paired_family_bootstrap(fam_scores_by_arm[best_real_name], fam_scores_by_arm[best_sham_name])

    if zero_acc <= 0.05 or zero_acc >= 0.95:
        verdict = "ADD_FRESH_ROOTS"
    elif best_vs_zero["passes_10pp_and_ci"] and best_vs_sham["passes_10pp_and_ci"]:
        verdict = "READY_FOR_CONFIRMATION_GATE"
    else:
        verdict = "NO_CAUSAL_GAIN"

    out = {
        "schema": "aleph.dg-cuda-04f.f2-dev.v1",
        "confirmation_split_sealed": True,
        "gym_sha256": gym_sha,
        "checkpoint": ckpt_meta,
        "basis_sha256": args.expected_basis_sha256,
        "epsilon": args.epsilon,
        "dev_tasks": len(dev_tasks),
        "dev_families": len(zero_fam),
        "baseline_zero_accuracy": zero_acc,
        "best_real_arm": best_real_name,
        "best_sham_arm": best_sham_name,
        "best_vs_zero": best_vs_zero,
        "best_vs_sham": best_vs_sham,
        "verdict": verdict,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(backend.device)),
        "host_peak_rss_kib": host_peak_rss_kib(),
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "arms": arm_stats,
    }
    del net
    torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    p.add_argument("--phase", choices=("f1_pilot", "f2_dev_eval"), required=True)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--expected-ckpt-sha256", required=True)
    p.add_argument("--expected-recipe-sha256", required=True)
    p.add_argument("--basis-pt", type=Path, required=True)
    p.add_argument("--expected-basis-sha256", required=True)
    p.add_argument("--dev-base", type=Path)
    p.add_argument("--dev-index", type=Path)
    p.add_argument("--expected-dev-index-sha256")
    p.add_argument("--tokenizer-json", type=Path)
    p.add_argument("--epsilon", type=float, default=0.01)
    p.add_argument("--gpu-cap-gib", type=float, default=12.5)
    p.add_argument("--host-reserve-gib", type=float, default=1.5)
    p.add_argument("--wall-seconds", type=int, default=900)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    if not (args.execute and args.outer_watchdog_confirmed and 0 < args.wall_seconds <= 1800):
        p.error("explicit bounded execution and independent watchdog required")
    if args.out_json.resolve().is_relative_to(ROOT):
        p.error("output must stay outside Git checkout")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    if args.phase == "f1_pilot":
        if not (args.dev_base and args.dev_index and args.expected_dev_index_sha256):
            p.error("f1_pilot requires --dev-base, --dev-index, --expected-dev-index-sha256")
        res = run_f1_pilot(args)
        args.out_json.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"[F1 COMPLETE] wall_s={res['total_wall_seconds']} "
            f"zero_nll={res['arms']['zero_control']['overall_nll']:.6f} arms={len(res['arms'])}",
            flush=True,
        )
    else:
        if not args.tokenizer_json:
            p.error("f2_dev_eval requires --tokenizer-json")
        res = run_f2_dev_eval(args)
        args.out_json.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"[F2 COMPLETE] wall_s={res['total_wall_seconds']} zero_acc={res['baseline_zero_accuracy']:.3f} "
            f"best={res['best_real_arm']} verdict={res['verdict']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
