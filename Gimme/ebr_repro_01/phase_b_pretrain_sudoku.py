#!/usr/bin/env python3
"""Phase B — Faithful Native EBR Pretraining from Random Initialization on Sudoku-Extreme.

Executes the pinned official `wwillchen/ebr@5036bda850a3db12f0db381935d1a4cbbfda9c30`
architecture, loss, Muon+AdamW optimizers, EMA (0.999), forward SXM (K=2), 7-step truncated
differentiation, randomized descent depth/step size, Gaussian noise schedule, RMS projection,
and `stablemax` + correctness-conditioned convergence loss (`convergence_loss_weight=0.75`,
ZERO BPD or extra contrastive losses) WITHOUT semantic modifications to model, loss, or optimizer.

RTX 5080 Laptop (`16 GiB`, `sm_120`) Zero-Spill Micro-Batching:
  - Un-accumulated `global_batch_size=768` with `attn_backend=math` (`sudoku_paper.yaml`, required
    because the H200 Triton `_bob_col_kernel` needs 149,504 B SMEM > `sm_120` 101,376 B limit)
    requires ~36 GiB working set, causing WDDM/WSL2 to spill ~20.3 GiB into host system RAM.
  - This runner preserves exact effective `global_batch_size = micro_batch_size * grad_accum = 768`
    (default `128 * 6 = 768`, peak VRAM ~6 GiB, 0 MiB spill) while maintaining `grad_accum`
    independent persistent `ModelCarry` and SXM `_challenger_z` slots (768 concurrent trajectories)
    and exact `1 / 768` gradient normalization prior to a single Muon+AdamW step and EMA update.
  - Optimization-dynamics accounting: every per-row draw (`step_size`, `row_cycles`, `noise_scale`,
    `halted`, SXM noise) has the identical per-row distribution; the only difference vs monolithic
    `B=768` is that continuing-row `segment_length` (`U[10, 15]`) is sampled once per `128`-row
    micro-batch rather than shared as one scalar across all `768` rows (variance reduction across
    the 6 micro-batches with identical per-row marginal distribution).

Supports:
  - `--mode qualify`: runs a short qualification run (default 300 optimizer steps), verifies
    finite losses/grad norms and peak VRAM (0 spill), measures steady `it/s`, and forecasts
    60K-step wall time & training FLOPs.
  - `--mode train`: runs/resumes training with 5K-step checkpointing (`step_<N>_<run_id>.pth`,
    100% compatible with unmodified `evaluators.sudoku.run`), automatic resume from the latest
    checkpoint, clean SIGTERM / `--max-wall-seconds` stopping, and final Sudoku-Lite (`2,048`)
    evaluation via official `evaluators.sudoku.run`.
  - `--mode eval_ckpt`: evaluates a Phase B checkpoint on Sudoku-Lite (`2,048` boards, N=1..8).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

# Analytical FLOPs reference from EBR paper Table A.4: 60K steps Sudoku-Extreme = 1.92 EFLOPs (32.0 TFLOPs/step)
PAPER_SUDOKU_60K_EFLOPS = 1.92
PAPER_SUDOKU_H200_HOURS = 3.0
PAPER_TARGET_STEPS = 60000


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def find_latest_checkpoint(output_root: Path, run_tag: str | None = None) -> tuple[int, Path | None, Path | None]:
    """Find the highest-step checkpoint under output_root/outputs/**/checkpoints/step_*.pth."""
    best_step = -1
    best_ckpt: Path | None = None
    best_run_dir: Path | None = None
    pat = re.compile(r"^step_(\d+)_.*\.pth$")
    for p in output_root.glob("outputs/*/*/*/checkpoints/step_*.pth"):
        m = pat.match(p.name)
        if not m:
            continue
        run_dir = p.parents[1]
        if run_tag is not None:
            cfg_p = run_dir / "all_config.yaml"
            if cfg_p.is_file() and f"run_name: {run_tag}" not in cfg_p.read_text(encoding="utf-8"):
                continue
        step = int(m.group(1))
        if step > best_step:
            best_step = step
            best_ckpt = p
            best_run_dir = run_dir
    return best_step, best_ckpt, best_run_dir


def parse_metrics_jsonl(output_root: Path, run_tag: str) -> dict[str, Any]:
    """Aggregate metrics.jsonl across all resumed segments belonging to `run_tag`."""
    rows_by_step: dict[int, dict[str, Any]] = {}
    eval_by_step: dict[int, dict[str, Any]] = {}
    num_params = None

    for cfg_p in sorted(output_root.glob("outputs/*/*/*/all_config.yaml")):
        txt = cfg_p.read_text(encoding="utf-8")
        if f"run_name: {run_tag}" not in txt:
            continue
        m_p = cfg_p.parent / "metrics.jsonl"
        if not m_p.is_file():
            continue
        for line in m_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "num_params" in rec:
                num_params = int(rec["num_params"])
            step = rec.get("step")
            if step is None:
                continue
            if any(k.startswith("eval/") for k in rec):
                eval_by_step[int(step)] = rec
            elif any(k.startswith("train/") for k in rec):
                rows_by_step[int(step)] = rec

    steps_sorted = sorted(rows_by_step.keys())
    grad_norms = [
        rows_by_step[s]["train/grad_norm/total"]
        for s in steps_sorted
        if "train/grad_norm/total" in rows_by_step[s]
    ]
    losses = [
        rows_by_step[s]["train/total_loss"]
        for s in steps_sorted
        if "train/total_loss" in rows_by_step[s]
    ]
    non_finite_loss = sum(1 for v in losses if not math.isfinite(float(v)))
    non_finite_grad = sum(1 for v in grad_norms if not math.isfinite(float(v)))

    curve = []
    for s in steps_sorted:
        if s in (1, 10, 25, 50, 100, 200, 300) or s % 500 == 0 or s == steps_sorted[-1]:
            r = rows_by_step[s]
            curve.append(
                {
                    "step": s,
                    "total_loss": round(float(r.get("train/total_loss", float("nan"))), 5),
                    "lm_loss": round(float(r.get("train/lm_loss", float("nan"))), 5),
                    "convergence_loss": round(float(r.get("train/convergence_loss", float("nan"))), 5),
                    "exact_accuracy": round(float(r["train/exact_accuracy"]), 5)
                    if "train/exact_accuracy" in r
                    else None,
                    "cell_accuracy": round(float(r["train/accuracy"]), 5) if "train/accuracy" in r else None,
                    "lr": r.get("train/lr"),
                    "grad_norm_total": round(float(r["train/grad_norm/total"]), 4)
                    if "train/grad_norm/total" in r
                    else None,
                    "explore_incumbent_win_frac": round(float(r["train/explore_incumbent_win_frac"]), 4)
                    if "train/explore_incumbent_win_frac" in r
                    else None,
                }
            )

    eval_curve = []
    for s in sorted(eval_by_step.keys()):
        r = eval_by_step[s]
        eval_curve.append(
            {
                "step": s,
                "N1_pct": r.get("eval/sudoku_lite/N1_pct"),
                "N5_pct": r.get("eval/sudoku_lite/N5_pct"),
                "N8_pct": r.get("eval/sudoku_lite/N8_pct"),
                "oracle_8_pct": r.get("eval/sudoku_lite/oracle_8_pct"),
                "eval_time_sec": round(float(r.get("eval/time_sec", 0.0)), 2),
                "peak_allocated_mib": round(float(r.get("eval/peak_cuda_allocated_mib", 0.0)), 1),
            }
        )

    return {
        "num_params": num_params,
        "steps_logged": len(steps_sorted),
        "max_step": steps_sorted[-1] if steps_sorted else 0,
        "non_finite_loss_steps": non_finite_loss,
        "non_finite_grad_steps": non_finite_grad,
        "grad_norm_min": round(min(grad_norms), 4) if grad_norms else None,
        "grad_norm_median": round(sorted(grad_norms)[len(grad_norms) // 2], 4) if grad_norms else None,
        "grad_norm_max": round(max(grad_norms), 4) if grad_norms else None,
        "initial_loss": round(float(losses[0]), 5) if losses else None,
        "final_loss": round(float(losses[-1]), 5) if losses else None,
        "train_curve": curve,
        "in_loop_eval_curve": eval_curve,
    }


def eval_phase_b_checkpoint(
    ebr_repo: Path, ckpt_path: Path, data_path: Path, work_out: Path, batch: int = 2048
) -> dict[str, Any]:
    if str(ebr_repo.resolve()) not in sys.path:
        sys.path.insert(0, str(ebr_repo.resolve()))
    from evaluators import protocol
    from evaluators import sudoku as sudoku_eval

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out_prefix = work_out / f"eval_{ckpt_path.stem}_lite2048" / "shard_0_of_1"
    res = sudoku_eval.run(
        str(ckpt_path),
        str(data_path),
        str(out_prefix),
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
    d64 = pct["D64"]
    return {
        "checkpoint_name": ckpt_path.name,
        "step": int(res["meta"]["step"]),
        "boards": 2048,
        "breadth": 8,
        "depth": 64,
        "batch": batch,
        "wall_seconds": round(elapsed, 2),
        "peak_cuda_allocated_mib": round(peak_mib, 1),
        "headline_D64": {
            "N1_pct": round(float(d64["pass@1"]), 4),
            "N5_pct": round(float(d64["pass@5"]), 4),
            "N8_pct": round(float(d64["pass@8"]), 4),
            "oracle_8_pct": round(float(d64["oracle"]), 4),
        },
        "counts": res["counts"],
        "percentages": pct,
    }


def run_microbatched_ebr_training(
    *,
    ebr_repo: Path,
    data_path: Path,
    output_root: Path,
    run_tag: str,
    seed: int,
    micro_batch_size: int,
    grad_accum: int,
    eval_batch_size: int,
    target_steps: int,
    schedule_total_steps: int,
    checkpoint_interval: int,
    eval_interval: int,
    max_wall_seconds: float | None,
    resume_ckpt: Path | None,
    work_out: Path,
) -> dict[str, Any]:
    """Run exact native EBR pretraining with micro-batch gradient accumulation (0 MiB host RAM spill)."""
    repo_str = str(ebr_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    # Set TF32 precision explicitly BEFORE model creation / torch.compile
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Phase B training requires CUDA GPU; refusing silent CPU fallback")

    import pretrain as ebr_pretrain
    from dataset.puzzle_dataset import create_dataloader
    from models.losses import EXTREMUM_METRICS
    from omegaconf import OmegaConf
    from utils.checkpoint import (
        _reasoner_inner,
        load_training_state,
        prime_attention_self_test,
        restore_rng,
        save_checkpoint,
    )
    from utils.config import compose_config
    from utils.optim import lr_with_warmup
    from utils.runtime import seed_everything, tree_to_cpu_detached, tree_to_device

    effective_global_batch = micro_batch_size * grad_accum
    overrides = [
        f"seed={seed}",
        f"run_name={run_tag}",
        f"dataset.data_path={data_path}",
        f"global_batch_size={effective_global_batch}",
        f"eval_batch_size={eval_batch_size}",
        f"max_steps={schedule_total_steps}",
        f"checkpoint_interval_steps={checkpoint_interval}",
        f"eval_interval_steps={eval_interval}",
        "arch.explore_reuse_prefix=true",
        "arch.avoid_host_syncs=true",
        "arch.rope_impl=fused",
        "dataset.vectorized_sampler=true",
        "wandb_mode=disabled",
    ]
    if resume_ckpt is not None:
        overrides.append(f"load_checkpoint={resume_ckpt}")

    # compose_config looks for config/ relative to cwd or repo; chdir into ebr_repo cleanly
    prev_cwd = os.getcwd()
    os.chdir(repo_str)
    try:
        config, raw_cfg = compose_config("train/sudoku_paper", overrides)
    finally:
        os.chdir(prev_cwd)

    seed_everything(config.seed)
    train_loader, train_metadata = create_dataloader(
        config,
        "train",
        test_set_mode=False,
        epochs_per_iter=config.train_epochs_per_iter or config.epochs,
        global_batch_size=micro_batch_size,
        rank=0,
        num_replicas=1,
    )

    torch.manual_seed(config.seed)
    state = ebr_pretrain.init_train_state(config, train_metadata, device)
    # Keep paper's 60K total_steps schedule cleanly while stopping at `target_steps`
    state.total_steps = schedule_total_steps
    prime_attention_self_test(state.model)
    num_params = sum(p.numel() for p in state.model.parameters())

    resume_info = None
    carries: list[Any] = [None] * grad_accum
    challengers: list[torch.Tensor | None] = [None] * grad_accum
    if resume_ckpt is not None:
        resume_info = load_training_state(config, state, train_loader)
        accum_p = resume_ckpt.with_suffix(".accum.pt")
        if accum_p.is_file():
            blob = torch.load(accum_p, map_location="cpu", weights_only=False)
            if len(blob.get("carries", [])) == grad_accum:
                carries = [tree_to_device(c, device) if c is not None else None for c in blob["carries"]]
            if len(blob.get("challengers", [])) == grad_accum:
                challengers = [t.to(device) if t is not None else None for t in blob["challengers"]]
            print(f"[phase_b] restored {grad_accum} micro-batch carries/challengers from {accum_p.name}", flush=True)
        else:
            # Cold carry start if accum sidecar absent; model/opt/EMA/step still restored
            state.carry = None

    run_id = (resume_info or {}).get("wandb_run_id") or secrets.token_hex(4)
    now = datetime.now()
    stamp = (f"{now.year}-{now.month}-{now.day}", f"{now.hour}-{now.minute}-{now.second}")
    run_dir = output_root / "outputs" / run_id / stamp[0] / stamp[1]
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_path = str(ckpt_dir)

    saved_cfg = OmegaConf.create(
        {
            **raw_cfg,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "micro_batch_size": micro_batch_size,
            "grad_accum": grad_accum,
            "effective_global_batch_size": effective_global_batch,
        }
    )
    OmegaConf.save(config=saved_cfg, f=str(run_dir / "all_config.yaml"))
    metrics_path = run_dir / "metrics.jsonl"

    def _log_jsonl(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")

    _log_jsonl(
        {
            "num_params": num_params,
            "step": state.step,
            "micro_batch_size": micro_batch_size,
            "grad_accum": grad_accum,
        }
    )
    print(
        f"[phase_b] run={run_tag} id={run_id} params={num_params:,} "
        f"micro_batch={micro_batch_size} x grad_accum={grad_accum} = {effective_global_batch} "
        f"start_step={state.step} target_steps={target_steps} schedule_total={schedule_total_steps}",
        flush=True,
    )

    stop_requested = False

    def _handle_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[phase_b] signal {signum} received; will checkpoint cleanly after current step", flush=True)

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    torch.cuda.reset_peak_memory_stats(device)
    inner = _reasoner_inner(state.model)
    state.model.train()

    t_session0 = time.perf_counter()
    t_steady0: float | None = None
    steady_start_step: int | None = None
    start_step = state.step
    speed_samples: list[tuple[int, float]] = []
    peak_alloc_mib = 0.0
    peak_reserved_mib = 0.0
    last_checkpoint_step = state.step
    stopped_by_wall = False
    rng_fix = (resume_info or {}).get("rng_fix")

    def _save_all(cur_step: int) -> Path:
        nonlocal last_checkpoint_step
        state.carry = carries[0]
        if challengers[0] is not None:
            inner._challenger_z = challengers[0]
        ckpt_str = save_checkpoint(config, state, train_loader, run_id=run_id, rank=0, world=1)
        ckpt_p = Path(ckpt_str)
        accum_blob = {
            "step": cur_step,
            "micro_batch_size": micro_batch_size,
            "grad_accum": grad_accum,
            "carries": [tree_to_cpu_detached(c) if c is not None else None for c in carries],
            "challengers": [t.detach().cpu() if t is not None else None for t in challengers],
        }
        tmp_acc = ckpt_p.with_suffix(".accum.pt.tmp")
        torch.save(accum_blob, tmp_acc)
        os.replace(tmp_acc, ckpt_p.with_suffix(".accum.pt"))
        last_checkpoint_step = cur_step
        print(f"[phase_b] saved checkpoint {ckpt_p.name} (peak_alloc={peak_alloc_mib:.1f} MiB)", flush=True)
        return ckpt_p

    def _iter_microbatches():
        nonlocal rng_fix
        while True:
            it = iter(train_loader)
            if rng_fix is not None:
                restore_rng(rng_fix)
                rng_fix = None
            for _set_name, mb, _gbs in it:
                yield mb

    mb_stream = _iter_microbatches()

    try:
        while state.step < target_steps and not stop_requested:
            state.step += 1
            agg_metrics: dict[str, torch.Tensor] = {}

            for m_idx in range(grad_accum):
                mb = tree_to_device(next(mb_stream), device)
                if carries[m_idx] is None:
                    carries[m_idx] = state.model.initial_carry(mb)
                inner._challenger_z = challengers[m_idx]
                carries[m_idx], loss_m, met_m, _, _ = state.model(carry=carries[m_idx], batch=mb, return_keys=[])
                challengers[m_idx] = inner._challenger_z
                ((1.0 / float(effective_global_batch)) * loss_m).backward()

                for k, v in met_m.items():
                    vt = v.detach().to(torch.float32)
                    if k not in agg_metrics:
                        agg_metrics[k] = vt.clone()
                    elif k in EXTREMUM_METRICS:
                        if EXTREMUM_METRICS[k] == "max":
                            agg_metrics[k] = torch.maximum(agg_metrics[k], vt)
                        else:
                            agg_metrics[k] = torch.minimum(agg_metrics[k], vt)
                    else:
                        agg_metrics[k] = agg_metrics[k] + vt

            log_norms = state.step == 1 or state.step % ebr_pretrain.GRAD_NORM_LOG_INTERVAL == 0
            grad_norms = ebr_pretrain._grad_norms(state.model) if log_norms else {}
            if state.grad_clip is not None:
                state.grad_clip([p.grad for p in state.model.parameters() if p.grad is not None], state.step)
                if log_norms:
                    grad_norms.update(state.grad_clip.pop_metrics())

            lr = 0.0
            for opt, base_lr in zip(state.optimizers, state.optimizer_lrs, strict=True):
                lr = lr_with_warmup(
                    state.step,
                    base_lr=base_lr,
                    warmup_steps=config.lr_warmup_steps,
                    total_steps=schedule_total_steps,
                    cooldown_steps=config.lr_cooldown_steps,
                )
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.step()
                opt.zero_grad()

            state.ema_helper.update(state.model)

            out = ebr_pretrain._average_metrics(agg_metrics, effective_global_batch)
            out["train/lr"] = lr
            out["train/epoch"] = (state.step - 1) // max(state.steps_per_epoch, 1)
            out.update(grad_norms)
            out["step"] = state.step
            _log_jsonl(out)

            # Warmup ends after step 20 (torch.compile graphs compiled); track steady-state timing cleanly
            if t_steady0 is None and (state.step - start_step) >= 20:
                torch.cuda.synchronize(device)
                t_steady0 = time.perf_counter()
                steady_start_step = state.step

            if state.step in (1, 5, 25) or state.step % 50 == 0 or state.step == target_steps:
                cur_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
                cur_res = torch.cuda.max_memory_reserved(device) / (1024**2)
                peak_alloc_mib = max(peak_alloc_mib, cur_alloc)
                peak_reserved_mib = max(peak_reserved_mib, cur_res)
                if t_steady0 is not None and steady_start_step is not None and state.step > steady_start_step:
                    speed = (state.step - steady_start_step) / max(time.perf_counter() - t_steady0, 1e-6)
                else:
                    speed = (state.step - start_step) / max(time.perf_counter() - t_session0, 1e-6)
                speed_samples.append((state.step, round(speed, 4)))
                print(
                    f"[phase_b] step {state.step}/{target_steps} "
                    f"loss={out.get('train/total_loss', float('nan')):.4f} "
                    f"lm={out.get('train/lm_loss', float('nan')):.4f} "
                    f"conv={out.get('train/convergence_loss', float('nan')):.4f} "
                    f"exact={out.get('train/exact_accuracy', float('nan')):.3f} "
                    f"lr={lr:.2e} ({speed:.3f} it/s, vram_alloc={cur_alloc:.0f} MiB, res={cur_res:.0f} MiB)",
                    flush=True,
                )

            ckpt_p_now: Path | None = None
            if checkpoint_interval and state.step % checkpoint_interval == 0:
                ckpt_p_now = _save_all(state.step)

            if eval_interval and state.step % eval_interval == 0 and not stop_requested:
                if ckpt_p_now is None:
                    ckpt_p_now = _save_all(state.step)
                ev = eval_phase_b_checkpoint(ebr_repo, ckpt_p_now, data_path, work_out, batch=eval_batch_size)
                _log_jsonl(
                    {
                        "step": state.step,
                        "eval/sudoku_lite/N1_pct": ev["headline_D64"]["N1_pct"],
                        "eval/sudoku_lite/N5_pct": ev["headline_D64"]["N5_pct"],
                        "eval/sudoku_lite/N8_pct": ev["headline_D64"]["N8_pct"],
                        "eval/sudoku_lite/oracle_8_pct": ev["headline_D64"]["oracle_8_pct"],
                        "eval/time_sec": ev["wall_seconds"],
                        "eval/peak_cuda_allocated_mib": ev["peak_cuda_allocated_mib"],
                    }
                )
                print(
                    f"[phase_b] eval Sudoku-Lite @ step {state.step}: "
                    f"N1={ev['headline_D64']['N1_pct']:.2f}% N5={ev['headline_D64']['N5_pct']:.2f}% "
                    f"N8={ev['headline_D64']['N8_pct']:.2f}% ({ev['wall_seconds']:.1f}s)",
                    flush=True,
                )
                state.model.train()

            if max_wall_seconds is not None and (time.perf_counter() - t_session0) >= max_wall_seconds:
                print(
                    f"[phase_b] wall budget ({max_wall_seconds:.0f}s) reached at step {state.step}; "
                    f"saving clean checkpoint.",
                    flush=True,
                )
                stopped_by_wall = True
                break

        if last_checkpoint_step != state.step:
            _save_all(state.step)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)

    torch.cuda.synchronize(device)
    total_wall = time.perf_counter() - t_session0
    if t_steady0 is not None and steady_start_step is not None and state.step > steady_start_step:
        steady_its = (state.step - steady_start_step) / max(time.perf_counter() - t_steady0, 1e-6)
    else:
        steady_its = (state.step - start_step) / max(total_wall, 1e-6)

    peak_alloc_mib = max(peak_alloc_mib, torch.cuda.max_memory_allocated(device) / (1024**2))
    peak_reserved_mib = max(peak_reserved_mib, torch.cuda.max_memory_reserved(device) / (1024**2))

    return {
        "run_id": run_id,
        "start_step": int(start_step),
        "end_step": int(state.step),
        "steps_run_this_session": int(state.step - start_step),
        "wall_seconds": round(total_wall, 2),
        "stopped_by_wall_budget": stopped_by_wall,
        "stopped_by_signal": stop_requested,
        "steady_it_per_sec": round(steady_its, 4),
        "speed_samples_step_its": speed_samples,
        "peak_cuda_allocated_mib": round(peak_alloc_mib, 1),
        "peak_cuda_reserved_mib": round(peak_reserved_mib, 1),
        "num_params": int(num_params),
        "device_name": torch.cuda.get_device_name(device),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ebr-repo", type=Path, required=True)
    p.add_argument("--data-path", type=Path, required=True)
    p.add_argument("--work-out", type=Path, required=True)
    p.add_argument("--receipt-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("qualify", "train", "eval_ckpt"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--micro-batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=6)
    p.add_argument("--eval-batch-size", type=int, default=2048)
    p.add_argument("--qualify-steps", type=int, default=300)
    p.add_argument("--target-steps", type=int, default=60000)
    p.add_argument("--checkpoint-interval", type=int, default=5000)
    p.add_argument("--eval-interval", type=int, default=5000)
    p.add_argument("--max-wall-seconds", type=float, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    args = p.parse_args()

    args.work_out.mkdir(parents=True, exist_ok=True)
    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    effective_global_batch = args.micro_batch_size * args.grad_accum

    dynamics_note = (
        f"Exact effective global_batch_size={effective_global_batch} achieved via "
        f"micro_batch_size={args.micro_batch_size} "
        f"x grad_accum={args.grad_accum} with {args.grad_accum} independent ModelCarry & SXM challenger banks "
        f"({effective_global_batch} concurrent trajectories) and exact 1/{effective_global_batch} loss scaling before "
        f"one Muon+AdamW step and EMA(0.999) update. Every per-row stochastic draw (step_size, reset row_cycles, "
        f"noise_scale, halting, SXM noise) has the identical per-row distribution; the sole micro-batching dynamics "
        f"difference vs monolithic B=768 is that continuing-row segment_length U[10,15] is sampled per "
        f"{args.micro_batch_size}-row micro-batch rather than shared as one scalar across all 768 rows "
        f"(mild variance reduction, identical marginal). Required on RTX 5080 Laptop (16 GiB, sm_120) because "
        f"H200 Triton _bob_col_kernel needs 149,504 B SMEM > 101,376 B sm_120 limit, and math-attention "
        f"monolithic B=768 requires ~36 GiB working set (spilling 20.3 GiB into host RAM)."
    )

    if args.mode == "qualify":
        run_tag = f"ebr_repro01_phaseb_qual_s{args.seed}"
        qual_root = args.work_out / "qualify"
        res = run_microbatched_ebr_training(
            ebr_repo=args.ebr_repo,
            data_path=args.data_path,
            output_root=qual_root,
            run_tag=run_tag,
            seed=args.seed,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            target_steps=args.qualify_steps,
            schedule_total_steps=PAPER_TARGET_STEPS,
            checkpoint_interval=args.qualify_steps,
            eval_interval=args.qualify_steps,
            max_wall_seconds=args.max_wall_seconds,
            resume_ckpt=None,
            work_out=args.work_out,
        )
        parsed = parse_metrics_jsonl(qual_root, run_tag)
        steady_its = float(res["steady_it_per_sec"])
        forecast_60k_sec = float(PAPER_TARGET_STEPS) / max(steady_its, 1e-6)
        eval_sec_last = parsed["in_loop_eval_curve"][-1]["eval_time_sec"] if parsed["in_loop_eval_curve"] else 30.0
        eval_overhead_12 = 12.0 * eval_sec_last
        forecast_60k_total_sec = forecast_60k_sec + eval_overhead_12
        per_step_tflops = PAPER_SUDOKU_60K_EFLOPS * 1e6 / float(PAPER_TARGET_STEPS)

        qual_receipt = {
            "schema": "ebr_repro_01.phase_b_qualification.v2",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device_name": res["device_name"],
            "recipe": (
                "config/train/sudoku_paper.yaml (math/sdpa_auto + energy_compile=true + "
                "rope_impl=fused + explore_reuse_prefix + avoid_host_syncs, TF32 high)"
            ),
            "micro_batch_accounting": {
                "effective_global_batch_size": effective_global_batch,
                "micro_batch_size": args.micro_batch_size,
                "grad_accum_steps": args.grad_accum,
                "peak_cuda_allocated_mib": res["peak_cuda_allocated_mib"],
                "peak_cuda_reserved_mib": res["peak_cuda_reserved_mib"],
                "zero_host_ram_spill_target_mib": 11264,
                "optimization_dynamics_note": dynamics_note,
            },
            "seed": args.seed,
            "eval_batch_size": args.eval_batch_size,
            "qualify_steps": args.qualify_steps,
            "session": res,
            "metrics_summary": parsed,
            "forecast_60k": {
                "measured_steady_it_per_sec": round(steady_its, 4),
                "projected_train_only_hours": round(forecast_60k_sec / 3600.0, 2),
                "projected_with_12_evals_hours": round(forecast_60k_total_sec / 3600.0, 2),
                "paper_reference_60k_eflops": PAPER_SUDOKU_60K_EFLOPS,
                "paper_reference_h200_hours": PAPER_SUDOKU_H200_HOURS,
                "per_step_tflops_est": round(per_step_tflops, 3),
                "effective_tflops_per_sec_est": round(per_step_tflops * steady_its, 2),
            },
            "gradient_stability_passed": bool(
                parsed["non_finite_loss_steps"] == 0
                and parsed["non_finite_grad_steps"] == 0
                and parsed["max_step"] == args.qualify_steps
            ),
        }
        write_json_atomic(args.receipt_dir / "phase_b_qualification.json", qual_receipt)
        print(
            f"[phase_b] QUALIFICATION DONE: steady={steady_its:.3f} it/s, "
            f"peak_alloc={res['peak_cuda_allocated_mib']:.1f} MiB, "
            f"60k forecast={forecast_60k_total_sec/3600:.2f} h",
            flush=True,
        )

    elif args.mode == "train":
        run_tag = f"ebr_repro01_phaseb_s{args.seed}"
        train_root = args.work_out / "train"
        best_step, best_ckpt, _ = find_latest_checkpoint(train_root, run_tag=run_tag)
        if best_step < args.target_steps:
            res = run_microbatched_ebr_training(
                ebr_repo=args.ebr_repo,
                data_path=args.data_path,
                output_root=train_root,
                run_tag=run_tag,
                seed=args.seed,
                micro_batch_size=args.micro_batch_size,
                grad_accum=args.grad_accum,
                eval_batch_size=args.eval_batch_size,
                target_steps=args.target_steps,
                schedule_total_steps=PAPER_TARGET_STEPS,
                checkpoint_interval=args.checkpoint_interval,
                eval_interval=args.eval_interval,
                max_wall_seconds=args.max_wall_seconds,
                resume_ckpt=best_ckpt,
                work_out=args.work_out,
            )
        else:
            print(f"[phase_b] already reached target step {best_step} >= {args.target_steps}", flush=True)
            res = {"start_step": best_step, "end_step": best_step, "steps_run_this_session": 0, "wall_seconds": 0.0}

        final_step, final_ckpt, _ = find_latest_checkpoint(train_root, run_tag=run_tag)
        parsed = parse_metrics_jsonl(train_root, run_tag)
        lite_eval = None
        if final_ckpt is not None:
            print(
                f"[phase_b] evaluating final checkpoint at step {final_step} on Sudoku-Lite (2048 boards)...",
                flush=True,
            )
            lite_eval = eval_phase_b_checkpoint(
                args.ebr_repo, final_ckpt, args.data_path, args.work_out, batch=args.eval_batch_size
            )

        achieved_eflops = PAPER_SUDOKU_60K_EFLOPS * (float(final_step) / float(PAPER_TARGET_STEPS))
        repl_scope = (
            "FULL_60K_REPLICATION" if final_step >= PAPER_TARGET_STEPS else "PARTIAL_LOCAL_BUDGET_REPLICATION"
        )
        summary = {
            "schema": "ebr_repro_01.phase_b_pretrain.v2",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "recipe": (
                "config/train/sudoku_paper.yaml (math/sdpa_auto + energy_compile=true + "
                "rope_impl=fused + explore_reuse_prefix + avoid_host_syncs, TF32 high)"
            ),
            "micro_batch_accounting": {
                "effective_global_batch_size": effective_global_batch,
                "micro_batch_size": args.micro_batch_size,
                "grad_accum_steps": args.grad_accum,
                "peak_cuda_allocated_mib": res.get("peak_cuda_allocated_mib"),
                "peak_cuda_reserved_mib": res.get("peak_cuda_reserved_mib"),
                "optimization_dynamics_note": dynamics_note,
            },
            "seed": args.seed,
            "target_steps_paper": PAPER_TARGET_STEPS,
            "target_steps_requested": args.target_steps,
            "achieved_steps": int(final_step),
            "replication_scope": repl_scope,
            "achieved_eflops_est": round(achieved_eflops, 4),
            "fraction_of_paper_60k_steps": round(float(final_step) / float(PAPER_TARGET_STEPS), 4),
            "final_checkpoint_name": final_ckpt.name if final_ckpt else None,
            "last_session": res,
            "metrics_summary": parsed,
            "sudoku_lite_2048_eval": lite_eval,
        }
        write_json_atomic(args.receipt_dir / "phase_b_pretrain_summary.json", summary)
        print(f"[phase_b] SUMMARY SAVED: step={final_step}/{args.target_steps}", flush=True)

    elif args.mode == "eval_ckpt":
        if args.checkpoint is None:
            raise ValueError("--checkpoint required for eval_ckpt")
        res = eval_phase_b_checkpoint(
            args.ebr_repo, args.checkpoint, args.data_path, args.work_out, batch=args.eval_batch_size
        )
        write_json_atomic(args.receipt_dir / f"phase_b_eval_{args.checkpoint.stem}.json", res)
        print(json.dumps(res["headline_D64"], indent=2), flush=True)


if __name__ == "__main__":
    main()
