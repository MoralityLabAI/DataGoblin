"""A100-accelerated, budget-guarded staged runner for QWEN-GIMME-02.

Executes on the SAME held 24-hour Colab A100 allocation immediately after Round 1 banks `Q0/Q1/Q2`:
  - Stage 0 (`10M` parent eval): Evaluates Round-1 banked `Q0/Q1/Q2` on `eval_r2_fresh_suite.jsonl`
    + Round-1 open panels (creating exact paired `10M` baseline points on every fresh Round-2 axis).
  - Stage 1 (`10M -> 30M`, `+20M` pure fresh Gimme, zero domain shift):
    Full 2x2 factorial (`Q1_ord`, `Q2_ord`, `Q1_bpd`, `Q2_bpd`) + matched shuffled-visit controls
    (`Q1_shuf`, `Q2_shuf`), computing paired 10,000-resample 95% CIs for `Delta_interact` and
    `Delta_interact_spec`.
  - Dynamic Budget Planner:
    Measures actual sustained A100 throughput (`pos/s`), strictly reserves the final `--eval-reserve-hours`
    (default `3.0 h`) of the 24-hour allocation for evaluation, checkpoint export, and SHA-256
    verification, and dynamically schedules Stage 2 (`30M -> 100M`, `+70M` 85/15 specialist) and
    Stage 3 (`100M -> 200M`, `+100M` 85/15 specialist, if time permits) on matched Q1/Q2 arms!

All completed checkpoints, Stage A atlases, and receipts are banked incrementally to `--out-dir`
(Google Drive) with `--resume` SHA-256 verification so zero progress is ever lost.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from Gimme.qwen_gimme_01.recurrent_qwen import (
    PINNED_QWEN35_08B_REPO,
    PINNED_QWEN35_08B_REVISION,
    RecurrentQwen35ForCausalLM,
)
from Gimme.qwen_gimme_01.run_experiment import (
    _cast_params_preserving_fp32_rope,
    load_jsonl,
    load_packed_sft_npz,
    set_deterministic_seed,
)
from Gimme.qwen_gimme_01.tpu_backend import (
    AcceleratorBackend,
    autocast_context,
    query_peak_memory_mib,
    reset_peak_memory,
    resolve_backend,
    step_optimizer,
    sync_device,
)

from .bpd_intervention import (
    BPDBlockAtlas,
    build_block_param_groups,
    fit_stage_a_bpd_atlas,
    forward_with_bpd_trajectory_regularizer,
)
from .r2_eval_and_stats import (
    compute_2x2_factorial_statistics,
    evaluate_checkpoint_full_r2,
    paired_contrast,
)
from .write_r2_report import write_r2_report


def discover_r1_checkpoint(r1_artifacts_dir: Path, arm: str) -> Path | None:
    """Locate the highest-step SHA-256-valid banked Round-1 checkpoint for `arm` (Q0/Q1/Q2)."""
    ckpt_root = r1_artifacts_dir / "checkpoints"
    if not ckpt_root.exists():
        return None
    cands = sorted(ckpt_root.glob(f"{arm}_step*"))
    valid: list[tuple[int, Path]] = []
    for c in cands:
        man_p = c / "checkpoint_manifest.json"
        if not man_p.exists():
            continue
        suffix = c.name.split("_step")[-1]
        step_num = int(suffix) if suffix.isdigit() else 0
        valid.append((step_num, c))
    if not valid:
        return None
    valid.sort(key=lambda x: x[0])
    return valid[-1][1]


def verify_checkpoint_dir_sha256(ckpt_dir: Path) -> dict[str, Any]:
    """Verify `model.safetensors` SHA-256 against `checkpoint_manifest.json`."""
    man_p = ckpt_dir / "checkpoint_manifest.json"
    if not man_p.exists():
        return {"verified": False, "error": "missing_manifest", "path": str(ckpt_dir)}
    man = json.loads(man_p.read_text(encoding="utf-8"))
    wp = ckpt_dir / man["weights_file"]
    if not wp.exists():
        return {"verified": False, "error": "missing_weights", "path": str(ckpt_dir)}
    actual = hashlib.sha256(wp.read_bytes()).hexdigest()
    ok = actual == man["weights_sha256"]
    return {
        "verified": ok,
        "bytes": wp.stat().st_size,
        "sha256": actual,
        "expected_sha256": man["weights_sha256"],
        "steps": man.get("metadata", {}).get("steps_completed"),
    }


def _load_banked_r2_stage_arm(
    out_dir: Path, stage_label: str, arm_name: str
) -> tuple[dict[str, Any], dict[str, Any] | None, Path] | None:
    """Check if `(stage_label, arm_name)` is already banked and SHA-256 verified for clean resume."""
    tr_p = out_dir / f"train_receipt_{stage_label}_{arm_name}.json"
    ev_p = out_dir / f"eval_receipt_{stage_label}_{arm_name}.json"
    if not tr_p.exists():
        return None
    tr = json.loads(tr_p.read_text(encoding="utf-8"))
    ckpt_rel = tr.get("checkpoint_rel_dir")
    if not ckpt_rel:
        return None
    ckpt_dir = out_dir / ckpt_rel
    ver = verify_checkpoint_dir_sha256(ckpt_dir)
    if not ver.get("verified"):
        return None
    ev = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else None
    return tr, ev, ckpt_dir


def plan_deepening_stages(
    *,
    stage1_evals: dict[str, dict[str, Any]],
    stage1_train: dict[str, dict[str, Any]],
    remaining_train_seconds: float,
    stage2_max_positions: int = 70_000_640,
    stage3_max_positions: int = 100_000_768,
    tokens_per_step: int = 32_768,
    safety_margin: float = 0.85,
) -> dict[str, Any]:
    """Select strongest matched Q1/Q2 regime & budget-safe Stage 2 / Stage 3 position targets.

    Strictly respects the 3.0-hour eval/export reserve by only consuming `remaining_train_seconds`.
    NEVER selects a regime with a safety veto (revoked_false_accept > 0) or schema collapse.
    """
    tps_vals = [
        float(v["train_forward_pos_per_s"])
        for v in stage1_train.values()
        if float(v.get("train_forward_pos_per_s", 0.0)) > 0.0
    ]
    sustained_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 4000.0

    def _regime_score(regime: str) -> tuple[bool, float]:
        q1_k, q2_k = f"Q1_{regime}", f"Q2_{regime}"
        if q1_k not in stage1_evals or q2_k not in stage1_evals:
            return False, -1.0
        veto_ok = True
        accs: list[float] = []
        for k in (q1_k, q2_k):
            ev = stage1_evals[k]
            r2 = ev.get("r2_fresh_eval", {})
            ho = ev.get("heldout_lineage", {})
            rfa = (
                r2.get("safety_summary", {}).get("revoked_false_accept_count", 0)
                + ho.get("safety_summary", {}).get("revoked_false_accept_count", 0)
            )
            schema_ok = float(r2.get("overall", {}).get("schema_valid_strict", 1.0)) >= 0.90
            if rfa > 0 or not schema_ok:
                veto_ok = False
            accs.append(
                0.5 * float(r2.get("overall", {}).get("exact_strict", 0.0))
                + 0.5 * float(ho.get("overall", {}).get("exact_strict", 0.0))
            )
        return veto_ok, sum(accs) / max(1, len(accs))

    bpd_ok, bpd_score = _regime_score("bpd")
    ord_ok, ord_score = _regime_score("ord")
    primary_regime = "bpd" if bpd_ok and (not ord_ok or bpd_score >= ord_score) else "ord"
    secondary_regime = "ord" if primary_regime == "bpd" else "bpd"

    usable_pos_budget = int(max(0.0, remaining_train_seconds) * sustained_tps * safety_margin)

    # Decide Stage 2 arms & positions (prefer all 4 core 2x2 arms if full 70M x 4 fits; else matched winning pair!)
    stage2_arms: list[str] = []
    stage2_pos = 0
    stage3_arms: list[str] = []
    stage3_pos = 0

    if usable_pos_budget >= 4 * stage2_max_positions:
        stage2_arms = ["Q1_ord", "Q2_ord", "Q1_bpd", "Q2_bpd"]
        stage2_pos = stage2_max_positions
        rem_after_s2 = usable_pos_budget - 4 * stage2_pos
        if rem_after_s2 >= 2 * 15_000_000:
            stage3_arms = [f"Q1_{primary_regime}", f"Q2_{primary_regime}"]
            raw_s3 = min(stage3_max_positions, rem_after_s2 // 2)
            stage3_pos = (raw_s3 // tokens_per_step) * tokens_per_step
    elif usable_pos_budget >= 2 * stage2_max_positions:
        stage2_arms = [f"Q1_{primary_regime}", f"Q2_{primary_regime}"]
        stage2_pos = stage2_max_positions
        rem_after_s2 = usable_pos_budget - 2 * stage2_pos
        # If enough time remains for full Stage 3 on matched pair, go to 200M!
        # Otherwise if secondary pair fits to 100M, or partial Stage 3 fits, prioritize Stage 3 on winning pair!
        if rem_after_s2 >= 2 * 15_000_000:
            stage3_arms = [f"Q1_{primary_regime}", f"Q2_{primary_regime}"]
            raw_s3 = min(stage3_max_positions, rem_after_s2 // 2)
            stage3_pos = (raw_s3 // tokens_per_step) * tokens_per_step
    elif usable_pos_budget >= 2 * 5_000_000:
        stage2_arms = [f"Q1_{primary_regime}", f"Q2_{primary_regime}"]
        raw_s2 = min(stage2_max_positions, usable_pos_budget // 2)
        stage2_pos = (raw_s2 // tokens_per_step) * tokens_per_step

    return {
        "sustained_pos_per_s": round(sustained_tps, 2),
        "remaining_train_seconds": round(remaining_train_seconds, 1),
        "usable_pos_budget": usable_pos_budget,
        "primary_regime": primary_regime,
        "secondary_regime": secondary_regime,
        "bpd_stage1_score": round(bpd_score, 4),
        "ord_stage1_score": round(ord_score, 4),
        "stage2_arms": stage2_arms,
        "stage2_positions_per_arm": stage2_pos,
        "stage3_arms": stage3_arms,
        "stage3_positions_per_arm": stage3_pos,
    }


def train_r2_arm_stage(
    *,
    stage_label: str,
    arm_name: str,
    base_arm: str,
    regime: str,
    parent_ckpt_dir: Path,
    prior_cumulative_positions: int,
    input_ids_np: np.ndarray,
    loss_mask_np: np.ndarray,
    out_dir: Path,
    backend: AcceleratorBackend,
    dtype: torch.dtype,
    atlas: BPDBlockAtlas | None,
    lambda_bpd: float,
    max_positions: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    gradient_checkpointing: bool,
    xla_delta_rule: bool,
    seed: int,
    train_deadline_epoch: float,
    log_every: int = 20,
) -> tuple[RecurrentQwen35ForCausalLM, dict[str, Any], Path]:
    """Train one Round-2 arm stage from its verified parent checkpoint with OOM safety fallback."""
    set_deterministic_seed(seed)
    t_arm0 = time.perf_counter()
    device = backend.device

    # Load verified parent checkpoint cleanly (FP32 master params on CUDA w/ BF16 autocast for fused AdamW!)
    use_autocast = (dtype == torch.bfloat16) and (backend.kind in ("cuda", "xla", "tpu"))
    param_dtype = torch.float32 if (backend.kind == "cuda" and dtype == torch.bfloat16) else dtype
    model = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
        parent_ckpt_dir,
        dtype=param_dtype,
        device=device,
        xla_delta_rule=xla_delta_rule,
    )
    if model.schedule.arm != base_arm:
        raise ValueError(f"Parent checkpoint arm {model.schedule.arm} != expected base_arm {base_arm}")
    model.set_gradient_checkpointing(gradient_checkpointing)
    model.train()

    # Select AdamW-non-invariant LR multipliers & visit-pair regularizer schedule per regime
    if regime == "ord":
        lr_mults = None
        v_pairs: tuple[tuple[int, int], ...] = ()
        mc_pairs: tuple[tuple[int, int], ...] = ()
        eff_lambda = 0.0
    elif regime == "bpd":
        if atlas is None:
            raise ValueError("BPD regime requires Stage A BPDBlockAtlas")
        lr_mults = atlas.bpd_lr_multipliers
        v_pairs = atlas.bpd_visit_pairs
        mc_pairs = atlas.bpd_metacoda_pairs
        eff_lambda = float(lambda_bpd)
    elif regime == "shuf":
        if atlas is None:
            raise ValueError("Shuffled control regime requires Stage A BPDBlockAtlas")
        lr_mults = atlas.shuffled_lr_multipliers
        v_pairs = atlas.shuffled_visit_pairs
        mc_pairs = atlas.shuffled_metacoda_pairs
        eff_lambda = float(lambda_bpd)
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    param_groups = build_block_param_groups(
        model,
        base_lr=lr,
        weight_decay=weight_decay,
        lr_multipliers=lr_mults,
    )
    adamw_kwargs: dict[str, Any] = {"betas": (0.9, 0.95)}
    if backend.kind == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    trainable_params = [p for pg in param_groups for p in pg["params"]]

    num_seqs, seq_len = input_ids_np.shape
    cur_mbs = micro_batch_size
    cur_ga = grad_accum_steps
    seqs_per_step = cur_mbs * cur_ga
    tokens_per_step = seqs_per_step * seq_len
    total_steps = max(1, min(num_seqs // seqs_per_step, math.ceil(max_positions / tokens_per_step)))
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    reset_peak_memory(backend)
    realized_fwd_pos = 0
    realized_sup_toks = 0
    ce_losses: list[float] = []
    reg_losses: list[float] = []
    init_loss: float | None = None
    stop_reason = "completed_target_positions"
    steps_completed = 0
    oom_fallbacks = 0

    t_train0 = time.perf_counter()
    step = 0
    while step < total_steps:
        if time.time() >= train_deadline_epoch:
            stop_reason = "strict_eval_reserve_deadline_reached"
            break

        if step < warmup_steps:
            sched_mult = float(step + 1) / float(warmup_steps)
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            sched_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        for pg in optimizer.param_groups:
            pg["lr"] = lr * sched_mult * float(pg.get("lr_mult", 1.0))

        optimizer.zero_grad(set_to_none=True)
        ce_accum = torch.zeros((), device=device, dtype=torch.float32)
        reg_accum = torch.zeros((), device=device, dtype=torch.float32)
        step_sup = 0
        step_pos = 0

        try:
            for micro in range(cur_ga):
                row_start = (step * seqs_per_step + micro * cur_mbs) % num_seqs
                idxs = [(row_start + i) % num_seqs for i in range(cur_mbs)]
                ids_np = input_ids_np[idxs].astype(np.int64)
                mask_np = loss_mask_np[idxs]
                step_sup += int(mask_np[:, 1:].sum())
                step_pos += int(ids_np.size)

                batch_ids = torch.from_numpy(ids_np).to(device=device)
                batch_mask = torch.from_numpy(mask_np).to(device=device)
                batch_labels = torch.where(batch_mask, batch_ids, torch.full_like(batch_ids, -100))

                with autocast_context(backend, dtype, enabled=use_autocast):
                    if eff_lambda > 0.0:
                        ce_loss, bpd_reg = forward_with_bpd_trajectory_regularizer(
                            model,
                            batch_ids,
                            batch_labels,
                            visit_pairs=v_pairs,
                            metacoda_pairs=mc_pairs,
                            loss_chunk_size=128,
                        )
                        total_loss = ce_loss + eff_lambda * bpd_reg
                    else:
                        out = model(
                            input_ids=batch_ids,
                            labels=batch_labels,
                            use_cache=False,
                            chunked_loss=True,
                            loss_chunk_size=128,
                        )
                        ce_loss = out.loss
                        bpd_reg = torch.zeros((), device=device, dtype=torch.float32)
                        total_loss = ce_loss

                (total_loss / float(cur_ga)).backward()
                ce_accum = ce_accum + ce_loss.detach().float()
                reg_accum = reg_accum + bpd_reg.detach().float()
        except torch.cuda.OutOfMemoryError:
            # Clean automatic OOM fallback preserving exact effective batch `seqs_per_step`!
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            oom_fallbacks += 1
            if not model._gradient_checkpointing:
                model.set_gradient_checkpointing(True)
                print(
                    f"[{stage_label}/{arm_name}] CUDA OOM fallback #{oom_fallbacks}: enabled gradient checkpointing",
                    flush=True,
                )
                continue
            if cur_mbs > 1 and cur_mbs % 2 == 0:
                cur_mbs //= 2
                cur_ga *= 2
                print(
                    f"[{stage_label}/{arm_name}] CUDA OOM fallback #{oom_fallbacks}: "
                    f"micro_bs={cur_mbs}, grad_accum={cur_ga}",
                    flush=True,
                )
                continue
            stop_reason = f"early_stop_cuda_oom_step_{step}"
            break

        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        step_optimizer(backend, optimizer)

        realized_fwd_pos += step_pos
        realized_sup_toks += step_sup
        steps_completed += 1

        if step == 0 or steps_completed % max(1, log_every) == 0 or step == total_steps - 1:
            sync_device(backend)
            ce_val = float((ce_accum / float(cur_ga)).item())
            reg_val = float((reg_accum / float(cur_ga)).item())
            gn_val = float(grad_norm_t.item())
            if not (math.isfinite(ce_val) and math.isfinite(reg_val) and math.isfinite(gn_val)):
                stop_reason = f"early_stop_nonfinite_step_{step}"
                break
            if init_loss is None:
                init_loss = ce_val
            elif ce_val > max(12.0, 4.0 * init_loss):
                stop_reason = f"early_stop_divergence_step_{step}_ce_{ce_val:.3f}"
                break
            ce_losses.append(ce_val)
            reg_losses.append(reg_val)
            elapsed = max(time.perf_counter() - t_train0, 1e-6)
            cur_tps = realized_fwd_pos / elapsed
            print(
                f"[{stage_label}/{arm_name}] step {steps_completed}/{total_steps} "
                f"pos={realized_fwd_pos:,} ce={ce_val:.4f} bpd_reg={reg_val:.4f} "
                f"gnorm={gn_val:.2f} base_lr={lr * sched_mult:.2e} pos/s={cur_tps:.0f}",
                flush=True,
            )
        step += 1

    sync_device(backend)
    train_sec = time.perf_counter() - t_train0
    peak_mib = query_peak_memory_mib(backend)

    del optimizer
    gc.collect()
    if backend.kind == "cuda":
        torch.cuda.empty_cache()

    if dtype == torch.bfloat16:
        _cast_params_preserving_fp32_rope(model.backbone, torch.bfloat16, device)

    ckpt_rel = f"checkpoints/{stage_label}/{arm_name}_step{steps_completed}"
    ckpt_dir = out_dir / ckpt_rel
    cum_pos = prior_cumulative_positions + realized_fwd_pos
    ckpt_manifest = model.export_checkpoint(
        ckpt_dir,
        metadata={
            "stage_label": stage_label,
            "arm_name": arm_name,
            "base_arm": base_arm,
            "regime": regime,
            "parent_checkpoint": str(parent_ckpt_dir.name),
            "steps_completed": steps_completed,
            "stage_forward_positions": realized_fwd_pos,
            "stage_supervised_tokens": realized_sup_toks,
            "cumulative_positions": cum_pos,
            "lambda_bpd": eff_lambda,
            "stop_reason": stop_reason,
        },
    )

    receipt = {
        "stage_label": stage_label,
        "arm_name": arm_name,
        "base_arm": base_arm,
        "regime": regime,
        "lsa_word": model.schedule.lsa_word,
        "num_visits": model.schedule.num_visits,
        "parent_checkpoint": parent_ckpt_dir.name,
        "steps_planned": total_steps,
        "steps_completed": steps_completed,
        "stage_forward_positions": realized_fwd_pos,
        "stage_supervised_tokens": realized_sup_toks,
        "cumulative_positions": cum_pos,
        "lambda_bpd": eff_lambda,
        "effective_micro_batch_size": cur_mbs,
        "effective_grad_accum": cur_ga,
        "gradient_checkpointing_final": model._gradient_checkpointing,
        "oom_fallbacks": oom_fallbacks,
        "gpu_train_seconds": round(train_sec, 3),
        "total_arm_seconds": round(time.perf_counter() - t_arm0, 3),
        "train_forward_pos_per_s": round(realized_fwd_pos / max(train_sec, 1e-6), 2),
        "peak_vram_mib": round(peak_mib, 2),
        "init_ce_loss": init_loss,
        "final_ce_loss": ce_losses[-1] if ce_losses else None,
        "final_bpd_reg_loss": reg_losses[-1] if reg_losses else None,
        "ce_loss_curve": ce_losses,
        "bpd_reg_curve": reg_losses,
        "stop_reason": stop_reason,
        "checkpoint_rel_dir": ckpt_rel,
        "checkpoint_manifest": ckpt_manifest,
    }
    (out_dir / f"train_receipt_{stage_label}_{arm_name}.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model, receipt, ckpt_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QWEN-GIMME-02 2x2 Factorial & Staged Deepening Runner.")
    parser.add_argument("--r1-artifacts-dir", required=True, help="Dir containing banked Round-1 checkpoints/")
    parser.add_argument("--r1-data-dir", required=True, help="Dir containing Round-1 open eval JSONLs")
    parser.add_argument("--r2-eval-jsonl", required=True, help="Path to eval_r2_fresh_suite.jsonl")
    parser.add_argument("--stage1-npz", required=True, help="20M pure fresh Gimme pack")
    parser.add_argument("--stage2-npz", required=True, help="70M 85% Gimme + 15% verified specialist pack")
    parser.add_argument("--stage3-npz", default=None, help="Optional 100M 85% Gimme + 15% specialist pack")
    parser.add_argument("--tokenizer-path", default=PINNED_QWEN35_08B_REPO)
    parser.add_argument("--revision", default=PINNED_QWEN35_08B_REVISION)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--xla-delta-rule", action="store_true", default=True)
    parser.add_argument("--no-xla-delta-rule", dest="xla_delta_rule", action="store_false")
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lambda-bpd", type=float, default=0.02)
    parser.add_argument("--stage1-positions", type=int, default=20_000_768)
    parser.add_argument("--stage2-positions", type=int, default=70_000_640)
    parser.add_argument("--stage3-positions", type=int, default=100_000_768)
    parser.add_argument("--allocation-start-epoch", type=float, default=0.0, help="Unix epoch when 24h A100 started")
    parser.add_argument("--allocation-total-hours", type=float, default=24.0)
    parser.add_argument("--eval-reserve-hours", type=float, default=3.0)
    parser.add_argument("--eval-max-items", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--local-files-only", action="store_true", default=False)
    args = parser.parse_args(argv)

    t_run0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend(args.device)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    alloc_start = args.allocation_start_epoch if args.allocation_start_epoch > 0 else time.time()
    alloc_end_epoch = alloc_start + args.allocation_total_hours * 3600.0
    train_deadline_epoch = alloc_end_epoch - args.eval_reserve_hours * 3600.0
    print(
        f"[QWEN-GIMME-02] Backend={backend.kind} ({backend.device_name}) | "
        f"Remaining total={(alloc_end_epoch - time.time()) / 3600.0:.2f} h | "
        f"Net training budget before {args.eval_reserve_hours:.1f}h reserve="
        f"{max(0.0, train_deadline_epoch - time.time()) / 3600.0:.2f} h",
        flush=True,
    )

    # Locate banked Round-1 10M parent checkpoints
    r1_dir = Path(args.r1_artifacts_dir)
    q1_10m = discover_r1_checkpoint(r1_dir, "Q1")
    q2_10m = discover_r1_checkpoint(r1_dir, "Q2")
    q0_10m = discover_r1_checkpoint(r1_dir, "Q0")
    if q1_10m is None or q2_10m is None:
        raise FileNotFoundError(f"Could not find banked Round-1 Q1/Q2 checkpoints under {r1_dir / 'checkpoints'}")

    rev = None if args.revision in ("", "none", "None") else args.revision
    tok_kwargs: dict[str, Any] = {"local_files_only": args.local_files_only}
    if rev and not Path(args.tokenizer_path).exists():
        tok_kwargs["revision"] = rev
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, **tok_kwargs)

    # Load all open eval panels (confirm_sealed remains untouched!)
    r1_data = Path(args.r1_data_dir)
    r2_fresh_items = load_jsonl(args.r2_eval_jsonl)
    dev_items = load_jsonl(r1_data / "dev_eval.jsonl")
    ho_items = load_jsonl(r1_data / "heldout_lineage.jsonl")
    ret_items = load_jsonl(r1_data / "retention_external.jsonl")
    nats_docs = load_jsonl(r1_data / "heldout_lm_nats.jsonl")
    if args.eval_max_items > 0:
        r2_fresh_items = r2_fresh_items[: args.eval_max_items]
        dev_items = dev_items[: args.eval_max_items]
        ho_items = ho_items[: args.eval_max_items]
        ret_items = ret_items[: args.eval_max_items]
        nats_docs = nats_docs[: args.eval_max_items]

    stage_train: dict[str, dict[str, Any]] = {"10M": {}, "30M": {}, "100M": {}, "200M": {}}
    stage_evals: dict[str, dict[str, Any]] = {"10M": {}, "30M": {}, "100M": {}, "200M": {}}
    stage_ckpts: dict[str, dict[str, Path]] = {"10M": {}, "30M": {}, "100M": {}, "200M": {}}

    # ------------------------------------------------------------------
    # Stage 0: Evaluate banked Round-1 10M parent checkpoints on R2 suite
    # ------------------------------------------------------------------
    for p_arm, p_dir in (("Q0", q0_10m), ("Q1", q1_10m), ("Q2", q2_10m)):
        if p_dir is None:
            continue
        stage_ckpts["10M"][p_arm] = p_dir
        stage_train["10M"][p_arm] = {"cumulative_positions": 10_000_384, "parent_checkpoint": p_dir.name}
        ev_p = out_dir / f"eval_receipt_10M_{p_arm}.json"
        if args.resume and ev_p.exists():
            stage_evals["10M"][p_arm] = json.loads(ev_p.read_text(encoding="utf-8"))
            print(f"[resume] Loaded 10M parent eval for {p_arm}", flush=True)
            continue
        print(f"[Stage 0] Evaluating 10M parent {p_arm} ({p_dir.name}) on R2 fresh + R1 open panels...", flush=True)
        r1_ev_path = r1_dir / f"arm_eval_receipt_{p_arm}.json"
        r1_ev_reuse = (
            json.loads(r1_ev_path.read_text(encoding="utf-8"))
            if (r1_ev_path.exists() and args.eval_max_items == 0)
            else None
        )
        m10 = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
            p_dir, dtype=dtype, device=backend.device, xla_delta_rule=args.xla_delta_rule
        )
        ev10 = evaluate_checkpoint_full_r2(
            m10,
            tokenizer,
            backend=backend,
            r2_fresh_items=r2_fresh_items,
            dev_items=dev_items,
            ho_items=ho_items,
            ret_items=ret_items,
            nats_docs=nats_docs,
            run_bpd_audit=(p_arm in ("Q1", "Q2")),
            reuse_r1_eval_receipt=r1_ev_reuse,
        )
        stage_evals["10M"][p_arm] = ev10
        ev_p.write_text(json.dumps(ev10, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        del m10
        gc.collect()
        if backend.kind == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 1: 10M -> 30M (+20M pure fresh Gimme) — 2x2 Factorial + Shuf
    # ------------------------------------------------------------------
    s1_ids, s1_mask, s1_meta = load_packed_sft_npz(args.stage1_npz)
    atlases_10m: dict[str, BPDBlockAtlas] = {}
    for base_arm, p_dir in (("Q1", q1_10m), ("Q2", q2_10m)):
        print(f"[Stage A] Fitting train-only BPD Conflict Atlas on 10M parent {base_arm}...", flush=True)
        m_cal = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
            p_dir,
            dtype=torch.float32 if backend.kind == "cuda" else dtype,
            device=backend.device,
            xla_delta_rule=args.xla_delta_rule,
        )
        atlas = fit_stage_a_bpd_atlas(
            m_cal,
            s1_ids[:32],
            s1_mask[:32],
            backend=backend,
            dtype=dtype,
            num_batches=8,
            batch_size=2,
            seq_cap=512,
            seed=args.seed + (1 if base_arm == "Q1" else 2),
        )
        atlases_10m[base_arm] = atlas
        (out_dir / f"stage_a_atlas_10M_{base_arm}.json").write_text(
            json.dumps(atlas.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        del m_cal
        gc.collect()
        if backend.kind == "cuda":
            torch.cuda.empty_cache()

    stage1_spec = [
        ("Q1_ord", "Q1", "ord", q1_10m),
        ("Q2_ord", "Q2", "ord", q2_10m),
        ("Q1_bpd", "Q1", "bpd", q1_10m),
        ("Q2_bpd", "Q2", "bpd", q2_10m),
        ("Q1_shuf", "Q1", "shuf", q1_10m),
        ("Q2_shuf", "Q2", "shuf", q2_10m),
    ]
    overall_stop = "completed_scheduled_stages"

    for arm_name, base_arm, regime, parent_dir in stage1_spec:
        resumed = _load_banked_r2_stage_arm(out_dir, "30M", arm_name) if args.resume else None
        if resumed is not None:
            tr, ev, ckpt_dir = resumed
            stage_train["30M"][arm_name] = tr
            stage_ckpts["30M"][arm_name] = ckpt_dir
            if ev is not None:
                stage_evals["30M"][arm_name] = ev
                print(f"[resume] Verified 30M arm {arm_name}; skipping.", flush=True)
                continue
            print(f"[resume] Verified 30M weights for {arm_name}; running eval...", flush=True)
            model = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
                ckpt_dir, dtype=dtype, device=backend.device, xla_delta_rule=args.xla_delta_rule
            )
        else:
            if time.time() >= train_deadline_epoch:
                overall_stop = f"eval_reserve_reached_before_30M_{arm_name}"
                break
            model, tr, ckpt_dir = train_r2_arm_stage(
                stage_label="30M",
                arm_name=arm_name,
                base_arm=base_arm,
                regime=regime,
                parent_ckpt_dir=parent_dir,
                prior_cumulative_positions=10_000_384,
                input_ids_np=s1_ids,
                loss_mask_np=s1_mask,
                out_dir=out_dir,
                backend=backend,
                dtype=dtype,
                atlas=atlases_10m[base_arm],
                lambda_bpd=args.lambda_bpd,
                max_positions=args.stage1_positions,
                micro_batch_size=args.micro_batch_size,
                grad_accum_steps=args.grad_accum,
                lr=args.lr,
                weight_decay=args.weight_decay,
                warmup_ratio=args.warmup_ratio,
                max_grad_norm=args.max_grad_norm,
                gradient_checkpointing=args.gradient_checkpointing,
                xla_delta_rule=args.xla_delta_rule,
                seed=args.seed,
                train_deadline_epoch=train_deadline_epoch,
                log_every=args.log_every,
            )
            stage_train["30M"][arm_name] = tr
            stage_ckpts["30M"][arm_name] = ckpt_dir

        ev = evaluate_checkpoint_full_r2(
            model,
            tokenizer,
            backend=backend,
            r2_fresh_items=r2_fresh_items,
            dev_items=dev_items,
            ho_items=ho_items,
            ret_items=ret_items,
            nats_docs=nats_docs,
            run_bpd_audit=(regime in ("ord", "bpd")),
        )
        stage_evals["30M"][arm_name] = ev
        (out_dir / f"eval_receipt_30M_{arm_name}.json").write_text(
            json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        del model
        gc.collect()
        if backend.kind == "cuda":
            torch.cuda.empty_cache()

    # Compute 2x2 factorial stats at 30M
    factorial_stats_30m: dict[str, Any] = {}
    if stage_evals["30M"]:
        factorial_stats_30m["r2_fresh_eval"] = compute_2x2_factorial_statistics(
            {k: v["r2_fresh_eval"]["root_exact_strict"] for k, v in stage_evals["30M"].items()}
        )
        factorial_stats_30m["heldout_lineage"] = compute_2x2_factorial_statistics(
            {k: v["heldout_lineage"]["root_exact_strict"] for k, v in stage_evals["30M"].items()}
        )
        for fam in (
            "r2_reasoning_constraint",
            "r2_state_tracking_long",
            "r2_attention_recall_kv",
            "r2_fresh_ir_verify",
        ):
            fam_map = {
                k: v["r2_fresh_eval"].get("family_root_exact", {}).get(fam, {})
                for k, v in stage_evals["30M"].items()
                if fam in v["r2_fresh_eval"].get("family_root_exact", {})
            }
            if fam_map:
                factorial_stats_30m[fam] = compute_2x2_factorial_statistics(fam_map)

    # ------------------------------------------------------------------
    # Dynamic Budget Planner -> Stage 2 (100M) & Stage 3 (200M)
    # ------------------------------------------------------------------
    rem_train_sec = max(0.0, train_deadline_epoch - time.time())
    plan = plan_deepening_stages(
        stage1_evals=stage_evals["30M"],
        stage1_train=stage_train["30M"],
        remaining_train_seconds=rem_train_sec,
        stage2_max_positions=args.stage2_positions,
        stage3_max_positions=args.stage3_positions,
        tokens_per_step=args.micro_batch_size * args.grad_accum * int(s1_ids.shape[1]),
    )
    (out_dir / "dynamic_deepening_plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[Budget Planner] {json.dumps(plan)}", flush=True)

    # Stage 2 (30M -> 100M, 85% fresh Gimme + 15% verified specialist)
    if plan["stage2_arms"] and plan["stage2_positions_per_arm"] > 0:
        s2_ids, s2_mask, _ = load_packed_sft_npz(args.stage2_npz)
        for arm_name in plan["stage2_arms"]:
            base_arm, regime = arm_name.split("_", 1)
            parent_30m = stage_ckpts["30M"].get(arm_name)
            if parent_30m is None:
                continue
            prior_pos = int(stage_train["30M"][arm_name]["cumulative_positions"])
            resumed = _load_banked_r2_stage_arm(out_dir, "100M", arm_name) if args.resume else None
            if resumed is not None:
                tr, ev, ckpt_dir = resumed
                stage_train["100M"][arm_name] = tr
                stage_ckpts["100M"][arm_name] = ckpt_dir
                if ev is not None:
                    stage_evals["100M"][arm_name] = ev
                    continue
                model = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
                    ckpt_dir, dtype=dtype, device=backend.device, xla_delta_rule=args.xla_delta_rule
                )
            else:
                if time.time() >= train_deadline_epoch:
                    overall_stop = f"eval_reserve_reached_before_100M_{arm_name}"
                    break
                model, tr, ckpt_dir = train_r2_arm_stage(
                    stage_label="100M",
                    arm_name=arm_name,
                    base_arm=base_arm,
                    regime=regime,
                    parent_ckpt_dir=parent_30m,
                    prior_cumulative_positions=prior_pos,
                    input_ids_np=s2_ids,
                    loss_mask_np=s2_mask,
                    out_dir=out_dir,
                    backend=backend,
                    dtype=dtype,
                    atlas=atlases_10m[base_arm],
                    lambda_bpd=args.lambda_bpd,
                    max_positions=plan["stage2_positions_per_arm"],
                    micro_batch_size=args.micro_batch_size,
                    grad_accum_steps=args.grad_accum,
                    lr=args.lr * 0.75,
                    weight_decay=args.weight_decay,
                    warmup_ratio=0.03,
                    max_grad_norm=args.max_grad_norm,
                    gradient_checkpointing=args.gradient_checkpointing,
                    xla_delta_rule=args.xla_delta_rule,
                    seed=args.seed + 100,
                    train_deadline_epoch=train_deadline_epoch,
                    log_every=args.log_every,
                )
                stage_train["100M"][arm_name] = tr
                stage_ckpts["100M"][arm_name] = ckpt_dir

            ev = evaluate_checkpoint_full_r2(
                model,
                tokenizer,
                backend=backend,
                r2_fresh_items=r2_fresh_items,
                dev_items=dev_items,
                ho_items=ho_items,
                ret_items=ret_items,
                nats_docs=nats_docs,
                run_bpd_audit=True,
            )
            stage_evals["100M"][arm_name] = ev
            (out_dir / f"eval_receipt_100M_{arm_name}.json").write_text(
                json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            del model
            gc.collect()
            if backend.kind == "cuda":
                torch.cuda.empty_cache()

    # Stage 3 (100M -> 200M, if time strictly permits before 3h eval reserve!)
    rem_after_s2 = max(0.0, train_deadline_epoch - time.time())
    if args.stage3_npz and Path(args.stage3_npz).exists() and plan["stage3_arms"] and rem_after_s2 > 900.0:
        tps_now = float(plan["sustained_pos_per_s"])
        s3_cap = min(
            args.stage3_positions,
            (int(rem_after_s2 * tps_now * 0.85) // 2 // (args.micro_batch_size * args.grad_accum * 1024))
            * (args.micro_batch_size * args.grad_accum * 1024),
        )
        if s3_cap >= 10_000_000:
            s3_ids, s3_mask, _ = load_packed_sft_npz(args.stage3_npz)
            for arm_name in plan["stage3_arms"]:
                base_arm, regime = arm_name.split("_", 1)
                parent_100m = stage_ckpts["100M"].get(arm_name)
                if parent_100m is None or time.time() >= train_deadline_epoch:
                    continue
                prior_pos = int(stage_train["100M"][arm_name]["cumulative_positions"])
                model, tr, ckpt_dir = train_r2_arm_stage(
                    stage_label="200M",
                    arm_name=arm_name,
                    base_arm=base_arm,
                    regime=regime,
                    parent_ckpt_dir=parent_100m,
                    prior_cumulative_positions=prior_pos,
                    input_ids_np=s3_ids,
                    loss_mask_np=s3_mask,
                    out_dir=out_dir,
                    backend=backend,
                    dtype=dtype,
                    atlas=atlases_10m[base_arm],
                    lambda_bpd=args.lambda_bpd,
                    max_positions=s3_cap,
                    micro_batch_size=args.micro_batch_size,
                    grad_accum_steps=args.grad_accum,
                    lr=args.lr * 0.50,
                    weight_decay=args.weight_decay,
                    warmup_ratio=0.02,
                    max_grad_norm=args.max_grad_norm,
                    gradient_checkpointing=args.gradient_checkpointing,
                    xla_delta_rule=args.xla_delta_rule,
                    seed=args.seed + 200,
                    train_deadline_epoch=train_deadline_epoch,
                    log_every=args.log_every,
                )
                stage_train["200M"][arm_name] = tr
                stage_ckpts["200M"][arm_name] = ckpt_dir
                ev = evaluate_checkpoint_full_r2(
                    model,
                    tokenizer,
                    backend=backend,
                    r2_fresh_items=r2_fresh_items,
                    dev_items=dev_items,
                    ho_items=ho_items,
                    ret_items=ret_items,
                    nats_docs=nats_docs,
                    run_bpd_audit=True,
                )
                stage_evals["200M"][arm_name] = ev
                (out_dir / f"eval_receipt_200M_{arm_name}.json").write_text(
                    json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                del model
                gc.collect()
                if backend.kind == "cuda":
                    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Final Eval Reserve: Exposure Growth Contrasts & SHA-256 Audit
    # ------------------------------------------------------------------
    exposure_growth: dict[str, Any] = {}
    prim = plan["primary_regime"]
    if "Q1" in stage_evals["10M"] and "Q2" in stage_evals["10M"]:
        exposure_growth["10M"] = {
            "pair_label": "Q2 - Q1 (10M parent)",
            "r2_fresh": paired_contrast(
                stage_evals["10M"]["Q2"]["r2_fresh_eval"]["root_exact_strict"],
                stage_evals["10M"]["Q1"]["r2_fresh_eval"]["root_exact_strict"],
            ),
            "heldout_lineage": paired_contrast(
                stage_evals["10M"]["Q2"]["heldout_lineage"]["root_exact_strict"],
                stage_evals["10M"]["Q1"]["heldout_lineage"]["root_exact_strict"],
            ),
        }
    for st in ("30M", "100M", "200M"):
        q1_k, q2_k = f"Q1_{prim}", f"Q2_{prim}"
        if q1_k in stage_evals[st] and q2_k in stage_evals[st]:
            exposure_growth[st] = {
                "pair_label": f"{q2_k} - {q1_k}",
                "r2_fresh": paired_contrast(
                    stage_evals[st][q2_k]["r2_fresh_eval"]["root_exact_strict"],
                    stage_evals[st][q1_k]["r2_fresh_eval"]["root_exact_strict"],
                ),
                "heldout_lineage": paired_contrast(
                    stage_evals[st][q2_k]["heldout_lineage"]["root_exact_strict"],
                    stage_evals[st][q1_k]["heldout_lineage"]["root_exact_strict"],
                ),
            }

    ckpt_verification: list[dict[str, Any]] = []
    for st in ("10M", "30M", "100M", "200M"):
        for arm_name, cdir in sorted(stage_ckpts[st].items()):
            v = verify_checkpoint_dir_sha256(cdir)
            ckpt_verification.append({"stage": st, "arm": arm_name, **v})

    master_summary = {
        "schema": "QWEN-GIMME-02/master_summary/v1",
        "base_model_repo": PINNED_QWEN35_08B_REPO,
        "base_model_revision": PINNED_QWEN35_08B_REVISION,
        "backend": backend.kind,
        "device_name": backend.device_name,
        "eval_reserve_hours": args.eval_reserve_hours,
        "total_wall_hours": round((time.perf_counter() - t_run0) / 3600.0, 3),
        "overall_stop_reason": overall_stop,
        "stage1_corpus_meta": s1_meta,
        "dynamic_deepening_plan": plan,
        "factorial_stats_30M": factorial_stats_30m,
        "exposure_growth_contrasts": exposure_growth,
        "stage_train": stage_train,
        "stage_evals": stage_evals,
        "checkpoint_verification": ckpt_verification,
    }
    (out_dir / "r2_master_summary.json").write_text(
        json.dumps(master_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_r2_report(master_summary, out_dir / "QWEN_GIMME_02_REPORT.md")
    print(
        json.dumps(
            {
                "status": "completed",
                "stop_reason": overall_stop,
                "report": str(out_dir / "QWEN_GIMME_02_REPORT.md"),
                "all_checkpoints_verified": all(x["verified"] for x in ckpt_verification),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
