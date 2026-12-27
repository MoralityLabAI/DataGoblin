"""Matched 7-Arm Replay-Anchored SFT v2 + Calibrated Behavioral & M1 Evaluation Runner.

Loads verified pretrained checkpoints (compacted BF16 state_dict or FP32 pretrain_resume.pt),
anchors SFT with exact SHA-pinned already-seen pretraining replay packs from `nmc_60m_packed.npz`,
evaluates non-saturated counterfactual benchmarks (`dev_decision_v2`, `state_tracking_v2`),
language likelihood & retention (`dev_panel` 4-lane, `exp1_retention_cooldown`, `BLiMP`, `EWoK`),
inference depth-shift (`k_outer in {1..4}`, `k_inner in {1..3}` on retention AND behavioral axes),
explicit M1 calibration (token-level + behavioral risk-coverage vs softmax margin), Floodgates,
and EvalMath `preflight.py --report --strict` on `nmc_dev_pilot [62001..62096]`.

NEVER edits frozen `SHA256SUMS.json` files and NEVER opens `nmc_confirm_sealed [64001..64128]`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TOURN_ROOT = HERE.parent
for _p in (str(HERE), str(TOURN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_benchmarks import (  # noqa: E402
    TextEncoder,
    build_text_encoder,
    evaluate_metacoda_and_floodgates,
    generate_minimal_pairs,
    score_dev_panel_4lane,
    score_minimal_pairs,
    score_token_batches_likelihood,
)
from evalmath_gates import (  # noqa: E402
    _to_bounded_rational_str,
    run_evalmath_preflight,
)
from lsa_schedules import ARM_NAMES, assert_and_trace, get_arm_spec  # noqa: E402
from model_nested import SharedCoreNestedLM, get_preset  # noqa: E402
from run_tournament import (  # noqa: E402
    PackedCorpusBatchSequence,
    _load_retention_npz,
)
from supervision_bpd import (  # noqa: E402
    DEFAULT_ALPHA_OBS,
    DEFAULT_LAMBDA_AUX,
    DEFAULT_META_OBS_GAIN,
    BPDVisitCreditTracker,
    compute_arm_loss,
    fit_sft_bpd_atlas,
)
from v2_benchmarks import (  # noqa: E402
    V2CounterfactualTriple,
    build_sft_v2_training_batches,
    generate_dev_decision_v2_triples,
    generate_state_tracking_v2_triples,
    run_depth_shift_v2,
    score_v2_triples_batched,
)


V2_EVALMATH_CONTRASTS: dict[str, dict[str, Any]] = {
    # Original 8 preregistered pairs mapped to non-saturated v2 benchmarks
    "H1_nested_ce_vs_flat_matched_state_v2": {
        "candidate": "nested_ce",
        "baseline": "flat_matched",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/8",
    },
    "H1_nested_ce_vs_direct_state_v2": {
        "candidate": "nested_ce",
        "baseline": "direct",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/8",
    },
    "H1_nested_ce_vs_a2_state_v2": {
        "candidate": "nested_ce",
        "baseline": "a2",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/8",
    },
    "H1_nested_ce_vs_flat_matched_decision_v2": {
        "candidate": "nested_ce",
        "baseline": "flat_matched",
        "metric": "dev_decision_v2.strict_triple_acc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/2",
    },
    "H2_bpd_metacoda_vs_nested_ce_state_v2": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_ce",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/8",
    },
    "H2_bpd_metacoda_vs_generic_aux_state_v2": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_generic_aux",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/8",
    },
    "H2_bpd_metacoda_vs_shuffled_credit_state_v2": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_shuffled_credit",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/8",
    },
    "H2_bpd_metacoda_vs_shuffled_credit_post_sft_gain_v2": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_shuffled_credit",
        "metric": "state_tracking_v2.post_sft_gain_strict_triple",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/8",
    },
    # Direct 1B-scaling decision contrasts (including A2 retention reference & depth-shift behavioral gain)
    "V2_bpd_vs_a2_state_strict": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "a2",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/8",
    },
    "V2_bpd_vs_flat_state_strict": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "flat_matched",
        "metric": "state_tracking_v2.strict_triple_acc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/8",
    },
    "V2_bpd_vs_a2_decision_strict": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "a2",
        "metric": "dev_decision_v2.strict_triple_acc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/2",
    },
    "V2_bpd_vs_flat_decision_strict": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "flat_matched",
        "metric": "dev_decision_v2.strict_triple_acc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/2",
    },
    "V2_bpd_vs_generic_decision_strict": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_generic_aux",
        "metric": "dev_decision_v2.strict_triple_acc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/2",
    },
    "V2_bpd_vs_a2_beyond_fc": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "a2",
        "metric": "state_tracking_v2.beyond_horizon_fc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/12",
    },
    "V2_bpd_vs_flat_beyond_fc": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "flat_matched",
        "metric": "state_tracking_v2.beyond_horizon_fc",
        "min_effect": "0.04",
        "target_effect": "0.08",
        "resolution": "1/12",
    },
    "V2_bpd_vs_shuffled_depth_k3_m_k2_beyond_fc": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "nested_shuffled_credit",
        "metric": "depth_shift.k3_minus_k2_beyond_fc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/12",
    },
    "V2_bpd_vs_flat_depth_k3_m_k2_beyond_fc": {
        "candidate": "nested_bpd_metacoda",
        "baseline": "flat_matched",
        "metric": "depth_shift.k3_minus_k2_beyond_fc",
        "min_effect": "0.03",
        "target_effect": "0.07",
        "resolution": "1/12",
    },
}


def load_pretrained_arm_checkpoint(
    weights_dir: Path,
    *,
    preset_name: str,
    seed: int,
    arm: str,
    device: torch.device,
) -> tuple[SharedCoreNestedLM, dict[str, Any]]:
    """Load exact pretrained checkpoint (BF16 compact state_dict or FP32 resume dict) into FP32 master model."""
    preset = get_preset(preset_name)
    model = SharedCoreNestedLM(preset, arm=arm)

    bf16_path = weights_dir / f"seed{seed}_{arm}_bf16.pt"
    meta_path = weights_dir / f"seed{seed}_{arm}_meta.json"
    resume_path = weights_dir / f"seed{seed}_{arm}_pretrain_resume.pt"

    meta_info: dict[str, Any] = {}
    if bf16_path.is_file():
        raw_sd = torch.load(bf16_path, map_location="cpu", weights_only=True)
        sd_fp32 = {k: v.float() for k, v in raw_sd.items()}
        model.load_state_dict(sd_fp32, strict=True)
        ckpt_source = bf16_path.name
        if meta_path.is_file():
            meta_info = json.loads(meta_path.read_text(encoding="utf-8"))
    elif resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        sd = ckpt["model_state"] if "model_state" in ckpt else ckpt
        sd_fp32 = {k: v.float() for k, v in sd.items()}
        model.load_state_dict(sd_fp32, strict=True)
        ckpt_source = resume_path.name
        meta_info = {
            "meta": ckpt.get("meta", {}),
            "bpd_tracker_state": ckpt.get("bpd_tracker_state"),
        }
    else:
        raise FileNotFoundError(
            f"No checkpoint found for seed={seed} arm={arm} in {weights_dir} "
            f"(checked {bf16_path.name} and {resume_path.name})"
        )

    model.to(device=device)
    # Verify schedule trace invariant
    ids_chk = torch.arange(16, dtype=torch.long, device=device)[None] % preset.vocab_size
    visits: list[dict[str, Any]] = []
    with torch.no_grad():
        _ = model(ids_chk, grad_ckpt=False, trace_out=visits)
    trace_info = assert_and_trace(arm, model, visits)
    meta_info["checkpoint_file"] = ckpt_source
    meta_info["unique_params"] = model.unique_parameter_count()
    meta_info["schedule_trace_sha256"] = trace_info["trace_sha256"]
    return model, meta_info


def build_replay_batches_from_packed_npz(
    packed_npz: Path,
    *,
    n_microbatches: int,
    batch_size: int = 1,
    seq_len: int = 2048,
    max_source_pack: int = 28800,
    seed: int = 20261225,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], str, dict[str, Any]]:
    """Deterministically sample already-seen pretraining replay packs strictly from packs[0:max_source_pack].

    Never touches packs >= 28800, exp1_retention_cooldown, or dev_panel.
    """
    arr = np.load(packed_npz, allow_pickle=False)
    input_ids = arr["input_ids"]
    mask_bits = arr["mask_bits"]
    last_target = arr["last_target"]
    total_packs, pack_seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if seq_len > pack_seq_len:
        raise ValueError(f"Requested replay seq_len={seq_len} > packed seq_len={pack_seq_len}")
    hi = min(total_packs, int(max_source_pack))
    if hi < batch_size:
        raise ValueError(f"Insufficient replay packs ({hi}) for batch_size={batch_size}")

    rng = random.Random(seed)
    n_packs_needed = n_microbatches * batch_size
    if n_packs_needed <= hi:
        chosen = rng.sample(range(hi), n_packs_needed)
    else:
        chosen = [rng.randrange(hi) for _ in range(n_packs_needed)]

    sub_ids = np.ascontiguousarray(input_ids[chosen], dtype=np.uint16)
    sub_msk = np.ascontiguousarray(mask_bits[chosen], dtype=np.uint8)
    sub_lt = np.ascontiguousarray(last_target[chosen], dtype=np.uint16)
    seq_obj = PackedCorpusBatchSequence(sub_ids, sub_msk, sub_lt, batch_size=batch_size)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    h = hashlib.sha256()
    for i in range(len(seq_obj)):
        x, y = seq_obj[i]
        if seq_len < pack_seq_len:
            x = x[:, :seq_len].contiguous()
            y = y[:, :seq_len].contiguous()
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
        batches.append((x, y))

    info = {
        "source_pack_range": [0, hi],
        "n_microbatches": len(batches),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_replay_tokens": len(batches) * batch_size * seq_len,
        "replay_seed": seed,
    }
    return batches, h.hexdigest(), info


def train_replay_anchored_sft_v2(
    model: SharedCoreNestedLM,
    *,
    sft_batches: list[tuple[torch.Tensor, torch.Tensor]],
    replay_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    n_steps: int,
    sft_micro_per_step: int,
    replay_micro_per_step: int,
    replay_weight: float,
    lr: float,
    weight_decay: float,
    lambda_aux: float,
    alpha_obs: float,
    meta_obs_gain: float,
    use_bf16_amp: bool,
    sft_bpd_tracker: BPDVisitCreditTracker | None,
    replay_bpd_tracker: BPDVisitCreditTracker | None,
) -> dict[str, Any]:
    """Run exact matched Replay-Anchored SFT v2 combining behavioral supervision and pretraining replay."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    warmup = max(1, n_steps // 10)
    w_rep = float(max(0.0, min(1.0, replay_weight)))
    w_sft = 1.0 - w_rep

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.monotonic()
    sft_ce_hist: list[float] = []
    rep_ce_hist: list[float] = []
    sft_aux_hist: list[float] = []
    rep_aux_hist: list[float] = []
    sft_sup_tokens = 0
    rep_sup_tokens = 0
    fwd_tokens = 0
    max_grad_norm = 0.0
    log_every = max(1, n_steps // 8)

    sft_ptr = 0
    rep_ptr = 0

    for step in range(1, n_steps + 1):
        if step <= warmup:
            scale = step / float(warmup)
        else:
            prog = min(1.0, (step - warmup) / float(max(1, n_steps - warmup)))
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        opt.zero_grad(set_to_none=True)
        step_sft_ce = 0.0
        step_sft_aux = 0.0
        step_rep_ce = 0.0
        step_rep_aux = 0.0

        # 1. SFT behavioral microbatches (grad_ckpt=True keeps peak VRAM strictly <= 2.3 GiB!)
        if w_sft > 0.0 and sft_micro_per_step > 0:
            for mi in range(sft_micro_per_step):
                ids, tgt = sft_batches[sft_ptr % len(sft_batches)]
                sft_ptr += 1
                ids = ids.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16_amp and device.type == "cuda",
                ):
                    loss, rec = compute_arm_loss(
                        model,
                        ids,
                        tgt,
                        grad_ckpt=True,
                        lambda_aux=lambda_aux,
                        alpha_obs=alpha_obs,
                        meta_obs_gain=meta_obs_gain,
                        bpd_tracker=sft_bpd_tracker,
                        step_idx=(step - 1) * (sft_micro_per_step + replay_micro_per_step) + mi + 1,
                    )
                (loss * (w_sft / float(sft_micro_per_step))).backward()
                del loss
                step_sft_ce += rec["ce_loss"] / float(sft_micro_per_step)
                step_sft_aux += rec["aux_loss_weighted"] / float(sft_micro_per_step)
                sft_sup_tokens += int(rec["n_valid_targets"])
                fwd_tokens += int(ids.numel())

        # 2. Pretraining replay microbatches (grad_ckpt=True + del loss caps VRAM strictly)
        if w_rep > 0.0 and replay_micro_per_step > 0 and replay_batches:
            for ri in range(replay_micro_per_step):
                ids, tgt = replay_batches[rep_ptr % len(replay_batches)]
                rep_ptr += 1
                ids = ids.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16_amp and device.type == "cuda",
                ):
                    loss, rec = compute_arm_loss(
                        model,
                        ids,
                        tgt,
                        grad_ckpt=True,
                        lambda_aux=lambda_aux,
                        alpha_obs=alpha_obs,
                        meta_obs_gain=meta_obs_gain,
                        bpd_tracker=replay_bpd_tracker,
                        step_idx=(step - 1) * (sft_micro_per_step + replay_micro_per_step) + sft_micro_per_step + ri + 1,
                    )
                (loss * (w_rep / float(replay_micro_per_step))).backward()
                del loss
                step_rep_ce += rec["ce_loss"] / float(replay_micro_per_step)
                step_rep_aux += rec["aux_loss_weighted"] / float(replay_micro_per_step)
                rep_sup_tokens += int(rec["n_valid_targets"])
                fwd_tokens += int(ids.numel())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu())
        max_grad_norm = max(max_grad_norm, gnorm)
        opt.step()
        if device.type == "cuda" and (step % 25 == 0):
            torch.cuda.empty_cache()

        sft_ce_hist.append(step_sft_ce)
        sft_aux_hist.append(step_sft_aux)
        if w_rep > 0.0:
            rep_ce_hist.append(step_rep_ce)
            rep_aux_hist.append(step_rep_aux)

        if step % log_every == 0 or step == n_steps:
            el = time.monotonic() - t0
            tps = fwd_tokens / max(1e-6, el)
            print(
                f"    [sft_v2 {model.arm}] step {step}/{n_steps} "
                f"sft_ce={step_sft_ce:.4f} rep_ce={step_rep_ce:.4f} "
                f"aux_sft={step_sft_aux:.4f} lr={lr * scale:.2e} gnorm={gnorm:.2f} "
                f"{tps:,.0f} tok/s ({el:.1f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 4)
    else:
        peak_gb = 0.0
    wall_s = round(time.monotonic() - t0, 4)

    return {
        "phase": "sft_v2_replay",
        "optimizer_steps": n_steps,
        "sft_micro_per_step": sft_micro_per_step,
        "replay_micro_per_step": replay_micro_per_step,
        "replay_weight": w_rep,
        "lr": lr,
        "weight_decay": weight_decay,
        "lambda_aux": 0.0 if model.arm_spec.supervision == "ordinary_ce" else float(lambda_aux),
        "sft_supervised_tokens": sft_sup_tokens,
        "replay_supervised_tokens": rep_sup_tokens,
        "forward_tokens": fwd_tokens,
        "wall_seconds": wall_s,
        "tokens_per_second": round(fwd_tokens / max(1e-6, wall_s), 1),
        "peak_vram_gb": peak_gb,
        "max_preclip_grad_norm": round(max_grad_norm, 4),
        "sft_ce_first": round(sft_ce_hist[0], 6) if sft_ce_hist else None,
        "sft_ce_last": round(sft_ce_hist[-1], 6) if sft_ce_hist else None,
        "sft_ce_last10_mean": round(float(np.mean(sft_ce_hist[-10:])), 6) if sft_ce_hist else None,
        "replay_ce_first": round(rep_ce_hist[0], 6) if rep_ce_hist else None,
        "replay_ce_last": round(rep_ce_hist[-1], 6) if rep_ce_hist else None,
        "replay_ce_last10_mean": round(float(np.mean(rep_ce_hist[-10:])), 6) if rep_ce_hist else None,
        "sft_aux_weighted_mean": round(float(np.mean(sft_aux_hist)), 6) if sft_aux_hist else 0.0,
        "replay_aux_weighted_mean": round(float(np.mean(rep_aux_hist)), 6) if rep_aux_hist else 0.0,
    }


@torch.no_grad()
def evaluate_v2_all_axes(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    *,
    decision_triples: list[V2CounterfactualTriple],
    state_triples: list[V2CounterfactualTriple],
    minimal_pairs: list[Any],
    retention_batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    dev_panel_dir: Path | None,
    device: torch.device,
    outer_depths: tuple[int, ...],
    inner_depths: tuple[int, ...],
    eval_batch_size: int = 64,
    run_depth_shift: bool = True,
) -> dict[str, Any]:
    """Run complete non-saturated 6-axis + behavioral depth-shift + M1 evaluation."""
    t0 = time.monotonic()
    use_amp = device.type == "cuda"

    def _flush(tag: str) -> None:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            al = torch.cuda.memory_allocated(device) / 1e9
            rs = torch.cuda.memory_reserved(device) / 1e9
            print(f"    [eval:{tag}] t={time.monotonic() - t0:.1f}s alloc={al:.2f}GB res={rs:.2f}GB", flush=True)

    dec_ev = score_v2_triples_batched(
        model, enc, decision_triples, device, batch_size=eval_batch_size, collect_m1=True
    )
    _flush("dec")
    st_ev = score_v2_triples_batched(
        model, enc, state_triples, device, batch_size=eval_batch_size, collect_m1=True
    )
    _flush("st")
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        mp_ev = score_minimal_pairs(model, enc, minimal_pairs, device)
    _flush("mp")
    ret_ev = score_token_batches_likelihood(model, retention_batches, device)
    _flush("ret")
    dp_ev = (
        score_dev_panel_4lane(model, enc, dev_panel_dir, device, max_records_per_lane=32)
        if (dev_panel_dir is not None and dev_panel_dir.is_dir())
        else {"present": False}
    )
    _flush("dp")
    meta_fg = evaluate_metacoda_and_floodgates(model, retention_batches, device)
    _flush("meta_fg")
    ds_ev = (
        run_depth_shift_v2(
            model,
            enc,
            decision_triples,
            state_triples,
            retention_batches,
            device,
            outer_depths=outer_depths,
            inner_depths=inner_depths,
            batch_size=eval_batch_size,
        )
        if run_depth_shift
        else None
    )
    if run_depth_shift:
        _flush("ds")
    return {
        "eval_wall_seconds": round(time.monotonic() - t0, 4),
        "dev_decision_v2": dec_ev,
        "state_tracking_v2": st_ev,
        "minimal_pairs": mp_ev,
        "likelihood_and_retention": ret_ev,
        "dev_panel_4lane": dp_ev,
        "depth_shift_v2": ds_ev,
        "metacoda_token_retention": meta_fg["metacoda_observability"],
        "floodgates_readonly": meta_fg["floodgates_readonly"],
    }


def _collect_root_metric(arm_rec: dict[str, Any], phase: str, metric: str) -> dict[str, float]:
    ev = arm_rec[phase]
    if metric == "state_tracking_v2.strict_triple_acc":
        return {r: float(v["strict_triple_acc"]) for r, v in ev["state_tracking_v2"]["per_root"].items()}
    if metric == "state_tracking_v2.beyond_horizon_fc":
        return {
            r: float(v["beyond_horizon_fc"])
            for r, v in ev["state_tracking_v2"]["per_root"].items()
            if v.get("beyond_horizon_fc") is not None
        }
    if metric == "dev_decision_v2.strict_triple_acc":
        return {r: float(v["strict_triple_acc"]) for r, v in ev["dev_decision_v2"]["per_root"].items()}
    if metric == "state_tracking_v2.post_sft_gain_strict_triple":
        pre = _collect_root_metric(arm_rec, "eval_pre_sft", "state_tracking_v2.strict_triple_acc")
        post = _collect_root_metric(arm_rec, "eval_post_sft", "state_tracking_v2.strict_triple_acc")
        return {r: post[r] - pre[r] for r in sorted(pre.keys() & post.keys())}
    if metric == "depth_shift.k3_minus_k2_beyond_fc":
        ds = ev.get("depth_shift_v2") or {}
        return {r: float(v) for r, v in (ds.get("per_root_k3_minus_k2_beyond_fc") or {}).items()}
    raise ValueError(f"Unsupported metric: {metric!r}")


def run_v2_evalmath_suite(
    arms_map: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    evalmath_root: Path | None,
    confirm_units_planned: int = 128,
) -> dict[str, Any]:
    """Run EvalMath `preflight.py --report --strict` across all V2 contrasts with matched shuffled sham."""
    em_dir = out_dir / "evalmath_preflight_v2"
    em_dir.mkdir(parents=True, exist_ok=True)
    planned_n = len(V2_EVALMATH_CONTRASTS)
    results: dict[str, Any] = {}

    for cid, cfg in V2_EVALMATH_CONTRASTS.items():
        cand = cfg["candidate"]
        base = cfg["baseline"]
        metric = cfg["metric"]
        if cand not in arms_map or base not in arms_map:
            results[cid] = {"skipped": True, "reason": f"Missing arm(s): {cand} or {base}"}
            continue

        c_map = _collect_root_metric(arms_map[cand], "eval_post_sft", metric)
        b_map = _collect_root_metric(arms_map[base], "eval_post_sft", metric)
        common = sorted(c_map.keys() & b_map.keys())
        paired = {r: c_map[r] - b_map[r] for r in common}

        # Matched physical sham: equal-budget wrong-visit control (nested_shuffled_credit - nested_ce)
        shams: dict[str, list[float]] = {}
        if "nested_shuffled_credit" in arms_map and "nested_ce" in arms_map:
            sh_map = _collect_root_metric(arms_map["nested_shuffled_credit"], "eval_post_sft", metric)
            nc_map = _collect_root_metric(arms_map["nested_ce"], "eval_post_sft", metric)
            for r in common:
                if r in sh_map and r in nc_map:
                    shams[r] = [sh_map[r] - nc_map[r]]

        pilot_rows = [
            {
                "unit_id": f"root-{uid}",
                "paired_effect": _to_bounded_rational_str(paired[uid]),
                "sham_effects": [_to_bounded_rational_str(z) for z in shams.get(uid, [0.0])],
            }
            for uid in common
        ]
        manifest = {
            "schema_version": 1,
            "evaluation_phase": "pre_run_planning",
            "experiment_id": f"NMC-100M-SFT-V2-{cid}",
            "independent_unit": "disjoint generator root seed in nmc_dev_pilot [62001..62096]",
            "alpha": "0.05",
            "scientific_min_effect": cfg["min_effect"],
            "target_effect": cfg["target_effect"],
            "measurement_resolution": cfg["resolution"],
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": planned_n,
            "confirm_units_planned": int(confirm_units_planned),
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_rows,
        }
        res = run_evalmath_preflight(
            manifest,
            em_dir / f"{cid}_manifest.json",
            em_dir / f"{cid}_report.json",
            evalmath_root=evalmath_root,
        )
        rep = res.get("report") or {}
        vals = [paired[r] for r in common]
        results[cid] = {
            "candidate": cand,
            "baseline": base,
            "metric": metric,
            "n_roots": len(common),
            "pilot_mean_diff": round(float(np.mean(vals)), 5) if vals else None,
            "pilot_sd_diff": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else None,
            "evalmath_invoked": res.get("evalmath_invoked"),
            "exit_code": res.get("exit_code"),
            "verdict": rep.get("verdict"),
            "compute_allocation_verdict": rep.get("compute_allocation_verdict"),
            "confirmation_authorized": rep.get("confirmation_authorized"),
            "recommended_confirm_units": rep.get("approx_worlds_for_80pct_power"),
            "reasons": rep.get("reasons"),
        }
    return results


def build_compact_arm_row(arm: str, cell: dict[str, Any]) -> dict[str, Any]:
    pre = cell["eval_pre_sft"]
    post = cell["eval_post_sft"]
    dp_pre = (pre.get("dev_panel_4lane") or {}).get("overall_nats_per_byte")
    dp_post = (post.get("dev_panel_4lane") or {}).get("overall_nats_per_byte")
    ret_pre = (pre.get("likelihood_and_retention") or {}).get("nats_per_byte")
    ret_post = (post.get("likelihood_and_retention") or {}).get("nats_per_byte")
    bl_pre = ((pre.get("minimal_pairs") or {}).get("blimp") or {}).get("acc")
    bl_post = ((post.get("minimal_pairs") or {}).get("blimp") or {}).get("acc")
    ew_pre = ((pre.get("minimal_pairs") or {}).get("ewok") or {}).get("acc")
    ew_post = ((post.get("minimal_pairs") or {}).get("ewok") or {}).get("acc")

    dec_pre = pre["dev_decision_v2"]["overall"]
    dec_post = post["dev_decision_v2"]["overall"]
    st_pre = pre["state_tracking_v2"]["overall"]
    st_post = post["state_tracking_v2"]["overall"]
    st_in = post["state_tracking_v2"]["by_horizon"].get("in_horizon", {})
    st_ood = post["state_tracking_v2"]["by_horizon"].get("beyond_horizon", {})

    ds_post = (post.get("depth_shift_v2") or {}).get("depth_extrapolation_deltas") or {}
    ds_pre = (pre.get("depth_shift_v2") or {}).get("depth_extrapolation_deltas") or {}

    m1_tok_pre = pre.get("metacoda_token_retention") or {}
    m1_tok_post = post.get("metacoda_token_retention") or {}
    beh_st_unc = post["state_tracking_v2"].get("behavioral_uncertainty") or {}
    beh_dec_unc = post["dev_decision_v2"].get("behavioral_uncertainty") or {}

    return {
        "arm": arm,
        "dev_panel_pre": dp_pre,
        "dev_panel_post": dp_post,
        "dev_panel_delta": round(dp_post - dp_pre, 6) if (dp_pre is not None and dp_post is not None) else None,
        "ret_pre": ret_pre,
        "ret_post": ret_post,
        "ret_delta": round(ret_post - ret_pre, 6) if (ret_pre is not None and ret_post is not None) else None,
        "blimp_pre": bl_pre,
        "blimp_post": bl_post,
        "ewok_pre": ew_pre,
        "ewok_post": ew_post,
        "decision_v2_pre_fc": dec_pre.get("mean_fc_acc"),
        "decision_v2_post_fc": dec_post.get("mean_fc_acc"),
        "decision_v2_post_strict": dec_post.get("strict_triple_acc"),
        "decision_v2_post_nll": dec_post.get("answer_only_nll"),
        "state_v2_pre_fc": st_pre.get("mean_fc_acc"),
        "state_v2_post_fc": st_post.get("mean_fc_acc"),
        "state_v2_post_strict": st_post.get("strict_triple_acc"),
        "state_v2_in_fc": st_in.get("mean_fc_acc"),
        "state_v2_in_strict": st_in.get("strict_triple_acc"),
        "state_v2_beyond_fc": st_ood.get("mean_fc_acc"),
        "state_v2_beyond_strict": st_ood.get("strict_triple_acc"),
        "state_v2_post_nll": st_post.get("answer_only_nll"),
        "state_v2_by_family_post": {
            f: {"fc": v.get("mean_fc_acc"), "strict": v.get("strict_triple_acc"), "nll": v.get("answer_only_nll")}
            for f, v in post["state_tracking_v2"]["by_family"].items()
        },
        "decision_v2_by_family_post": {
            f: {"fc": v.get("mean_fc_acc"), "strict": v.get("strict_triple_acc"), "nll": v.get("answer_only_nll")}
            for f, v in post["dev_decision_v2"]["by_family"].items()
        },
        "depth_ret_k4_m_k2_pre": ds_pre.get("retention_nats_per_byte_k4_minus_k2"),
        "depth_ret_k4_m_k2_post": ds_post.get("retention_nats_per_byte_k4_minus_k2"),
        "depth_ret_k3_m_k2_post": ds_post.get("retention_nats_per_byte_k3_minus_k2"),
        "depth_beyond_fc_k3_m_k2_post": ds_post.get("state_beyond_mean_fc_acc_k3_minus_k2"),
        "depth_beyond_fc_k4_m_k2_post": ds_post.get("state_beyond_mean_fc_acc_k4_minus_k2"),
        "depth_decision_fc_k3_m_k2_post": ds_post.get("decision_mean_fc_acc_k3_minus_k2"),
        "depth_decision_fc_k4_m_k2_post": ds_post.get("decision_mean_fc_acc_k4_minus_k2"),
        "m1_tok_auroc_pre": m1_tok_pre.get("error_prob_auroc"),
        "m1_tok_auroc_post": m1_tok_post.get("error_prob_auroc"),
        "m1_tok_brier_post": m1_tok_post.get("error_prob_brier"),
        "m1_tok_ece_post": m1_tok_post.get("error_prob_ece"),
        "m1_tok_progress_r_post": m1_tok_post.get("progress_nll_r"),
        "beh_state_softmax_auroc": (beh_st_unc.get("softmax_prob") or {}).get("auroc"),
        "beh_state_softmax_aurc": (beh_st_unc.get("softmax_prob") or {}).get("aurc"),
        "beh_state_m1_auroc": (beh_st_unc.get("metacoda_m1") or {}).get("auroc"),
        "beh_state_m1_brier": (beh_st_unc.get("metacoda_m1") or {}).get("brier"),
        "beh_state_m1_aurc": (beh_st_unc.get("metacoda_m1") or {}).get("aurc"),
        "beh_state_comb_minus_sm_aurc": beh_st_unc.get("combined_minus_softmax_aurc"),
        "beh_dec_softmax_auroc": (beh_dec_unc.get("softmax_prob") or {}).get("auroc"),
        "beh_dec_softmax_aurc": (beh_dec_unc.get("softmax_prob") or {}).get("aurc"),
        "beh_dec_m1_auroc": (beh_dec_unc.get("metacoda_m1") or {}).get("auroc"),
        "beh_dec_m1_brier": (beh_dec_unc.get("metacoda_m1") or {}).get("brier"),
        "beh_dec_m1_aurc": (beh_dec_unc.get("metacoda_m1") or {}).get("aurc"),
        "beh_dec_comb_minus_sm_aurc": beh_dec_unc.get("combined_minus_softmax_aurc"),
        "fg_cos_pre": (pre.get("floodgates_readonly") or {}).get("mean_cross_visit_cos"),
        "fg_cos_post": (post.get("floodgates_readonly") or {}).get("mean_cross_visit_cos"),
        "sft_v2_wall_s": cell["sft_v2"]["wall_seconds"],
        "sft_v2_peak_vram_gb": cell["sft_v2"]["peak_vram_gb"],
        "sft_v2_max_gnorm": cell["sft_v2"]["max_preclip_grad_norm"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Replay-Anchored SFT v2 + Calibrated Behavioral Eval.")
    ap.add_argument("--weights-dir", type=Path, required=True, help="Directory with pretrained seed{seed}_{arm}_bf16.pt")
    ap.add_argument("--data-dir", type=Path, required=True, help="Unpacked nmc_data directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for v2 cells & reports")
    ap.add_argument("--preset", type=str, default="100m_param")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--arms", type=str, default=",".join(ARM_NAMES))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--eval-split", type=str, default="nmc_dev_pilot")
    ap.add_argument("--eval-roots", type=int, default=96)
    ap.add_argument("--sft-roots", type=int, default=96)
    ap.add_argument("--decision-draws", type=int, default=8)
    ap.add_argument("--state-draws", type=int, default=12)
    ap.add_argument("--n-steps", type=int, default=400, help="Optimizer steps for replay-anchored SFT v2")
    ap.add_argument("--sft-batch-size", type=int, default=16)
    ap.add_argument("--sft-micro-per-step", type=int, default=2)
    ap.add_argument("--replay-micro-per-step", type=int, default=2)
    ap.add_argument("--replay-batch-size", type=int, default=1)
    ap.add_argument("--replay-seq-len", type=int, default=2048)
    ap.add_argument("--replay-weight", type=float, default=0.50)
    ap.add_argument("--lr-sft", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lambda-aux", type=float, default=DEFAULT_LAMBDA_AUX)
    ap.add_argument("--alpha-obs", type=float, default=DEFAULT_ALPHA_OBS)
    ap.add_argument("--meta-obs-gain", type=float, default=DEFAULT_META_OBS_GAIN)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--vram-cap-gb", type=float, default=3.8, help="Hard per-process CUDA allocator cap (prevents Windows WDDM shared-RAM spill)")
    ap.add_argument("--outer-depths", type=str, default="1,2,3,4")
    ap.add_argument("--inner-depths", type=str, default="1,2,3")
    ap.add_argument("--evalmath-root", type=Path, default=None)
    ap.add_argument("--skip-pre-depth-shift", action="store_true", help="Skip depth-shift on Pre-SFT to save time during pilot")
    ap.add_argument("--resume", action="store_true", help="Skip arms whose cell_v2_{seed}_{arm}.json already exists")
    ap.add_argument("--save-post-sft-bf16", action="store_true", help="Optionally save post-SFT BF16 state_dicts")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.eval_split == "nmc_confirm_sealed":
        raise PermissionError("nmc_confirm_sealed is SEALED. Evaluate only on nmc_dev_pilot or nmc_smoke.")

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    use_bf16_amp = device.type == "cuda"
    if device.type == "cuda" and args.vram_cap_gb > 0:
        dev_idx = 0 if device.index is None else int(device.index)
        tot_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)
        frac = max(0.05, min(0.95, float(args.vram_cap_gb) / tot_gb))
        torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
        print(f"[vram_cap] hard CUDA allocator cap set to {args.vram_cap_gb:.2f} GiB ({frac:.3f} of {tot_gb:.2f} GiB)", flush=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        get_arm_spec(a)  # validates arm name

    outer_depths = tuple(int(x) for x in args.outer_depths.split(",") if x.strip())
    inner_depths = tuple(int(x) for x in args.inner_depths.split(",") if x.strip())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc = build_text_encoder(args.data_dir / "tokenizer.json")

    # 1. Build evaluation benchmarks FIRST so we can strictly assert zero train/eval problem-key overlap!
    eval_dec = generate_dev_decision_v2_triples(args.eval_split, max_roots=args.eval_roots, draws_per_root=1)
    eval_st = generate_state_tracking_v2_triples(
        args.eval_split,
        max_roots=args.eval_roots,
        include_atomic_l1=False,
        include_beyond_horizon=True,
        draws_per_root=1,
        s3_partition="eval",
    )
    eval_keys = {t.canonical_key for t in (*eval_dec, *eval_st)}
    minimal_pairs = generate_minimal_pairs(
        args.eval_split,
        max_roots=args.eval_roots,
        external_blimp_ewok_json=args.data_dir / "babylm_blimp_ewok.json",
    )
    # batch_size=1 gives bit-identical retention nats/B & M1 metrics while halving peak M1 logit VRAM on Windows WDDM
    retention_batches = _load_retention_npz(args.data_dir / "exp1_retention_cooldown.npz", enc, batch_size=1, max_packs=16)
    dev_panel_dir = args.data_dir / "dev_panel"

    # 2. Build exact matched SFT v2 training stream (strictly nmc_fit_atlas) & verify zero overlap
    n_sft_micro = args.n_steps * max(1, args.sft_micro_per_step)
    sft_batches, train_keys, sft_sha, sft_data_stats = build_sft_v2_training_batches(
        enc,
        max_roots=args.sft_roots,
        decision_draws_per_root=args.decision_draws,
        state_draws_per_root=args.state_draws,
        batch_size=args.sft_batch_size,
        max_seq_len=256,
        n_microbatches=n_sft_micro,
        seed=20261225,
        exclude_canonical_keys=eval_keys,
    )
    assert len(train_keys & eval_keys) == 0, "FATAL: train/eval canonical_key overlap detected!"

    # 3. Build exact matched Replay stream strictly from already-seen packs[0:28800]
    n_rep_micro = args.n_steps * max(1, args.replay_micro_per_step)
    if args.replay_weight > 0.0 and args.replay_micro_per_step > 0:
        replay_batches, replay_sha, replay_stats = build_replay_batches_from_packed_npz(
            args.data_dir / "nmc_60m_packed.npz",
            n_microbatches=n_rep_micro,
            batch_size=args.replay_batch_size,
            seq_len=args.replay_seq_len,
            max_source_pack=28800,
            seed=20261225,
        )
    else:
        replay_batches, replay_sha, replay_stats = [], "none", {"n_microbatches": 0}

    print(
        f"[sft_v2_replay] device={device} preset={args.preset} seed={args.seed} arms={arms}\n"
        f"  steps={args.n_steps} lr={args.lr_sft} replay_w={args.replay_weight} "
        f"sft_sha={sft_sha[:12]} (overlap={len(train_keys & eval_keys)}) replay_sha={replay_sha[:12]}",
        flush=True,
    )

    arms_map: dict[str, dict[str, Any]] = {}
    for arm in arms:
        cell_path = args.out_dir / f"cell_v2_seed{args.seed}_{arm}.json"
        if args.resume and cell_path.is_file():
            print(f"[resume] loading existing {cell_path.name}", flush=True)
            arms_map[arm] = json.loads(cell_path.read_text(encoding="utf-8"))
            continue

        print(f"\n=== ARM: {arm} (seed={args.seed}) ===", flush=True)
        torch.manual_seed(args.seed + 777)
        np.random.seed(args.seed + 777)
        random.seed(args.seed + 777)

        model, ckpt_meta = load_pretrained_arm_checkpoint(
            args.weights_dir,
            preset_name=args.preset,
            seed=args.seed,
            arm=arm,
            device=device,
        )

        # Pre-SFT v2 evaluation
        eval_pre = evaluate_v2_all_axes(
            model,
            enc,
            decision_triples=eval_dec,
            state_triples=eval_st,
            minimal_pairs=minimal_pairs,
            retention_batches=retention_batches,
            dev_panel_dir=dev_panel_dir,
            device=device,
            outer_depths=outer_depths,
            inner_depths=inner_depths,
            eval_batch_size=args.eval_batch_size,
            run_depth_shift=not args.skip_pre_depth_shift,
        )
        print(
            f"  [pre ] dp={eval_pre['dev_panel_4lane'].get('overall_nats_per_byte')} "
            f"ret={eval_pre['likelihood_and_retention'].get('nats_per_byte')} "
            f"dec_fc={eval_pre['dev_decision_v2']['overall']['mean_fc_acc']:.3f} "
            f"st_fc={eval_pre['state_tracking_v2']['overall']['mean_fc_acc']:.3f} "
            f"({eval_pre['eval_wall_seconds']:.1f}s)",
            flush=True,
        )

        # Fit frozen nmc_fit_atlas BPD atlas on SFT batches + preserve pretrain BPD weights for replay
        sft_atlas: dict[str, Any] | None = None
        sft_tracker: BPDVisitCreditTracker | None = None
        rep_tracker: BPDVisitCreditTracker | None = None
        if model.arm_spec.supervision in ("bpd_metacoda", "shuffled_credit"):
            atlas_batches = [(x.to(device), y.to(device)) for x, y in sft_batches[:32]]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                sft_atlas = fit_sft_bpd_atlas(model, atlas_batches)
            del atlas_batches
            sft_tracker = BPDVisitCreditTracker(frozen_weights=sft_atlas["bpd_visit_weights"])

            pre_bpd = (ckpt_meta.get("bpd_tracker_state") or {}).get("weights")
            if pre_bpd and len(pre_bpd) == 4:
                rep_weights = [float(w) for w in pre_bpd]
            else:
                rep_atlas_b = [(x.to(device), y.to(device)) for x, y in replay_batches[:8]]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                    rep_weights = fit_sft_bpd_atlas(model, rep_atlas_b)["bpd_visit_weights"]
                del rep_atlas_b
            rep_tracker = BPDVisitCreditTracker(frozen_weights=rep_weights)
            sft_atlas["replay_bpd_weights_used"] = [round(w, 6) for w in rep_weights]

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Run Replay-Anchored SFT v2
        sft_rec = train_replay_anchored_sft_v2(
            model,
            sft_batches=sft_batches,
            replay_batches=replay_batches,
            device=device,
            n_steps=args.n_steps,
            sft_micro_per_step=args.sft_micro_per_step,
            replay_micro_per_step=args.replay_micro_per_step,
            replay_weight=args.replay_weight,
            lr=args.lr_sft,
            weight_decay=args.weight_decay,
            lambda_aux=args.lambda_aux,
            alpha_obs=args.alpha_obs,
            meta_obs_gain=args.meta_obs_gain,
            use_bf16_amp=use_bf16_amp,
            sft_bpd_tracker=sft_tracker,
            replay_bpd_tracker=rep_tracker,
        )

        if device.type == "cuda":
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        # Post-SFT v2 evaluation
        eval_post = evaluate_v2_all_axes(
            model,
            enc,
            decision_triples=eval_dec,
            state_triples=eval_st,
            minimal_pairs=minimal_pairs,
            retention_batches=retention_batches,
            dev_panel_dir=dev_panel_dir,
            device=device,
            outer_depths=outer_depths,
            inner_depths=inner_depths,
            eval_batch_size=args.eval_batch_size,
            run_depth_shift=True,
        )
        dp_pre = eval_pre["dev_panel_4lane"].get("overall_nats_per_byte") or 0.0
        dp_post = eval_post["dev_panel_4lane"].get("overall_nats_per_byte") or 0.0
        print(
            f"  [post] dp={dp_post:.4f} (Δ={dp_post - dp_pre:+.4f}) "
            f"ret={eval_post['likelihood_and_retention']['nats_per_byte']:.4f} "
            f"dec_fc={eval_post['dev_decision_v2']['overall']['mean_fc_acc']:.3f} "
            f"(strict={eval_post['dev_decision_v2']['overall']['strict_triple_acc']:.3f}) "
            f"st_in_fc={eval_post['state_tracking_v2']['by_horizon']['in_horizon']['mean_fc_acc']:.3f} "
            f"st_ood_fc={eval_post['state_tracking_v2']['by_horizon']['beyond_horizon']['mean_fc_acc']:.3f} "
            f"st_strict={eval_post['state_tracking_v2']['overall']['strict_triple_acc']:.3f} "
            f"({eval_post['eval_wall_seconds']:.1f}s)",
            flush=True,
        )

        if args.save_post_sft_bf16:
            ckpt_out = args.out_dir / f"post_sft_v2_seed{args.seed}_{arm}_bf16.pt"
            torch.save({k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}, ckpt_out)

        cell = {
            "schema": "NMC-100M-SFT-V2-REPLAY/cell/v1",
            "seed": args.seed,
            "arm": arm,
            "preset": args.preset,
            "checkpoint_meta": ckpt_meta,
            "sft_v2_sha256": sft_sha,
            "replay_sha256": replay_sha,
            "sft_bpd_atlas": sft_atlas,
            "sft_v2": sft_rec,
            "eval_pre_sft": eval_pre,
            "eval_post_sft": eval_post,
        }
        cell_path.write_text(json.dumps(cell, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        arms_map[arm] = cell

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate summary & EvalMath preflight
    evalmath_res = run_v2_evalmath_suite(
        arms_map,
        args.out_dir,
        evalmath_root=args.evalmath_root,
        confirm_units_planned=128,
    )
    compact_rows = {arm: build_compact_arm_row(arm, arms_map[arm]) for arm in arms if arm in arms_map}
    summary = {
        "schema": "NMC-100M-SFT-V2-REPLAY/summary/v1",
        "preset": args.preset,
        "seed": args.seed,
        "eval_split": args.eval_split,
        "eval_roots": args.eval_roots,
        "sealed_split_untouched": True,
        "sft_v2_sha256": sft_sha,
        "replay_sha256": replay_sha,
        "sft_data_stats": sft_data_stats,
        "replay_stats": replay_stats,
        "hyperparams": {
            "n_steps": args.n_steps,
            "lr_sft": args.lr_sft,
            "weight_decay": args.weight_decay,
            "replay_weight": args.replay_weight,
            "sft_batch_size": args.sft_batch_size,
            "sft_micro_per_step": args.sft_micro_per_step,
            "replay_batch_size": args.replay_batch_size,
            "replay_micro_per_step": args.replay_micro_per_step,
            "replay_seq_len": args.replay_seq_len,
            "lambda_aux": args.lambda_aux,
        },
        "arms": compact_rows,
        "evalmath_preflight_v2": evalmath_res,
    }
    sum_path = args.out_dir / "sft_v2_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[DONE] Summary written -> {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
