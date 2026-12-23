"""Experiment 1: SFT Learning Curves (250K -> 1M -> 3M sup tokens), Matched LoRA vs Full-Weight.

Compares existing 100M Direct and A2 checkpoints folded identically into 14-physical-block
shared-core models so weight sharing across core visits is preserved in BOTH regimes.

At exact checkpoints (0, 250K, 1M, 3M supervised tokens), measures separately (no composite):
  1. In-distribution sft_val (disjoint stage1_v4_s2 tail + old stage2_v3 val@91..100)
  2. Novel zero-shot task-family transfer (new_toucan_tool, new_openreasoning_tool, new_synthetic2_other)
  3. Retention (old_cleared_cooldown from stage1_v4_s3)
  4. BPD #438 verifiable suite on bg_dev_select (64 roots, 448 items):
     - format-token NLL vs decision/answer-only NLL
     - correct vs incorrect candidate preference margin & win rate
     - forced-choice accuracy over all legal JSON candidates
     - greedy exact-match verifier (schema validity, EM, invalid id, revoked FA, loops)
     - read-only Floodgates observer cross-visit cosine (stratified allocation vs non-arithmetic)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_suite_nested import (  # noqa: E402
    eval_bpd_suite_diagnostics,
    eval_jsonl_sft_val,
    eval_npz_split,
    generate_bg_split,
)
from shared_core_bg import fold_llama24_into_shared_core  # noqa: E402

DIRECT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_direct_100m_hf\llama24")
A2_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_a2_full100m_out\export_step383\llama24")
DATA_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")
OUT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\exp1")


def lr_mult(step: int, total: int, warmup: int, min_ratio: float = 0.1) -> float:
    if step <= warmup:
        return step / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def evaluate_all(tag: str, model, tok, bpd_items, device: torch.device, *, do_greedy: bool = True, collect_fg: bool = True) -> dict[str, Any]:
    t0 = time.monotonic()
    out: dict[str, Any] = {"tag": tag}
    out["sft_val_indist"] = eval_npz_split(model, DATA_DIR / "exp1_sft_val_indist.npz", tok, device, batch_size=2)
    out["stage2_v3_val_91_100"] = eval_jsonl_sft_val(model, DATA_DIR / "stage2_v3_val_91_100.jsonl", device)
    out["retention_cooldown"] = eval_npz_split(model, DATA_DIR / "exp1_retention_cooldown.npz", tok, device, batch_size=2)
    out["novel_families"] = {}
    for fam in ("new_openreasoning_tool", "new_synthetic2_other", "new_toucan_tool"):
        out["novel_families"][fam] = eval_npz_split(model, DATA_DIR / f"exp1_novel_{fam}.npz", tok, device, batch_size=2)
    bpd = eval_bpd_suite_diagnostics(model, bpd_items, tok, device, do_greedy=do_greedy, collect_floodgates=collect_fg, batch_greedy=16)
    bpd.pop("_per_item_em", None)
    out["bpd_dev_select"] = bpd
    out["eval_wall_s"] = round(time.monotonic() - t0, 2)
    print(
        f"  [eval {tag}] sft_val={out['sft_val_indist']['nll_nats']:.4f} "
        f"s2v3={out['stage2_v3_val_91_100']['nll_nats']:.4f} "
        f"ret={out['retention_cooldown']['nll_nats']:.4f} "
        f"fmt={bpd['format_token_nll']:.4f} dec={bpd['decision_answer_only_nll']:.4f} "
        f"margin={bpd['pref_margin_mean']:+.4f} fc={bpd['forced_choice_acc']:.3f} "
        f"em={bpd.get('greedy', {}).get('exact_match', -1):.3f} ({out['eval_wall_s']:.1f}s)",
        flush=True,
    )
    return out


def run_arm(
    arch: str,
    regime: str,
    *,
    batch_packs: int = 8,
    micro_bs: int = 2,
    grad_ckpt: bool = True,
    target_sup_tokens: int = 3_000_000,
    seed: int = 20261223,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT_DIR / f"exp1_{arch}_{regime}.json"
    if receipt_path.is_file():
        print(f"[skip] {receipt_path} already exists", flush=True)
        return receipt_path
    ldir = DIRECT_DIR if arch == "direct" else A2_DIR
    device = torch.device("cuda:0")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(ldir / "tokenizer.json"))
    bpd_items = generate_bg_split("bg_dev_select", allow_sealed=False, items_per_family=1)

    train_npz = np.load(DATA_DIR / "exp1_train_3m.npz")
    ids_all = train_npz["input_ids"]
    msk_all = train_npz["loss_mask"]
    n_total_packs = len(ids_all)

    # Plan deterministic steps of batch_packs
    steps_packs = [list(range(i, min(n_total_packs, i + batch_packs))) for i in range(0, n_total_packs, batch_packs)]
    step_sups = [int(msk_all[idxs, 1:].sum()) for idxs in steps_packs]
    cum_sup = np.cumsum(step_sups)

    # Identify exact milestone steps (first step reaching 250K, 1M, 3M)
    milestones: dict[int, str] = {}
    last_step = len(steps_packs)
    for tag, tgt in (("250k", 250_000), ("1m", 1_000_000), ("3m", target_sup_tokens)):
        hits = np.where(cum_sup >= tgt)[0]
        if len(hits):
            s1 = int(hits[0]) + 1
            milestones[s1] = tag
            if tag == "3m":
                last_step = s1
        elif tag == "3m":
            milestones[len(steps_packs)] = tag
            last_step = len(steps_packs)

    steps_packs = steps_packs[:last_step]
    step_sups = step_sups[:last_step]
    print(f"\n=== EXP1 {arch} / {regime} | steps={last_step} batch={batch_packs} mb={micro_bs} milestones={milestones} ===", flush=True)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, fold_rec = fold_llama24_into_shared_core(ldir, arch=arch, device=device)

    emb_param = model.embed_tokens.weight
    special_ids = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    hook_handle = None
    if regime == "lora":
        lora_params, n_lora = model.apply_lora(r=32, alpha=64, seed=seed)
        emb_param.requires_grad_(True)
        row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=device)
        row_mask[special_ids] = 1.0
        hook_handle = emb_param.register_hook(lambda g: g * row_mask)
        base_lr = 2.0e-4
        spec_lr = 1.0e-3
        opt = bnb.optim.AdamW8bit(
            [
                {"params": lora_params, "lr": base_lr, "weight_decay": 0.01},
                {"params": [emb_param], "lr": spec_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
        trainable_params = lora_params + [emb_param]
        n_trainable = n_lora + 3 * emb_param.shape[1]
    elif regime == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        decay_p = [p for n, p in model.named_parameters() if p.ndim >= 2 and p is not emb_param]
        nodecay_p = [p for n, p in model.named_parameters() if p.ndim < 2 or p is emb_param]
        base_lr = 2.0e-5
        spec_lr = 2.0e-5
        opt = bnb.optim.AdamW8bit(
            [
                {"params": decay_p, "lr": base_lr, "weight_decay": 0.01},
                {"params": nodecay_p, "lr": base_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
        trainable_params = list(model.parameters())
        n_trainable = sum(p.numel() for p in trainable_params)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Baseline eval at 0 tokens
    snapshots: dict[str, Any] = {}
    snapshots["0"] = evaluate_all("0", model, tok, bpd_items, device, do_greedy=True, collect_fg=True)

    warmup = max(5, last_step // 25)
    train_log = []
    tot_sup = 0
    tot_fwd = 0
    t_train_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)

    for s_idx, (p_idxs, s_sup) in enumerate(zip(steps_packs, step_sups), 1):
        ts = time.monotonic()
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for mi in range(0, len(p_idxs), micro_bs):
            mb_idxs = p_idxs[mi:mi + micro_bs]
            b_ids = torch.tensor(ids_all[mb_idxs], dtype=torch.long, device=device)
            b_msk = torch.tensor(msk_all[mb_idxs], dtype=torch.bool, device=device)
            logits, _ = model(b_ids, grad_ckpt=grad_ckpt)
            tmask = b_msk[:, 1:]
            if not bool(tmask.any()):
                continue
            lsum = F.cross_entropy(logits[:, :-1, :].float()[tmask], b_ids[:, 1:][tmask], reduction="sum")
            (lsum / float(s_sup)).backward()
            loss_acc += float(lsum.detach().cpu())
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).detach().cpu())
        mult = lr_mult(s_idx, last_step, warmup, 0.1)
        opt.param_groups[0]["lr"] = base_lr * mult
        opt.param_groups[1]["lr"] = spec_lr * mult
        opt.step()

        tot_sup += s_sup
        tot_fwd += len(p_idxs) * ids_all.shape[1]
        avg_loss = loss_acc / max(1, s_sup)
        dt = time.monotonic() - ts
        train_log.append({"step": s_idx, "cum_sup": tot_sup, "loss": round(avg_loss, 5), "gnorm": round(gnorm, 4), "lr": round(opt.param_groups[0]["lr"], 8), "wall_s": round(dt, 2)})

        if s_idx == 1 or s_idx % 20 == 0 or s_idx in milestones:
            print(f"  [{arch}/{regime} s={s_idx:03d}/{last_step}] cum_sup={tot_sup:,} loss={avg_loss:.4f} gnorm={gnorm:.3f} lr={opt.param_groups[0]['lr']:.2e} dt={dt:.2f}s", flush=True)

        if s_idx in milestones:
            mtag = milestones[s_idx]
            ev = evaluate_all(mtag, model, tok, bpd_items, device, do_greedy=True, collect_fg=True)
            ev["step"] = s_idx
            ev["cum_sup_tokens"] = tot_sup
            ev["cum_fwd_tokens"] = tot_fwd
            ev["cum_train_wall_s"] = round(time.monotonic() - t_train_start, 2)
            snapshots[mtag] = ev

    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    if hook_handle is not None:
        hook_handle.remove()

    # Keep lightweight summary receipt (NO model weights committed to Git!)
    receipt = {
        "schema": "bg_nested.exp1_arm_receipt.v1",
        "arch": arch,
        "regime": regime,
        "seed": seed,
        "fold_receipt": fold_rec,
        "n_trainable_params": n_trainable,
        "optimizer": "bnb.optim.AdamW8bit",
        "base_lr": base_lr,
        "spec_lr": spec_lr,
        "batch_packs": batch_packs,
        "micro_bs": micro_bs,
        "grad_ckpt": grad_ckpt,
        "warmup_steps": warmup,
        "total_steps": last_step,
        "total_sup_tokens": tot_sup,
        "total_fwd_tokens": tot_fwd,
        "peak_alloc_gb": peak_gb,
        "total_wall_s": round(time.monotonic() - t_train_start, 2),
        "snapshots": snapshots,
        "train_log_tail": train_log[-10:],
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"SAVED {receipt_path} (peak={peak_gb} GB, total_wall={receipt['total_wall_s']:.1f}s)", flush=True)
    del model, opt, trainable_params
    gc.collect()
    torch.cuda.empty_cache()
    return receipt_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=("direct", "a2", "all"), default="all")
    p.add_argument("--regime", choices=("lora", "full", "all"), default="all")
    p.add_argument("--batch-packs", type=int, default=8)
    p.add_argument("--micro-bs", type=int, default=2)
    p.add_argument("--target-sup", type=int, default=3_000_000)
    args = p.parse_args()

    archs = ("direct", "a2") if args.arch == "all" else (args.arch,)
    regimes = ("lora", "full") if args.regime == "all" else (args.regime,)
    for reg in regimes:
        for ar in archs:
            run_arm(ar, reg, batch_packs=args.batch_packs, micro_bs=args.micro_bs, target_sup_tokens=args.target_sup)


if __name__ == "__main__":
    main()
