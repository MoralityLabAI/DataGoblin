"""Matched fixed SFT recipe for Direct 100M vs A2 100M (unrolled llama24/ BF16 exports).

Recipe is frozen identically for both arms (seed=20261222, zero eval-based tuning):
  - Data: stage2_v3_anchor20_expanded_packed.jsonl (SHA-256 ef7cc1635d0099667eef39fd466d0345463622c40fa442ab5052000dd5adcb5a)
    * Train split: step_idx 1..90 (90 packed steps, 1.0x unique, exact order)
    * Held-out val split: step_idx 91..100 (10 packed steps, assistant CE monitor only)
  - LoRA: PEFT r=32, alpha=64, dropout=0.0 on all 7 attention+MLP linear projections across all 24 layers
    (identical parameter count, identical seed initialization on both arms!)
  - Special-token unfreezing: exact gradient mask on embed_tokens.weight for ChatML/EOS ids [0, 1, 2]
    (<|endoftext|>, <|im_start|>, <|im_end|>) — fixes pretraining special-token collapse cleanly!
  - Optimizer: AdamW (lr=2e-4 LoRA, lr=1e-3 special embed rows, betas=0.9/0.95, wd=0.01 LoRA / 0.0 embed, clip=1.0)
  - Schedule: 5-step linear warmup -> cosine decay to 2e-5 at step 90
  - Precision: BF16 weights/compute, FP32 loss reduction & optimizer states, gradient checkpointing ON
  - Exports: adapter safetensors + merged BF16 llama24/ (with tied embeddings preserved!) + SHA-256 receipt
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

RECIPE_SPEC: dict[str, Any] = {
    "schema": "babygoblin.matched_sft_recipe.v1",
    "dataset_sha256": "ef7cc1635d0099667eef39fd466d0345463622c40fa442ab5052000dd5adcb5a",
    "train_step_range": [1, 90],
    "val_step_range": [91, 100],
    "seed": 20261222,
    "max_seq_len": 2048,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "trainable_special_token_ids": [0, 1, 2],
    "lr_lora": 2.0e-4,
    "lr_special_embed": 1.0e-3,
    "lr_min_ratio": 0.1,
    "warmup_steps": 5,
    "betas": [0.9, 0.95],
    "weight_decay_lora": 0.01,
    "weight_decay_embed": 0.0,
    "clip_global_norm": 1.0,
    "precision": "bf16_base_fp32_loss_and_adamw",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lr_mult(step: int, total: int, warmup: int, min_ratio: float) -> float:
    if step <= warmup:
        return step / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def special_token_cosines(embed_w: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        e0, e1, e2 = embed_w[0].float(), embed_w[1].float(), embed_w[2].float()
        return {
            "cos_0_1_eos_imstart": round(float(F.cosine_similarity(e0[None], e1[None])), 6),
            "cos_0_2_eos_imend": round(float(F.cosine_similarity(e0[None], e2[None])), 6),
            "cos_1_2_imstart_imend": round(float(F.cosine_similarity(e1[None], e2[None])), 6),
            "norm_0": round(float(e0.norm()), 4),
            "norm_1": round(float(e1.norm()), 4),
            "norm_2": round(float(e2.norm()), 4),
        }


def eval_val(model: Any, val_rows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    with torch.no_grad():
        for r in val_rows:
            ids = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
            mask = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None]
            # Shifted next-token CE strictly on loss_mask[1:] == True
            logits = model(input_ids=ids).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            tmask = mask[:, 1:]
            if not bool(tmask.any()):
                continue
            loss_sum = F.cross_entropy(logits[tmask], targets[tmask], reduction="sum")
            tot_loss += float(loss_sum.detach().cpu())
            tot_tok += int(tmask.sum().item())
    nll = tot_loss / max(1, tot_tok)
    return {"val_rows": len(val_rows), "val_sup_tokens": tot_tok, "val_nll_nats": round(nll, 6), "val_ppl": round(math.exp(min(nll, 20.0)), 4)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("direct", "a2"), required=True)
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--data-jsonl", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tokenizer-extra-dir", type=Path, default=None, help="Optional dir providing tokenizer_config.json / special_tokens_map.json / vocab.json / merges.txt")
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(args.data_jsonl) == RECIPE_SPEC["dataset_sha256"], "SFT dataset SHA mismatch"
    recipe_sha = hashlib.sha256(json.dumps(RECIPE_SPEC, sort_keys=True).encode("utf-8")).hexdigest()

    # Load and split packed rows deterministically by step_idx (1..90 train, 91..100 val)
    all_rows = [json.loads(l) for l in args.data_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_by_step: dict[int, list[dict[str, Any]]] = {}
    val_rows: list[dict[str, Any]] = []
    for r in all_rows:
        si = int(r["step_idx"])
        if RECIPE_SPEC["train_step_range"][0] <= si <= RECIPE_SPEC["train_step_range"][1]:
            train_by_step.setdefault(si, []).append(r)
        elif RECIPE_SPEC["val_step_range"][0] <= si <= RECIPE_SPEC["val_step_range"][1]:
            val_rows.append(r)
    steps = sorted(train_by_step)
    assert steps == list(range(RECIPE_SPEC["train_step_range"][0], RECIPE_SPEC["train_step_range"][1] + 1))

    # Deterministic seed for identical LoRA init across both arms
    torch.manual_seed(RECIPE_SPEC["seed"])
    torch.cuda.manual_seed_all(RECIPE_SPEC["seed"])

    print(f"[{args.arm}-sft] loading base from {args.base_dir} ...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(str(args.base_dir), dtype=torch.bfloat16, device_map={"": device})
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Verify/capture initial special token cosine collapse
    emb_w = base_model.get_input_embeddings().weight
    cos_before = special_token_cosines(emb_w)
    print(f"[{args.arm}-sft] special tokens BEFORE: {cos_before}", flush=True)

    # Apply identical LoRA config
    lcfg = LoraConfig(
        r=RECIPE_SPEC["lora_r"],
        lora_alpha=RECIPE_SPEC["lora_alpha"],
        lora_dropout=RECIPE_SPEC["lora_dropout"],
        target_modules=RECIPE_SPEC["lora_targets"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lcfg)

    # Also train special token embedding rows [0, 1, 2] cleanly (via exact sparse grad mask on tied embed_tokens!)
    emb_param = model.get_input_embeddings().weight
    emb_param.requires_grad_(True)
    special_ids = torch.tensor(RECIPE_SPEC["trainable_special_token_ids"], dtype=torch.long, device=device)
    row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=device)
    row_mask[special_ids] = 1.0
    hook_handle = emb_param.register_hook(lambda g: g * row_mask)
    emb_special_init = emb_param[special_ids].detach().float().clone()

    lora_params = [param for n, param in model.named_parameters() if param.requires_grad and param is not emb_param]
    n_lora = sum(x.numel() for x in lora_params)
    n_spec = len(RECIPE_SPEC["trainable_special_token_ids"]) * emb_param.shape[1]
    print(f"[{args.arm}-sft] trainable: LoRA={n_lora:,} + special_embed([0,1,2])={n_spec:,} (recipe_sha={recipe_sha[:12]})", flush=True)

    # Baseline val CE before SFT
    val_0 = eval_val(model, val_rows, device)
    print(f"[{args.arm}-sft] val@0: nll={val_0['val_nll_nats']} ppl={val_0['val_ppl']} tok={val_0['val_sup_tokens']}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": RECIPE_SPEC["lr_lora"], "weight_decay": RECIPE_SPEC["weight_decay_lora"]},
            {"params": [emb_param], "lr": RECIPE_SPEC["lr_special_embed"], "weight_decay": RECIPE_SPEC["weight_decay_embed"]},
        ],
        betas=tuple(RECIPE_SPEC["betas"]),
        eps=1e-8,
    )

    torch.cuda.reset_peak_memory_stats(device)
    total_steps = len(steps)
    train_log = []
    val_log = [{"step": 0, **val_0}]
    tot_sup_toks = 0
    tot_fwd_toks = 0

    for step_idx_1, si in enumerate(steps, 1):
        ts = time.monotonic()
        step_rows = train_by_step[si]
        step_sup = sum(sum(r["loss_mask"][1:]) for r in step_rows)
        step_fwd = sum(len(r["input_ids"]) for r in step_rows)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for r in step_rows:
            ids = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
            mask = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None]
            logits = model(input_ids=ids).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            tmask = mask[:, 1:]
            if not bool(tmask.any()):
                continue
            lsum = F.cross_entropy(logits[tmask], targets[tmask], reduction="sum")
            (lsum / float(step_sup)).backward()
            loss_acc += float(lsum.detach().cpu())

        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params + [emb_param], RECIPE_SPEC["clip_global_norm"]).detach().cpu())
        mult = lr_mult(step_idx_1, total_steps, RECIPE_SPEC["warmup_steps"], RECIPE_SPEC["lr_min_ratio"])
        opt.param_groups[0]["lr"] = RECIPE_SPEC["lr_lora"] * mult
        opt.param_groups[1]["lr"] = RECIPE_SPEC["lr_special_embed"] * mult
        opt.step()

        avg_loss = loss_acc / max(1, step_sup)
        tot_sup_toks += step_sup
        tot_fwd_toks += step_fwd
        dt = time.monotonic() - ts
        rec = {
            "step": step_idx_1, "data_step_idx": si, "rows": len(step_rows),
            "fwd_tokens": step_fwd, "sup_tokens": step_sup,
            "loss": round(avg_loss, 6), "gnorm": round(gnorm, 4),
            "lr_lora": round(opt.param_groups[0]["lr"], 8),
            "wall_s": round(dt, 2),
        }
        train_log.append(rec)
        if step_idx_1 == 1 or step_idx_1 % 15 == 0 or step_idx_1 == total_steps:
            print(f"[{args.arm}-sft s={step_idx_1:02d}/{total_steps}] loss={avg_loss:.4f} gnorm={gnorm:.3f} lr={rec['lr_lora']:.2e} dt={dt:.1f}s sup={step_sup}", flush=True)
        if step_idx_1 in (30, 60, total_steps):
            ve = eval_val(model, val_rows, device)
            val_log.append({"step": step_idx_1, **ve})
            print(f"[{args.arm}-sft val@{step_idx_1}] nll={ve['val_nll_nats']} ppl={ve['val_ppl']}", flush=True)

    cos_after = special_token_cosines(model.get_input_embeddings().weight)
    emb_special_final = model.get_input_embeddings().weight[special_ids].detach().float().clone()
    spec_delta_norms = {
        str(tid): round(float((emb_special_final[i] - emb_special_init[i]).norm().cpu()), 6)
        for i, tid in enumerate(RECIPE_SPEC["trainable_special_token_ids"])
    }
    print(f"[{args.arm}-sft] special tokens AFTER: {cos_after} delta_norms={spec_delta_norms}", flush=True)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    peak_res_gb = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)

    # Remove sparse gradient hook cleanly before saving/merging
    hook_handle.remove()

    # Save LoRA adapter + special delta separately
    ad_dir = args.out_dir / "adapter"
    ad_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ad_dir))
    saved_special_rows = emb_param[special_ids].detach().cpu().clone()
    torch.save({"ids": [0, 1, 2], "weights": saved_special_rows}, ad_dir / "special_embed_012.pt")

    # Merge LoRA into base model cleanly and save llama24/ BF16 (preserving tied embeddings!)
    merged_dir = args.out_dir / "merged_llama24"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.tie_weights()
    m_in = merged.get_input_embeddings().weight
    m_out = merged.get_output_embeddings().weight
    assert torch.allclose(m_in[special_ids].detach().cpu(), saved_special_rows, atol=0.0, rtol=0.0), "embed_tokens special rows lost on merge!"
    assert torch.allclose(m_out[special_ids].detach().cpu(), saved_special_rows, atol=0.0, rtol=0.0), "lm_head special rows lost on merge!"
    tied_ok = bool(m_in.data_ptr() == m_out.data_ptr())
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok_extra_dir = args.tokenizer_extra_dir or args.base_dir
    copied_tok_files = []
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        sp = args.base_dir / fn
        if not sp.is_file():
            sp = tok_extra_dir / fn
        if sp.is_file():
            shutil.copyfile(sp, merged_dir / fn)
            copied_tok_files.append(fn)

    merged_st = merged_dir / "model.safetensors"
    receipt = {
        "schema": "babygoblin.matched_sft_receipt.v1",
        "arm": args.arm,
        "base_model_sha256": sha256_file(args.base_dir / "model.safetensors"),
        "recipe_sha256": recipe_sha,
        "recipe": RECIPE_SPEC,
        "trainable_lora_params": n_lora,
        "trainable_special_embed_params": n_spec,
        "total_train_steps": total_steps,
        "total_fwd_tokens": tot_fwd_toks,
        "total_sup_tokens": tot_sup_toks,
        "special_tokens_before": cos_before,
        "special_tokens_after": cos_after,
        "special_token_delta_l2": spec_delta_norms,
        "embed_lm_head_tied": tied_ok,
        "merged_special_verified": True,
        "copied_tokenizer_files": copied_tok_files,
        "peak_alloc_gb": peak_alloc_gb,
        "peak_res_gb": peak_res_gb,
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "merged_safetensors_bytes": merged_st.stat().st_size if merged_st.is_file() else None,
        "merged_safetensors_sha256": sha256_file(merged_st) if merged_st.is_file() else None,
        "val_log": val_log,
        "train_log": train_log,
    }
    (args.out_dir / "sft_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.arm}-sft] DONE in {receipt['total_wall_seconds']:.1f}s peak={peak_alloc_gb:.2f}GB merged_sha={str(receipt['merged_safetensors_sha256'])[:16]}", flush=True)
    del merged, model, base_model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
