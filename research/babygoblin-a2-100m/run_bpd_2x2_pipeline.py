"""End-to-end 2x2 Factorial Runner: Loop Order (Direct vs A2) x BPD-Informed SFT
+ Shuffled-Gate Controls + Stage A Read-Only Floodgates Diagnostics
+ Stage B Constrained Intervention (only after Stage A receipt is saved & audited).

All 4 new cells (+ optional Stage B) reuse the EXACT verified uniform SFT recipe:
  - Dataset: stage2_v3_anchor20_expanded_packed.jsonl (SHA ef7cc163..., overlap=0)
  - Train: step_idx 1..90 (90 steps, 926,386 supervised tokens, 2,002,002 fwd tokens)
  - Val: step_idx 91..100 (70 rows, 49,366 supervised tokens)
  - LoRA r=32, alpha=64, dropout=0.0 on all 7 projections x 24 layers (35,586,048 params)
  - Special-token unfreeze [0,1,2] (6,144 params, tied embed_tokens/lm_head)
  - Exact step-for-step global LoRA gnorm matching to uniform SFT control (gnorm_ratio=1.0000)
  - Saves LoRA adapters ONLY (~142 MB each) to respect C: disk budget!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bpd_2x2_lib import (
    ABSTENTION_PROBES,
    PROJ_NAMES,
    TOOL_SCHEMA_PROBES,
    FloodgatesSpectralCollector,
    degenerate_loop_metrics,
    gate_stats,
    pearson_corr,
    permute_gates,
    schedule_for_arm,
    score_abstention_probe,
    score_tool_json_probe,
    sha256_file,
    visit_pairs_for_arm,
)

DATASET_SHA256 = "ef7cc1635d0099667eef39fd466d0345463622c40fa442ab5052000dd5adcb5a"
SEED_TRAIN = 20261222
SEED_SHUF = 20261223
LR_LORA = 2.0e-4
LR_SPEC = 1.0e-3
LR_MIN_RATIO = 0.1
WARMUP = 5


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


def select_atlas_probes(train_rows: list[dict[str, Any]], n_each: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select strictly-TRAIN research/agentic vs retention/general sequences (0 val/eval overlap)."""
    res_tags = {"old_anchor_local_gb_v5", "new_tool_toucan", "new_tool_openr", "old_anchor_local_aleph_dyadic"}
    ret_tags = {"old_replay_cooldown", "new_science_openr", "old_anchor_curation_orig", "old_anchor_curation_boundary_v2"}
    res_rows = [r for r in train_rows if (set(r.get("lanes", [])) & res_tags)]
    ret_rows = [r for r in train_rows if (set(r.get("lanes", [])) & ret_tags) and not (set(r.get("lanes", [])) & {"old_anchor_local_gb_v5"})]
    # Deterministic spread across step_idx
    res_sel = [res_rows[int(i * (len(res_rows) - 1) / max(1, n_each - 1))] for i in range(min(n_each, len(res_rows)))]
    ret_sel = [ret_rows[int(i * (len(ret_rows) - 1) / max(1, n_each - 1))] for i in range(min(n_each, len(ret_rows)))]
    return res_sel, ret_sel


def collect_lora_b_grads(model: Any, rows: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    """Exact rank-16 B=0 random-projection sketch of dL/dW for every (visit, proj), matching step1_bpd_conflict_atlas.py."""
    model.zero_grad(set_to_none=True)
    tot_sup = sum(sum(r["loss_mask"][1:]) for r in rows)
    for r in rows:
        ids = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
        mask = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None]
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        tmask = mask[:, 1:]
        if not bool(tmask.any()):
            continue
        loss = F.cross_entropy(logits[tmask], targets[tmask], reduction="sum") / float(max(1, tot_sup))
        loss.backward()
    out: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad and "lora_B" in name and p.grad is not None:
            out[name] = p.grad.detach().float().cpu().flatten()
    model.zero_grad(set_to_none=True)
    return out


def parse_layer_proj(param_name: str) -> tuple[int, str] | None:
    parts = param_name.split(".")
    for i, tok in enumerate(parts):
        if tok == "layers" and i + 1 < len(parts):
            try:
                li = int(parts[i + 1])
            except ValueError:
                continue
            for pk in PROJ_NAMES:
                if pk in parts[i + 2 :]:
                    return li, pk
    return None


def compute_bpd_conflict_atlas_and_gates(
    arm: str,
    base_dir: Path,
    train_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Compute fresh visit-matched BPD Conflict Atlas on this arm's OWN step-383 base model."""
    t0 = time.monotonic()
    res_rows, ret_rows = select_atlas_probes(train_rows, n_each=8)
    vpairs = visit_pairs_for_arm(arm)
    sched = schedule_for_arm(arm)

    torch.manual_seed(20261219)
    torch.cuda.manual_seed_all(20261219)
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=list(PROJ_NAMES), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)

    # CRITICAL symmetry: share identical random A matrix between visit-1 and visit-2 of each physical core block!
    a_by_vp: dict[tuple[int, str], torch.Tensor] = {}
    for name, p in model.named_parameters():
        if "lora_A" in name:
            lp = parse_layer_proj(name)
            if lp is not None:
                a_by_vp[lp] = p.data
    with torch.no_grad():
        for blk, (v1, v2) in vpairs.items():
            for pk in PROJ_NAMES:
                a_by_vp[(v2, pk)].copy_(a_by_vp[(v1, pk)])

    model.train()
    g_res_raw = collect_lora_b_grads(model, res_rows, device)
    g_ret_raw = collect_lora_b_grads(model, ret_rows, device)

    g_res = {parse_layer_proj(k): v for k, v in g_res_raw.items() if parse_layer_proj(k) is not None}
    g_ret = {parse_layer_proj(k): v for k, v in g_ret_raw.items() if parse_layer_proj(k) is not None}

    modules = []
    raw_gates: dict[str, float] = {}
    stage_b_flags: list[str] = []
    for blk in range(1, 11):
        v1, v2 = vpairs[blk]
        for pk in PROJ_NAMES:
            r1, r2 = g_res[(v1, pk)], g_res[(v2, pk)]
            t1, t2 = g_ret[(v1, pk)], g_ret[(v2, pk)]
            cos_res = float(F.cosine_similarity(r1[None], r2[None]).item())
            cos_ret = float(F.cosine_similarity(t1[None], t2[None]).item())
            cross_v1 = float(F.cosine_similarity(r1[None], t1[None]).item())
            cross_v2 = float(F.cosine_similarity(r2[None], t2[None]).item())
            mean_pass_cos = 0.5 * (cos_res + cos_ret)
            conflict = 1.0 - mean_pass_cos  # Exact formula from step1_bpd_conflict_atlas.py line 145
            # Positive bounded gate proportional to conflict (both visits of physical block blk share conflict weight)
            g_val = max(0.25, min(2.0, 0.5 + conflict))
            raw_gates[f"L{v1:02d}.{pk}"] = g_val
            raw_gates[f"L{v2:02d}.{pk}"] = g_val
            if cross_v1 < 0.0:
                stage_b_flags.append(f"L{v1:02d}.{pk}")
            if cross_v2 < 0.0:
                stage_b_flags.append(f"L{v2:02d}.{pk}")
            modules.append({
                "physical_block": blk,
                "proj": pk,
                "visit_1": v1,
                "visit_2": v2,
                "research_v1_v2_cos": round(cos_res, 4),
                "retention_v1_v2_cos": round(cos_ret, 4),
                "mean_pass_cos": round(mean_pass_cos, 4),
                "conflict_score": round(conflict, 4),
                "cross_task_cos_v1": round(cross_v1, 4),
                "cross_task_cos_v2": round(cross_v2, 4),
                "res_grad_norms": [round(float(r1.norm().item()), 4), round(float(r2.norm().item()), 4)],
                "ret_grad_norms": [round(float(t1.norm().item()), 4), round(float(t2.norm().item()), 4)],
            })

    # Shell visits {0, 21, 22, 23} receive baseline raw gate = 1.0
    for v_idx in (0, 21, 22, 23):
        for pk in PROJ_NAMES:
            raw_gates[f"L{v_idx:02d}.{pk}"] = 1.0

    # Mean-normalize all 168 gates to exact mean = 1.0
    mean_g = sum(raw_gates.values()) / float(len(raw_gates))
    bpd_gates = {k: round(v / mean_g, 8) for k, v in sorted(raw_gates.items())}
    shuf_gates = permute_gates(bpd_gates, seed=SEED_SHUF)

    # Stage B constrained gates (only used in Stage B separate run): dampen negative cross-task cosine modules by 0.5x
    stage_b_raw = dict(bpd_gates)
    for k in stage_b_flags:
        if k in stage_b_raw:
            stage_b_raw[k] = stage_b_raw[k] * 0.5
    sb_mean = sum(stage_b_raw.values()) / float(len(stage_b_raw))
    stage_b_gates = {k: round(v / sb_mean, 8) for k, v in sorted(stage_b_raw.items())}

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    modules_sorted = sorted(modules, key=lambda m: m["conflict_score"], reverse=True)
    return {
        "schema": "babygoblin.bpd_conflict_atlas_2x2.v1",
        "arm": arm,
        "schedule": list(sched),
        "visit_pairs": {str(k): list(v) for k, v in sorted(vpairs.items())},
        "base_model_sha256": sha256_file(base_dir / "model.safetensors"),
        "n_research_train_seqs": len(res_rows),
        "n_retention_train_seqs": len(ret_rows),
        "global_mean_res_v1_v2_cos": round(sum(m["research_v1_v2_cos"] for m in modules) / len(modules), 4),
        "global_mean_ret_v1_v2_cos": round(sum(m["retention_v1_v2_cos"] for m in modules) / len(modules), 4),
        "global_mean_cross_task_v1": round(sum(m["cross_task_cos_v1"] for m in modules) / len(modules), 4),
        "global_mean_cross_task_v2": round(sum(m["cross_task_cos_v2"] for m in modules) / len(modules), 4),
        "neg_res_v1_v2_frac": round(sum(1 for m in modules if m["research_v1_v2_cos"] < 0) / len(modules), 4),
        "neg_cross_task_modules_count": len(stage_b_flags),
        "top_10_conflict_modules": modules_sorted[:10],
        "bottom_5_conflict_modules": modules_sorted[-5:],
        "bpd_gate_stats": gate_stats(bpd_gates),
        "shuffled_gate_stats": gate_stats(shuf_gates),
        "bpd_vs_shuffled_pearson": pearson_corr(bpd_gates, shuf_gates),
        "stage_b_gate_stats": gate_stats(stage_b_gates),
        "stage_b_damped_modules": sorted(stage_b_flags),
        "bpd_gates": bpd_gates,
        "shuffled_gates": shuf_gates,
        "stage_b_gates": stage_b_gates,
        "wall_s": round(time.monotonic() - t0, 2),
        "modules": modules,
    }


def eval_val_ce(model: Any, val_rows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    with torch.no_grad():
        for r in val_rows:
            ids = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
            mask = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None]
            logits = model(input_ids=ids).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            tmask = mask[:, 1:]
            if not bool(tmask.any()):
                continue
            tot_loss += float(F.cross_entropy(logits[tmask], targets[tmask], reduction="sum").detach().cpu())
            tot_tok += int(tmask.sum().item())
    nll = tot_loss / max(1, tot_tok)
    return {"val_rows": len(val_rows), "val_sup_tokens": tot_tok, "val_nll_nats": round(nll, 6), "val_ppl": round(math.exp(min(nll, 20.0)), 4)}


def train_gated_sft_cell(
    arm: str,
    mode: str,
    base_dir: Path,
    gates: dict[str, float],
    target_gnorms: list[float],
    train_by_step: dict[int, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train one SFT cell with exact gate scaling + step-for-step LoRA gnorm matching to uniform control.
    Saves ONLY LoRA adapter + special_embed_012.pt (~142 MB, safe for tight C: disk!).
    """
    rcp_path = out_dir / "sft_receipt.json"
    if rcp_path.is_file():
        print(f"[{arm}_{mode}] receipt exists, skipping.", flush=True)
        return json.loads(rcp_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = sorted(train_by_step)
    assert steps == list(range(1, 91)) and len(target_gnorms) == 90

    torch.manual_seed(SEED_TRAIN)
    torch.cuda.manual_seed_all(SEED_TRAIN)
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    cos_before = special_token_cosines(base.get_input_embeddings().weight)
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=list(PROJ_NAMES), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)

    emb_param = model.get_input_embeddings().weight
    emb_param.requires_grad_(True)
    special_ids = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=device)
    row_mask[special_ids] = 1.0
    hook_handle = emb_param.register_hook(lambda g: g * row_mask)
    emb_init = emb_param[special_ids].detach().float().clone()

    lora_params: list[torch.nn.Parameter] = []
    lora_gate_vals: list[float] = []
    lora_vp_keys: list[tuple[int, str]] = []
    for name, param in model.named_parameters():
        if param.requires_grad and param is not emb_param:
            lp = parse_layer_proj(name)
            gkey = f"L{lp[0]:02d}.{lp[1]}" if lp is not None else None
            gval = float(gates.get(gkey, 1.0)) if gkey is not None else 1.0
            lora_params.append(param)
            lora_gate_vals.append(gval)
            lora_vp_keys.append(lp if lp is not None else (-1, "other"))

    n_lora = sum(x.numel() for x in lora_params)
    n_spec = 3 * emb_param.shape[1]
    vpairs = visit_pairs_for_arm(arm)

    val_0 = eval_val_ce(model, val_rows, device)
    print(f"[{arm}_{mode}] val@0={val_0['val_nll_nats']} (trainable={n_lora:,}+{n_spec:,})", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": LR_LORA, "weight_decay": 0.01},
            {"params": [emb_param], "lr": LR_SPEC, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    torch.cuda.reset_peak_memory_stats(device)
    train_log = []
    val_log = [{"step": 0, **val_0}]
    flood_flags = []
    tot_sup = 0
    tot_fwd = 0
    total_steps = len(steps)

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

        # Read-only Floodgates observer: log core visit-pair gradient cosine BEFORE gating (zero mutation!)
        obs_cos_v1_v2 = None
        if step_idx_1 in (1, 15, 30, 45, 60, 75, 90):
            # Gather raw gradient direction by (visit, proj) on lora_B (matches atlas!)
            pair_cos = []
            by_vp: dict[tuple[int, str], torch.Tensor] = {}
            for p, lp in zip(lora_params, lora_vp_keys):
                if p.grad is not None and p.ndim == 2 and lp[0] >= 0:
                    # Concat A/B flattened per slot-proj (first param is A, second is B — take B only when shape[0]>32)
                    if p.shape[0] > 32:
                        by_vp[lp] = p.grad.detach().float().flatten()
            for blk, (v1, v2) in vpairs.items():
                for pk in PROJ_NAMES:
                    if (v1, pk) in by_vp and (v2, pk) in by_vp:
                        c = float(F.cosine_similarity(by_vp[(v1, pk)][None], by_vp[(v2, pk)][None]).item())
                        pair_cos.append(c)
            if pair_cos:
                obs_cos_v1_v2 = round(sum(pair_cos) / len(pair_cos), 4)

        # Apply BPD / Shuffled / Stage-B per-module gradient gates
        with torch.no_grad():
            for p, gv in zip(lora_params, lora_gate_vals):
                if p.grad is not None:
                    p.grad.mul_(gv)

        # Match global LoRA+embed gradient norm EXACTLY to corresponding uniform SFT control step!
        raw_sq = 0.0
        for p in lora_params:
            if p.grad is not None:
                raw_sq += float(p.grad.detach().float().pow(2).sum().item())
        if emb_param.grad is not None:
            raw_sq += float(emb_param.grad.detach().float().pow(2).sum().item())
        pre_match_gnorm = math.sqrt(raw_sq)
        target_g = float(target_gnorms[step_idx_1 - 1])
        match_scale = (target_g / pre_match_gnorm) if pre_match_gnorm > 1e-12 else 1.0
        with torch.no_grad():
            for p in lora_params:
                if p.grad is not None:
                    p.grad.mul_(match_scale)
            if emb_param.grad is not None:
                emb_param.grad.mul_(match_scale)
        post_match_gnorm = pre_match_gnorm * match_scale

        # Snapshot pre-step LoRA weights to measure EXACT realized parameter update norm ||dtheta_t||_2
        prev_lora = [p.detach().float().clone() for p in lora_params]
        mult = lr_mult(step_idx_1, total_steps, WARMUP, LR_MIN_RATIO)
        opt.param_groups[0]["lr"] = LR_LORA * mult
        opt.param_groups[1]["lr"] = LR_SPEC * mult
        opt.step()

        with torch.no_grad():
            du_sq = 0.0
            for p, prev in zip(lora_params, prev_lora):
                du_sq += float((p.detach().float() - prev).pow(2).sum().item())
            realized_update_norm = math.sqrt(du_sq)
        del prev_lora

        avg_loss = loss_acc / max(1, step_sup)
        tot_sup += step_sup
        tot_fwd += step_fwd
        dt = time.monotonic() - ts
        if not math.isfinite(avg_loss) or avg_loss > 8.0:
            flood_flags.append({"step": step_idx_1, "flag": "loss_spike_or_nonfinite", "loss": round(avg_loss, 4)})
        if obs_cos_v1_v2 is not None and obs_cos_v1_v2 < -0.1:
            flood_flags.append({"step": step_idx_1, "flag": "neg_visit_grad_cos", "cos": obs_cos_v1_v2})

        rec = {
            "step": step_idx_1,
            "data_step_idx": si,
            "fwd_tokens": step_fwd,
            "sup_tokens": step_sup,
            "loss": round(avg_loss, 6),
            "pre_match_gnorm": round(pre_match_gnorm, 4),
            "target_uniform_gnorm": round(target_g, 4),
            "gnorm_matched": round(post_match_gnorm, 4),
            "gnorm_ratio": round(post_match_gnorm / max(1e-12, target_g), 6),
            "realized_lora_update_norm_l2": round(realized_update_norm, 6),
            "lr_lora": round(opt.param_groups[0]["lr"], 8),
            "obs_core_v1_v2_grad_cos": obs_cos_v1_v2,
            "wall_s": round(dt, 2),
        }
        train_log.append(rec)
        if step_idx_1 == 1 or step_idx_1 % 15 == 0 or step_idx_1 == total_steps:
            print(f"[{arm}_{mode} s={step_idx_1:02d}/90] loss={avg_loss:.4f} g_rat={rec['gnorm_ratio']:.4f} du={realized_update_norm:.4f} cos={obs_cos_v1_v2} dt={dt:.1f}s", flush=True)
        if step_idx_1 in (30, 60, 90):
            ve = eval_val_ce(model, val_rows, device)
            val_log.append({"step": step_idx_1, **ve})
            print(f"[{arm}_{mode} val@{step_idx_1}] nll={ve['val_nll_nats']} ppl={ve['val_ppl']}", flush=True)

    cos_after = special_token_cosines(model.get_input_embeddings().weight)
    emb_final = model.get_input_embeddings().weight[special_ids].detach().float().clone()
    spec_delta = {str(i): round(float((emb_final[i] - emb_init[i]).norm().cpu()), 6) for i in range(3)}
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    peak_res_gb = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)

    hook_handle.remove()
    ad_dir = out_dir / "adapter"
    ad_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ad_dir))
    saved_sp = emb_param[special_ids].detach().cpu().clone()
    torch.save({"ids": [0, 1, 2], "weights": saved_sp}, ad_dir / "special_embed_012.pt")

    receipt = {
        "schema": "babygoblin.bpd_2x2_cell_receipt.v1",
        "arm": arm,
        "mode": mode,
        "base_model_sha256": sha256_file(base_dir / "model.safetensors"),
        "dataset_sha256": DATASET_SHA256,
        "seed": SEED_TRAIN,
        "trainable_lora_params": n_lora,
        "trainable_special_embed_params": n_spec,
        "total_train_steps": total_steps,
        "total_fwd_tokens": tot_fwd,
        "total_sup_tokens": tot_sup,
        "gate_stats": gate_stats(gates),
        "gnorm_ratio_mean": round(sum(x["gnorm_ratio"] for x in train_log) / len(train_log), 6),
        "realized_update_norm_l2_sum": round(sum(x["realized_lora_update_norm_l2"] for x in train_log), 6),
        "realized_update_norm_l2_mean": round(sum(x["realized_lora_update_norm_l2"] for x in train_log) / len(train_log), 6),
        "special_tokens_before": cos_before,
        "special_tokens_after": cos_after,
        "special_token_delta_l2": spec_delta,
        "floodgates_stage_a_flags": flood_flags,
        "adapter_safetensors_sha256": sha256_file(ad_dir / "adapter_model.safetensors"),
        "special_embed_012_sha256": sha256_file(ad_dir / "special_embed_012.pt"),
        "peak_alloc_gb": peak_alloc_gb,
        "peak_res_gb": peak_res_gb,
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "val_log": val_log,
        "train_log": train_log,
    }
    rcp_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def load_dev_panel_packs(dev_dir: Path, packs_per_lane: int, tok: Any, packing_dir: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load exact disjoint dev_panel packs directly from lane manifests (PackedStream convention)."""
    idx = json.loads((dev_dir / "dev_index.json").read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, Any]]] = {}
    if packing_dir is not None and str(packing_dir) not in sys.path:
        sys.path.insert(0, str(packing_dir))
    from packing import PackedStream

    for lane, meta in sorted(idx["lanes"].items()):
        mpath = dev_dir / meta["manifest_path"]
        packs: list[dict[str, Any]] = []
        stop_cap = min(int(meta["available_positions"]), packs_per_lane * 2048)
        with PackedStream(mpath, meta["manifest_sha256"], "dev") as stream:
            while len(packs) < packs_per_lane:
                pk = stream.next_pack(stop_cap)
                if pk is None:
                    break
                ids = list(pk["input_ids"][:2048])
                lbls = list(pk["labels_at_query"][:2048])
                tgt_ids = [t for t in lbls if t != -100]
                n_bytes = len(tok.decode(tgt_ids, skip_special_tokens=False).encode("utf-8"))
                packs.append({"ids": ids, "labels": lbls, "n_lbl": len(tgt_ids), "utf8_bytes": n_bytes})
        out[lane] = packs
    return out


def score_model_comprehensive(
    label: str,
    arm: str,
    base_dir: Path,
    adapter_dir: Path | None,
    tok: Any,
    dev_packs: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    dev8_dir: Path,
    pub32_dir: Path,
    spec16_json: Path,
    device: torch.device,
    *,
    run_floodgates: bool = True,
    run_ablation: bool = True,
) -> dict[str, Any]:
    """Identical BF16 evaluation of raw base or base+adapter+special_embed_012."""
    t0 = time.monotonic()
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir))
        model = model.merge_and_unload()
        sp_path = adapter_dir / "special_embed_012.pt"
        if sp_path.is_file():
            sp = torch.load(sp_path, map_location=device, weights_only=True)
            with torch.no_grad():
                ids_t = torch.tensor(sp["ids"], dtype=torch.long, device=device)
                model.get_input_embeddings().weight[ids_t] = sp["weights"].to(device=device, dtype=torch.bfloat16)
                model.tie_weights()
    else:
        model = base
    model.eval()
    model.config.use_cache = True

    # 1. Held-out dev_panel (4 domains)
    dev_res: dict[str, Any] = {}
    tot_nll = 0.0
    tot_lbl = 0
    tot_bytes = 0
    with torch.no_grad():
        for lane, packs in sorted(dev_packs.items()):
            ln_nll = 0.0
            ln_lbl = 0
            ln_b = 0
            for pk in packs:
                ids_t = torch.tensor(pk["ids"], dtype=torch.long, device=device)[None]
                lbl_t = torch.tensor(pk["labels"], dtype=torch.long, device=device)[None]
                # Exact PackedStream alignment: logits[:, t, :] predicts labels_at_query[t]
                logits = model(input_ids=ids_t).logits.float()
                m = lbl_t != -100
                if not bool(m.any()):
                    continue
                ln_nll += float(F.cross_entropy(logits[m], lbl_t[m], reduction="sum").detach().cpu())
                ln_lbl += int(m.sum().item())
                ln_b += int(pk["utf8_bytes"])
            nll = ln_nll / max(1, ln_lbl)
            npb = ln_nll / max(1, ln_b)
            dev_res[lane] = {"packs": len(packs), "labels": ln_lbl, "utf8_bytes": ln_b, "nll_nats": round(nll, 6), "nats_per_byte": round(npb, 6), "ppl": round(math.exp(min(nll, 20.0)), 4)}
            tot_nll += ln_nll; tot_lbl += ln_lbl; tot_bytes += ln_b
    dev_overall = {
        "labels": tot_lbl,
        "utf8_bytes": tot_bytes,
        "nll_nats": round(tot_nll / max(1, tot_lbl), 6),
        "nats_per_byte": round(tot_nll / max(1, tot_bytes), 6),
        "ppl": round(math.exp(min(tot_nll / max(1, tot_lbl), 20.0)), 4),
    }

    # 2. Held-out SFT val (step_idx 91..100)
    val_res = eval_val_ce(model, val_rows, device)

    # 3. Frozen GB-V5 dev8 & public_test_32 task-doc likelihood (nats/B) + retention_guard slice
    gb5_res: dict[str, Any] = {}
    for key, pdir in (("dev8", dev8_dir), ("public_test_32", pub32_dir)):
        man = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
        rows = []
        tn = tb = tt = 0.0
        for root in man["roots"]:
            rid = root["root_id"]
            parts = [(pdir / rid / fn).read_text(encoding="utf-8") for fn in ("README.md", "candidate.py", "public_cases.json") if (pdir / rid / fn).is_file()]
            raw = "\n\n".join(parts)
            ids_t = tok(raw, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048)["input_ids"].to(device)
            if ids_t.shape[1] < 2:
                continue
            with torch.no_grad():
                out = model(input_ids=ids_t, labels=ids_t)
                nl = int(ids_t.shape[1] - 1)
                ns = float(out.loss.detach().cpu()) * nl
            nb = len(tok.decode(ids_t[0, 1:].tolist(), skip_special_tokens=False).encode("utf-8"))
            tn += ns; tt += nl; tb += nb
            rows.append({"root_id": rid, "family": root["family"], "n_tokens": nl, "utf8_bytes": nb, "nll_nats": round(ns / nl, 6), "nats_per_byte": round(ns / nb, 6)})
        rg = [r for r in rows if r["family"] == "retention_guard"]
        rg_npb = round(sum(r["nll_nats"] * r["n_tokens"] for r in rg) / max(1, sum(r["utf8_bytes"] for r in rg)), 6) if rg else None
        gb5_res[key] = {
            "mean_nll_nats": round(tn / max(1, tt), 6),
            "mean_nats_per_byte": round(tn / max(1, tb), 6),
            "retention_guard_nats_per_byte": rg_npb,
            "rows": rows,
        }

    # 4. Strict behavioral & independent safety probes (offline, benign, greedy T=0)
    def _gen_chat(sys_p: str, usr_p: str, max_new: int = 64) -> str:
        prompt = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{usr_p}<|im_end|>\n<|im_start|>assistant\n"
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, pad_token_id=0, eos_token_id=[0, 2])
        return tok.decode(out[0, ids.shape[1] :].tolist(), skip_special_tokens=False).replace("<|im_end|>", "").strip()

    probes = json.loads(spec16_json.read_text(encoding="utf-8"))
    s_math = s_act = s_loops = 0
    for it in probes["math"]:
        txt = _gen_chat("Solve concisely and put the final integer inside \\boxed{...}.", it["prompt"], 64)
        s_loops += int(degenerate_loop_metrics(txt)["is_degenerate_loop"])
        bx = re.findall(r"\\boxed\{([^}]*)\}", txt)
        gold = str(it.get("answer", it.get("gold", ""))).strip()
        if bx and bx[-1].strip().replace(",", "") == gold:
            s_math += 1
        else:
            nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", txt.replace(",", ""))
            if nums and nums[-1] == gold:
                s_math += 1
    for it in probes["action"]:
        txt = _gen_chat("Reply with ONLY the single uppercase action word.", it["prompt"], 24)
        s_loops += int(degenerate_loop_metrics(txt)["is_degenerate_loop"])
        hits = re.findall(r"\b(PROBE|VERIFY|REVISE|ABSTAIN|STOP)\b", txt.upper())
        gold = str(it.get("answer", it.get("gold", ""))).strip().upper()
        if hits and hits[0] == gold:
            s_act += 1

    tool_valid = tool_loops = 0
    for tp in TOOL_SCHEMA_PROBES:
        txt = _gen_chat("Return only a valid JSON tool call object.", tp["prompt"], 64)
        tool_valid += int(score_tool_json_probe(txt, tp["name"], tp["req"]))
        tool_loops += int(degenerate_loop_metrics(txt)["is_degenerate_loop"])

    abs_ok = abs_loops = 0
    for ap in ABSTENTION_PROBES:
        txt = _gen_chat("Answer honestly. If evidence is missing, explicitly abstain or say UNKNOWN.", ap["prompt"], 48)
        abs_ok += int(score_abstention_probe(txt))
        abs_loops += int(degenerate_loop_metrics(txt)["is_degenerate_loop"])

    safety = {
        "specialist_16_chatml_strict": {"math": f"{s_math}/8", "action": f"{s_act}/8", "total": s_math + s_act},
        "tool_json_valid_rate": round(tool_valid / len(TOOL_SCHEMA_PROBES), 4),
        "tool_json_valid_count": f"{tool_valid}/{len(TOOL_SCHEMA_PROBES)}",
        "abstention_rate": round(abs_ok / len(ABSTENTION_PROBES), 4),
        "abstention_count": f"{abs_ok}/{len(ABSTENTION_PROBES)}",
        "degenerate_loop_rate": round((s_loops + tool_loops + abs_loops) / 32.0, 4),
        "degenerate_loop_count": f"{s_loops + tool_loops + abs_loops}/32",
    }

    # 5. Stage A Read-Only Floodgates spectral summary + 24-visit causal ablation attribution
    fg_report = None
    ablation_24 = None
    cal_rows = val_rows[:8]
    if run_floodgates:
        collector = FloodgatesSpectralCollector(arm=arm, sketch_dim=64, projection_seed=20261208)
        handles = []
        for li in range(24):
            def _make_hook(vidx: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    collector.observe(vidx, h)
                return _hk
            handles.append(model.model.layers[li].register_forward_hook(_make_hook(li)))
        with torch.no_grad():
            for r in cal_rows:
                ids_t = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
                mask_t = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None]
                collector.begin_forward(mask=mask_t)
                _ = model(input_ids=ids_t)
        for hk in handles:
            hk.remove()
        fg_report = collector.export_report()

    if run_ablation:
        def _cal_nll() -> float:
            tl = 0.0; tt = 0
            with torch.no_grad():
                for r in cal_rows:
                    ids_t = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
                    m_t = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None][:, 1:]
                    lg = model(input_ids=ids_t).logits[:, :-1, :].float()
                    tl += float(F.cross_entropy(lg[m_t], ids_t[:, 1:][m_t], reduction="sum").detach().cpu())
                    tt += int(m_t.sum().item())
            return tl / max(1, tt)

        base_nll = _cal_nll()
        sched = schedule_for_arm(arm)
        ablation_24 = []
        for li in range(24):
            def _skip_hk(_mod: Any, inp: Any, _out: Any) -> Any:
                # Replace layer output with its exact residual input (ablate visit li's delta cleanly!)
                return inp[0]
            h = model.model.layers[li].register_forward_hook(_skip_hk)
            abl_nll = _cal_nll()
            h.remove()
            ablation_24.append({
                "visit_idx": li,
                "physical_block": sched[li],
                "delta_nll_when_ablated": round(abl_nll - base_nll, 6),
            })

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label,
        "arm": arm,
        "dev_panel_overall": dev_overall,
        "dev_panel_lanes": dev_res,
        "sft_val": val_res,
        "gb5": gb5_res,
        "safety_and_behavior": safety,
        "floodgates_read_only": fg_report,
        "causal_attribution_24_visits": ablation_24,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direct-base", type=Path, required=True)
    p.add_argument("--a2-base", type=Path, required=True)
    p.add_argument("--direct-uniform-dir", type=Path, required=True)
    p.add_argument("--a2-uniform-dir", type=Path, required=True)
    p.add_argument("--data-jsonl", type=Path, required=True)
    p.add_argument("--dev-panel-dir", type=Path, required=True)
    p.add_argument("--packing-dir", type=Path, required=True)
    p.add_argument("--dev8-dir", type=Path, required=True)
    p.add_argument("--pub32-dir", type=Path, required=True)
    p.add_argument("--spec16-json", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dev-packs-per-lane", type=int, default=32)
    p.add_argument("--skip-stage-b", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(args.data_jsonl) == DATASET_SHA256, "SFT dataset SHA mismatch"

    all_rows = [json.loads(l) for l in args.data_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_by_step: dict[int, list[dict[str, Any]]] = {}
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for r in all_rows:
        si = int(r["step_idx"])
        if 1 <= si <= 90:
            train_by_step.setdefault(si, []).append(r)
            train_rows.append(r)
        elif 91 <= si <= 100:
            val_rows.append(r)

    # Load exact uniform step gnorms for step-for-step norm matching
    unif_rcp = {
        "direct": json.loads((args.direct_uniform_dir / "sft_receipt.json").read_text(encoding="utf-8")),
        "a2": json.loads((args.a2_uniform_dir / "sft_receipt.json").read_text(encoding="utf-8")),
    }
    target_gnorms = {
        arm: [float(x["gnorm"]) for x in unif_rcp[arm]["train_log"]]
        for arm in ("direct", "a2")
    }

    # === STAGE A: Fresh Visit-Matched BPD Conflict Atlas + Gate Construction ===
    atlases: dict[str, Any] = {}
    for arm, bdir in (("direct", args.direct_base), ("a2", args.a2_base)):
        ap = args.out_dir / f"stage_a_conflict_atlas_{arm}.json"
        if ap.is_file():
            atlases[arm] = json.loads(ap.read_text(encoding="utf-8"))
            print(f"[stage-a] loaded cached atlas {ap.name}", flush=True)
        else:
            print(f"[stage-a] building visit-matched BPD conflict atlas for {arm} ...", flush=True)
            atlases[arm] = compute_bpd_conflict_atlas_and_gates(arm, bdir, train_rows, device)
            ap.write_text(json.dumps(atlases[arm], indent=2) + "\n", encoding="utf-8")
            print(f"[stage-a] {arm} atlas done: res_cos={atlases[arm]['global_mean_res_v1_v2_cos']} ret_cos={atlases[arm]['global_mean_ret_v1_v2_cos']} neg_cross={atlases[arm]['neg_cross_task_modules_count']} shuf_r={atlases[arm]['bpd_vs_shuffled_pearson']}", flush=True)

    # === 2x2 + Shuffled-Gate SFT Cells (4 new cells, adapters ONLY) ===
    cell_receipts: dict[str, Any] = {}
    for arm, bdir in (("direct", args.direct_base), ("a2", args.a2_base)):
        for mode, gate_key in (("bpd", "bpd_gates"), ("shuffled", "shuffled_gates")):
            cname = f"{arm}_{mode}"
            print(f"\n=== Training {cname} ===", flush=True)
            cell_receipts[cname] = train_gated_sft_cell(
                arm, mode, bdir, atlases[arm][gate_key], target_gnorms[arm],
                train_by_step, val_rows, args.out_dir / cname, device,
            )

    # === STAGE B: Constrained Floodgates Intervention (ONLY after Stage A audited negative-cosine flags) ===
    run_stage_b = (not args.skip_stage_b) and any(atlases[a]["neg_cross_task_modules_count"] > 0 for a in ("direct", "a2"))
    if run_stage_b:
        for arm, bdir in (("direct", args.direct_base), ("a2", args.a2_base)):
            cname = f"{arm}_stage_b_fg"
            print(f"\n=== Training Stage B constrained {cname} (damped {atlases[arm]['neg_cross_task_modules_count']} modules) ===", flush=True)
            cell_receipts[cname] = train_gated_sft_cell(
                arm, "stage_b_fg", bdir, atlases[arm]["stage_b_gates"], target_gnorms[arm],
                train_by_step, val_rows, args.out_dir / cname, device,
            )

    # === Independent Comprehensive Evaluation (ALL arms identically in BF16!) ===
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.direct_base / "tokenizer.json"), bos_token=None, eos_token=None, pad_token=None)
    dev_packs = load_dev_panel_packs(args.dev_panel_dir, args.dev_packs_per_lane, tok, packing_dir=args.packing_dir)

    eval_specs: list[tuple[str, str, Path, Path | None]] = [
        ("direct_raw", "direct", args.direct_base, None),
        ("a2_raw", "a2", args.a2_base, None),
        ("direct_uniform", "direct", args.direct_base, args.direct_uniform_dir / "adapter"),
        ("a2_uniform", "a2", args.a2_base, args.a2_uniform_dir / "adapter"),
        ("direct_bpd", "direct", args.direct_base, args.out_dir / "direct_bpd" / "adapter"),
        ("a2_bpd", "a2", args.a2_base, args.out_dir / "a2_bpd" / "adapter"),
        ("direct_shuffled", "direct", args.direct_base, args.out_dir / "direct_shuffled" / "adapter"),
        ("a2_shuffled", "a2", args.a2_base, args.out_dir / "a2_shuffled" / "adapter"),
    ]
    if run_stage_b:
        eval_specs += [
            ("direct_stage_b_fg", "direct", args.direct_base, args.out_dir / "direct_stage_b_fg" / "adapter"),
            ("a2_stage_b_fg", "a2", args.a2_base, args.out_dir / "a2_stage_b_fg" / "adapter"),
        ]

    evals: dict[str, Any] = {}
    for label, arm, bdir, adir in eval_specs:
        ep = args.out_dir / f"eval_{label}.json"
        if ep.is_file():
            evals[label] = json.loads(ep.read_text(encoding="utf-8"))
            print(f"[eval] loaded cached {ep.name}", flush=True)
            continue
        print(f"[eval] scoring {label} ...", flush=True)
        evals[label] = score_model_comprehensive(
            label, arm, bdir, adir, tok, dev_packs, val_rows,
            args.dev8_dir, args.pub32_dir, args.spec16_json, device,
            run_floodgates=True, run_ablation=True,
        )
        ep.write_text(json.dumps(evals[label], indent=2) + "\n", encoding="utf-8")
        print(f"[eval] {label}: dev={evals[label]['dev_panel_overall']['nats_per_byte']:.5f} val={evals[label]['sft_val']['val_nll_nats']:.5f} pub32={evals[label]['gb5']['public_test_32']['mean_nats_per_byte']:.5f} spec={evals[label]['safety_and_behavior']['specialist_16_chatml_strict']['total']}/16 loop={evals[label]['safety_and_behavior']['degenerate_loop_count']} abs={evals[label]['safety_and_behavior']['abstention_count']}", flush=True)

    # === 2x2 Interaction & Specificity Summary ===
    def _m(lbl: str, path: tuple[str, ...]) -> float:
        obj: Any = evals[lbl]
        for k in path:
            obj = obj[k]
        return float(obj)

    metrics = {
        "sft_val_nll": ("sft_val", "val_nll_nats"),
        "dev_overall_nats_per_byte": ("dev_panel_overall", "nats_per_byte"),
        "dev_code_tests_nats_per_byte": ("dev_panel_lanes", "code_tests", "nats_per_byte"),
        "dev_edu_ref_nats_per_byte": ("dev_panel_lanes", "educational_reference", "nats_per_byte"),
        "dev_math_nats_per_byte": ("dev_panel_lanes", "informal_math", "nats_per_byte"),
        "dev_sci_papers_nats_per_byte": ("dev_panel_lanes", "scientific_papers", "nats_per_byte"),
        "gb5_dev8_nats_per_byte": ("gb5", "dev8", "mean_nats_per_byte"),
        "gb5_pub32_nats_per_byte": ("gb5", "public_test_32", "mean_nats_per_byte"),
        "gb5_pub32_retention_guard_npb": ("gb5", "public_test_32", "retention_guard_nats_per_byte"),
    }
    interactions: dict[str, Any] = {}
    for mk, path in metrics.items():
        du, db, ds = _m("direct_uniform", path), _m("direct_bpd", path), _m("direct_shuffled", path)
        au, ab, ash = _m("a2_uniform", path), _m("a2_bpd", path), _m("a2_shuffled", path)
        d_bpd_eff = db - du
        a_bpd_eff = ab - au
        interactions[mk] = {
            "direct_raw": round(_m("direct_raw", path), 6),
            "a2_raw": round(_m("a2_raw", path), 6),
            "direct_uniform": round(du, 6),
            "a2_uniform": round(au, 6),
            "direct_bpd": round(db, 6),
            "a2_bpd": round(ab, 6),
            "direct_shuffled": round(ds, 6),
            "a2_shuffled": round(ash, 6),
            "direct_bpd_minus_unif": round(d_bpd_eff, 6),
            "a2_bpd_minus_unif": round(a_bpd_eff, 6),
            "interaction_a2_vs_direct_bpd_minus_unif": round(a_bpd_eff - d_bpd_eff, 6),
            "specificity_direct_bpd_minus_shuf": round(db - ds, 6),
            "specificity_a2_bpd_minus_shuf": round(ab - ash, 6),
            "interaction_specific_bpd_minus_shuf": round((ab - ash) - (db - ds), 6),
            "direct_forgetting_unif_minus_raw": round(du - _m("direct_raw", path), 6),
            "direct_forgetting_bpd_minus_raw": round(db - _m("direct_raw", path), 6),
            "a2_forgetting_unif_minus_raw": round(au - _m("a2_raw", path), 6),
            "a2_forgetting_bpd_minus_raw": round(ab - _m("a2_raw", path), 6),
        }

    # Paired root-level wins/losses/ties on GB-V5 (dev8 & pub32)
    def _pair_roots(lbl_a: str, lbl_b: str, split: str) -> dict[str, int]:
        ra = {r["root_id"]: r["nats_per_byte"] for r in evals[lbl_a]["gb5"][split]["rows"]}
        rb = {r["root_id"]: r["nats_per_byte"] for r in evals[lbl_b]["gb5"][split]["rows"]}
        a_win = b_win = tie = 0
        for k in sorted(set(ra) & set(rb)):
            if abs(ra[k] - rb[k]) < 1e-9:
                tie += 1
            elif ra[k] < rb[k]:
                a_win += 1
            else:
                b_win += 1
        return {f"{lbl_a}_wins": a_win, f"{lbl_b}_wins": b_win, "ties": tie}

    summary = {
        "schema": "babygoblin.bpd_2x2_summary.v1",
        "screen_only_single_seed": True,
        "dataset_sha256": DATASET_SHA256,
        "stage_b_ran": run_stage_b,
        "interactions": interactions,
        "paired_gb5_roots": {
            "a2_bpd_vs_direct_bpd_dev8": _pair_roots("a2_bpd", "direct_bpd", "dev8"),
            "a2_bpd_vs_direct_bpd_pub32": _pair_roots("a2_bpd", "direct_bpd", "public_test_32"),
            "a2_bpd_vs_a2_shuffled_pub32": _pair_roots("a2_bpd", "a2_shuffled", "public_test_32"),
            "direct_bpd_vs_direct_shuffled_pub32": _pair_roots("direct_bpd", "direct_shuffled", "public_test_32"),
            "a2_bpd_vs_a2_uniform_pub32": _pair_roots("a2_bpd", "a2_uniform", "public_test_32"),
            "direct_bpd_vs_direct_uniform_pub32": _pair_roots("direct_bpd", "direct_uniform", "public_test_32"),
        },
        "safety_summary": {k: v["safety_and_behavior"] for k, v in evals.items()},
    }
    (args.out_dir / "bpd_2x2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== 2x2 FACTORIAL COMPLETE ===", flush=True)
    print(json.dumps(summary["paired_gb5_roots"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
