#!/usr/bin/env python3
"""D-ADAPTER-02B Explicit Anti-Interference & Retention-Anchored Specialist Trainer.

Trains ONE pass-conditioned (`p0 r=4`, `p1 r=4`, exact `2,555,904` param parity) specialist adapter
`a` on frozen `Nanbeige4.3-3B` using four explicit composition-aware training signals:
  1. Target-role SFT (solo + Pass-0/Pass-1 interface-alignment dropout),
  2. In-domain active sibling co-injection (`0.5 a + 0.5 b`, `(b, a)`, `(a, b)` with sibling `b`
     frozen, optimizing ONLY `a` on `a`'s verified targets),
  3. Off-domain sibling preservation (`0.5 a + 0.5 b` with `b` frozen, optimizing ONLY `a` on `b`'s
     verified examples so `a` explicitly learns NOT to destroy sibling `b` when combined),
  4. Base-retention KL anchor (`KL(p_base || p_a)` on off-domain retention prompts using pre-cached
     frozen base top-K/full distributions so `a` stays near-identity off-domain).

Strict isolation: zero updates to base weights or frozen siblings (`requires_grad=False`), zero held-out
`F1..F4` roots used during training, exact `0.0` rollback preserved.
"""

from __future__ import annotations

import gc
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.nancloud_02.pass_conditioned_engine import (
    PassConditionedAdapterBank,
    forward_two_pass_pc,
)


def _encode_pair(
    tokenizer: Any,
    eos_id: int | None,
    prompt_txt: str,
    target_txt: str,
    device: torch.device,
) -> tuple[torch.Tensor, int] | None:
    add_sp = not prompt_txt.startswith("<|im_start|>")
    p_ids = tokenizer.encode(prompt_txt, add_special_tokens=add_sp)
    t_ids = tokenizer.encode(target_txt, add_special_tokens=False)
    if eos_id is not None:
        t_ids = [*t_ids, int(eos_id)]
    if not t_ids:
        return None
    full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    return full_ids, len(t_ids)


def train_anti_interference_adapter(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    adapter_name: str,
    *,
    role_examples: list[tuple[str, str]],
    sibling_preserve_examples: dict[str, list[tuple[str, str]]],
    retention_prompts: list[str],
    frozen_siblings: list[str],
    epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 2.5e-4,
    weight_decay: float = 0.01,
    co_inject_prob: float = 0.35,
    interface_align_prob: float = 0.15,
    kl_weight: float = 0.35,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train ONE anti-interference / retention-anchored pass-conditioned specialist."""
    t0 = time.perf_counter()
    if device is None:
        device = next(model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None) or getattr(model.config, "eos_token_id", None)

    # Pre-cache frozen base first-token probability distributions for retention KL anchors (exact, 1 pass!)
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    model.eval()
    ret_encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for rp in retention_prompts:
            add_sp = not rp.startswith("<|im_start|>")
            p_ids = tokenizer.encode(rp, add_special_tokens=add_sp)
            if not p_ids:
                continue
            ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            logits_b, _, _ = forward_two_pass_pc(
                model,
                ids_t,
                bank=bank,
                pass_weights=({}, {}),
                capture_six_coda=False,
                use_checkpoint=False,
                logits_to_keep=1,
                use_cache=False,
            )
            base_probs = F.softmax(logits_b[0].float(), dim=-1).detach().cpu()
            ret_encoded.append((ids_t, base_probs))

    # Encode target-role examples
    role_enc: list[tuple[torch.Tensor, int]] = []
    for p_txt, t_txt in role_examples:
        enc = _encode_pair(tokenizer, eos_id, p_txt, t_txt, device)
        if enc is not None:
            role_enc.append(enc)
    assert role_enc, f"Zero valid role examples for {adapter_name!r}"

    # Encode sibling preservation examples: (sibling_name, full_ids, tgt_len)
    sib_enc: list[tuple[str, torch.Tensor, int]] = []
    for sib_name, ex_list in sorted(sibling_preserve_examples.items()):
        if sib_name == adapter_name:
            continue
        for p_txt, t_txt in ex_list:
            enc = _encode_pair(tokenizer, eos_id, p_txt, t_txt, device)
            if enc is not None:
                sib_enc.append((sib_name, enc[0], enc[1]))

    # Build explicit mixed schedule per epoch:
    #   - All role_enc items (solo / interface-align / in-domain co-injected sibling)
    #   - All sib_enc items (off-domain sibling preservation under 0.5 a + 0.5 sib, updating ONLY a!)
    #   - All ret_encoded items (base-retention KL anchor under (a, a))
    params = bank.trainable_parameters(adapter_name)
    for p in params:
        p.grad = None
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    rng = random.Random(seed)

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    total_micro = epochs * (len(role_enc) + len(sib_enc) + len(ret_encoded))
    total_opt_steps = max(1, math.ceil(total_micro / grad_accum))
    warmup_steps = max(1, total_opt_steps // 10)

    mode_counts = {
        "role_joint": 0,
        "role_interface_align": 0,
        "role_co_inject_blend": 0,
        "role_co_inject_cross_pass": 0,
        "sibling_preserve_blend": 0,
        "sibling_preserve_cross_pass": 0,
        "retention_kl_anchor": 0,
    }
    role_losses: list[float] = []
    sib_losses: list[float] = []
    kl_losses: list[float] = []
    opt_steps_done = 0
    micro_done = 0
    opt.zero_grad(set_to_none=True)

    for _ep in range(epochs):
        events: list[tuple[str, int]] = (
            [("role", i) for i in range(len(role_enc))]
            + [("sib", i) for i in range(len(sib_enc))]
            + [("ret", i) for i in range(len(ret_encoded))]
        )
        rng.shuffle(events)
        for etype, idx in events:
            if etype == "role":
                full_ids, tgt_len = role_enc[idx]
                u = rng.random()
                if frozen_siblings and u < co_inject_prob:
                    sib = rng.choice(frozen_siblings)
                    if rng.random() < 0.55:
                        pw = ({adapter_name: 0.5, sib: 0.5}, {adapter_name: 0.5, sib: 0.5})
                        mode_counts["role_co_inject_blend"] += 1
                    elif rng.random() < 0.5:
                        pw = ({sib: 1.0}, {adapter_name: 1.0})
                        mode_counts["role_co_inject_cross_pass"] += 1
                    else:
                        pw = ({adapter_name: 1.0}, {sib: 1.0})
                        mode_counts["role_co_inject_cross_pass"] += 1
                elif u < co_inject_prob + interface_align_prob:
                    pw = ({}, {adapter_name: 1.0}) if rng.random() < 0.5 else ({adapter_name: 1.0}, {})
                    mode_counts["role_interface_align"] += 1
                else:
                    pw = ({adapter_name: 1.0}, {adapter_name: 1.0})
                    mode_counts["role_joint"] += 1

                logits, _, _ = forward_two_pass_pc(
                    model,
                    full_ids,
                    bank=bank,
                    pass_weights=pw,
                    capture_six_coda=False,
                    use_checkpoint=True,
                    logits_to_keep=tgt_len + 1,
                    use_cache=False,
                )
                shift_logits = logits[:, :-1, :].contiguous().float().view(-1, logits.shape[-1])
                shift_labels = full_ids[:, -tgt_len:].contiguous().view(-1)
                loss = F.cross_entropy(shift_logits, shift_labels)
                role_losses.append(float(loss.detach().item()))

            elif etype == "sib":
                sib_name, full_ids, tgt_len = sib_enc[idx]
                # Preserve frozen sibling `sib_name`'s verified output when combined with trainable `adapter_name`!
                if rng.random() < 0.65:
                    pw = ({adapter_name: 0.5, sib_name: 0.5}, {adapter_name: 0.5, sib_name: 0.5})
                    mode_counts["sibling_preserve_blend"] += 1
                elif rng.random() < 0.5:
                    pw = ({adapter_name: 1.0}, {sib_name: 1.0})
                    mode_counts["sibling_preserve_cross_pass"] += 1
                else:
                    pw = ({sib_name: 1.0}, {adapter_name: 1.0})
                    mode_counts["sibling_preserve_cross_pass"] += 1

                logits, _, _ = forward_two_pass_pc(
                    model,
                    full_ids,
                    bank=bank,
                    pass_weights=pw,
                    capture_six_coda=False,
                    use_checkpoint=True,
                    logits_to_keep=tgt_len + 1,
                    use_cache=False,
                )
                shift_logits = logits[:, :-1, :].contiguous().float().view(-1, logits.shape[-1])
                shift_labels = full_ids[:, -tgt_len:].contiguous().view(-1)
                loss = 0.75 * F.cross_entropy(shift_logits, shift_labels)
                sib_losses.append(float(loss.detach().item()))

            else:
                # Explicit retention KL anchor against frozen base distribution on off-domain prompt
                ids_t, base_probs_cpu = ret_encoded[idx]
                base_probs = base_probs_cpu.to(device=device, dtype=torch.float32)
                pw = ({adapter_name: 1.0}, {adapter_name: 1.0})
                logits, _, _ = forward_two_pass_pc(
                    model,
                    ids_t,
                    bank=bank,
                    pass_weights=pw,
                    capture_six_coda=False,
                    use_checkpoint=True,
                    logits_to_keep=1,
                    use_cache=False,
                )
                log_p = F.log_softmax(logits[0].float(), dim=-1)
                # KL(p_base || p_a) = sum p_base * (log p_base - log p_a)
                kl_val = F.kl_div(log_p, base_probs, reduction="sum", log_target=False)
                loss = kl_weight * kl_val
                kl_losses.append(float(kl_val.detach().item()))
                mode_counts["retention_kl_anchor"] += 1

            (loss / float(grad_accum)).backward()
            micro_done += 1

            if micro_done % grad_accum == 0 or micro_done == total_micro:
                step_next = opt_steps_done + 1
                if step_next <= warmup_steps:
                    cur_lr = lr * float(step_next) / float(warmup_steps)
                else:
                    prog = (step_next - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps_done += 1

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    n_tail = max(1, min(16, len(role_losses)))
    return {
        "adapter_name": adapter_name,
        "training_protocol": "anti_interference_and_retention_v1",
        "n_role_examples": len(role_enc),
        "n_sibling_preserve_examples": len(sib_enc),
        "n_retention_kl_anchors": len(ret_encoded),
        "epochs": epochs,
        "grad_accum": grad_accum,
        "lr": lr,
        "co_inject_prob": co_inject_prob,
        "kl_weight": kl_weight,
        "optimizer_steps": opt_steps_done,
        "mode_counts": mode_counts,
        "role_loss_initial": round(float(np.mean(role_losses[:n_tail])), 5),
        "role_loss_final": round(float(np.mean(role_losses[-n_tail:])), 5),
        "sibling_preserve_loss_mean": round(float(np.mean(sib_losses)) if sib_losses else 0.0, 5),
        "retention_kl_mean": round(float(np.mean(kl_losses)) if kl_losses else 0.0, 5),
        "peak_vram_allocated_mib": peak_vram_mib,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
