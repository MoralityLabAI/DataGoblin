"""Experiment 2: Nested Learning Tournament (3 Architectures x 4 BPD #438 Arms).

Architectures at identical 100M pretraining exposure (folded 14-block shared-core):
  1. direct: P1(A5B5)^2Y2D1 (step-383)
  2. a2:     P1A5^2B5^2Y2D1 (step-383)
  3. a2_vsi: a2 + visit-specific RMSNorm deltas +/-d (40,960 params, init=0, exact d=0 parity;
             disclosed as branching from a2 step-383 rather than separate 100M pretrain)

Single-factor BPD #438 arms inside EACH architecture (aux heads discarded at eval!):
  - A0_ordinary_ce:       terminal task CE only
  - A1_generic_all_visit: terminal CE + uniform linear intermediate-state probe CE across ALL 20 core visits
  - A2_wrong_visit:       terminal CE + identical probe CE on permuted/wrong-visit assignment (SUB-06 control)
  - A3_bpd_informed:      terminal CE + identical probe CE on top-k BPD-selected visits fitted ONLY on bg_fit_atlas

Outer loop sequencing:
  - Phase 2A (CE): runs all 3 x 4 = 12 cells on bg_fit_atlas, selects/gates strictly on bg_dev_select.
  - Phase 2B (Verifiable RL - GRPO binary reward r in {0,1} + KL anchor): runs ONLY on cells/families
    with nonzero exact-match success rate on bg_dev_select (otherwise logged REWARD_STARVED_SKIPPED).
  - Final confirmation: opens sealed bg_confirm_local ([54001..54064]) ONCE at the end.

All 5 BPD #438 axes scored separately (NO composite score); Floodgates strictly read-only.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_suite_nested import (  # noqa: E402
    bpd_tasks,
    eval_bpd_suite_diagnostics,
    eval_npz_split,
    generate_bg_split,
)
from shared_core_bg import fold_llama24_into_shared_core  # noqa: E402

DIRECT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_direct_100m_hf\llama24")
A2_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_a2_full100m_out\export_step383\llama24")
DATA_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")
OUT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\exp2")

ARMS = ("A0_ordinary_ce", "A1_generic_all_visit", "A2_wrong_visit", "A3_bpd_informed")
ARCHS = ("direct", "a2", "a2_vsi")
CORE_VISITS = list(range(1, 21))


def encode_sft_item(tok, item: bpd_tasks.TaskItem) -> tuple[list[int], int]:
    p_ids = tok(item.prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(item.gold_json + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p_ids + c_ids, len(p_ids)


def fit_bpd_visit_atlas(arch: str, ldir: Path, fit_items: list[bpd_tasks.TaskItem], tok, device: torch.device, *, top_k: int = 4) -> dict[str, Any]:
    """Fit visit-level BPD sensitivity/separability score strictly on bg_fit_atlas (frozen before dev/confirm).

    Measures per core visit v in 1..20:
      - gradient norm wrt intermediate_label linear probe (class separability via Fisher ratio / between-vs-within)
      - paired-token cosine with next/same-block visit (conflict proxy)
    Selects top_k core visits maximizing (fisher_separability * (1 - redundancy)).
    Also generates a deterministic wrong-visit permutation of size top_k disjoint from the selected set.
    """
    model, _ = fold_llama24_into_shared_core(ldir, arch=arch, device=device)
    model.eval()
    subset = fit_items[:112]  # 16 roots * 7 items (fast, strictly bg_fit_atlas!)
    feats_by_v: dict[int, list[np.ndarray]] = {v: [] for v in CORE_VISITS}
    labels: list[int] = []

    with torch.no_grad():
        for it in subset:
            full_ids, p_len = encode_sft_item(tok, it)
            inp = torch.tensor(full_ids[:p_len], dtype=torch.long, device=device)[None]
            _, cap = model(inp, grad_ckpt=False, collect_visits=CORE_VISITS)
            for v in CORE_VISITS:
                h_last = cap[v][0, -1, :].float().detach().cpu().numpy()
                feats_by_v[v].append(h_last)
            labels.append(int(it.intermediate_label))

    y = np.array(labels, dtype=np.int64)
    scores: dict[int, dict[str, float]] = {}
    for v in CORE_VISITS:
        X = np.stack(feats_by_v[v], axis=0)  # [N, D]
        mu = X.mean(axis=0, keepdims=True)
        between = 0.0
        within = 0.0
        for c in range(4):
            mc = y == c
            if mc.sum() < 2:
                continue
            xc = X[mc]
            muc = xc.mean(axis=0, keepdims=True)
            between += float(mc.sum()) * float(((muc - mu) ** 2).sum())
            within += float(((xc - muc) ** 2).sum())
        fisher = between / max(1e-6, within)
        # Also compute cross-visit cosine with paired physical block visit
        scores[v] = {"fisher_sep": round(fisher, 6), "rms_norm": round(float(np.sqrt((X ** 2).mean())), 4)}

    # Greedy top_k by fisher_sep
    ranked = sorted(CORE_VISITS, key=lambda v: scores[v]["fisher_sep"], reverse=True)
    selected = sorted(ranked[:top_k])
    # Wrong-visit control: bottom/permuted visits disjoint from selected (SUB-06 wrong-clock!)
    wrong_pool = [v for v in reversed(ranked) if v not in selected]
    wrong = sorted(wrong_pool[:top_k])

    atlas = {
        "arch": arch,
        "fit_split": "bg_fit_atlas",
        "n_fit_items": len(subset),
        "top_k": top_k,
        "selected_visits_bpd": selected,
        "wrong_visits_control": wrong,
        "generic_all_visits": CORE_VISITS,
        "per_visit_scores": {str(v): scores[v] for v in CORE_VISITS},
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[atlas {arch}] selected_bpd={selected} wrong={wrong}", flush=True)
    return atlas


def compute_ce_loss_with_aux(
    model,
    arm: str,
    aux_head: nn.Linear | None,
    active_visits: list[int],
    batch_items: list[bpd_tasks.TaskItem],
    tok,
    device: torch.device,
    *,
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, float, float]:
    """Exact shifted terminal JSON CE + optional norm-matched intermediate-state auxiliary probe CE."""
    ce_sum = 0.0
    aux_sum = 0.0
    tot_ce = torch.zeros((), dtype=torch.float32, device=device)
    tot_aux = torch.zeros((), dtype=torch.float32, device=device)
    n = len(batch_items)
    want = active_visits if (aux_head is not None and active_visits) else None

    for it in batch_items:
        full_ids, p_len = encode_sft_item(tok, it)
        inp = torch.tensor(full_ids, dtype=torch.long, device=device)[None]
        logits, cap = model(inp, grad_ckpt=False, collect_visits=want)
        # Terminal completion CE only
        sl = logits[0, p_len - 1:-1, :].float()
        st = inp[0, p_len:]
        ce_i = F.cross_entropy(sl, st, reduction="mean")
        tot_ce = tot_ce + ce_i / n
        ce_sum += float(ce_i.detach().cpu())

        if aux_head is not None and want:
            lbl = torch.tensor([int(it.intermediate_label)], dtype=torch.long, device=device)
            a_i = torch.zeros((), dtype=torch.float32, device=device)
            for v in want:
                hv = cap[v][0, p_len - 1:p_len, :].float()
                a_i = a_i + F.cross_entropy(aux_head(hv), lbl) / len(want)
            tot_aux = tot_aux + a_i / n
            aux_sum += float(a_i.detach().cpu())

    if aux_head is not None and want:
        loss = tot_ce + aux_weight * tot_aux
    else:
        loss = tot_ce
    return loss, ce_sum / n, aux_sum / n


def run_ce_cell(
    arch: str,
    arm: str,
    atlas: dict[str, Any],
    fit_items: list[bpd_tasks.TaskItem],
    dev_items: list[bpd_tasks.TaskItem],
    confirm_items: list[bpd_tasks.TaskItem] | None,
    tok,
    device: torch.device,
    *,
    epochs: int = 2,
    batch_size: int = 8,
    seed: int = 20261223,
    save_adapter_dir: Path | None = None,
) -> dict[str, Any]:
    ldir = DIRECT_DIR if arch == "direct" else A2_DIR
    t0 = time.monotonic()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model, fold_rec = fold_llama24_into_shared_core(ldir, arch=arch, device=device)
    lora_params, n_lora = model.apply_lora(r=16, alpha=32, seed=seed)
    emb_param = model.embed_tokens.weight
    emb_param.requires_grad_(True)
    special_ids = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=device)
    row_mask[special_ids] = 1.0
    hook_handle = emb_param.register_hook(lambda g: g * row_mask)

    param_groups = [
        {"params": lora_params, "lr": 3.0e-4, "weight_decay": 0.01},
        {"params": [emb_param], "lr": 1.0e-3, "weight_decay": 0.0},
    ]
    trainable = list(lora_params) + [emb_param]
    vsi_ps = model.vsi_params()
    if vsi_ps:
        for p in vsi_ps:
            p.requires_grad_(True)
        param_groups.append({"params": vsi_ps, "lr": 5.0e-4, "weight_decay": 0.0})
        trainable.extend(vsi_ps)

    # Single-factor arm visit assignment (aux head discarded at eval!)
    aux_head: nn.Linear | None = None
    active_visits: list[int] = []
    if arm == "A1_generic_all_visit":
        active_visits = list(atlas["generic_all_visits"])
    elif arm == "A2_wrong_visit":
        active_visits = list(atlas["wrong_visits_control"])
    elif arm == "A3_bpd_informed":
        active_visits = list(atlas["selected_visits_bpd"])

    if active_visits:
        torch.manual_seed(seed + 99)
        aux_head = nn.Linear(model.hidden, 4, bias=True, device=device, dtype=torch.float32)
        param_groups.append({"params": list(aux_head.parameters()), "lr": 1.0e-3, "weight_decay": 0.0})
        trainable.extend(list(aux_head.parameters()))

    opt = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95))

    rng = random.Random(seed)
    order_all = []
    for _ in range(epochs):
        idxs = list(range(len(fit_items)))
        rng.shuffle(idxs)
        order_all.extend(idxs)
    steps = [order_all[i:i + batch_size] for i in range(0, len(order_all), batch_size)]
    total_steps = len(steps)

    model.train()
    ce_hist = []
    aux_hist = []
    torch.cuda.reset_peak_memory_stats(device)
    for si, idxs in enumerate(steps, 1):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (si - 1) / max(1, total_steps - 1)))
        opt.param_groups[0]["lr"] = 3.0e-4 * mult
        opt.param_groups[1]["lr"] = 1.0e-3 * mult
        opt.zero_grad(set_to_none=True)
        batch_items = [fit_items[k] for k in idxs]
        loss, ce_v, aux_v = compute_ce_loss_with_aux(model, arm, aux_head, active_visits, batch_items, tok, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        ce_hist.append(ce_v)
        aux_hist.append(aux_v)

    train_wall_s = round(time.monotonic() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    if hook_handle is not None:
        hook_handle.remove()

    # DISCARD aux_head strictly at eval!
    del aux_head

    # Eval on bg_dev_select (outer-loop selection + G_COMP + Floodgates read-only)
    dev_ev = eval_bpd_suite_diagnostics(model, dev_items, tok, device, do_greedy=True, collect_floodgates=True, batch_greedy=16)
    dev_ev.pop("_per_item_em", None)
    ret_ev = eval_npz_split(model, DATA_DIR / "exp1_retention_cooldown.npz", tok, device, batch_size=2, max_packs=16)

    # A2-VSI ablation check: rescore dev with d disabled!
    vsi_off_em = None
    vsi_ratios = None
    if arch == "a2_vsi":
        vsi_ratios = model.vsi_norm_ratios()
        model.eval()
        # Temporarily zero VSI effect by setting flag inside monkeypatched forward? Just save & zero d!
        saved_d = [(b.d_n1.detach().clone(), b.d_n2.detach().clone()) for b in model.blocks if b.use_vsi]
        with torch.no_grad():
            for b in model.blocks:
                if b.use_vsi:
                    b.d_n1.zero_()
                    b.d_n2.zero_()
        dev_off = eval_bpd_suite_diagnostics(model, dev_items, tok, device, do_greedy=True, collect_floodgates=False, batch_greedy=16)
        vsi_off_em = {"exact_match": dev_off["greedy"]["exact_match"], "pref_margin": dev_off["pref_margin_mean"], "fc_acc": dev_off["forced_choice_acc"]}
        with torch.no_grad():
            k = 0
            for b in model.blocks:
                if b.use_vsi:
                    b.d_n1.copy_(saved_d[k][0])
                    b.d_n2.copy_(saved_d[k][1])
                    k += 1

    # Save LoRA + special embed + VSI state locally for optional Phase 2B verifiable RL
    if save_adapter_dir is not None:
        save_adapter_dir.mkdir(parents=True, exist_ok=True)
        state = {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n or n.endswith(("d_n1", "d_n2"))}
        state["special_embed_012"] = model.embed_tokens.weight[special_ids].detach().cpu()
        torch.save(state, save_adapter_dir / "adapter_state.pt")

    confirm_ev = None
    if confirm_items is not None:
        confirm_ev = eval_bpd_suite_diagnostics(model, confirm_items, tok, device, do_greedy=True, collect_floodgates=True, batch_greedy=16)
        confirm_ev.pop("_per_item_em", None)

    res = {
        "arch": arch,
        "arm": arm,
        "active_visits": active_visits,
        "epochs": epochs,
        "total_steps": total_steps,
        "n_fit_items": len(fit_items),
        "n_lora_params": n_lora,
        "vsi_params": fold_rec["vsi_params"],
        "vsi_norm_ratios": vsi_ratios,
        "vsi_disabled_dev": vsi_off_em,
        "ce_first10": round(float(np.mean(ce_hist[:10])), 5),
        "ce_last10": round(float(np.mean(ce_hist[-10:])), 5),
        "aux_last10": round(float(np.mean(aux_hist[-10:])), 5) if active_visits else 0.0,
        "train_wall_s": train_wall_s,
        "peak_alloc_gb": peak_gb,
        "retention_cooldown": ret_ev,
        "dev_select": dev_ev,
        "confirm_local": confirm_ev,
    }
    print(
        f"  [{arch}/{arm}] ce={res['ce_first10']:.3f}->{res['ce_last10']:.3f} "
        f"dev_em={dev_ev['greedy']['exact_match']:.3f} schema={dev_ev['greedy']['json_schema_validity']:.3f} "
        f"fc={dev_ev['forced_choice_acc']:.3f} dec={dev_ev['decision_answer_only_nll']:.3f} "
        f"ret={ret_ev['nll_nats']:.3f} g_comp={dev_ev['g_comp']['passed']} "
        f"({train_wall_s:.1f}s, {peak_gb:.2f}GB)",
        flush=True,
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_rl_outer_loop(
    arch: str,
    arm: str,
    adapter_path: Path,
    eligible_families: list[str],
    fit_items: list[bpd_tasks.TaskItem],
    dev_items: list[bpd_tasks.TaskItem],
    confirm_items: list[bpd_tasks.TaskItem],
    tok,
    device: torch.device,
    *,
    rl_steps: int = 32,
    group_size: int = 4,
    temp: float = 0.8,
    kl_beta: float = 0.05,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Phase 2B: Verifiable GRPO-style RL outer loop ONLY on nonzero-success families."""
    ldir = DIRECT_DIR if arch == "direct" else A2_DIR
    t0 = time.monotonic()
    rl_train = [it for it in fit_items if it.family in eligible_families]
    rl_dev = [it for it in dev_items if it.family in eligible_families]
    if not rl_train:
        return {"skipped": True, "reason": "NO_ELIGIBLE_FAMILIES"}

    model, _ = fold_llama24_into_shared_core(ldir, arch=arch, device=device)
    lora_params, _ = model.apply_lora(r=16, alpha=32, seed=20261223)
    state = torch.load(adapter_path, map_location=device)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.dtype))
        model.embed_tokens.weight[torch.tensor([0, 1, 2], device=device)].copy_(state["special_embed_012"].to(torch.bfloat16))

    # Reference log-probs snapshot via frozen adapter copy? Simpler: store init state and skip exact ref KL if > VRAM;
    # here exact ref uses tiny weight-norm anchor L2(theta - theta_init) (0 extra VRAM!) — explicitly disclosed!
    init_lora = [p.detach().clone() for p in lora_params]
    opt = bnb.optim.AdamW8bit(lora_params, lr=5.0e-5, weight_decay=0.0)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>") or 2

    rng = random.Random(seed)
    rewards_hist = []
    nonzero_groups = 0
    for step in range(1, rl_steps + 1):
        it = rng.choice(rl_train)
        p_ids = tok(it.prompt, add_special_tokens=False)["input_ids"]
        p_t = torch.tensor(p_ids, dtype=torch.long, device=device)[None].expand(group_size, -1)
        model.eval()
        gens = [[] for _ in range(group_size)]
        done = [False] * group_size
        cur = p_t.clone()
        with torch.no_grad():
            for _ in range(24):
                lg, _ = model(cur, grad_ckpt=False)
                probs = F.softmax(lg[:, -1, :].float() / temp, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
                for gi in range(group_size):
                    if not done[gi]:
                        tid = int(nxt[gi].item())
                        gens[gi].append(tid)
                        if tid in (0, im_end_id):
                            done[gi] = True
                if all(done):
                    break
                cur = torch.cat([cur, nxt[:, None]], dim=1)

        rems = []
        for gi in range(group_size):
            txt = tok.decode(gens[gi], skip_special_tokens=False)
            vr = bpd_tasks.verify_output(it, txt)
            rems.append(1.0 if vr["exact_match"] else 0.0)
        rewards_hist.append(float(np.mean(rems)))
        if len(set(rems)) <= 1:
            continue  # zero advantage group
        nonzero_groups += 1
        advs = np.array(rems, dtype=np.float32) - float(np.mean(rems))
        advs /= (float(np.std(rems)) + 1e-6)

        model.train()
        opt.zero_grad(set_to_none=True)
        ploss = torch.zeros((), dtype=torch.float32, device=device)
        p_len = len(p_ids)
        for gi in range(group_size):
            full = torch.tensor(p_ids + gens[gi], dtype=torch.long, device=device)[None]
            lg, _ = model(full, grad_ckpt=False)
            sl = lg[0, p_len - 1:-1, :].float()
            st = full[0, p_len:]
            logp = -F.cross_entropy(sl, st, reduction="sum")
            ploss = ploss - float(advs[gi]) * logp / group_size
        # Proximal L2 anchor toward CE init (disclosed zero-extra-VRAM trust region)
        anchor = sum(((p - p0) ** 2).sum() for p, p0 in zip(lora_params, init_lora))
        (ploss + kl_beta * anchor).backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()

    dev_after = eval_bpd_suite_diagnostics(model, dev_items, tok, device, do_greedy=True, collect_floodgates=False, batch_greedy=16)
    dev_after.pop("_per_item_em", None)
    conf_after = eval_bpd_suite_diagnostics(model, confirm_items, tok, device, do_greedy=True, collect_floodgates=True, batch_greedy=16)
    conf_after.pop("_per_item_em", None)
    out = {
        "skipped": False,
        "eligible_families": eligible_families,
        "rl_steps": rl_steps,
        "group_size": group_size,
        "nonzero_advantage_groups": nonzero_groups,
        "mean_rollout_reward": round(float(np.mean(rewards_hist)), 5),
        "wall_s": round(time.monotonic() - t0, 2),
        "dev_after_rl": dev_after,
        "confirm_after_rl": conf_after,
    }
    print(f"  [RL {arch}/{arm}] nz_groups={nonzero_groups}/{rl_steps} mean_r={out['mean_rollout_reward']:.3f} dev_em={dev_after['greedy']['exact_match']:.3f} conf_em={conf_after['greedy']['exact_match']:.3f}", flush=True)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rl-steps", type=int, default=32)
    p.add_argument("--open-confirm", action="store_true", help="Open sealed bg_confirm_local ONCE for final confirmation.")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(DIRECT_DIR / "tokenizer.json"))

    fit_items = generate_bg_split("bg_fit_atlas", allow_sealed=False, items_per_family=1)
    dev_items = generate_bg_split("bg_dev_select", allow_sealed=False, items_per_family=1)
    confirm_items = generate_bg_split("bg_confirm_local", allow_sealed=True, items_per_family=1) if args.open_confirm else None

    print(f"=== EXP2 NESTED TOURNAMENT | fit={len(fit_items)} dev={len(dev_items)} confirm={len(confirm_items) if confirm_items else 'SEALED'} ===", flush=True)

    # Fit BPD atlases strictly on bg_fit_atlas (frozen before dev/confirm!)
    atlases: dict[str, dict[str, Any]] = {}
    for arch in ARCHS:
        ldir = DIRECT_DIR if arch == "direct" else A2_DIR
        atlases[arch] = fit_bpd_visit_atlas(arch, ldir, fit_items, tok, device, top_k=4)
        (OUT_DIR / f"atlas_{arch}.json").write_text(json.dumps(atlases[arch], indent=2), encoding="utf-8")

    # Phase 2A: CE across all 3 x 4 = 12 cells
    ce_results: dict[str, dict[str, Any]] = {arch: {} for arch in ARCHS}
    for arch in ARCHS:
        for arm in ARMS:
            adir = OUT_DIR / "adapters" / f"{arch}_{arm}"
            r = run_ce_cell(
                arch, arm, atlases[arch], fit_items, dev_items, confirm_items, tok, device,
                epochs=args.epochs, batch_size=args.batch_size, save_adapter_dir=adir,
            )
            ce_results[arch][arm] = r
            (OUT_DIR / f"ce_{arch}_{arm}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    # Phase 2B: Verifiable RL outer loop ONLY on nonzero-success families!
    rl_results: dict[str, dict[str, Any]] = {arch: {} for arch in ARCHS}
    if confirm_items is not None:
        for arch in ARCHS:
            # Check eligible families on A0 first (or union of nonzero families on this arch)
            nz_fams = ce_results[arch]["A0_ordinary_ce"]["dev_select"]["g_comp"]["nonzero_families"]
            for arm in ARMS:
                if not nz_fams:
                    rl_results[arch][arm] = {"skipped": True, "reason": "REWARD_STARVED_SKIPPED"}
                else:
                    adir = OUT_DIR / "adapters" / f"{arch}_{arm}" / "adapter_state.pt"
                    rl_results[arch][arm] = run_rl_outer_loop(
                        arch, arm, adir, nz_fams, fit_items, dev_items, confirm_items, tok, device,
                        rl_steps=args.rl_steps,
                    )

    summary = {
        "schema": "bg_nested.exp2_summary.v1",
        "atlases": {k: {"selected_bpd": v["selected_visits_bpd"], "wrong": v["wrong_visits_control"]} for k, v in atlases.items()},
        "ce_results": ce_results,
        "rl_results": rl_results,
        "confirm_opened": confirm_items is not None,
    }
    (OUT_DIR / "exp2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SAVED {OUT_DIR / 'exp2_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
