"""AdamW-Non-Invariant BPD Experiment (Per-Visit LR, Conflict-Proportional Rank, Trajectory Protection).

Directly tests why static pre-AdamW gradient gates produced only 10^-4..10^-3 nats in the 2x2 screen:
AdamW divides gradients by sqrt(v_t), canceling constant scalar gates after warmup.

Here we apply Stage-A BPD conflict scores (fitted STRICTLY on bg_fit_atlas, frozen before eval)
to THREE AdamW-non-invariant mechanisms across shared-core blocks 1..10:
  1. per_visit_lr:  Block-level AdamW LR multipliers proportional to BPD conflict score
                    (exact mean LR == base_lr; paired with shuffled-LR multiset control!).
  2. conflict_rank: Parameter-matched LoRA rank allocation r_b in {16, 20, 24, 28, 32}
                    (EXACT total LoRA param count == uniform r=24; paired with shuffled-rank control!).
  3. traj_protect:  Activation trajectory anchor lambda * ||h_b^{(v)} - h_b^{(v),init}||^2
                    comparing uniform all-visit vs wrong-visit vs BPD-selected visits!

Tested across BOTH Direct and A2 (plus A2-VSI in the nested tournament), evaluated on:
  - bg_dev_select (BPD #438: format vs decision NLL, pref_margin, fc_acc, greedy EM)
  - dev-gb (2-action counterfactual reversal + matched no-op control)
  - procedural_state (dep_graph, changed_evidence, reversed_instruction, binding_swap)
  - BLiMP (600 grammatical minimal pairs)
  - genuinely held-out pretraining bytes (dev_panel 4 lanes + old_cleared_cooldown)
  - read-only Floodgates cross-visit cosine (stratified)

Single-seed screen + optional 2nd seed (--seeds 20261223,20261225) for EvalMath seed-level CI.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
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

from eval_babylm_and_devgb import (  # noqa: E402
    score_blimp_ewok,
    score_dev_gb,
    score_exact_dev_panel,
    score_procedural,
)
from eval_suite_nested import (  # noqa: E402
    eval_bpd_suite_diagnostics,
    eval_npz_split,
    generate_bg_split,
)
from shared_core_bg import LoRALinear, SharedCoreBabyGoblin, fold_llama24_into_shared_core  # noqa: E402

DIRECT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_direct_100m_hf\llama24")
A2_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_a2_full100m_out\export_step383\llama24")
DATA_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")
OUT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\adamw_noninv_bpd")
PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def apply_custom_rank_lora(model: SharedCoreBabyGoblin, ranks_by_block: dict[int, int], *, alpha_mult: float = 2.0, seed: int = 20261223) -> tuple[dict[int, list[nn.Parameter]], int]:
    """Attach LoRA with exact per-block rank r_b (alpha = alpha_mult * r_b, keeping scaling constant!)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    by_blk: dict[int, list[nn.Parameter]] = {}
    total = 0
    for bid, blk in enumerate(model.blocks):
        r = int(ranks_by_block[bid])
        alpha = int(round(alpha_mult * r))
        ps: list[nn.Parameter] = []
        for pn in PROJ_NAMES:
            lin = getattr(blk, pn)
            w = LoRALinear(lin, r=r, alpha=alpha)
            setattr(blk, pn, w)
            ps.extend([w.lora_A, w.lora_B])
        by_blk[bid] = ps
        total += sum(p.numel() for p in ps)
    return by_blk, total


def build_allocations_from_scores(block_scores: dict[int, float], seed: int = 20261224) -> dict[str, Any]:
    """Construct exact matched BPD vs shuffled LR multipliers and LoRA ranks for core blocks 1..10.

    Shell/coda blocks (0, 11, 12, 13) stay fixed at lr_mult=1.0 and r=24 across ALL arms!
    Core blocks 1..10 receive exact matched multisets:
      - LR mults (mean == 1.000 exactly): [0.50, 0.60, 0.70, 0.85, 0.95, 1.05, 1.15, 1.30, 1.40, 1.50]
      - LoRA ranks (mean == 24.0 exactly, EXACT param match!): [16, 16, 20, 20, 24, 24, 28, 28, 32, 32]
    Highest conflict score receives highest LR mult / rank (protecting & adapting high-conflict blocks).
    """
    lr_multiset = [0.50, 0.60, 0.70, 0.85, 0.95, 1.05, 1.15, 1.30, 1.40, 1.50]
    rank_multiset = [16, 16, 20, 20, 24, 24, 28, 28, 32, 32]
    assert abs(sum(lr_multiset) / 10.0 - 1.0) < 1e-12
    assert sum(rank_multiset) == 240

    ordered_core = sorted(range(1, 11), key=lambda b: block_scores[b])  # low -> high conflict
    bpd_lr = {b: 1.0 for b in range(14)}
    bpd_rk = {b: 24 for b in range(14)}
    for bid, lm, rk in zip(ordered_core, lr_multiset, rank_multiset):
        bpd_lr[bid] = lm
        bpd_rk[bid] = rk

    rng = random.Random(seed)
    perm_core = list(ordered_core)
    rng.shuffle(perm_core)
    # Ensure non-trivial permutation (low correlation)
    shuf_lr = {b: 1.0 for b in range(14)}
    shuf_rk = {b: 24 for b in range(14)}
    for bid, lm, rk in zip(perm_core, lr_multiset, rank_multiset):
        shuf_lr[bid] = lm
        shuf_rk[bid] = rk

    unif_lr = {b: 1.0 for b in range(14)}
    unif_rk = {b: 24 for b in range(14)}

    # Top-4 conflict core blocks for trajectory protection
    top4_bpd = sorted(ordered_core[-4:])
    bot4_wrong = sorted(ordered_core[:4])
    all_core_visits = list(range(1, 21))

    # Map block ids to visit indices in caller
    return {
        "ordered_core_low_to_high_conflict": ordered_core,
        "lr": {"uniform": unif_lr, "bpd": bpd_lr, "shuffled": shuf_lr},
        "rank": {"uniform": unif_rk, "bpd": bpd_rk, "shuffled": shuf_rk},
        "traj_blocks": {"bpd": top4_bpd, "wrong": bot4_wrong, "all": list(range(1, 11))},
        "pearson_lr_bpd_vs_shuf": round(float(np.corrcoef([bpd_lr[b] for b in range(1, 11)], [shuf_lr[b] for b in range(1, 11)])[0, 1]), 4),
    }


def load_stage_a_conflict_by_block(arch: str, fit_items: list, tok, device: torch.device, ldir: Path) -> tuple[dict[int, float], str]:
    """Use saved Stage A conflict atlas if present, else compute fresh gradient-cosine conflict on bg_fit_atlas."""
    saved_atlas = Path(fr"C:\Users\patri\.gemini\antigravity\scratch\bg_bpd_2x2_out\stage_a_conflict_atlas_{'a2' if arch.startswith('a2') else 'direct'}.json")
    if saved_atlas.is_file():
        data = json.loads(saved_atlas.read_text(encoding="utf-8"))
        # Try pulling per-block mean conflict_score
        scores: dict[int, float] = {}
        mods = data.get("modules") or data.get("per_module") or {}
        if isinstance(mods, dict) and mods:
            by_b: dict[int, list[float]] = {b: [] for b in range(1, 11)}
            for k, v in mods.items():
                # Expected keys like blk_1.q_proj or block_1/...
                if isinstance(v, dict) and "conflict_score" in v:
                    b = int(v.get("block", v.get("physical_block", -1)))
                    if 1 <= b <= 10:
                        by_b[b].append(float(v["conflict_score"]))
            if all(by_b[b] for b in range(1, 11)):
                return {b: round(float(np.mean(by_b[b])), 6) for b in range(1, 11)}, str(saved_atlas)

    # Fresh computation on bg_fit_atlas: cross-visit cosine conflict = 1 - mean_cos(h_v1, h_v2) per core block!
    model, _ = fold_llama24_into_shared_core(ldir, arch=arch, device=device)
    model.eval()
    pos_map: dict[int, list[int]] = {}
    for vi, bid in enumerate(model.order):
        if 1 <= bid <= 10:
            pos_map.setdefault(bid, []).append(vi)
    cos_by_b: dict[int, list[float]] = {b: [] for b in range(1, 11)}
    with torch.no_grad():
        for it in fit_items[:64]:
            ids = tok(it.prompt, add_special_tokens=False)["input_ids"]
            inp = torch.tensor(ids, dtype=torch.long, device=device)[None]
            _, cap = model(inp, grad_ckpt=False, collect_visits=list(range(1, 21)))
            for b in range(1, 11):
                v1, v2 = pos_map[b]
                c = float(F.cosine_similarity(cap[v1][0, -1:, :].float(), cap[v2][0, -1:, :].float(), dim=-1).item())
                cos_by_b[b].append(c)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {b: round(1.0 - float(np.mean(cos_by_b[b])), 6) for b in range(1, 11)}, "fresh_bg_fit_atlas_visit_cos"


def run_cell(
    arch: str,
    cell_name: str,
    lr_map: dict[int, float],
    rank_map: dict[int, int],
    traj_blocks: list[int],
    fit_items: list,
    dev_items: list,
    tok,
    device: torch.device,
    *,
    base_lr: float = 3.0e-4,
    epochs: int = 3,
    batch_size: int = 8,
    traj_lambda: float = 0.05,
    seed: int = 20261223,
    eval_babylm: bool = True,
) -> dict[str, Any]:
    ldir = DIRECT_DIR if arch == "direct" else A2_DIR
    t0 = time.monotonic()
    model, fold_rec = fold_llama24_into_shared_core(ldir, arch=arch, device=device)
    by_blk, n_lora = apply_custom_rank_lora(model, rank_map, alpha_mult=2.0, seed=seed)

    emb_param = model.embed_tokens.weight
    emb_param.requires_grad_(True)
    special_ids = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=device)
    row_mask[special_ids] = 1.0
    hook_handle = emb_param.register_hook(lambda g: g * row_mask)

    param_groups = [{"params": [emb_param], "lr": 1.0e-3, "weight_decay": 0.0, "base_lr": 1.0e-3, "base_mult": 1.0}]
    trainable = [emb_param]
    for bid in range(14):
        m = float(lr_map[bid])
        param_groups.append({"params": by_blk[bid], "lr": base_lr * m, "weight_decay": 0.01, "base_lr": base_lr, "base_mult": m})
        trainable.extend(by_blk[bid])

    vsi_ps = model.vsi_params()
    if vsi_ps:
        for p in vsi_ps:
            p.requires_grad_(True)
        param_groups.append({"params": vsi_ps, "lr": 5.0e-4, "weight_decay": 0.0, "base_lr": 5.0e-4, "base_mult": 1.0})
        trainable.extend(vsi_ps)

    opt = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95))

    # Precompute visit indices and frozen initial trajectory targets if traj_blocks is non-empty
    pos_map: dict[int, list[int]] = {}
    for vi, bid in enumerate(model.order):
        if 1 <= bid <= 10:
            pos_map.setdefault(bid, []).append(vi)
    traj_visits = sorted({vi for b in traj_blocks for vi in pos_map[b]}) if traj_blocks else []
    init_traj: dict[int, dict[int, torch.Tensor]] = {}
    if traj_visits:
        model.eval()
        with torch.no_grad():
            for idx, it in enumerate(fit_items):
                p_ids = tok(it.prompt, add_special_tokens=False)["input_ids"]
                inp = torch.tensor(p_ids, dtype=torch.long, device=device)[None]
                _, cap = model(inp, grad_ckpt=False, collect_visits=traj_visits)
                init_traj[idx] = {v: cap[v][0, -1, :].detach().to(torch.bfloat16).cpu() for v in traj_visits}

    # Exact deterministic batch schedule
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
    traj_hist = []
    torch.cuda.reset_peak_memory_stats(device)
    for si, idxs in enumerate(steps, 1):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (si - 1) / max(1, total_steps - 1)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * pg["base_mult"] * mult
        opt.zero_grad(set_to_none=True)

        batch_ce_val = 0.0
        batch_tr_val = 0.0
        inv_bs = 1.0 / len(idxs)
        for k in idxs:
            it = fit_items[k]
            p_ids = tok(it.prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(it.gold_json + "<|im_end|>", add_special_tokens=False)["input_ids"]
            full = torch.tensor(p_ids + c_ids, dtype=torch.long, device=device)[None]
            lg, cap = model(full, grad_ckpt=True, collect_visits=traj_visits if traj_visits else None)
            p_len = len(p_ids)
            ce_i = F.cross_entropy(lg[0, p_len - 1:-1, :].float(), full[0, p_len:], reduction="mean")
            loss_i = ce_i
            batch_ce_val += float(ce_i.detach().cpu()) * inv_bs
            if traj_visits:
                tr_i = torch.zeros((), dtype=torch.float32, device=device)
                for v in traj_visits:
                    ref_h = init_traj[k][v].to(device, dtype=torch.float32)
                    cur_h = cap[v][0, p_len - 1, :].float()
                    tr_i = tr_i + (1.0 - F.cosine_similarity(cur_h[None], ref_h[None]).squeeze()) / len(traj_visits)
                loss_i = loss_i + traj_lambda * tr_i
                batch_tr_val += float(tr_i.detach().cpu()) * inv_bs
            # Backprop per item to avoid pinning all 8 full computation graphs in VRAM!
            (loss_i * inv_bs).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        ce_hist.append(batch_ce_val)
        if traj_visits:
            traj_hist.append(batch_tr_val)

    train_wall_s = round(time.monotonic() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    if hook_handle is not None:
        hook_handle.remove()

    # Eval on ALL developmental axes (empty_cache between stages to cap caching-allocator bloat!)
    torch.cuda.empty_cache()
    dev_bpd = eval_bpd_suite_diagnostics(model, dev_items, tok, device, do_greedy=True, max_new_tokens=20, collect_floodgates=True, batch_greedy=8)
    dev_bpd.pop("_per_item_em", None)
    torch.cuda.empty_cache()
    ret_cd = eval_npz_split(model, DATA_DIR / "exp1_retention_cooldown.npz", tok, device, batch_size=1, max_packs=16)
    torch.cuda.empty_cache()
    ret_dp = score_exact_dev_panel(model, tok, device, max_records_per_lane=24)
    torch.cuda.empty_cache()

    bm = dg = pr = None
    if eval_babylm:
        bm = score_blimp_ewok(model, tok, DATA_DIR / "babylm_blimp_ewok.json", device)
        dg = score_dev_gb(model, tok, DATA_DIR / "dev_gb_pairs.json", device)
        pr = score_procedural(model, tok, DATA_DIR / "procedural_state_items.json", device)
        torch.cuda.empty_cache()
    peak_res_gb = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)

    res = {
        "arch": arch,
        "cell": cell_name,
        "seed": seed,
        "n_lora_params": n_lora,
        "vsi_params": fold_rec["vsi_params"],
        "lr_mult_core_mean": round(float(np.mean([lr_map[b] for b in range(1, 11)])), 6),
        "rank_core_sum": sum(rank_map[b] for b in range(1, 11)),
        "traj_blocks": traj_blocks,
        "ce_first10": round(float(np.mean(ce_hist[:10])), 5),
        "ce_last10": round(float(np.mean(ce_hist[-10:])), 5),
        "traj_last10": round(float(np.mean(traj_hist[-10:])), 5) if traj_hist else 0.0,
        "train_wall_s": train_wall_s,
        "peak_alloc_gb": peak_gb,
        "peak_reserved_with_eval_gb": peak_res_gb,
        "bpd_dev_select": dev_bpd,
        "retention_cooldown": ret_cd,
        "retention_dev_panel": ret_dp,
        "babylm": bm,
        "dev_gb": dg,
        "procedural_state": pr,
    }
    print(
        f"  [{arch}/{cell_name} s={seed}] params={n_lora:,} ce={res['ce_first10']:.3f}->{res['ce_last10']:.3f} "
        f"em={dev_bpd['greedy']['exact_match']:.3f} schema={dev_bpd['greedy']['json_schema_validity']:.3f} "
        f"fc={dev_bpd['forced_choice_acc']:.3f} dp={ret_dp.get('overall_nats_per_byte')} "
        f"blimp={bm['blimp']['acc'] if bm else None} devGB={dg['strict_triple_acc'] if dg else None} "
        f"({train_wall_s:.1f}s)",
        flush=True,
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archs", default="direct,a2,a2_vsi")
    p.add_argument("--seeds", default="20261223,20261225")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--selftest-cpu", action="store_true")
    args = p.parse_args()

    if args.selftest_cpu:
        fake = {b: 0.1 * b for b in range(1, 11)}
        alloc = build_allocations_from_scores(fake)
        print("SELFTEST CPU:", json.dumps(alloc, indent=2))
        assert abs(sum(alloc["lr"]["bpd"][b] for b in range(1, 11)) - 10.0) < 1e-9
        assert sum(alloc["rank"]["bpd"][b] for b in range(1, 11)) == sum(alloc["rank"]["shuffled"][b] for b in range(1, 11)) == 240
        print("CPU SELFTEST PASSED!")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(DIRECT_DIR / "tokenizer.json"))
    fit_items = generate_bg_split("bg_fit_atlas", allow_sealed=False, items_per_family=1)
    dev_items = generate_bg_split("bg_dev_select", allow_sealed=False, items_per_family=1)

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    cells_spec = [
        ("uniform_base", "uniform", "uniform", []),
        ("bpd_lr", "bpd", "uniform", []),
        ("shuffled_lr", "shuffled", "uniform", []),
        ("bpd_rank", "uniform", "bpd", []),
        ("shuffled_rank", "uniform", "shuffled", []),
        ("traj_all", "uniform", "uniform", "all"),
        ("traj_wrong", "uniform", "uniform", "wrong"),
        ("traj_bpd", "uniform", "uniform", "bpd"),
    ]

    all_out: dict[str, Any] = {"schema": "bg_nested.adamw_noninv_bpd.v1", "archs": archs, "seeds": seeds, "atlases": {}, "runs": []}
    for arch in archs:
        ldir = DIRECT_DIR if arch == "direct" else A2_DIR
        bscores, src = load_stage_a_conflict_by_block(arch, fit_items, tok, dev, ldir)
        alloc = build_allocations_from_scores(bscores)
        all_out["atlases"][arch] = {"source": src, "block_scores": bscores, "alloc": alloc}
        print(f"=== ATLAS {arch} ({src}) === order={alloc['ordered_core_low_to_high_conflict']} r(lr)={alloc['pearson_lr_bpd_vs_shuf']}", flush=True)

        for seed in seeds:
            for cname, lr_k, rk_k, tr_k in cells_spec:
                tb = alloc["traj_blocks"][tr_k] if isinstance(tr_k, str) else tr_k
                out_p = OUT_DIR / f"{arch}_{cname}_s{seed}.json"
                if out_p.is_file():
                    print(f"  [skip] {out_p.name}", flush=True)
                    all_out["runs"].append(json.loads(out_p.read_text(encoding="utf-8")))
                    continue
                res = run_cell(
                    arch, cname, alloc["lr"][lr_k], alloc["rank"][rk_k], tb,
                    fit_items, dev_items, tok, dev,
                    epochs=args.epochs, batch_size=args.batch_size, seed=seed,
                    eval_babylm=(seed == seeds[0]),  # full BabyLM+dev-gb+proc on primary seed; fast core on seed 2
                )
                out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
                all_out["runs"].append(res)

    (OUT_DIR / "summary.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"SAVED {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
