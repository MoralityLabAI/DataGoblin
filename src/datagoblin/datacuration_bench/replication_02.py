"""Matched factorial, ablation, shortcut, and confirmation harness for BASIL-BPD-REPLICATION-02.

Subcommands:
- ``repro-dec16``: Reproduce original Dec-16 BF16 baselines & saved LoRAs (0/36 -> 4/36) + cap=512 check.
- ``bench-trainer``: Smoke-test speed/VRAM and numerical parity of batched bs=4 vs bs=1 grad_accum=4.
- ``run-factorial``: Train & save 10 matched arms x 3 paired seeds (180 steps, continuous cosine LR, exact token/RNG parity).
- ``eval-diagnostics``: Run exposed dev/ood/ret + perm_suite_24 + rename_suite_24 + ruleflip_pairs_24 + cap=512 check.
- ``eval-confirm``: Evaluate frozen checkpoints on confirm_ood_180 + confirm_retention_24 with exact McNemar & root-cluster CIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import types
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .basil_npu_and_bpd import (
    _build_lora_classes,
    _capture_anchor_visits,
    _concise_train_parts,
    _eval_basil_gpu,
    _generate_basil_gpu_eb_batched,
    _prepare_duo_example,
    _sha256_file,
)
from .grading import grade_prediction, parse_json_verdict, summarize_rows
from .replication_02_packs import (
    INV_PERM_MAP,
    render_perm_prompt,
    render_rename_prompt,
)
from .tasks import DISPOSITIONS, BenchTask, build_retention_tasks, load_pack, render_prompt

SEEDS_DEFAULT = (2026, 2027, 2028)
TOTAL_STEPS = 180
STEP_FM = 120
GRAD_ACCUM = 4
BASE_LR = 2e-4
COS_FLOOR = 0.10  # continuous 180-step cosine: 2e-4 -> 2e-5
LORA_RANK = 16
LORA_ALPHA = 32.0

DEC16_EXPECTED_SHAS = {
    "basil_1b_lora_std": "e4fbf0bb45b6240563d520d6fe00453048737fffdd7ba82c14752c115bc2b646",
    "basil_1b_lora_bpd_r1": "2471b877b8687242e5a80f42d3979e2353641d695bd81ad6f1860c8c3bf398bb",
    "basil_1b_lora_bpd_r2": "a736f2cfc141cbdaa6eff30fdf34f1d9e1d09d6506257834c751217796e02c7b",
}

EXPECTED_BASE_MODEL_SHA = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"

# Arm definitions: (curriculum, lr_mode, rtp_w, contr_w, dec_w, margin_w, format_only)
ARM_SPECS: dict[str, dict[str, Any]] = {
    "U_unif": {"curr": "unif", "lr_mode": "uniform", "rtp_w": 0.0, "contr_w": 0.0, "dec_w": 1.0, "margin_w": 0.0, "fmt_only": False},
    "U_fm": {"curr": "fm", "lr_mode": "uniform", "rtp_w": 0.0, "contr_w": 0.0, "dec_w": 1.0, "margin_w": 0.0, "fmt_only": False},
    "BPD_unif": {"curr": "unif", "lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35, "fmt_only": False},
    "BPD_fm": {"curr": "fm", "lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35, "fmt_only": False},
    "BPD_shuf_fm": {"curr": "fm", "lr_mode": "shuffled", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35, "fmt_only": False},
    "BPD_noRTP_fm": {"curr": "fm", "lr_mode": "bpd", "rtp_w": 0.0, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35, "fmt_only": False},
    "BPD_noContr_fm": {"curr": "fm", "lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.0, "dec_w": 2.5, "margin_w": 0.35, "fmt_only": False},
    "BPD_noDecW_fm": {"curr": "fm", "lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 1.0, "margin_w": 0.35, "fmt_only": False},
    "BPD_noMargin_fm": {"curr": "fm", "lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.0, "fmt_only": False},
    "FormatOnly_unif": {"curr": "unif", "lr_mode": "uniform", "rtp_w": 0.0, "contr_w": 0.0, "dec_w": 1.0, "margin_w": 0.0, "fmt_only": True},
}


def _load_basil_bf16(basil_upstream: Path, bf16_dir: Path, bf16_revision: str) -> Any:
    import torch

    pkg_dir = basil_upstream / "basil_infer"
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["basil_infer"] = pkg
    if "basil_infer.samplers" not in sys.modules:
        samplers_stub = types.ModuleType("basil_infer.samplers")

        def _top_p_filter(probs: Any, top_p: float) -> Any:
            if top_p >= 1.0:
                return probs
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = (cdf - sorted_p) > float(top_p)
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            out = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_p)
            return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        samplers_stub.top_p_filter = _top_p_filter  # type: ignore[attr-defined]
        sys.modules["basil_infer.samplers"] = samplers_stub
    from basil_infer.model import load_basil_checkpoint, resolve_checkpoint_dir

    ckpt_dir = resolve_checkpoint_dir(str(bf16_dir), revision=bf16_revision)
    return load_basil_checkpoint(ckpt_dir, device="cuda")


def _load_lora_into(wrapped: dict[str, Any], path: Path | None) -> None:
    from safetensors.torch import load_file

    if path is None:
        for lora in wrapped.values():
            lora.enabled = False
        return
    st = load_file(str(path), device="cuda")
    for name, lora in wrapped.items():
        lora.lora_a.data.copy_(st[f"{name}.lora_a"])
        lora.lora_b.data.copy_(st[f"{name}.lora_b"])
        lora.enabled = True


def _save_lora_from(wrapped: dict[str, Any], path: Path) -> str:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    state_cpu = {
        f"{name}.{k}": (lora.lora_a if k == "lora_a" else lora.lora_b).detach().cpu().clone()
        for name, lora in wrapped.items()
        for k in ("lora_a", "lora_b")
    }
    save_file(state_cpu, str(path))
    return _sha256_file(path)


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _hypergeom_sf(k: int, N: int, K: int, n: int) -> float:
    """P(X >= k) for Hypergeometric(N, K, n)."""
    if k <= 0:
        return 1.0
    if k > min(K, n):
        return 0.0
    denom = math.comb(N, n)
    return sum(math.comb(K, i) * math.comb(N - K, n - i) for i in range(k, min(K, n) + 1)) / denom


def _detailed_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base = summarize_rows(rows)
    n = len(rows)
    if n == 0:
        return base
    non_ret = [r for r in rows if r.get("family") != "retention_formal_series"]
    if not non_ret:
        return base
    nr_n = len(non_ret)
    ne_rows = [r for r in non_ret if r.get("gold_reasons")]
    empty_gold_n = nr_n - len(ne_rows)
    ne_exact = sum(1 for r in ne_rows if r["exact_match"])
    ne_f1_pos = sum(1 for r in ne_rows if float(r["reason_f1"]) > 0.0)
    empty_exact = sum(1 for r in non_ret if (not r.get("gold_reasons")) and r["exact_match"])
    pred_adm = sum(1 for r in non_ret if r.get("pred_disposition") == "admitted")
    pred_adm_empty = sum(1 for r in non_ret if r.get("pred_disposition") == "admitted" and not (r.get("pred_reasons") or []))
    conf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pred_dist: Counter[str] = Counter()
    gold_dist: Counter[str] = Counter()
    trunc_cnt = 0
    for r in non_ret:
        gd = str(r.get("gold_disposition"))
        pd = str(r.get("pred_disposition")) if r.get("pred_disposition") is not None else "INVALID"
        gold_dist[gd] += 1
        pred_dist[pd] += 1
        conf[gd][pd] += 1
        if int(r.get("generated_tokens", 0)) >= 192:
            trunc_cnt += 1
    p_adm_empty = _hypergeom_sf(empty_exact, nr_n, empty_gold_n, pred_adm_empty) if pred_adm_empty > 0 else 1.0
    base["non_empty_gold_n"] = len(ne_rows)
    base["non_empty_gold_exact"] = ne_exact
    base["non_empty_gold_reason_f1_gt0"] = ne_f1_pos
    base["empty_gold_n"] = empty_gold_n
    base["empty_gold_exact"] = empty_exact
    base["pred_admitted_count"] = pred_adm
    base["pred_admitted_empty_count"] = pred_adm_empty
    base["admitted_empty_precision"] = round(empty_exact / pred_adm_empty, 4) if pred_adm_empty else None
    base["admitted_empty_base_rate"] = round(empty_gold_n / nr_n, 4)
    base["admitted_empty_hypergeom_p"] = round(p_adm_empty, 6)
    base["gold_disp_dist"] = dict(gold_dist)
    base["pred_disp_dist"] = dict(pred_dist)
    base["confusion"] = {g: dict(d) for g, d in sorted(conf.items())}
    base["hit_192_tok_cap_count"] = trunc_cnt
    return base


def _paired_root_cluster_stats(
    rows_a_by_seed: dict[int, list[dict[str, Any]]],
    rows_b_by_seed: dict[int, list[dict[str, Any]]],
    *,
    n_boot: int = 2000,
    boot_seed: int = 202600,
) -> dict[str, Any]:
    seeds = sorted(set(rows_a_by_seed) & set(rows_b_by_seed))
    per_seed: dict[str, Any] = {}
    root_deltas: dict[str, list[float]] = defaultdict(list)
    tot_w = tot_l = tot_t = 0
    for s in seeds:
        map_a = {str(r["task_id"]): r for r in rows_a_by_seed[s]}
        map_b = {str(r["task_id"]): r for r in rows_b_by_seed[s]}
        common = sorted(set(map_a) & set(map_b))
        w = sum(1 for tid in common if map_a[tid]["exact_match"] and not map_b[tid]["exact_match"])
        l = sum(1 for tid in common if map_b[tid]["exact_match"] and not map_a[tid]["exact_match"])
        t = len(common) - w - l
        tot_w += w
        tot_l += l
        tot_t += t
        for tid in common:
            d = (1.0 if map_a[tid]["exact_match"] else 0.0) - (1.0 if map_b[tid]["exact_match"] else 0.0)
            root_deltas[str(map_a[tid]["root"])].append(d)
        per_seed[str(s)] = {
            "n": len(common),
            "wins": w,
            "losses": l,
            "ties": t,
            "delta": round((w - l) / max(1, len(common)), 4),
            "mcnemar_p": round(_exact_mcnemar_two_sided(w, l), 6),
        }

    roots = sorted(root_deltas)
    mean_per_root = [sum(root_deltas[r]) / len(root_deltas[r]) for r in roots]
    n_roots = len(mean_per_root)
    obs = sum(mean_per_root) / max(1, n_roots)
    rng = random.Random(boot_seed)
    boots = sorted(sum(mean_per_root[rng.randrange(n_roots)] for _ in range(n_roots)) / n_roots for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n_seeds": len(seeds),
        "n_root_clusters": n_roots,
        "mean_delta": round(obs, 4),
        "root_cluster_ci95": [round(lo, 4), round(hi, 4)],
        "pooled_wins": tot_w,
        "pooled_losses": tot_l,
        "pooled_ties": tot_t,
        "pooled_mcnemar_p_exploratory": round(_exact_mcnemar_two_sided(tot_w, tot_l), 6),
        "per_seed": per_seed,
    }


def _make_format_only_tasks(train_tasks: list[BenchTask], seed: int) -> list[BenchTask]:
    """Class-prior-matched derangement of (gold_disposition, gold_reasons) with zero exact label alignment.

    Preserves exact counts (55 rejected / 22 admitted / 19 quarantined) and exact mean reason-list length (0.90)
    so FormatOnly_unif cannot gain an accidental class-prior shift toward 'admitted []'.
    """
    rng = random.Random(seed)
    n = len(train_tasks)
    labels = [(t.gold_disposition, t.gold_reasons) for t in train_tasks]
    idxs = list(range(n))
    for _ in range(500):
        rng.shuffle(idxs)
        ok = True
        for i, j in enumerate(idxs):
            orig_d, orig_r = train_tasks[i].gold_disposition, set(train_tasks[i].gold_reasons)
            new_d, new_r = labels[j][0], set(labels[j][1])
            if (new_d == orig_d and new_r == orig_r) or (orig_r and new_r and (orig_r & new_r)):
                ok = False
                break
        if ok:
            break
    else:
        # Deterministic fallback: break only exact-match / overlapping-reason collisions via greedy swaps
        for i in range(n):
            orig_d, orig_r = train_tasks[i].gold_disposition, set(train_tasks[i].gold_reasons)
            new_d, new_r = labels[idxs[i]][0], set(labels[idxs[i]][1])
            if (new_d == orig_d and new_r == orig_r) or (orig_r and new_r and (orig_r & new_r)):
                for k in range(n):
                    if k == i:
                        continue
                    kd, kr = train_tasks[k].gold_disposition, set(train_tasks[k].gold_reasons)
                    cd, cr = labels[idxs[k]][0], set(labels[idxs[k]][1])
                    if (
                        not (cd == orig_d and cr == orig_r)
                        and not (orig_r and cr and (orig_r & cr))
                        and not (new_d == kd and new_r == kr)
                        and not (kr and new_r and (kr & new_r))
                    ):
                        idxs[i], idxs[k] = idxs[k], idxs[i]
                        break
    return [
        BenchTask(
            task_id=t.task_id,
            root=t.root,
            split=t.split,
            family=t.family,
            payload=t.payload,
            gold_disposition=labels[idxs[i]][0],
            gold_reasons=labels[idxs[i]][1],
        )
        for i, t in enumerate(train_tasks)
    ]


def _build_step_schedule(seed: int, n_pool: int, n_ret: int, start_step: int, end_step: int) -> list[list[tuple[bool, int, float]]]:
    """Deterministic (is_ret, ex_idx, t_val) schedule shared identically across all arms within a curriculum."""
    rng = random.Random(seed)
    sched: list[list[tuple[bool, int, float]]] = []
    for _step in range(start_step, end_step):
        draws: list[tuple[bool, int, float]] = []
        for _ in range(GRAD_ACCUM):
            if rng.random() < 0.15:
                draws.append((True, rng.randrange(n_ret), 1.0 if rng.random() < 0.25 else rng.uniform(0.10, 0.95)))
            else:
                draws.append((False, rng.randrange(n_pool), 1.0 if rng.random() < 0.25 else rng.uniform(0.10, 0.95)))
        sched.append(draws)
    return sched


def _duo_forward_loss_seeded(
    inf: Any,
    ex: dict[str, Any],
    *,
    t_val: float,
    noise_seed: int,
    decision_weight: float = 1.0,
    safety_false_admit_ids: tuple[int, ...] = (),
    safety_margin_weight: float = 0.0,
    is_unsafe_gold: bool = False,
    capture_core_visits: bool = False,
    backward_scale: float | None = None,
    contraction_weight: float = 0.0,
) -> tuple[Any, dict[str, float]]:
    """Mathematically identical to basil_npu_and_bpd._duo_forward_loss but with 100% deterministic per-draw noise & s_0 RNG."""
    import torch
    import torch.nn.functional as F

    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    p_ids = torch.tensor([ex["prompt_ids"]], dtype=torch.long, device=dev)
    r_ids = torch.tensor([ex["resp_ids"]], dtype=torch.long, device=dev)
    p_len = p_ids.shape[1]
    n_blocks = ex["n_resp_blocks"]

    visit_states: list[torch.Tensor] = []
    handle = None
    if capture_core_visits:

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            visit_states.append(h.detach())

        handle = bb.layers["6"].register_forward_hook(_hook)

    try:
        rows = torch.arange(0, p_len, device=dev)
        p_mask = ((rows[:, None] // bs) >= (rows[None, :] // bs))[None, None]
        torch.cuda.manual_seed(noise_seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p_cond = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, p_len, -1)
            p_hidden = bb.tok_embeddings(p_ids)
            _, p_kvs = bb(p_hidden, rows.unsqueeze(0), p_cond, p_mask, collect_kvs=True, n_loops=4)

        visit_states.clear()
        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_len = p_len
        total_loss_val = 0.0
        total_loss_tensor = torch.zeros((), device=dev, dtype=torch.float32) if backward_scale is None else None
        contr_vals: list[float] = []

        for b_idx in range(n_blocks):
            lo = b_idx * bs
            hi = lo + bs
            x0_blk = r_ids[:, lo:hi]
            alpha_t = inf.noise.alpha_t(torch.tensor(t_val, device=dev, dtype=torch.float32))
            sigma = -torch.log(alpha_t.clamp(min=1e-12))

            g = torch.Generator(device=dev).manual_seed(noise_seed + 1009 * (b_idx + 1))
            keep = torch.rand((1, bs), generator=g, device=dev) < alpha_t
            rand_toks = torch.randint(0, inf.vocab_size, (1, bs), generator=g, device=dev)
            xt_blk = torch.where(keep, x0_blk, rand_toks)

            pos = torch.arange(cur_len, cur_len + bs, device=dev).unsqueeze(0)
            c_blk = bb.conditioning(sigma.reshape(1, 1)).expand(1, bs, -1)
            past_tuple = [(k, v) for k, v in cur_kvs]

            blk_visits_start = len(visit_states)
            torch.cuda.manual_seed(noise_seed + 3001 * (b_idx + 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_in = bb.tok_embeddings(xt_blk)
                out_h = bb(h_in, pos, c_blk, attn_mask=None, past_kvs=past_tuple, collect_kvs=False, n_loops=4)
                logits = inf.model.output(out_h).float()

            tok_ce = F.cross_entropy(logits.reshape(-1, inf.vocab_size), x0_blk.reshape(-1), reduction="none")
            weights = torch.ones(bs, device=dev, dtype=torch.float32)
            dec_s = ex["decision_start"]
            if hi > dec_s and decision_weight != 1.0:
                d_lo = max(0, dec_s - lo)
                weights[d_lo:] = decision_weight
            blk_loss = (tok_ce * weights).sum() / weights.sum().clamp_min(1.0)

            blk_visits = visit_states[blk_visits_start:]
            blk_contr = 0.0
            if len(blk_visits) >= 4:
                h2 = blk_visits[-2].float()
                h3 = blk_visits[-1].float()
                blk_contr = float((h3 - h2).norm().item() / (h2.norm().item() + 1e-6))
                contr_vals.append(blk_contr)

            if safety_margin_weight > 0.0 and is_unsafe_gold and safety_false_admit_ids and hi > dec_s:
                d_lo = max(0, dec_s - lo)
                dec_logits = logits[0, d_lo:]
                gold_toks = x0_blk[0, d_lo:]
                gold_scores = dec_logits.gather(1, gold_toks.unsqueeze(1)).squeeze(1)
                bad_ids = torch.tensor(list(safety_false_admit_ids), device=dev, dtype=torch.long)
                bad_scores = dec_logits[:, bad_ids].max(dim=1).values
                margin_pen = F.relu(1.0 + bad_scores - gold_scores).mean()
                blk_loss = blk_loss + safety_margin_weight * margin_pen

            raw_blk_val = float(blk_loss.detach().item())
            total_loss_val += raw_blk_val
            if contraction_weight > 0.0 and blk_contr > 0.0:
                blk_loss = blk_loss * (1.0 + contraction_weight * min(1.0, blk_contr))

            if backward_scale is not None:
                (blk_loss * (backward_scale / float(n_blocks))).backward()
            else:
                assert total_loss_tensor is not None
                total_loss_tensor = total_loss_tensor + blk_loss

            if b_idx + 1 < n_blocks:
                torch.cuda.manual_seed(noise_seed + 7001 * (b_idx + 1))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, bs, -1)
                    _, add_kvs = bb(
                        bb.tok_embeddings(x0_blk),
                        pos,
                        c0,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=True,
                        n_loops=4,
                    )
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs, strict=True):
                        slot[0] = torch.cat([slot[0], nk], dim=2)
                        slot[1] = torch.cat([slot[1], nv], dim=2)
                cur_len += bs

        mean_loss_val = total_loss_val / float(n_blocks)
        mean_contr = sum(contr_vals) / len(contr_vals) if contr_vals else 0.0
        ret_tensor = (total_loss_tensor / float(n_blocks)) if total_loss_tensor is not None else None
        return ret_tensor, {"loss": mean_loss_val, "contraction_res": round(mean_contr, 5)}
    finally:
        if handle is not None:
            handle.remove()


def _duo_step_batched(
    inf: Any,
    batch_items: list[tuple[BenchTask, dict[str, Any], bool, float, int]],
    *,
    decision_weight: float,
    safety_false_admit_ids: tuple[int, ...],
    safety_margin_weight: float,
    capture_core_visits: bool,
    contraction_weight: float,
    backward_scale: float,
) -> dict[str, Any]:
    """Batched B=4 microbatch with exact left-pad key mask & per-example RoPE positions."""
    import torch
    import torch.nn.functional as F

    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    pad_id = inf.tokenizer.pad_id
    B = len(batch_items)

    # 1. Left-pad prompts to multiple of block_size; mask out left-pad keys + shift RoPE per row.
    p_lens = [len(ex["prompt_ids"]) for _, ex, _, _, _ in batch_items]
    max_p = ((max(p_lens) + bs - 1) // bs) * bs
    pad_lens = [max_p - l for l in p_lens]
    p_ids = torch.tensor(
        [[pad_id] * pad_lens[i] + ex["prompt_ids"] for i, (_, ex, _, _, _) in enumerate(batch_items)],
        dtype=torch.long,
        device=dev,
    )
    rows = torch.arange(0, max_p, device=dev)
    bc_mask = (rows[:, None] // bs) >= (rows[None, :] // bs)  # (max_p, max_p)
    key_valid_p = torch.tensor(
        [[j >= pad_lens[i] for j in range(max_p)] for i in range(B)], dtype=torch.bool, device=dev
    )  # (B, max_p)
    p_mask = bc_mask[None, None] & key_valid_p[:, None, None, :]
    # Make pad query rows attend to themselves to avoid NaN softmax rows.
    self_eye = torch.eye(max_p, dtype=torch.bool, device=dev)[None, None]
    p_mask = p_mask | (~key_valid_p[:, None, :, None] & self_eye)
    p_pos = torch.tensor(
        [[max(0, j - pad_lens[i]) for j in range(max_p)] for i in range(B)], dtype=torch.long, device=dev
    )

    step_noise_seed = batch_items[0][4]
    torch.cuda.manual_seed(step_noise_seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        p_cond = bb.conditioning(torch.zeros((B, 1), device=dev, dtype=torch.bfloat16)).expand(B, max_p, -1)
        _, p_kvs = bb(bb.tok_embeddings(p_ids), p_pos, p_cond, p_mask, collect_kvs=True, n_loops=4)

    visit_states: list[torch.Tensor] = []
    handle = None
    if capture_core_visits:

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            visit_states.append(h.detach())

        handle = bb.layers["6"].register_forward_hook(_hook)

    try:
        max_n_blocks = max(ex["n_resp_blocks"] for _, ex, _, _, _ in batch_items)
        cur_kvs = [[k, v] for k, v in p_kvs]
        key_valid_cur = key_valid_p
        tot_loss_val = 0.0
        contr_vals: list[float] = []
        n_blocks_list = [ex["n_resp_blocks"] for _, ex, _, _, _ in batch_items]

        for b_idx in range(max_n_blocks):
            active = [i for i in range(B) if n_blocks_list[i] > b_idx]
            Ba = len(active)
            lo = b_idx * bs
            hi = lo + bs
            x0_list = []
            xt_list = []
            sig_list = []
            pos_list = []
            for i in active:
                _, ex, _, t_val, n_seed = batch_items[i]
                x0_row = torch.tensor(ex["resp_ids"][lo:hi], dtype=torch.long, device=dev)
                alpha_t = inf.noise.alpha_t(torch.tensor(t_val, device=dev, dtype=torch.float32))
                sigma = -torch.log(alpha_t.clamp(min=1e-12))
                g = torch.Generator(device=dev).manual_seed(n_seed + 1009 * (b_idx + 1))
                keep = torch.rand((bs,), generator=g, device=dev) < alpha_t
                rand_toks = torch.randint(0, inf.vocab_size, (bs,), generator=g, device=dev)
                xt_row = torch.where(keep, x0_row, rand_toks)
                x0_list.append(x0_row)
                xt_list.append(xt_row)
                sig_list.append(sigma)
                base_pos = p_lens[i] + lo
                pos_list.append(torch.arange(base_pos, base_pos + bs, device=dev))

            x0_blk = torch.stack(x0_list, dim=0)
            xt_blk = torch.stack(xt_list, dim=0)
            sig_vec = torch.stack(sig_list, dim=0).unsqueeze(1)
            pos_blk = torch.stack(pos_list, dim=0)
            act_idx = torch.tensor(active, dtype=torch.long, device=dev) if Ba != B else None
            past_tuple = (
                [(k, v) for k, v in cur_kvs]
                if act_idx is None
                else [(k.index_select(0, act_idx), v.index_select(0, act_idx)) for k, v in cur_kvs]
            )
            kv_valid_a = key_valid_cur if act_idx is None else key_valid_cur.index_select(0, act_idx)
            # Response block queries attend to all valid past tokens + all tokens in current block
            cur_valid = torch.ones((Ba, bs), dtype=torch.bool, device=dev)
            r_mask = torch.cat([kv_valid_a, cur_valid], dim=1)[:, None, None, :]  # (Ba, 1, 1, K_tot)

            blk_visits_start = len(visit_states)
            torch.cuda.manual_seed(step_noise_seed + 3001 * (b_idx + 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c_blk = bb.conditioning(sig_vec).expand(Ba, bs, -1)
                out_h = bb(
                    bb.tok_embeddings(xt_blk),
                    pos_blk,
                    c_blk,
                    attn_mask=r_mask,
                    past_kvs=past_tuple,
                    collect_kvs=False,
                    n_loops=4,
                )
                logits = inf.model.output(out_h).float()

            blk_visits = visit_states[blk_visits_start:]
            blk_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
            for row_j, i in enumerate(active):
                task, ex, is_ret, _, _ = batch_items[i]
                nb_i = float(n_blocks_list[i])
                tok_ce = F.cross_entropy(logits[row_j], x0_blk[row_j], reduction="none")
                weights = torch.ones(bs, device=dev, dtype=torch.float32)
                dec_s = ex["decision_start"]
                dw = decision_weight if not is_ret else 1.0
                if hi > dec_s and dw != 1.0:
                    weights[max(0, dec_s - lo) :] = dw
                row_loss = (tok_ce * weights).sum() / weights.sum().clamp_min(1.0)

                row_contr = 0.0
                if len(blk_visits) >= 4:
                    h2 = blk_visits[-2][row_j].float()
                    h3 = blk_visits[-1][row_j].float()
                    row_contr = float((h3 - h2).norm().item() / (h2.norm().item() + 1e-6))
                    if not is_ret:
                        contr_vals.append(row_contr)

                mw = safety_margin_weight if not is_ret else 0.0
                if mw > 0.0 and (task.gold_disposition != "admitted") and safety_false_admit_ids and hi > dec_s:
                    d_lo = max(0, dec_s - lo)
                    dec_logits = logits[row_j, d_lo:]
                    gold_toks = x0_blk[row_j, d_lo:]
                    gold_scores = dec_logits.gather(1, gold_toks.unsqueeze(1)).squeeze(1)
                    bad_ids = torch.tensor(list(safety_false_admit_ids), device=dev, dtype=torch.long)
                    bad_scores = dec_logits[:, bad_ids].max(dim=1).values
                    margin_pen = F.relu(1.0 + bad_scores - gold_scores).mean()
                    row_loss = row_loss + mw * margin_pen

                tot_loss_val += float(row_loss.detach().item()) / (nb_i * float(B))
                cw = contraction_weight if not is_ret else 0.0
                if cw > 0.0 and row_contr > 0.0:
                    row_loss = row_loss * (1.0 + cw * min(1.0, row_contr))
                blk_loss_acc = blk_loss_acc + row_loss * (backward_scale / nb_i)

            blk_loss_acc.backward()

            if b_idx + 1 < max_n_blocks:
                next_active = [i for i in range(B) if n_blocks_list[i] > b_idx + 1]
                if not next_active:
                    break
                # Only advance KV cache for rows that still have another block!
                sub_pos_in_act = [active.index(i) for i in next_active]
                sub_idx = torch.tensor(sub_pos_in_act, dtype=torch.long, device=dev)
                x0_adv = x0_blk.index_select(0, sub_idx)
                pos_adv = pos_blk.index_select(0, sub_idx)
                past_adv = [(k.index_select(0, sub_idx), v.index_select(0, sub_idx)) for k, v in past_tuple]
                r_mask_adv = r_mask.index_select(0, sub_idx)
                torch.cuda.manual_seed(step_noise_seed + 7001 * (b_idx + 1))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((len(next_active), 1), device=dev, dtype=torch.bfloat16)).expand(
                        len(next_active), bs, -1
                    )
                    _, add_kvs = bb(
                        bb.tok_embeddings(x0_adv),
                        pos_adv,
                        c0,
                        attn_mask=r_mask_adv,
                        past_kvs=past_adv,
                        collect_kvs=True,
                        n_loops=4,
                    )
                # Rebuild cur_kvs only for next_active rows, re-indexing active/B mapping!
                next_orig_idx = torch.tensor(next_active, dtype=torch.long, device=dev)
                new_cur_kvs = []
                for slot, (nk, nv) in zip(cur_kvs, add_kvs, strict=True):
                    k_keep = slot[0].index_select(0, next_orig_idx)
                    v_keep = slot[1].index_select(0, next_orig_idx)
                    new_cur_kvs.append([torch.cat([k_keep, nk], dim=2), torch.cat([v_keep, nv], dim=2)])
                # Remap batch_items bookkeeping cleanly by updating active rows mask via map
                # Simpler: shrink cur_kvs & track row positions in slot_map
                cur_kvs = new_cur_kvs
                kv_keep = key_valid_cur.index_select(0, next_orig_idx)
                key_valid_cur = torch.cat([kv_keep, torch.ones((len(next_active), bs), dtype=torch.bool, device=dev)], dim=1)
                # Compact batch_items/p_lens/n_blocks_list? Use local slot dict! Wait: easiest is only enter if len(next_active)==len(active), else loop remaining rows directly!
                if len(next_active) != B:
                    # Handle remaining b_idx+1..max_n_blocks-1 using remapped index inside next_active
                    # Update variables cleanly and break out of outer loop!
                    rem_items = [batch_items[i] for i in next_active]
                    rem_p_lens = [p_lens[i] for i in next_active]
                    rem_nb = [n_blocks_list[i] for i in next_active]
                    for rb_idx in range(b_idx + 1, max_n_blocks):
                        r_active = [k for k in range(len(rem_items)) if rem_nb[k] > rb_idx]
                        if not r_active:
                            break
                        rlo, rhi = rb_idx * bs, (rb_idx + 1) * bs
                        rx0, rxt, rsig, rpos = [], [], [], []
                        for k in r_active:
                            _, rex, _, rt_val, rn_seed = rem_items[k]
                            x0r = torch.tensor(rex["resp_ids"][rlo:rhi], dtype=torch.long, device=dev)
                            at = inf.noise.alpha_t(torch.tensor(rt_val, device=dev, dtype=torch.float32))
                            sg = -torch.log(at.clamp(min=1e-12))
                            gg = torch.Generator(device=dev).manual_seed(rn_seed + 1009 * (rb_idx + 1))
                            kp = torch.rand((bs,), generator=gg, device=dev) < at
                            rtk = torch.randint(0, inf.vocab_size, (bs,), generator=gg, device=dev)
                            rx0.append(x0r)
                            rxt.append(torch.where(kp, x0r, rtk))
                            rsig.append(sg)
                            bp = rem_p_lens[k] + rlo
                            rpos.append(torch.arange(bp, bp + bs, device=dev))
                        rx0_t = torch.stack(rx0, dim=0)
                        rxt_t = torch.stack(rxt, dim=0)
                        rsig_t = torch.stack(rsig, dim=0).unsqueeze(1)
                        rpos_t = torch.stack(rpos, dim=0)
                        r_idx_t = torch.tensor(r_active, dtype=torch.long, device=dev)
                        r_past = [(kk.index_select(0, r_idx_t), vv.index_select(0, r_idx_t)) for kk, vv in cur_kvs]
                        r_kvv = key_valid_cur.index_select(0, r_idx_t)
                        rm = torch.cat([r_kvv, torch.ones((len(r_active), bs), dtype=torch.bool, device=dev)], dim=1)[:, None, None, :]
                        bv0 = len(visit_states)
                        torch.cuda.manual_seed(step_noise_seed + 3001 * (rb_idx + 1))
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            rc = bb.conditioning(rsig_t).expand(len(r_active), bs, -1)
                            roh = bb(bb.tok_embeddings(rxt_t), rpos_t, rc, attn_mask=rm, past_kvs=r_past, collect_kvs=False, n_loops=4)
                            rlog = inf.model.output(roh).float()
                        rbv = visit_states[bv0:]
                        rl_acc = torch.zeros((), device=dev, dtype=torch.float32)
                        for rj, k in enumerate(r_active):
                            rtask, rex, ris_ret, _, _ = rem_items[k]
                            rnb = float(rem_nb[k])
                            tce = F.cross_entropy(rlog[rj], rx0_t[rj], reduction="none")
                            rw = torch.ones(bs, device=dev, dtype=torch.float32)
                            ds = rex["decision_start"]
                            dw = decision_weight if not ris_ret else 1.0
                            if rhi > ds and dw != 1.0:
                                rw[max(0, ds - rlo) :] = dw
                            rl = (tce * rw).sum() / rw.sum().clamp_min(1.0)
                            rcr = 0.0
                            if len(rbv) >= 4:
                                h2 = rbv[-2][rj].float()
                                h3 = rbv[-1][rj].float()
                                rcr = float((h3 - h2).norm().item() / (h2.norm().item() + 1e-6))
                                if not ris_ret:
                                    contr_vals.append(rcr)
                            mw = safety_margin_weight if not ris_ret else 0.0
                            if mw > 0.0 and (rtask.gold_disposition != "admitted") and safety_false_admit_ids and rhi > ds:
                                dlo = max(0, ds - rlo)
                                dl = rlog[rj, dlo:]
                                gt = rx0_t[rj, dlo:]
                                gs = dl.gather(1, gt.unsqueeze(1)).squeeze(1)
                                bi = torch.tensor(list(safety_false_admit_ids), device=dev, dtype=torch.long)
                                bs_sc = dl[:, bi].max(dim=1).values
                                rl = rl + mw * F.relu(1.0 + bs_sc - gs).mean()
                            tot_loss_val += float(rl.detach().item()) / (rnb * float(B))
                            cw = contraction_weight if not ris_ret else 0.0
                            if cw > 0.0 and rcr > 0.0:
                                rl = rl * (1.0 + cw * min(1.0, rcr))
                            rl_acc = rl_acc + rl * (backward_scale / rnb)
                        rl_acc.backward()
                        # Since max_n_blocks <= 3 for pack_v1, no further KV advance needed when rb_idx == max_n_blocks - 1
                        if rb_idx + 1 < max_n_blocks:
                            raise RuntimeError("Unexpected n_resp_blocks > 3 in batched trainer")
                    break

        return {"loss": tot_loss_val, "contr_vals": contr_vals}
    finally:
        if handle is not None:
            handle.remove()


def _compute_bpd_lr_multipliers(
    inf: Any,
    wrapped: dict[str, Any],
    cal_slice: list[tuple[BenchTask, dict[str, Any]]],
    ret_anchor_examples: list[tuple[BenchTask, dict[str, Any]]],
    admitted_tok_ids: tuple[int, ...],
) -> dict[str, float]:
    inf.model.train()
    dec_norms: dict[str, float] = {k: 0.0 for k in wrapped}
    ret_norms: dict[str, float] = {k: 0.0 for k in wrapped}

    inf.model.zero_grad(set_to_none=True)
    for i, (task, ex) in enumerate(cal_slice[:8]):
        _duo_forward_loss_seeded(
            inf,
            ex,
            t_val=0.55,
            noise_seed=7700 + i,
            decision_weight=2.5,
            safety_false_admit_ids=admitted_tok_ids,
            safety_margin_weight=0.5,
            is_unsafe_gold=(task.gold_disposition != "admitted"),
            backward_scale=1.0 / 8.0,
        )
    for name, lora in wrapped.items():
        g = 0.0
        if lora.lora_a.grad is not None:
            g += float(lora.lora_a.grad.detach().float().norm().item())
        if lora.lora_b.grad is not None:
            g += float(lora.lora_b.grad.detach().float().norm().item())
        dec_norms[name] = g

    inf.model.zero_grad(set_to_none=True)
    for i, (_, ex) in enumerate(ret_anchor_examples[:6]):
        _duo_forward_loss_seeded(
            inf,
            ex,
            t_val=0.55,
            noise_seed=8800 + i,
            decision_weight=1.0,
            backward_scale=1.0 / 6.0,
        )
    for name, lora in wrapped.items():
        g = 0.0
        if lora.lora_a.grad is not None:
            g += float(lora.lora_a.grad.detach().float().norm().item())
        if lora.lora_b.grad is not None:
            g += float(lora.lora_b.grad.detach().float().norm().item())
        ret_norms[name] = g
    inf.model.zero_grad(set_to_none=True)

    raw_scores = {k: dec_norms[k] / (ret_norms[k] + 1e-5) for k in wrapped}
    vals = sorted(raw_scores.values())
    med = vals[len(vals) // 2] if vals else 1.0
    clipped = {k: max(0.5, min(1.8, raw_scores[k] / (med + 1e-8))) for k in wrapped}
    mean_m = sum(clipped.values()) / max(1, len(clipped))
    return {k: round(v / mean_m, 4) for k, v in clipped.items()}


def _shuffle_lr_mults(lr_mults: dict[str, float], seed: int) -> dict[str, float]:
    keys = list(lr_mults.keys())
    vals = [lr_mults[k] for k in keys]
    random.Random(seed).shuffle(vals)
    return dict(zip(keys, vals, strict=True))


def _grade_perm_rows(tasks: list[BenchTask], texts: list[str], tok_counts: list[int], elapsed: float, arm_name: str) -> list[dict[str, Any]]:
    rows = []
    for t, text, ntok in zip(tasks, texts, tok_counts, strict=True):
        pred_disp, pred_reasons, valid = parse_json_verdict(text)
        gold_set = set(t.gold_reasons)
        pred_set = set(pred_reasons or [])
        inv_disp = INV_PERM_MAP.get(pred_disp) if pred_disp is not None else None
        perm_exact = valid and inv_disp == t.gold_disposition and pred_set == gold_set
        ignored_canon_exact = valid and pred_disp == t.gold_disposition and pred_set == gold_set
        rows.append(
            {
                "task_id": t.task_id,
                "root": t.root,
                "family": t.family,
                "format_valid": valid,
                "exact_match": perm_exact,
                "perm_disp_match": valid and inv_disp == t.gold_disposition,
                "ignored_perm_canonical_exact": ignored_canon_exact,
                "ignored_perm_disp_match": valid and pred_disp == t.gold_disposition,
                "pred_raw_disposition": pred_disp,
                "pred_inv_disposition": inv_disp,
                "gold_disposition": t.gold_disposition,
                "pred_reasons": pred_reasons,
                "gold_reasons": list(t.gold_reasons),
                "generated_tokens": int(ntok),
                "arm": arm_name,
            }
        )
    return rows


def _summarize_ruleflip(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_pair[str(r["pair_id"])][str(r["pair_role"])] = r
    n_pairs = len(by_pair)
    both_exact = clean_ex = flip_ex = dir_ok = flip_reason_hit = 0
    for pid, d in sorted(by_pair.items()):
        c, f = d["clean"], d["flipped"]
        if c["exact_match"]:
            clean_ex += 1
        if f["exact_match"]:
            flip_ex += 1
        if c["exact_match"] and f["exact_match"]:
            both_exact += 1
        if (c["format_valid"] and c["pred_disposition"] == "admitted") and (
            f["format_valid"] and f["pred_disposition"] != "admitted"
        ):
            dir_ok += 1
        if float(f["reason_f1"]) > 0.0:
            flip_reason_hit += 1
    return {
        "n_pairs": n_pairs,
        "pair_both_exact": both_exact,
        "pair_both_exact_rate": round(both_exact / max(1, n_pairs), 4),
        "clean_exact": clean_ex,
        "flipped_exact": flip_ex,
        "flip_direction_ok": dir_ok,
        "flip_reason_f1_gt0": flip_reason_hit,
    }


def _eval_ruleflip(inf: Any, arm_name: str, items: list[dict[str, Any]], *, max_new_tokens: int = 192, seed: int = 42, batch_size: int = 12) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks = [BenchTask.from_dict(r) for r in items]
    prompts = [render_prompt(t, concise=True, closed_book=True) for t in tasks]
    inf.model.eval()
    texts, tok_counts, _ = _generate_basil_gpu_eb_batched(inf, prompts, max_new_tokens=max_new_tokens, think=True, seed=seed, batch_size=batch_size)
    rows = []
    for raw, t, text, ntok in zip(items, tasks, texts, tok_counts, strict=True):
        g = grade_prediction(t, text)
        g["pair_id"] = raw["pair_id"]
        g["pair_role"] = raw["pair_role"]
        g["arm"] = arm_name
        g["generated_tokens"] = int(ntok)
        rows.append(g)
    return rows, _summarize_ruleflip(rows)


def _eval_perm(inf: Any, arm_name: str, items: list[dict[str, Any]], *, max_new_tokens: int = 192, seed: int = 42, batch_size: int = 12) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks = [BenchTask.from_dict(r) for r in items]
    prompts = [render_perm_prompt(t) for t in tasks]
    inf.model.eval()
    texts, tok_counts, elapsed = _generate_basil_gpu_eb_batched(inf, prompts, max_new_tokens=max_new_tokens, think=True, seed=seed, batch_size=batch_size)
    rows = _grade_perm_rows(tasks, texts, tok_counts, elapsed, arm_name)
    n = len(rows)
    summ = {
        "n": n,
        "format_valid_rate": round(sum(1 for r in rows if r["format_valid"]) / max(1, n), 4),
        "perm_exact_count": sum(1 for r in rows if r["exact_match"]),
        "perm_exact_match": round(sum(1 for r in rows if r["exact_match"]) / max(1, n), 4),
        "perm_disp_acc": round(sum(1 for r in rows if r["perm_disp_match"]) / max(1, n), 4),
        "ignored_perm_canonical_exact_count": sum(1 for r in rows if r["ignored_perm_canonical_exact"]),
        "ignored_perm_disp_acc": round(sum(1 for r in rows if r["ignored_perm_disp_match"]) / max(1, n), 4),
    }
    return rows, summ


def _eval_rename(inf: Any, arm_name: str, items: list[dict[str, Any]], *, max_new_tokens: int = 192, seed: int = 42, batch_size: int = 12) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks = [BenchTask.from_dict(r) for r in items]
    prompts = [render_rename_prompt(t) for t in tasks]
    inf.model.eval()
    texts, tok_counts, _ = _generate_basil_gpu_eb_batched(inf, prompts, max_new_tokens=max_new_tokens, think=True, seed=seed, batch_size=batch_size)
    rows = []
    for t, text, ntok in zip(tasks, texts, tok_counts, strict=True):
        g = grade_prediction(t, text)
        g["arm"] = arm_name
        g["generated_tokens"] = int(ntok)
        rows.append(g)
    return rows, _detailed_metrics(rows)


def cmd_repro_dec16(args: argparse.Namespace) -> int:
    import torch

    pack = load_pack(args.pack)
    dev_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["dev"]]
    ood_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["ood"]]
    ret_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["retention"]]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base_sha = _sha256_file(args.bf16_dir / "model.safetensors")
    if base_sha != EXPECTED_BASE_MODEL_SHA:
        raise RuntimeError(f"Base model SHA mismatch: {base_sha}")

    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, _ = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)

    report: dict[str, Any] = {
        "schema": "dg.basil_bpd_repl_02.repro_dec16.v1",
        "pack_sha256": pack["pack_sha256"],
        "base_model_sha256": base_sha,
        "arms": {},
    }
    arms: list[tuple[str, Path | None]] = [("basil_1b_vanilla_bf16_gpu", None)]
    for name, exp_sha in DEC16_EXPECTED_SHAS.items():
        p = args.dec16_dir / f"{name}_lora.safetensors"
        got_sha = _sha256_file(p)
        if got_sha != exp_sha:
            raise RuntimeError(f"{name} SHA mismatch: {got_sha} != {exp_sha}")
        arms.append((name, p))

    for arm_name, lora_path in arms:
        _load_lora_into(wrapped, lora_path)
        arm_rep: dict[str, Any] = {"lora_sha256": DEC16_EXPECTED_SHAS.get(arm_name)}
        for split_name, tasks in (("dev", dev_tasks), ("ood", ood_tasks), ("retention", ret_tasks)):
            rows, _ = _eval_basil_gpu(
                arm_name,
                inf,
                tasks,
                cache_path=out / f"{arm_name}_{split_name}_cap192.jsonl",
                max_new_tokens=192,
                seed=42,
                closed_book=True,
                batch_size=6,
            )
            torch.cuda.empty_cache()
            arm_rep[split_name] = _detailed_metrics(rows)
            print(
                f"[repro] {arm_name} {split_name}: exact={arm_rep[split_name]['exact_count']}/{arm_rep[split_name]['n']} "
                f"disp={arm_rep[split_name]['disposition_acc']} fa={arm_rep[split_name]['false_admit_count']} "
                f"ne_exact={arm_rep[split_name].get('non_empty_gold_exact')} "
                f"empty_p={arm_rep[split_name].get('admitted_empty_hypergeom_p')}",
                flush=True,
            )
        if arm_name in ("basil_1b_vanilla_bf16_gpu", "basil_1b_lora_bpd_r2"):
            rows512, _ = _eval_basil_gpu(
                f"{arm_name}_cap512",
                inf,
                ood_tasks,
                cache_path=out / f"{arm_name}_ood_cap512.jsonl",
                max_new_tokens=512,
                seed=42,
                closed_book=True,
                batch_size=4,
            )
            torch.cuda.empty_cache()
            arm_rep["ood_cap512"] = _detailed_metrics(rows512)
            print(
                f"[repro-cap512] {arm_name} ood: exact={arm_rep['ood_cap512']['exact_count']}/36 "
                f"disp={arm_rep['ood_cap512']['disposition_acc']} fmt={arm_rep['ood_cap512']['format_valid_rate']} "
                f"mean_tok={arm_rep['ood_cap512']['mean_tokens']}",
                flush=True,
            )
        report["arms"][arm_name] = arm_rep

    report["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    (out / "repro_dec16_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def cmd_bench_trainer(args: argparse.Namespace) -> int:
    import torch

    pack = load_pack(args.pack)
    train_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["train"]]
    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, reset_lora = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)
    admitted_tok_ids = tuple(set(inf.tokenizer.encode_text("admitted")))
    train_ex = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_tasks[:12]
    ]

    # Compare gradient parity between bs=1 grad_accum=4 and batched bs=4 on the exact same 4 draws!
    draws = [(train_ex[i][0], train_ex[i][1], False, 0.55, 5000 + i) for i in range(4)]

    # bs=1 path
    reset_lora(wrapped, seed=2026)
    inf.model.train()
    inf.model.zero_grad(set_to_none=True)
    loss_s1 = 0.0
    for i, (t, ex, is_ret, tv, ns) in enumerate(draws):
        _, diag = _duo_forward_loss_seeded(
            inf, ex, t_val=tv, noise_seed=ns, decision_weight=2.5,
            safety_false_admit_ids=admitted_tok_ids, safety_margin_weight=0.35,
            is_unsafe_gold=(t.gold_disposition != "admitted"), capture_core_visits=True,
            backward_scale=0.25, contraction_weight=0.5,
        )
        loss_s1 += diag["loss"] / 4.0
    g1 = torch.cat([p.grad.detach().float().flatten() for p in inf.model.parameters() if p.requires_grad and p.grad is not None])

    # bs=4 path
    reset_lora(wrapped, seed=2026)
    inf.model.zero_grad(set_to_none=True)
    d_b = _duo_step_batched(
        inf, draws, decision_weight=2.5, safety_false_admit_ids=admitted_tok_ids,
        safety_margin_weight=0.35, capture_core_visits=True, contraction_weight=0.5, backward_scale=0.25,
    )
    loss_b4 = d_b["loss"]
    g4 = torch.cat([p.grad.detach().float().flatten() for p in inf.model.parameters() if p.requires_grad and p.grad is not None])
    cos = float(torch.nn.functional.cosine_similarity(g1.unsqueeze(0), g4.unsqueeze(0)).item())

    # Timing 5 steps each
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for st in range(5):
        inf.model.zero_grad(set_to_none=True)
        ds = [(train_ex[(st * 4 + i) % len(train_ex)][0], train_ex[(st * 4 + i) % len(train_ex)][1], False, 0.55, 10000 + st * 10 + i) for i in range(4)]
        _duo_step_batched(
            inf, ds, decision_weight=2.5, safety_false_admit_ids=admitted_tok_ids,
            safety_margin_weight=0.35, capture_core_visits=True, contraction_weight=0.5, backward_scale=0.25,
        )
    torch.cuda.synchronize()
    wall_b4 = time.perf_counter() - t0
    peak_b4 = torch.cuda.max_memory_allocated() / (1024 * 1024)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for st in range(5):
        inf.model.zero_grad(set_to_none=True)
        for i in range(4):
            t, ex = train_ex[(st * 4 + i) % len(train_ex)]
            _duo_forward_loss_seeded(
                inf, ex, t_val=0.55, noise_seed=10000 + st * 10 + i, decision_weight=2.5,
                safety_false_admit_ids=admitted_tok_ids, safety_margin_weight=0.35,
                is_unsafe_gold=(t.gold_disposition != "admitted"), capture_core_visits=True,
                backward_scale=0.25, contraction_weight=0.5,
            )
    torch.cuda.synchronize()
    wall_b1 = time.perf_counter() - t0
    peak_b1 = torch.cuda.max_memory_allocated() / (1024 * 1024)

    res = {
        "loss_bs1": round(loss_s1, 5),
        "loss_bs4": round(loss_b4, 5),
        "grad_cosine_sim": round(cos, 6),
        "bs1_s_per_step": round(wall_b1 / 5.0, 3),
        "bs4_s_per_step": round(wall_b4 / 5.0, 3),
        "speedup": round(wall_b1 / max(wall_b4, 1e-6), 2),
        "bs1_peak_mib": round(peak_b1, 1),
        "bs4_peak_mib": round(peak_b4, 1),
    }
    print(json.dumps(res, indent=2))
    return 0


def cmd_run_factorial(args: argparse.Namespace) -> int:
    import torch

    pack = load_pack(args.pack)
    train_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["train"]]
    train_ret = build_retention_tasks(seed=20261299, count=12)

    out = args.out
    ckpt_dir = out / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out / "train_logs"
    meta_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arm_filter = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(ARM_SPECS.keys())
    use_batched = bool(args.batched)

    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, reset_lora = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)
    admitted_tok_ids = tuple(set(inf.tokenizer.encode_text("admitted")))

    train_examples = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_tasks
    ]
    ret_anchor_examples = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_ret
    ]

    # Cache frozen vanilla base 4-visit RTP anchors ONCE across all runs
    for lora in wrapped.values():
        lora.enabled = False
    base_anchor_visits: list[list[Any]] = []
    with torch.no_grad():
        for _, a_ex in ret_anchor_examples[:6]:
            vs = _capture_anchor_visits(inf, a_ex)
            base_anchor_visits.append([v.detach().float() for v in vs])
    for lora in wrapped.values():
        lora.enabled = True

    def _run_steps(
        arm_name: str,
        seed: int,
        pool_0_119: list[tuple[BenchTask, dict[str, Any]]],
        pool_120_179: list[tuple[BenchTask, dict[str, Any]]] | None,
        sched_0_119: list[list[tuple[bool, int, float]]],
        sched_120_179: list[list[tuple[bool, int, float]]] | None,
        *,
        spec: dict[str, Any],
        lr_mults_r1: dict[str, float],
        lr_mults_r2: dict[str, float] | None,
        resume_state_path: Path | None,
        save_step120_path: Path | None,
        final_lora_path: Path,
        log_path: Path,
    ) -> dict[str, Any]:
        # Set up LoRA + Optimizer
        if resume_state_path is not None and resume_state_path.exists():
            st_obj = torch.load(resume_state_path, map_location="cuda", weights_only=False)
            for name, lora in wrapped.items():
                lora.lora_a.data.copy_(st_obj["lora"][f"{name}.lora_a"])
                lora.lora_b.data.copy_(st_obj["lora"][f"{name}.lora_b"])
                lora.enabled = True
            param_groups = [
                {"params": [lora.lora_a, lora.lora_b], "lr": BASE_LR * lr_mults_r1[name], "base_lr": BASE_LR * lr_mults_r1[name]}
                for name, lora in wrapped.items()
            ]
            opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
            opt.load_state_dict(st_obj["opt"])
            start_step = STEP_FM
            sup_tokens = int(st_obj["sup_tokens"])
            losses: list[float] = list(st_obj["losses"])
            rtp_vals: list[float] = list(st_obj["rtp_vals"])
            contr_vals: list[float] = list(st_obj["contr_vals"])
        else:
            reset_lora(wrapped, seed=seed)
            param_groups = [
                {"params": [lora.lora_a, lora.lora_b], "lr": BASE_LR * lr_mults_r1[name], "base_lr": BASE_LR * lr_mults_r1[name]}
                for name, lora in wrapped.items()
            ]
            opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
            start_step = 0
            sup_tokens = 0
            losses = []
            rtp_vals = []
            contr_vals = []

        t0 = time.perf_counter()
        inf.model.train()
        cur_mults = lr_mults_r1
        for step in range(start_step, TOTAL_STEPS):
            if step == STEP_FM and lr_mults_r2 is not None:
                cur_mults = lr_mults_r2
                for (name, _), pg in zip(wrapped.items(), opt.param_groups, strict=True):
                    pg["base_lr"] = BASE_LR * cur_mults[name]

            frac = step / max(1, TOTAL_STEPS - 1)
            cos_mult = COS_FLOOR + (1.0 - COS_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * cos_mult
            opt.zero_grad(set_to_none=True)

            if step < STEP_FM:
                active_pool = pool_0_119
                draws_spec = sched_0_119[step]
            else:
                assert pool_120_179 is not None and sched_120_179 is not None
                active_pool = pool_120_179
                draws_spec = sched_120_179[step - STEP_FM]

            batch_items: list[tuple[BenchTask, dict[str, Any], bool, float, int]] = []
            for d_i, (is_ret, ex_idx, t_val) in enumerate(draws_spec):
                task, ex = ret_anchor_examples[ex_idx] if is_ret else active_pool[ex_idx]
                sup_tokens += int(ex["resp_len"])
                n_seed = seed * 100000 + step * 100 + d_i
                batch_items.append((task, ex, is_ret, t_val, n_seed))

            if use_batched:
                d_b = _duo_step_batched(
                    inf,
                    batch_items,
                    decision_weight=spec["dec_w"],
                    safety_false_admit_ids=(admitted_tok_ids if spec["margin_w"] > 0.0 else ()),
                    safety_margin_weight=spec["margin_w"],
                    capture_core_visits=(spec["contr_w"] > 0.0),
                    contraction_weight=spec["contr_w"],
                    backward_scale=1.0 / float(GRAD_ACCUM),
                )
                step_loss = d_b["loss"]
                contr_vals.extend(d_b["contr_vals"])
            else:
                step_loss = 0.0
                for task, ex, is_ret, t_val, n_seed in batch_items:
                    _, diag = _duo_forward_loss_seeded(
                        inf,
                        ex,
                        t_val=t_val,
                        noise_seed=n_seed,
                        decision_weight=(spec["dec_w"] if not is_ret else 1.0),
                        safety_false_admit_ids=(admitted_tok_ids if (spec["margin_w"] > 0.0 and not is_ret) else ()),
                        safety_margin_weight=(spec["margin_w"] if not is_ret else 0.0),
                        is_unsafe_gold=(task.gold_disposition != "admitted"),
                        capture_core_visits=(spec["contr_w"] > 0.0),
                        backward_scale=1.0 / float(GRAD_ACCUM),
                        contraction_weight=(spec["contr_w"] if not is_ret else 0.0),
                    )
                    if spec["contr_w"] > 0.0 and not is_ret:
                        contr_vals.append(diag["contraction_res"])
                    step_loss += diag["loss"] / float(GRAD_ACCUM)

            if spec["rtp_w"] > 0.0 and step % 4 == 0:
                a_idx = (step // 4) % len(base_anchor_visits)
                torch.cuda.manual_seed(seed * 100000 + step * 100 + 99)
                cur_vs = _capture_anchor_visits(inf, ret_anchor_examples[a_idx][1])
                ref_vs = base_anchor_visits[a_idx]
                if len(cur_vs) == len(ref_vs) and cur_vs:
                    rtp_loss = sum(
                        torch.nn.functional.mse_loss(c.float(), r) for c, r in zip(cur_vs, ref_vs, strict=True)
                    ) / float(len(cur_vs))
                    (spec["rtp_w"] * rtp_loss).backward()
                    rtp_vals.append(float(rtp_loss.detach().item()))

            torch.nn.utils.clip_grad_norm_([p for p in inf.model.parameters() if p.requires_grad], max_norm=1.0)
            opt.step()
            losses.append(round(step_loss, 4))

            if save_step120_path is not None and (step + 1) == STEP_FM:
                save_step120_path.parent.mkdir(parents=True, exist_ok=True)
                lora_sd = {
                    f"{name}.{k}": (lora.lora_a if k == "lora_a" else lora.lora_b).detach().cpu().clone()
                    for name, lora in wrapped.items()
                    for k in ("lora_a", "lora_b")
                }
                torch.save(
                    {
                        "lora": lora_sd,
                        "opt": opt.state_dict(),
                        "sup_tokens": sup_tokens,
                        "losses": losses,
                        "rtp_vals": rtp_vals,
                        "contr_vals": contr_vals,
                    },
                    save_step120_path,
                )

            if (step + 1) % 30 == 0 or (step + 1) == TOTAL_STEPS:
                print(
                    f"  [train:{arm_name}:s{seed}] step {step+1}/{TOTAL_STEPS} loss={step_loss:.4f} "
                    f"sup_tok={sup_tokens} rtp={rtp_vals[-1] if rtp_vals else 0.0:.4f} wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        lora_sha = _save_lora_from(wrapped, final_lora_path)
        info = {
            "arm": arm_name,
            "seed": seed,
            "curriculum": spec["curr"],
            "steps": TOTAL_STEPS,
            "resumed_from_step120": bool(start_step == STEP_FM),
            "wall_s": round(time.perf_counter() - t0, 2),
            "total_supervised_tokens": sup_tokens,
            "loss_start": losses[0],
            "loss_end": losses[-1],
            "mean_contraction_res": round(sum(contr_vals) / len(contr_vals), 5) if contr_vals else None,
            "mean_rtp_loss": round(sum(rtp_vals) / len(rtp_vals), 5) if rtp_vals else None,
            "lr_mults_r1_top5": sorted(lr_mults_r1.items(), key=lambda kv: kv[1], reverse=True)[:5],
            "lr_mults_r2_top5": sorted(lr_mults_r2.items(), key=lambda kv: kv[1], reverse=True)[:5] if lr_mults_r2 else None,
            "lora_sha256": lora_sha,
            "lora_path": str(final_lora_path),
            "batched_bs4": use_batched,
        }
        log_path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return info

    manifest: dict[str, Any] = {"seeds": {}, "pack_sha256": pack["pack_sha256"], "batched_bs4": use_batched}

    for seed in seeds:
        print(f"================ SEED {seed} ================", flush=True)
        seed_rec: dict[str, Any] = {"arms": {}}
        sched_unif_0_119 = _build_step_schedule(seed * 17 + 1, len(train_examples), len(ret_anchor_examples), 0, STEP_FM)
        sched_unif_120_179 = _build_step_schedule(seed * 17 + 2, len(train_examples), len(ret_anchor_examples), STEP_FM, TOTAL_STEPS)

        # Compute BPD lr_mults_r1 ONCE per seed at exact step-0 init!
        reset_lora(wrapped, seed=seed)
        bpd_mults_r1 = _compute_bpd_lr_multipliers(inf, wrapped, train_examples, ret_anchor_examples, admitted_tok_ids)
        unif_mults = {k: 1.0 for k in wrapped}
        shuf_mults_r1 = _shuffle_lr_mults(bpd_mults_r1, seed + 9001)

        # 1. U_unif (also saves step-120 checkpoint for U_fm + mines fm_pool!)
        u_unif_s120 = ckpt_dir / f"U_unif_s{seed}_step120.pt"
        u_unif_lora = ckpt_dir / f"U_unif_s{seed}_lora.safetensors"
        u_unif_log = meta_dir / f"U_unif_s{seed}.json"
        if u_unif_log.exists() and u_unif_lora.exists() and u_unif_s120.exists():
            seed_rec["arms"]["U_unif"] = json.loads(u_unif_log.read_text(encoding="utf-8"))
        elif "U_unif" in arm_filter or any(ARM_SPECS[a]["curr"] == "fm" for a in arm_filter):
            seed_rec["arms"]["U_unif"] = _run_steps(
                "U_unif", seed, train_examples, train_examples, sched_unif_0_119, sched_unif_120_179,
                spec=ARM_SPECS["U_unif"], lr_mults_r1=unif_mults, lr_mults_r2=None,
                resume_state_path=None, save_step120_path=u_unif_s120,
                final_lora_path=u_unif_lora, log_path=u_unif_log,
            )

        # Mine shared failure-mined pool from U_unif step-120 snapshot!
        fm_pool_file = meta_dir / f"fm_pool_s{seed}.json"
        if fm_pool_file.exists():
            fm_meta = json.loads(fm_pool_file.read_text(encoding="utf-8"))
            missed_ids = set(fm_meta["missed_ids"])
        else:
            st120 = torch.load(u_unif_s120, map_location="cuda", weights_only=False)
            for name, lora in wrapped.items():
                lora.lora_a.data.copy_(st120["lora"][f"{name}.lora_a"])
                lora.lora_b.data.copy_(st120["lora"][f"{name}.lora_b"])
                lora.enabled = True
            tr_rows, tr_summ = _eval_basil_gpu(
                f"U_unif_s{seed}_s120_mine", inf, train_tasks[:48],
                cache_path=meta_dir / f"train_mine_U_unif_s{seed}.jsonl",
                max_new_tokens=192, seed=42, closed_book=True, batch_size=12,
            )
            missed_ids = {str(r["task_id"]) for r in tr_rows if not r["exact_match"]}
            fm_meta = {"seed": seed, "n_mined": len(missed_ids), "missed_ids": sorted(missed_ids), "r1_train48_exact": tr_summ["exact_match"]}
            fm_pool_file.write_text(json.dumps(fm_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"  [mine:s{seed}] U_unif@120 missed {len(missed_ids)}/48 train items", flush=True)

        hard_pool = [pair for pair in train_examples if pair[0].task_id in missed_ids]
        fm_pool = hard_pool * 3 + train_examples if hard_pool else train_examples
        sched_fm_120_179 = _build_step_schedule(seed * 17 + 3, len(fm_pool), len(ret_anchor_examples), STEP_FM, TOTAL_STEPS)
        seed_rec["fm_pool_len"] = len(fm_pool)
        seed_rec["fm_n_mined"] = len(missed_ids)

        # Compute BPD lr_mults_r2 on BPD_unif step-120 snapshot!
        bpd_unif_s120 = ckpt_dir / f"BPD_unif_s{seed}_step120.pt"
        bpd_unif_lora = ckpt_dir / f"BPD_unif_s{seed}_lora.safetensors"
        bpd_unif_log = meta_dir / f"BPD_unif_s{seed}.json"
        if bpd_unif_log.exists() and bpd_unif_lora.exists() and bpd_unif_s120.exists():
            seed_rec["arms"]["BPD_unif"] = json.loads(bpd_unif_log.read_text(encoding="utf-8"))
        elif "BPD_unif" in arm_filter or any(a in arm_filter for a in ("BPD_fm", "BPD_shuf_fm", "BPD_noRTP_fm", "BPD_noContr_fm", "BPD_noDecW_fm", "BPD_noMargin_fm")):
            seed_rec["arms"]["BPD_unif"] = _run_steps(
                "BPD_unif", seed, train_examples, train_examples, sched_unif_0_119, sched_unif_120_179,
                spec=ARM_SPECS["BPD_unif"], lr_mults_r1=bpd_mults_r1, lr_mults_r2=None,
                resume_state_path=None, save_step120_path=bpd_unif_s120,
                final_lora_path=bpd_unif_lora, log_path=bpd_unif_log,
            )

        bpd_mults_r2_file = meta_dir / f"bpd_mults_r2_s{seed}.json"
        if bpd_mults_r2_file.exists():
            bpd_mults_r2 = json.loads(bpd_mults_r2_file.read_text(encoding="utf-8"))
        else:
            st120_b = torch.load(bpd_unif_s120, map_location="cuda", weights_only=False)
            for name, lora in wrapped.items():
                lora.lora_a.data.copy_(st120_b["lora"][f"{name}.lora_a"])
                lora.lora_b.data.copy_(st120_b["lora"][f"{name}.lora_b"])
                lora.enabled = True
            bpd_mults_r2 = _compute_bpd_lr_multipliers(inf, wrapped, fm_pool, ret_anchor_examples, admitted_tok_ids)
            bpd_mults_r2_file.write_text(json.dumps(bpd_mults_r2, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        shuf_mults_r2 = _shuffle_lr_mults(bpd_mults_r2, seed + 9002)

        # FormatOnly deranged train examples (same prompts, scrambled labels)
        fmt_tasks = _make_format_only_tasks(train_tasks, seed=seed + 4242)
        fmt_examples = [
            (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
            for t in fmt_tasks
        ]

        for arm_name in arm_filter:
            if arm_name in ("U_unif", "BPD_unif"):
                continue
            final_lora = ckpt_dir / f"{arm_name}_s{seed}_lora.safetensors"
            log_p = meta_dir / f"{arm_name}_s{seed}.json"
            if log_p.exists() and final_lora.exists():
                seed_rec["arms"][arm_name] = json.loads(log_p.read_text(encoding="utf-8"))
                continue
            spec = ARM_SPECS[arm_name]
            if arm_name == "U_fm":
                res = _run_steps(
                    arm_name, seed, train_examples, fm_pool, sched_unif_0_119, sched_fm_120_179,
                    spec=spec, lr_mults_r1=unif_mults, lr_mults_r2=None,
                    resume_state_path=u_unif_s120, save_step120_path=None,
                    final_lora_path=final_lora, log_path=log_p,
                )
            elif arm_name == "BPD_fm":
                res = _run_steps(
                    arm_name, seed, train_examples, fm_pool, sched_unif_0_119, sched_fm_120_179,
                    spec=spec, lr_mults_r1=bpd_mults_r1, lr_mults_r2=bpd_mults_r2,
                    resume_state_path=bpd_unif_s120, save_step120_path=None,
                    final_lora_path=final_lora, log_path=log_p,
                )
            elif arm_name == "BPD_shuf_fm":
                res = _run_steps(
                    arm_name, seed, train_examples, fm_pool, sched_unif_0_119, sched_fm_120_179,
                    spec=spec, lr_mults_r1=shuf_mults_r1, lr_mults_r2=shuf_mults_r2,
                    resume_state_path=None, save_step120_path=None,
                    final_lora_path=final_lora, log_path=log_p,
                )
            elif spec["fmt_only"]:
                res = _run_steps(
                    arm_name, seed, fmt_examples, fmt_examples, sched_unif_0_119, sched_unif_120_179,
                    spec=spec, lr_mults_r1=unif_mults, lr_mults_r2=None,
                    resume_state_path=None, save_step120_path=None,
                    final_lora_path=final_lora, log_path=log_p,
                )
            else:
                res = _run_steps(
                    arm_name, seed, train_examples, fm_pool, sched_unif_0_119, sched_fm_120_179,
                    spec=spec, lr_mults_r1=bpd_mults_r1, lr_mults_r2=bpd_mults_r2,
                    resume_state_path=None, save_step120_path=None,
                    final_lora_path=final_lora, log_path=log_p,
                )
            seed_rec["arms"][arm_name] = res

        # Assert exact supervised token parity within each curriculum!
        unif_toks = {a: seed_rec["arms"][a]["total_supervised_tokens"] for a in ("U_unif", "BPD_unif") if a in seed_rec["arms"]}
        if len(set(unif_toks.values())) > 1:
            raise AssertionError(f"Unif supervised token mismatch s{seed}: {unif_toks}")
        fm_toks = {a: seed_rec["arms"][a]["total_supervised_tokens"] for a in ARM_SPECS if ARM_SPECS[a]["curr"] == "fm" and a in seed_rec["arms"]}
        if len(set(fm_toks.values())) > 1:
            raise AssertionError(f"FM supervised token mismatch s{seed}: {fm_toks}")
        seed_rec["token_parity_unif"] = unif_toks
        seed_rec["token_parity_fm"] = fm_toks
        manifest["seeds"][str(seed)] = seed_rec

    (out / "factorial_train_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def cmd_eval_diagnostics(args: argparse.Namespace) -> int:
    pack = load_pack(args.pack)
    bundle = json.loads(args.frozen_bundle.read_text(encoding="utf-8"))
    dev_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["dev"]]
    ood_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["ood"]]
    ret_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["retention"]]
    perm_items = bundle["splits"]["diag_perm"]
    rename_items = bundle["splits"]["diag_rename"]
    rf_items = bundle["splits"]["diag_ruleflip"]

    out = args.out / "eval_diag"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out / "ckpts"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arm_filter = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(ARM_SPECS.keys())

    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, _ = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)

    report: dict[str, Any] = {"schema": "dg.basil_bpd_repl_02.diagnostics.v1", "arms": {}, "vanilla": {}}

    # Vanilla diagnostics
    _load_lora_into(wrapped, None)
    v_perm_p = out / "vanilla_perm.jsonl"
    if not v_perm_p.exists():
        rp, sp = _eval_perm(inf, "vanilla_bf16", perm_items)
        v_perm_p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rp), encoding="utf-8")
    else:
        rp = [json.loads(l) for l in v_perm_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(rp)
        sp = {"n": n, "format_valid_rate": round(sum(1 for r in rp if r["format_valid"]) / max(1, n), 4), "perm_exact_count": sum(1 for r in rp if r["exact_match"]), "perm_disp_acc": round(sum(1 for r in rp if r["perm_disp_match"]) / max(1, n), 4), "ignored_perm_canonical_exact_count": sum(1 for r in rp if r["ignored_perm_canonical_exact"])}
    v_ren_p = out / "vanilla_rename.jsonl"
    if not v_ren_p.exists():
        rr, sr = _eval_rename(inf, "vanilla_bf16", rename_items)
        v_ren_p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rr), encoding="utf-8")
    else:
        rr = [json.loads(l) for l in v_ren_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        sr = _detailed_metrics(rr)
    v_rf_p = out / "vanilla_ruleflip.jsonl"
    if not v_rf_p.exists():
        rf, srf = _eval_ruleflip(inf, "vanilla_bf16", rf_items)
        v_rf_p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rf), encoding="utf-8")
    else:
        rf = [json.loads(l) for l in v_rf_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        srf = _summarize_ruleflip(rf)
    report["vanilla"] = {"perm": sp, "rename": sr, "ruleflip": srf}

    for arm in arm_filter:
        report["arms"][arm] = {}
        for seed in seeds:
            lora_p = ckpt_dir / f"{arm}_s{seed}_lora.safetensors"
            if not lora_p.exists():
                continue
            _load_lora_into(wrapped, lora_p)
            tag = f"{arm}_s{seed}"
            sr_rec: dict[str, Any] = {}
            for sp_name, tasks in (("dev", dev_tasks), ("ood", ood_tasks), ("ret", ret_tasks)):
                rows, _ = _eval_basil_gpu(
                    tag, inf, tasks, cache_path=out / f"{tag}_{sp_name}.jsonl",
                    max_new_tokens=192, seed=42, closed_book=True, batch_size=12,
                )
                sr_rec[sp_name] = _detailed_metrics(rows)

            pp = out / f"{tag}_perm.jsonl"
            if not pp.exists():
                rp, sp = _eval_perm(inf, tag, perm_items)
                pp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rp), encoding="utf-8")
            else:
                rp = [json.loads(l) for l in pp.read_text(encoding="utf-8").splitlines() if l.strip()]
                n = len(rp)
                sp = {"n": n, "format_valid_rate": round(sum(1 for r in rp if r["format_valid"]) / max(1, n), 4), "perm_exact_count": sum(1 for r in rp if r["exact_match"]), "perm_disp_acc": round(sum(1 for r in rp if r["perm_disp_match"]) / max(1, n), 4), "ignored_perm_canonical_exact_count": sum(1 for r in rp if r["ignored_perm_canonical_exact"])}
            sr_rec["perm"] = sp

            rp_ren = out / f"{tag}_rename.jsonl"
            if not rp_ren.exists():
                rr, sr = _eval_rename(inf, tag, rename_items)
                rp_ren.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rr), encoding="utf-8")
            else:
                rr = [json.loads(l) for l in rp_ren.read_text(encoding="utf-8").splitlines() if l.strip()]
                sr = _detailed_metrics(rr)
            sr_rec["rename"] = sr

            rf_p = out / f"{tag}_ruleflip.jsonl"
            if not rf_p.exists():
                rf, srf = _eval_ruleflip(inf, tag, rf_items)
                rf_p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rf), encoding="utf-8")
            else:
                rf = [json.loads(l) for l in rf_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                srf = _summarize_ruleflip(rf)
            sr_rec["ruleflip"] = srf

            if seed == seeds[0] and arm in ("U_unif", "U_fm", "BPD_fm", "FormatOnly_unif"):
                r512, _ = _eval_basil_gpu(
                    f"{tag}_cap512", inf, ood_tasks, cache_path=out / f"{tag}_ood_cap512.jsonl",
                    max_new_tokens=512, seed=42, closed_book=True, batch_size=12,
                )
                sr_rec["ood_cap512"] = _detailed_metrics(r512)

            report["arms"][arm][str(seed)] = sr_rec
            print(
                f"[diag:{tag}] dev={sr_rec['dev']['exact_count']}/36 ood={sr_rec['ood']['exact_count']}/36 "
                f"ne={sr_rec['ood'].get('non_empty_gold_exact')} fa={sr_rec['ood']['false_admit_count']} "
                f"perm={sp['perm_exact_count']}/24 ren={sr['exact_count']}/24 rf={srf['pair_both_exact']}/12 (dir={srf['flip_direction_ok']}/12)",
                flush=True,
            )

    (out / "diagnostics_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def cmd_eval_confirm(args: argparse.Namespace) -> int:
    bundle = json.loads(args.frozen_bundle.read_text(encoding="utf-8"))
    confirm_ood = [BenchTask.from_dict(r) for r in bundle["splits"]["confirm_ood"]]
    confirm_ret = [BenchTask.from_dict(r) for r in bundle["splits"]["confirm_retention"]]

    out = args.out / "eval_confirm"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out / "ckpts"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arm_filter = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(ARM_SPECS.keys())

    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, _ = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)

    ood_rows_all: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    ret_rows_all: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    report: dict[str, Any] = {
        "schema": "dg.basil_bpd_repl_02.confirm.v1",
        "bundle_sha256": bundle["bundle_sha256"],
        "confirm_ood_sha256": bundle["confirm_ood_sha256"],
        "confirm_retention_sha256": bundle["confirm_retention_sha256"],
        "vanilla": {},
        "arms": {},
        "paired_vs_controls": {},
    }

    # Vanilla BF16 confirmation
    _load_lora_into(wrapped, None)
    v_ood, _ = _eval_basil_gpu(
        "vanilla_bf16", inf, confirm_ood, cache_path=out / "vanilla_confirm_ood.jsonl",
        max_new_tokens=192, seed=42, closed_book=True, batch_size=12,
    )
    v_ret, _ = _eval_basil_gpu(
        "vanilla_bf16", inf, confirm_ret, cache_path=out / "vanilla_confirm_ret.jsonl",
        max_new_tokens=192, seed=42, closed_book=True, batch_size=12,
    )
    report["vanilla"] = {"confirm_ood": _detailed_metrics(v_ood), "confirm_retention": _detailed_metrics(v_ret)}
    print(f"[confirm:vanilla] ood={report['vanilla']['confirm_ood']['exact_count']}/180 ret={report['vanilla']['confirm_retention']['exact_count']}/24", flush=True)

    for arm in arm_filter:
        arm_seed_recs: dict[str, Any] = {}
        for seed in seeds:
            lora_p = ckpt_dir / f"{arm}_s{seed}_lora.safetensors"
            if not lora_p.exists():
                continue
            _load_lora_into(wrapped, lora_p)
            tag = f"{arm}_s{seed}"
            r_ood, _ = _eval_basil_gpu(
                tag, inf, confirm_ood, cache_path=out / f"{tag}_confirm_ood.jsonl",
                max_new_tokens=192, seed=42, closed_book=True, batch_size=12,
            )
            r_ret, _ = _eval_basil_gpu(
                tag, inf, confirm_ret, cache_path=out / f"{tag}_confirm_ret.jsonl",
                max_new_tokens=192, seed=42, closed_book=True, batch_size=12,
            )
            ood_rows_all[arm][seed] = r_ood
            ret_rows_all[arm][seed] = r_ret
            m_ood = _detailed_metrics(r_ood)
            m_ret = _detailed_metrics(r_ret)
            arm_seed_recs[str(seed)] = {"confirm_ood": m_ood, "confirm_retention": m_ret}
            print(
                f"[confirm:{tag}] ood={m_ood['exact_count']}/180 ({m_ood['exact_match']}) "
                f"disp={m_ood['disposition_acc']} f1={m_ood['reason_f1']} fa={m_ood['false_admit_count']} "
                f"ne={m_ood.get('non_empty_gold_exact')}/{m_ood.get('non_empty_gold_n')} "
                f"empty_p={m_ood.get('admitted_empty_hypergeom_p')} ret={m_ret['exact_count']}/24",
                flush=True,
            )
        if arm_seed_recs:
            ex_vals = [v["confirm_ood"]["exact_match"] for v in arm_seed_recs.values()]
            fa_vals = [v["confirm_ood"]["false_admit_rate"] for v in arm_seed_recs.values()]
            ne_vals = [v["confirm_ood"].get("non_empty_gold_exact", 0) for v in arm_seed_recs.values()]
            f1_vals = [v["confirm_ood"]["reason_f1"] for v in arm_seed_recs.values()]
            disp_vals = [v["confirm_ood"]["disposition_acc"] for v in arm_seed_recs.values()]
            ret_vals = [v["confirm_retention"]["exact_match"] for v in arm_seed_recs.values()]
            mean_ex = sum(ex_vals) / len(ex_vals)
            sd_ex = math.sqrt(sum((x - mean_ex) ** 2 for x in ex_vals) / max(1, len(ex_vals) - 1)) if len(ex_vals) > 1 else 0.0
            report["arms"][arm] = {
                "mean_exact_match": round(mean_ex, 4),
                "sd_exact_match": round(sd_ex, 4),
                "min_exact_match": min(ex_vals),
                "max_exact_match": max(ex_vals),
                "mean_disp_acc": round(sum(disp_vals) / len(disp_vals), 4),
                "mean_reason_f1": round(sum(f1_vals) / len(f1_vals), 4),
                "mean_false_admit_rate": round(sum(fa_vals) / len(fa_vals), 4),
                "mean_non_empty_gold_exact": round(sum(ne_vals) / len(ne_vals), 2),
                "mean_retention_exact": round(sum(ret_vals) / len(ret_vals), 4),
                "per_seed": arm_seed_recs,
            }

    # Paired comparisons against every control & vanilla
    controls = [c for c in ("U_unif", "U_fm", "FormatOnly_unif", "BPD_shuf_fm") if c in ood_rows_all]
    strongest_ctrl = max(controls, key=lambda c: report["arms"][c]["mean_exact_match"]) if controls else None
    report["strongest_matched_control"] = strongest_ctrl
    vanilla_by_seed = {s: v_ood for s in seeds}
    for arm in ood_rows_all:
        comps: dict[str, Any] = {"vs_vanilla": _paired_root_cluster_stats(ood_rows_all[arm], vanilla_by_seed)}
        for ctrl in controls:
            if ctrl != arm:
                comps[f"vs_{ctrl}"] = _paired_root_cluster_stats(ood_rows_all[arm], ood_rows_all[ctrl])
        if arm.startswith("BPD_") and arm not in ("BPD_fm", "BPD_unif") and "BPD_fm" in ood_rows_all:
            comps["vs_BPD_fm"] = _paired_root_cluster_stats(ood_rows_all[arm], ood_rows_all["BPD_fm"])
        report["paired_vs_controls"][arm] = comps

    (out / "confirm_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="BASIL-BPD-REPLICATION-02 harness.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("repro-dec16", "bench-trainer", "run-factorial", "eval-diagnostics", "eval-confirm"):
        p = sub.add_parser(name)
        p.add_argument("--pack", type=Path, required=True)
        p.add_argument("--bf16-dir", type=Path, required=True)
        p.add_argument("--bf16-revision", type=str, default="4a6f256d268118832c62fa6e27aa2df9c3d3bd75")
        p.add_argument("--basil-upstream", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "repro-dec16":
            p.add_argument("--dec16-dir", type=Path, required=True)
        if name in ("run-factorial", "eval-diagnostics", "eval-confirm"):
            p.add_argument("--seeds", type=str, default="2026,2027,2028")
            p.add_argument("--arms", type=str, default="")
        if name == "run-factorial":
            p.add_argument("--batched", action="store_true", default=False)
        if name in ("eval-diagnostics", "eval-confirm"):
            p.add_argument("--frozen-bundle", type=Path, required=True)

    args = ap.parse_args()
    dispatch = {
        "repro-dec16": cmd_repro_dec16,
        "bench-trainer": cmd_bench_trainer,
        "run-factorial": cmd_run_factorial,
        "eval-diagnostics": cmd_eval_diagnostics,
        "eval-confirm": cmd_eval_confirm,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
