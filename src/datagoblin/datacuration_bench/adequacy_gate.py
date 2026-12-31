"""Baseline adequacy gate (nested 96..6144 doses) + matched BPD vs vanilla comparison.

Fixes Dec-16 padding confound via explicit ``pad_weight=0.0`` loss masking on trailing ``<|pad|>``
tokens (keeping ``<|im_end|>`` supervised at weight ``1.0``), applying ``decision_weight`` and
``safety_margin_weight`` strictly on non-pad decision tokens.

Subcommands:
- ``run-dose-ladder``: Train uniform rank-16 LoRA on nested balanced datasets (96, 384, 1536, 6144)
  with identical decoding, schema, and retention replay; evaluate train_96, fresh_dev_180, retention.
- ``run-bpd-vs-vanilla``: Head-to-head uniform vs BPD (+ shuffled + ablations) at equal supervised
  tokens, update budget, and paired seeds on fresh_dev_180, confirm_ood_180, confirm_retention_24,
  and diagnostic suites (perm / rename / ruleflip).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .basil_npu_and_bpd import (
    _build_lora_classes,
    _capture_anchor_visits,
    _concise_train_parts,
    _eval_basil_gpu,
    _prepare_duo_example,
)
from .replication_02 import (
    BASE_LR,
    COS_FLOOR,
    EXPECTED_BASE_MODEL_SHA,
    LORA_ALPHA,
    LORA_RANK,
    _detailed_metrics,
    _eval_perm,
    _eval_rename,
    _eval_ruleflip,
    _load_basil_bf16,
    _load_lora_into,
    _paired_root_cluster_stats,
    _save_lora_from,
    _sha256_file,
    _shuffle_lr_mults,
)
from .tasks import BenchTask, build_retention_tasks, render_prompt


def _duo_forward_masked(
    inf: Any,
    ex: dict[str, Any],
    *,
    t_val: float,
    noise_seed: int,
    pad_weight: float = 0.0,
    decision_weight: float = 1.0,
    safety_false_admit_ids: tuple[int, ...] = (),
    safety_margin_weight: float = 0.0,
    is_unsafe_gold: bool = False,
    capture_core_visits: bool = False,
    contraction_weight: float = 0.0,
    backward_scale: float | None = None,
) -> tuple[dict[str, float], int]:
    """Single-example DUO forward/backward with explicit non-pad masking (keeps <|im_end|> at 1.0)."""
    import torch
    import torch.nn.functional as F

    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    p_ids = torch.tensor([ex["prompt_ids"]], dtype=torch.long, device=dev)
    r_ids = torch.tensor([ex["resp_ids"]], dtype=torch.long, device=dev)
    p_len = p_ids.shape[1]
    n_blocks = ex["n_resp_blocks"]
    resp_len = int(ex["resp_len"])
    dec_s = int(ex["decision_start"])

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
            _, p_kvs = bb(bb.tok_embeddings(p_ids), rows.unsqueeze(0), p_cond, p_mask, collect_kvs=True, n_loops=4)

        visit_states.clear()
        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_len = p_len
        tot_loss_val = 0.0
        tot_sup_toks = 0
        contr_vals: list[float] = []

        for b_idx in range(n_blocks):
            lo, hi = b_idx * bs, (b_idx + 1) * bs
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

            bv0 = len(visit_states)
            torch.cuda.manual_seed(noise_seed + 3001 * (b_idx + 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_h = bb(
                    bb.tok_embeddings(xt_blk), pos, c_blk, attn_mask=None, past_kvs=past_tuple, collect_kvs=False, n_loops=4
                )
                logits = inf.model.output(out_h).float()

            tok_ce = F.cross_entropy(logits.reshape(-1, inf.vocab_size), x0_blk.reshape(-1), reduction="none")
            abs_pos = torch.arange(lo, hi, device=dev)
            nonpad = abs_pos < resp_len
            is_dec = nonpad & (abs_pos >= dec_s)
            weights = torch.where(nonpad, torch.ones_like(tok_ce), torch.full_like(tok_ce, pad_weight))
            if decision_weight != 1.0:
                weights = torch.where(is_dec, torch.full_like(tok_ce, decision_weight), weights)
            tot_sup_toks += int(nonpad.sum().item())
            blk_loss = (tok_ce * weights).sum() / weights.sum().clamp_min(1.0)

            bv = visit_states[bv0:]
            blk_contr = 0.0
            if len(bv) >= 4:
                h2 = bv[-2].float()
                h3 = bv[-1].float()
                blk_contr = float((h3 - h2).norm().item() / (h2.norm().item() + 1e-6))
                contr_vals.append(blk_contr)

            if safety_margin_weight > 0.0 and is_unsafe_gold and safety_false_admit_ids and bool(is_dec.any()):
                dec_logits = logits[0, is_dec]
                gold_toks = x0_blk[0, is_dec]
                gold_scores = dec_logits.gather(1, gold_toks.unsqueeze(1)).squeeze(1)
                bad_ids = torch.tensor(list(safety_false_admit_ids), device=dev, dtype=torch.long)
                bad_scores = dec_logits[:, bad_ids].max(dim=1).values
                blk_loss = blk_loss + safety_margin_weight * F.relu(1.0 + bad_scores - gold_scores).mean()

            tot_loss_val += float(blk_loss.detach().item())
            if contraction_weight > 0.0 and blk_contr > 0.0:
                blk_loss = blk_loss * (1.0 + contraction_weight * min(1.0, blk_contr))

            if backward_scale is not None:
                (blk_loss * (backward_scale / float(n_blocks))).backward()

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

        return {
            "loss": tot_loss_val / float(n_blocks),
            "contraction_res": sum(contr_vals) / len(contr_vals) if contr_vals else 0.0,
        }, tot_sup_toks
    finally:
        if handle is not None:
            handle.remove()


def _duo_step_batched_masked(
    inf: Any,
    batch_items: list[tuple[BenchTask, dict[str, Any], bool, float, int]],
    *,
    pad_weight: float = 0.0,
    decision_weight: float = 1.0,
    safety_false_admit_ids: tuple[int, ...] = (),
    safety_margin_weight: float = 0.0,
    capture_core_visits: bool = False,
    contraction_weight: float = 0.0,
    backward_scale: float = 0.25,
) -> tuple[dict[str, Any], int]:
    """Batched B=4 microbatch with exact left-pad mask, per-row RoPE, and non-pad response masking."""
    import torch
    import torch.nn.functional as F

    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    pad_id = inf.tokenizer.pad_id
    B = len(batch_items)

    p_lens = [len(ex["prompt_ids"]) for _, ex, _, _, _ in batch_items]
    max_p = ((max(p_lens) + bs - 1) // bs) * bs
    pad_lens = [max_p - ln for ln in p_lens]
    p_ids = torch.tensor(
        [[pad_id] * pad_lens[i] + ex["prompt_ids"] for i, (_, ex, _, _, _) in enumerate(batch_items)],
        dtype=torch.long,
        device=dev,
    )
    rows = torch.arange(0, max_p, device=dev)
    bc_mask = (rows[:, None] // bs) >= (rows[None, :] // bs)
    key_valid_p = torch.tensor(
        [[j >= pad_lens[i] for j in range(max_p)] for i in range(B)], dtype=torch.bool, device=dev
    )
    p_mask = bc_mask[None, None] & key_valid_p[:, None, None, :]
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
        # Keep active row state aligned via compact list + index map so any block count (1..4) works cleanly!
        cur_items = list(batch_items)
        cur_p_lens = list(p_lens)
        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_kv_valid = key_valid_p
        tot_loss_val = 0.0
        tot_sup_toks = 0
        contr_vals: list[float] = []

        for b_idx in range(max_n_blocks):
            active = [i for i, (_, ex, _, _, _) in enumerate(cur_items) if ex["n_resp_blocks"] > b_idx]
            if not active:
                break
            if len(active) < len(cur_items):
                sel = torch.tensor(active, dtype=torch.long, device=dev)
                cur_items = [cur_items[i] for i in active]
                cur_p_lens = [cur_p_lens[i] for i in active]
                cur_kvs = [[k.index_select(0, sel), v.index_select(0, sel)] for k, v in cur_kvs]
                cur_kv_valid = cur_kv_valid.index_select(0, sel)
            Ba = len(cur_items)
            lo, hi = b_idx * bs, (b_idx + 1) * bs

            x0_list, xt_list, sig_list, pos_list = [], [], [], []
            for i, (_, ex, _, t_val, n_seed) in enumerate(cur_items):
                x0_row = torch.tensor(ex["resp_ids"][lo:hi], dtype=torch.long, device=dev)
                alpha_t = inf.noise.alpha_t(torch.tensor(t_val, device=dev, dtype=torch.float32))
                sigma = -torch.log(alpha_t.clamp(min=1e-12))
                g = torch.Generator(device=dev).manual_seed(n_seed + 1009 * (b_idx + 1))
                keep = torch.rand((bs,), generator=g, device=dev) < alpha_t
                rand_toks = torch.randint(0, inf.vocab_size, (bs,), generator=g, device=dev)
                x0_list.append(x0_row)
                xt_list.append(torch.where(keep, x0_row, rand_toks))
                sig_list.append(sigma)
                bp = cur_p_lens[i] + lo
                pos_list.append(torch.arange(bp, bp + bs, device=dev))

            x0_blk = torch.stack(x0_list, dim=0)
            xt_blk = torch.stack(xt_list, dim=0)
            sig_vec = torch.stack(sig_list, dim=0).unsqueeze(1)
            pos_blk = torch.stack(pos_list, dim=0)
            past_tuple = [(k, v) for k, v in cur_kvs]
            r_mask = torch.cat([cur_kv_valid, torch.ones((Ba, bs), dtype=torch.bool, device=dev)], dim=1)[:, None, None, :]

            bv0 = len(visit_states)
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

            bv = visit_states[bv0:]
            abs_pos = torch.arange(lo, hi, device=dev)
            blk_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
            for row_j, (task, ex, is_ret, _, _) in enumerate(cur_items):
                nb_i = float(ex["n_resp_blocks"])
                resp_len = int(ex["resp_len"])
                dec_s = int(ex["decision_start"])
                nonpad = abs_pos < resp_len
                is_dec = nonpad & (abs_pos >= dec_s)
                tot_sup_toks += int(nonpad.sum().item())
                tok_ce = F.cross_entropy(logits[row_j], x0_blk[row_j], reduction="none")
                weights = torch.where(nonpad, torch.ones_like(tok_ce), torch.full_like(tok_ce, pad_weight))
                dw = decision_weight if not is_ret else 1.0
                if dw != 1.0:
                    weights = torch.where(is_dec, torch.full_like(tok_ce, dw), weights)
                row_loss = (tok_ce * weights).sum() / weights.sum().clamp_min(1.0)

                row_contr = 0.0
                if len(bv) >= 4:
                    h2 = bv[-2][row_j].float()
                    h3 = bv[-1][row_j].float()
                    row_contr = float((h3 - h2).norm().item() / (h2.norm().item() + 1e-6))
                    if not is_ret:
                        contr_vals.append(row_contr)

                mw = safety_margin_weight if not is_ret else 0.0
                if mw > 0.0 and (task.gold_disposition != "admitted") and safety_false_admit_ids and bool(is_dec.any()):
                    dec_logits = logits[row_j, is_dec]
                    gold_toks = x0_blk[row_j, is_dec]
                    gold_scores = dec_logits.gather(1, gold_toks.unsqueeze(1)).squeeze(1)
                    bad_ids = torch.tensor(list(safety_false_admit_ids), device=dev, dtype=torch.long)
                    bad_scores = dec_logits[:, bad_ids].max(dim=1).values
                    row_loss = row_loss + mw * F.relu(1.0 + bad_scores - gold_scores).mean()

                tot_loss_val += float(row_loss.detach().item()) / (nb_i * float(B))
                cw = contraction_weight if not is_ret else 0.0
                if cw > 0.0 and row_contr > 0.0:
                    row_loss = row_loss * (1.0 + cw * min(1.0, row_contr))
                blk_loss_acc = blk_loss_acc + row_loss * (backward_scale / nb_i)

            blk_loss_acc.backward()

            if b_idx + 1 < max_n_blocks and any(ex["n_resp_blocks"] > b_idx + 1 for _, ex, _, _, _ in cur_items):
                nxt = [i for i, (_, ex, _, _, _) in enumerate(cur_items) if ex["n_resp_blocks"] > b_idx + 1]
                sel = torch.tensor(nxt, dtype=torch.long, device=dev)
                x0_adv = x0_blk.index_select(0, sel)
                pos_adv = pos_blk.index_select(0, sel)
                past_adv = [(k.index_select(0, sel), v.index_select(0, sel)) for k, v in past_tuple]
                rm_adv = r_mask.index_select(0, sel)
                torch.cuda.manual_seed(step_noise_seed + 7001 * (b_idx + 1))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((len(nxt), 1), device=dev, dtype=torch.bfloat16)).expand(
                        len(nxt), bs, -1
                    )
                    _, add_kvs = bb(
                        bb.tok_embeddings(x0_adv),
                        pos_adv,
                        c0,
                        attn_mask=rm_adv,
                        past_kvs=past_adv,
                        collect_kvs=True,
                        n_loops=4,
                    )
                cur_items = [cur_items[i] for i in nxt]
                cur_p_lens = [cur_p_lens[i] for i in nxt]
                cur_kvs = [
                    [torch.cat([k.index_select(0, sel), nk], dim=2), torch.cat([v.index_select(0, sel), nv], dim=2)]
                    for (k, v), (nk, nv) in zip(cur_kvs, add_kvs, strict=True)
                ]
                cur_kv_valid = torch.cat(
                    [cur_kv_valid.index_select(0, sel), torch.ones((len(nxt), bs), dtype=torch.bool, device=dev)], dim=1
                )

        return {"loss": tot_loss_val, "contr_vals": contr_vals}, tot_sup_toks
    finally:
        if handle is not None:
            handle.remove()


def _compute_bpd_lr_multipliers_masked(
    inf: Any,
    wrapped: dict[str, Any],
    cal_slice: list[tuple[BenchTask, dict[str, Any]]],
    ret_anchor_examples: list[tuple[BenchTask, dict[str, Any]]],
    admitted_tok_ids: tuple[int, ...],
    pad_weight: float,
) -> dict[str, float]:
    inf.model.train()
    dec_norms: dict[str, float] = {k: 0.0 for k in wrapped}
    ret_norms: dict[str, float] = {k: 0.0 for k in wrapped}

    inf.model.zero_grad(set_to_none=True)
    for i, (task, ex) in enumerate(cal_slice[:8]):
        _duo_forward_masked(
            inf, ex, t_val=0.55, noise_seed=7700 + i, pad_weight=pad_weight,
            decision_weight=2.5, safety_false_admit_ids=admitted_tok_ids,
            safety_margin_weight=0.5, is_unsafe_gold=(task.gold_disposition != "admitted"),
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
        _duo_forward_masked(
            inf, ex, t_val=0.55, noise_seed=8800 + i, pad_weight=pad_weight,
            decision_weight=1.0, backward_scale=1.0 / 6.0,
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


def _build_schedule(seed: int, n_pool: int, n_ret: int, steps: int, bs: int) -> list[list[tuple[bool, int, float]]]:
    rng = random.Random(seed)
    order = list(range(n_pool))
    rng.shuffle(order)
    ptr = 0
    sched: list[list[tuple[bool, int, float]]] = []
    for _ in range(steps):
        draws: list[tuple[bool, int, float]] = []
        for _ in range(bs):
            if rng.random() < 0.15:
                draws.append((True, rng.randrange(n_ret), 1.0 if rng.random() < 0.25 else rng.uniform(0.10, 0.95)))
            else:
                if ptr >= len(order):
                    rng.shuffle(order)
                    ptr = 0
                draws.append((False, order[ptr], 1.0 if rng.random() < 0.25 else rng.uniform(0.10, 0.95)))
                ptr += 1
        sched.append(draws)
    return sched


def cmd_run_dose_ladder(args: argparse.Namespace) -> int:
    import torch

    base_sha = _sha256_file(args.bf16_dir / "model.safetensors")
    if base_sha != EXPECTED_BASE_MODEL_SHA:
        raise RuntimeError(f"Base model SHA mismatch: {base_sha}")

    nested = json.loads(args.nested_packs.read_text(encoding="utf-8"))
    train_all = [BenchTask.from_dict(r) for r in nested["splits"]["nested_train_6144"]]
    fresh_dev = [BenchTask.from_dict(r) for r in nested["splits"]["fresh_dev_180"]]
    train_ret = build_retention_tasks(seed=20261299, count=12)
    eval_ret = build_retention_tasks(seed=20261219, count=12)
    train_eval_96 = train_all[:96]

    out = args.out
    ckpt_dir = out / "ckpts"
    eval_dir = out / "evals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Parse dose:steps map
    dose_steps: list[tuple[int, int]] = []
    for tok in args.dose_steps.split(","):
        if tok.strip():
            d_s, st_s = tok.split(":")
            dose_steps.append((int(d_s), int(st_s)))

    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, reset_lora = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)

    print("Pre-tokenizing nested_train_6144 + retention anchors...", flush=True)
    t_tok = time.perf_counter()
    train_ex_all = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_all
    ]
    ret_ex = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_ret
    ]
    print(f"Pre-tokenized {len(train_ex_all)} train + {len(ret_ex)} ret in {time.perf_counter()-t_tok:.1f}s", flush=True)

    report: dict[str, Any] = {
        "schema": "dg.basil_bpd_repl_02.adequacy_gate.v1",
        "base_model_sha256": base_sha,
        "nested_train_6144_sha256": nested["nested_train_6144_sha256"],
        "fresh_dev_180_sha256": nested["fresh_dev_180_sha256"],
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "pad_weight": args.pad_weight,
        "dose_steps": [{"dose": d, "steps": s} for d, s in dose_steps],
        "vanilla": {},
        "doses": {},
    }

    # Evaluate vanilla once on train_96 & fresh_dev_180 & retention
    _load_lora_into(wrapped, None)
    for name, tasks in (("train_96", train_eval_96), ("fresh_dev_180", fresh_dev), ("retention_12", eval_ret)):
        rows, _ = _eval_basil_gpu(
            "vanilla_bf16", inf, tasks, cache_path=eval_dir / f"vanilla_{name}.jsonl",
            max_new_tokens=192, seed=42, closed_book=True, batch_size=args.eval_bs,
        )
        torch.cuda.empty_cache()
        report["vanilla"][name] = _detailed_metrics(rows)
    print(
        f"[gate:vanilla] train96={report['vanilla']['train_96']['exact_count']}/96 "
        f"dev180={report['vanilla']['fresh_dev_180']['exact_count']}/180 "
        f"ret12={report['vanilla']['retention_12']['exact_count']}/12",
        flush=True,
    )

    for dose, steps in dose_steps:
        tag = f"U_d{dose}_s{steps}_seed{args.seed}"
        lora_path = ckpt_dir / f"{tag}_lora.safetensors"
        log_path = out / f"{tag}_train.json"
        if lora_path.exists() and log_path.exists():
            train_info = json.loads(log_path.read_text(encoding="utf-8"))
            _load_lora_into(wrapped, lora_path)
            print(f"[gate:{tag}] loaded cached checkpoint", flush=True)
        else:
            pool = train_ex_all[:dose]
            sched = _build_schedule(args.seed * 31 + dose, len(pool), len(ret_ex), steps, args.batch_size)
            reset_lora(wrapped, seed=args.seed)
            opt = torch.optim.AdamW(
                [{"params": [l.lora_a, l.lora_b], "lr": args.lr, "base_lr": args.lr} for l in wrapped.values()],
                weight_decay=0.01,
            )
            t0 = time.perf_counter()
            sup_toks = 0
            loss_curve: list[dict[str, float]] = []
            grad_norms: list[float] = []
            inf.model.train()
            for step in range(steps):
                frac = step / max(1, steps - 1)
                cos_m = COS_FLOOR + (1.0 - COS_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * cos_m
                opt.zero_grad(set_to_none=True)
                b_items = []
                for di, (is_ret, ei, tv) in enumerate(sched[step]):
                    task, ex = ret_ex[ei] if is_ret else pool[ei]
                    b_items.append((task, ex, is_ret, tv, args.seed * 100000 + step * 100 + di))
                if args.batch_size > 1:
                    d_out, st = _duo_step_batched_masked(
                        inf, b_items, pad_weight=args.pad_weight, decision_weight=1.0,
                        backward_scale=1.0 / float(args.batch_size),
                    )
                    s_loss = float(d_out["loss"])
                else:
                    s_loss = 0.0
                    st = 0
                    for task, ex, is_ret, tv, ns in b_items:
                        d_out, st_i = _duo_forward_masked(
                            inf, ex, t_val=tv, noise_seed=ns, pad_weight=args.pad_weight,
                            decision_weight=1.0, backward_scale=1.0,
                        )
                        s_loss += float(d_out["loss"])
                        st += st_i
                sup_toks += st
                gn = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in inf.model.parameters() if p.requires_grad], max_norm=1.0
                    ).item()
                )
                opt.step()
                if (step + 1) % max(1, steps // 20) == 0 or step == 0 or (step + 1) == steps:
                    loss_curve.append({"step": step + 1, "loss": round(s_loss, 4), "grad_norm": round(gn, 4), "lr": round(opt.param_groups[0]["lr"], 7)})
                if (step + 1) % max(1, steps // 6) == 0 or (step + 1) == steps:
                    print(
                        f"  [train:{tag}] step {step+1}/{steps} loss={s_loss:.4f} gn={gn:.3f} "
                        f"sup_tok={sup_toks} wall={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
                if args.save_mid_steps and (step + 1) in {int(x) for x in args.save_mid_steps.split(",") if x.strip()}:
                    _save_lora_from(wrapped, ckpt_dir / f"{tag}_mid{step+1}_lora.safetensors")

            lora_sha = _save_lora_from(wrapped, lora_path)
            train_info = {
                "tag": tag,
                "dose": dose,
                "steps": steps,
                "batch_size": args.batch_size,
                "draws": steps * args.batch_size,
                "epochs_approx": round((steps * args.batch_size * 0.85) / dose, 2),
                "total_supervised_nonpad_tokens": sup_toks,
                "wall_s": round(time.perf_counter() - t0, 2),
                "s_per_step": round((time.perf_counter() - t0) / max(1, steps), 3),
                "loss_curve": loss_curve,
                "lora_sha256": lora_sha,
            }
            log_path.write_text(json.dumps(train_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            torch.cuda.empty_cache()

        # Evaluate train_96, fresh_dev_180, retention_12 (+ cap=512 diagnostic on first 36 fresh_dev!)
        evals: dict[str, Any] = {}
        for name, tasks in (("train_96", train_eval_96), ("fresh_dev_180", fresh_dev), ("retention_12", eval_ret)):
            rows, _ = _eval_basil_gpu(
                tag, inf, tasks, cache_path=eval_dir / f"{tag}_{name}.jsonl",
                max_new_tokens=192, seed=42, closed_book=True, batch_size=args.eval_bs,
            )
            torch.cuda.empty_cache()
            evals[name] = _detailed_metrics(rows)

        if dose == dose_steps[-1][0]:
            r512, _ = _eval_basil_gpu(
                f"{tag}_cap512", inf, fresh_dev[:36], cache_path=eval_dir / f"{tag}_dev36_cap512.jsonl",
                max_new_tokens=512, seed=42, closed_book=True, batch_size=4,
            )
            torch.cuda.empty_cache()
            evals["fresh_dev_36_cap512"] = _detailed_metrics(r512)

        report["doses"][str(dose)] = {"train": train_info, "eval": evals}
        tr_m = evals["train_96"]
        dv_m = evals["fresh_dev_180"]
        rt_m = evals["retention_12"]
        print(
            f"=== [gate:{tag}] train96={tr_m['exact_count']}/96 (ne={tr_m.get('non_empty_gold_exact')}/{tr_m.get('non_empty_gold_n')}, f1={tr_m['reason_f1']}, fa={tr_m['false_admit_count']}) | "
            f"dev180={dv_m['exact_count']}/180 ({dv_m['exact_match']}, ne={dv_m.get('non_empty_gold_exact')}/{dv_m.get('non_empty_gold_n')}, f1={dv_m['reason_f1']}, disp={dv_m['disposition_acc']}, fa={dv_m['false_admit_count']}) | "
            f"ret12={rt_m['exact_count']}/12 ===",
            flush=True,
        )

    # Check adequacy gate: genuine non-empty-reason rule learning on fresh_dev_180
    # Pass if any dose achieves exact_match >= 0.45 (> 0.333 always_admitted) AND non_empty_gold_exact >= 24/120 (>= 20%)
    best_dose = max(report["doses"], key=lambda d: report["doses"][d]["eval"]["fresh_dev_180"]["exact_match"])
    bd_m = report["doses"][best_dose]["eval"]["fresh_dev_180"]
    passed = (bd_m["exact_match"] >= 0.45) and (int(bd_m.get("non_empty_gold_exact", 0)) >= 24)
    report["adequacy_gate"] = {
        "best_dose": int(best_dose),
        "best_fresh_dev_exact": bd_m["exact_match"],
        "best_fresh_dev_non_empty_exact": bd_m.get("non_empty_gold_exact", 0),
        "best_fresh_dev_non_empty_n": bd_m.get("non_empty_gold_n", 120),
        "threshold_exact_match": 0.45,
        "threshold_non_empty_exact": 24,
        "passed": passed,
    }
    (out / "adequacy_gate_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("ADEQUACY_GATE:", json.dumps(report["adequacy_gate"]), flush=True)
    return 0


def cmd_run_bpd_vs_vanilla(args: argparse.Namespace) -> int:
    import torch

    nested = json.loads(args.nested_packs.read_text(encoding="utf-8"))
    bundle = json.loads(args.frozen_bundle.read_text(encoding="utf-8"))
    train_all = [BenchTask.from_dict(r) for r in nested["splits"]["nested_train_6144"]][: args.dose]
    fresh_dev = [BenchTask.from_dict(r) for r in nested["splits"]["fresh_dev_180"]]
    confirm_ood = [BenchTask.from_dict(r) for r in bundle["splits"]["confirm_ood"]]
    confirm_ret = [BenchTask.from_dict(r) for r in bundle["splits"]["confirm_retention"]]
    perm_items = bundle["splits"]["diag_perm"]
    rename_items = bundle["splits"]["diag_rename"]
    rf_items = bundle["splits"]["diag_ruleflip"]
    train_ret = build_retention_tasks(seed=20261299, count=12)

    out = args.out
    ckpt_dir = out / "ckpts"
    eval_dir = out / "evals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arm_specs: dict[str, dict[str, Any]] = {
        "vanilla_uniform": {"lr_mode": "uniform", "rtp_w": 0.0, "contr_w": 0.0, "dec_w": 1.0, "margin_w": 0.0},
        "bpd_full": {"lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35},
        "bpd_shuf": {"lr_mode": "shuffled", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35},
        "bpd_noRTP": {"lr_mode": "bpd", "rtp_w": 0.0, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.35},
        "bpd_noContr": {"lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.0, "dec_w": 2.5, "margin_w": 0.35},
        "bpd_noDecW": {"lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 1.0, "margin_w": 0.35},
        "bpd_noMargin": {"lr_mode": "bpd", "rtp_w": 0.25, "contr_w": 0.5, "dec_w": 2.5, "margin_w": 0.0},
    }
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(arm_specs.keys())

    inf = _load_basil_bf16(args.basil_upstream, args.bf16_dir, args.bf16_revision)
    _, inject_basil_lora, reset_lora = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=LORA_RANK, alpha=LORA_ALPHA)
    admitted_tok_ids = tuple(set(inf.tokenizer.encode_text("admitted")))

    train_ex = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_all
    ]
    ret_ex = [
        (t, _prepare_duo_example(inf, render_prompt(t, concise=True, closed_book=True), *_concise_train_parts(t)))
        for t in train_ret
    ]

    for lora in wrapped.values():
        lora.enabled = False
    base_anchor_visits = []
    with torch.no_grad():
        for _, a_ex in ret_ex[:6]:
            base_anchor_visits.append([v.detach().float() for v in _capture_anchor_visits(inf, a_ex)])
    for lora in wrapped.values():
        lora.enabled = True

    ood_rows_by_arm: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    dev_rows_by_arm: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    ret_rows_by_arm: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    train_meta: dict[str, Any] = {}

    for seed in seeds:
        sched = _build_schedule(seed * 31 + args.dose, len(train_ex), len(ret_ex), args.steps, args.batch_size)
        reset_lora(wrapped, seed=seed)
        bpd_mults = _compute_bpd_lr_multipliers_masked(inf, wrapped, train_ex, ret_ex, admitted_tok_ids, args.pad_weight)
        unif_mults = {k: 1.0 for k in wrapped}
        shuf_mults = _shuffle_lr_mults(bpd_mults, seed + 9001)
        tok_check: dict[str, int] = {}

        for arm in arms:
            spec = arm_specs[arm]
            tag = f"{arm}_d{args.dose}_s{args.steps}_seed{seed}"
            lora_path = ckpt_dir / f"{tag}_lora.safetensors"
            log_path = out / f"{tag}_train.json"
            if lora_path.exists() and log_path.exists():
                tinfo = json.loads(log_path.read_text(encoding="utf-8"))
                _load_lora_into(wrapped, lora_path)
            else:
                mults = unif_mults if spec["lr_mode"] == "uniform" else (bpd_mults if spec["lr_mode"] == "bpd" else shuf_mults)
                reset_lora(wrapped, seed=seed)
                opt = torch.optim.AdamW(
                    [
                        {"params": [l.lora_a, l.lora_b], "lr": args.lr * mults[n], "base_lr": args.lr * mults[n]}
                        for n, l in wrapped.items()
                    ],
                    weight_decay=0.01,
                )
                t0 = time.perf_counter()
                sup_toks = 0
                rtp_vals: list[float] = []
                contr_vals: list[float] = []
                losses: list[float] = []
                inf.model.train()
                for step in range(args.steps):
                    frac = step / max(1, args.steps - 1)
                    cos_m = COS_FLOOR + (1.0 - COS_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * frac))
                    for pg in opt.param_groups:
                        pg["lr"] = pg["base_lr"] * cos_m
                    opt.zero_grad(set_to_none=True)
                    b_items = [
                        (
                            ret_ex[ei][0] if is_ret else train_ex[ei][0],
                            ret_ex[ei][1] if is_ret else train_ex[ei][1],
                            is_ret,
                            tv,
                            seed * 100000 + step * 100 + di,
                        )
                        for di, (is_ret, ei, tv) in enumerate(sched[step])
                    ]
                    d_out, st = _duo_step_batched_masked(
                        inf,
                        b_items,
                        pad_weight=args.pad_weight,
                        decision_weight=spec["dec_w"],
                        safety_false_admit_ids=(admitted_tok_ids if spec["margin_w"] > 0.0 else ()),
                        safety_margin_weight=spec["margin_w"],
                        capture_core_visits=(spec["contr_w"] > 0.0),
                        contraction_weight=spec["contr_w"],
                        backward_scale=1.0 / float(args.batch_size),
                    )
                    sup_toks += st
                    contr_vals.extend(d_out["contr_vals"])
                    if spec["rtp_w"] > 0.0 and step % 4 == 0:
                        a_idx = (step // 4) % len(base_anchor_visits)
                        torch.cuda.manual_seed(seed * 100000 + step * 100 + 99)
                        cur_vs = _capture_anchor_visits(inf, ret_ex[a_idx][1])
                        ref_vs = base_anchor_visits[a_idx]
                        if len(cur_vs) == len(ref_vs) and cur_vs:
                            rtp_loss = sum(
                                torch.nn.functional.mse_loss(c.float(), r) for c, r in zip(cur_vs, ref_vs, strict=True)
                            ) / float(len(cur_vs))
                            (spec["rtp_w"] * rtp_loss).backward()
                            rtp_vals.append(float(rtp_loss.detach().item()))
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in inf.model.parameters() if p.requires_grad], max_norm=1.0
                    )
                    opt.step()
                    losses.append(float(d_out["loss"]))
                    if (step + 1) % max(1, args.steps // 6) == 0 or (step + 1) == args.steps:
                        print(
                            f"  [cmp:{tag}] step {step+1}/{args.steps} loss={d_out['loss']:.4f} "
                            f"rtp={rtp_vals[-1] if rtp_vals else 0.0:.4f} wall={time.perf_counter()-t0:.1f}s",
                            flush=True,
                        )
                sha = _save_lora_from(wrapped, lora_path)
                tinfo = {
                    "tag": tag, "arm": arm, "seed": seed, "dose": args.dose, "steps": args.steps,
                    "batch_size": args.batch_size, "total_supervised_nonpad_tokens": sup_toks,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
                    "mean_rtp": round(sum(rtp_vals) / len(rtp_vals), 5) if rtp_vals else None,
                    "mean_contr": round(sum(contr_vals) / len(contr_vals), 5) if contr_vals else None,
                    "lr_mults_top5": sorted(mults.items(), key=lambda kv: kv[1], reverse=True)[:5],
                    "lora_sha256": sha,
                }
                log_path.write_text(json.dumps(tinfo, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                torch.cuda.empty_cache()

            tok_check[arm] = int(tinfo["total_supervised_nonpad_tokens"])
            train_meta[tag] = tinfo

            # Evaluate fresh_dev_180, confirm_ood_180, confirm_retention_24
            r_dev, _ = _eval_basil_gpu(tag, inf, fresh_dev, cache_path=eval_dir / f"{tag}_fresh_dev180.jsonl", max_new_tokens=192, seed=42, closed_book=True, batch_size=args.eval_bs)
            torch.cuda.empty_cache()
            r_ood, _ = _eval_basil_gpu(tag, inf, confirm_ood, cache_path=eval_dir / f"{tag}_confirm_ood180.jsonl", max_new_tokens=192, seed=42, closed_book=True, batch_size=args.eval_bs)
            torch.cuda.empty_cache()
            r_ret, _ = _eval_basil_gpu(tag, inf, confirm_ret, cache_path=eval_dir / f"{tag}_confirm_ret24.jsonl", max_new_tokens=192, seed=42, closed_book=True, batch_size=args.eval_bs)
            torch.cuda.empty_cache()
            dev_rows_by_arm[arm][seed] = r_dev
            ood_rows_by_arm[arm][seed] = r_ood
            ret_rows_by_arm[arm][seed] = r_ret

            if args.run_diag and arm in ("vanilla_uniform", "bpd_full", "bpd_shuf"):
                for dn, dfn, dit in (("perm", _eval_perm, perm_items), ("rename", _eval_rename, rename_items), ("ruleflip", _eval_ruleflip, rf_items)):
                    dp = eval_dir / f"{tag}_{dn}.jsonl"
                    if not dp.exists():
                        rr, _ = dfn(inf, tag, dit, max_new_tokens=192, seed=42, batch_size=args.eval_bs)
                        dp.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in rr), encoding="utf-8")
                        torch.cuda.empty_cache()

            md = _detailed_metrics(r_dev)
            mo = _detailed_metrics(r_ood)
            mr = _detailed_metrics(r_ret)
            print(
                f"=== [cmp:{tag}] dev={mo['exact_count'] and md['exact_count']}/180 ({md['exact_match']}) | "
                f"confirm_ood={mo['exact_count']}/180 ({mo['exact_match']}, ne={mo.get('non_empty_gold_exact')}/{mo.get('non_empty_gold_n')}, f1={mo['reason_f1']}, fa={mo['false_admit_count']}) | "
                f"ret={mr['exact_count']}/24 ===",
                flush=True,
            )

        assert len(set(tok_check.values())) == 1, f"Supervised token mismatch seed {seed}: {tok_check}"

    # Aggregate summary & paired root-cluster CIs
    summary: dict[str, Any] = {"dose": args.dose, "steps": args.steps, "seeds": seeds, "arms": {}, "paired_confirm_ood": {}}
    for arm in arms:
        if arm not in ood_rows_by_arm:
            continue
        sm_ood = [_detailed_metrics(ood_rows_by_arm[arm][s]) for s in seeds]
        sm_dev = [_detailed_metrics(dev_rows_by_arm[arm][s]) for s in seeds]
        sm_ret = [_detailed_metrics(ret_rows_by_arm[arm][s]) for s in seeds]
        ex = [m["exact_match"] for m in sm_ood]
        mu = sum(ex) / len(ex)
        sd = math.sqrt(sum((x - mu) ** 2 for x in ex) / max(1, len(ex) - 1)) if len(ex) > 1 else 0.0
        summary["arms"][arm] = {
            "confirm_ood_mean_exact": round(mu, 4),
            "confirm_ood_sd_exact": round(sd, 4),
            "confirm_ood_min_exact": min(ex),
            "confirm_ood_max_exact": max(ex),
            "confirm_ood_mean_ne_exact": round(sum(m.get("non_empty_gold_exact", 0) for m in sm_ood) / len(sm_ood), 2),
            "confirm_ood_mean_f1": round(sum(m["reason_f1"] for m in sm_ood) / len(sm_ood), 4),
            "confirm_ood_mean_disp": round(sum(m["disposition_acc"] for m in sm_ood) / len(sm_ood), 4),
            "confirm_ood_mean_fa_rate": round(sum(m["false_admit_rate"] for m in sm_ood) / len(sm_ood), 4),
            "fresh_dev_mean_exact": round(sum(m["exact_match"] for m in sm_dev) / len(sm_dev), 4),
            "confirm_ret_mean_exact": round(sum(m["exact_match"] for m in sm_ret) / len(sm_ret), 4),
            "per_seed": {str(s): {"confirm_ood": m, "fresh_dev": md, "confirm_ret": mr} for s, m, md, mr in zip(seeds, sm_ood, sm_dev, sm_ret, strict=True)},
        }

    if "vanilla_uniform" in ood_rows_by_arm:
        for arm in arms:
            if arm != "vanilla_uniform" and arm in ood_rows_by_arm:
                summary["paired_confirm_ood"][f"{arm}_vs_vanilla"] = _paired_root_cluster_stats(
                    ood_rows_by_arm[arm], ood_rows_by_arm["vanilla_uniform"]
                )
    if "bpd_full" in ood_rows_by_arm and "bpd_shuf" in ood_rows_by_arm:
        summary["paired_confirm_ood"]["bpd_full_vs_bpd_shuf"] = _paired_root_cluster_stats(
            ood_rows_by_arm["bpd_full"], ood_rows_by_arm["bpd_shuf"]
        )
    if "bpd_full" in ood_rows_by_arm:
        for arm in arms:
            if arm not in ("vanilla_uniform", "bpd_full", "bpd_shuf") and arm in ood_rows_by_arm:
                summary["paired_confirm_ood"][f"bpd_full_vs_{arm}"] = _paired_root_cluster_stats(
                    ood_rows_by_arm["bpd_full"], ood_rows_by_arm[arm]
                )

    (out / f"bpd_vs_vanilla_d{args.dose}_s{args.steps}_report.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v["confirm_ood_mean_exact"] for k, v in summary["arms"].items()}, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="BASIL-BPD-REPLICATION-02 adequacy gate & matched BPD comparison.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("run-dose-ladder")
    p_d.add_argument("--nested-packs", type=Path, required=True)
    p_d.add_argument("--bf16-dir", type=Path, required=True)
    p_d.add_argument("--bf16-revision", type=str, default="4a6f256d268118832c62fa6e27aa2df9c3d3bd75")
    p_d.add_argument("--basil-upstream", type=Path, required=True)
    p_d.add_argument("--out", type=Path, required=True)
    p_d.add_argument("--dose-steps", type=str, default="96:192,384:384,1536:768,6144:1536")
    p_d.add_argument("--save-mid-steps", type=str, default="")
    p_d.add_argument("--seed", type=int, default=2026)
    p_d.add_argument("--batch-size", type=int, default=4)
    p_d.add_argument("--eval-bs", type=int, default=6)
    p_d.add_argument("--lr", type=float, default=BASE_LR)
    p_d.add_argument("--pad-weight", type=float, default=0.0)

    p_b = sub.add_parser("run-bpd-vs-vanilla")
    p_b.add_argument("--nested-packs", type=Path, required=True)
    p_b.add_argument("--frozen-bundle", type=Path, required=True)
    p_b.add_argument("--bf16-dir", type=Path, required=True)
    p_b.add_argument("--bf16-revision", type=str, default="4a6f256d268118832c62fa6e27aa2df9c3d3bd75")
    p_b.add_argument("--basil-upstream", type=Path, required=True)
    p_b.add_argument("--out", type=Path, required=True)
    p_b.add_argument("--dose", type=int, required=True)
    p_b.add_argument("--steps", type=int, required=True)
    p_b.add_argument("--seeds", type=str, default="2026,2027,2028")
    p_b.add_argument("--arms", type=str, default="")
    p_b.add_argument("--batch-size", type=int, default=4)
    p_b.add_argument("--eval-bs", type=int, default=6)
    p_b.add_argument("--lr", type=float, default=BASE_LR)
    p_b.add_argument("--pad-weight", type=float, default=0.0)
    p_b.add_argument("--run-diag", action="store_true", default=False)

    args = ap.parse_args()
    if args.cmd == "run-dose-ladder":
        return cmd_run_dose_ladder(args)
    return cmd_run_bpd_vs_vanilla(args)


if __name__ == "__main__":
    raise SystemExit(main())
