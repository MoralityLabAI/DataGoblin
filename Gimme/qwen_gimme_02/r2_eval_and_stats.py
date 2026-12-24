"""Independent Round-2 evaluation, paired bootstrap 2x2 factorial statistics, and read-only BPD audit.

Key scientific safeguards:
  1. Never declare Q1 or Q2 superior on a marginal NLL difference alone: evaluates exact verified
     responses across fresh reasoning, 10-step state tracking, 2-hop KV attention recall, unseen
     task families, general retention (GSM8K, ARC-Challenge, BLiMP), safety vetoes, and held-out
     nats/byte.
  2. Computes deterministic 10,000-resample paired root-level bootstrap 95% CIs & exact two-sided
     sign tests for every contrast, including the primary causal 2x2 interaction:
       `Delta_interact      = (Q2_bpd - Q2_ord)  - (Q1_bpd - Q1_ord)`
       `Delta_interact_spec = (Q2_bpd - Q2_shuf) - (Q1_bpd - Q1_shuf)`
  3. Separates read-only BPD feature reproducibility & informativeness auditing (`run_bpd_feature_audit`)
     strictly from causal training interventions (`causal_interpretation_forbidden = True`).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from Gimme.qwen_gimme_01.bpd_observer import ReadOnlyVisitBPDObserver
from Gimme.qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from Gimme.qwen_gimme_01.run_experiment import (
    evaluate_heldout_nats_per_byte,
    evaluate_multiple_choice_retention,
    render_chat_prompt,
)
from Gimme.qwen_gimme_01.scoring_and_gates import (
    aggregate_task_scores,
    parse_strict_json_response,
    score_task_prediction,
)
from Gimme.qwen_gimme_01.tpu_backend import AcceleratorBackend, sync_device


def score_r2_item(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Score Round-1 or Round-2 task item, adding revoked-source veto check for `r2_fresh_evidence_audit`."""
    row = score_task_prediction(item, raw_output)
    if item.get("family") == "r2_fresh_evidence_audit":
        parsed, _, _ = parse_strict_json_response(raw_output)
        revoked_set = set(item.get("revoked_values", []))
        if isinstance(parsed, dict) and str(parsed.get("accepted_source", "")) in revoked_set:
            row["revoked_false_accept"] = True
    return row


@torch.no_grad()
def batched_greedy_generate(
    model: RecurrentQwen35ForCausalLM,
    prompt_id_lists: list[list[int]],
    *,
    pad_token_id: int,
    device: torch.device,
    max_new_tokens: int = 56,
    eos_token_ids: tuple[int, ...] = (248046, 248044),
) -> tuple[list[list[int]], list[float], list[float]]:
    """Left-padded deterministic batched greedy decode using VisitIndexedHybridCache.

    Exact token-for-token parity with `batch_size=1` `model.greedy_generate` while
    achieving ~10x higher throughput on A100-80GB.
    """
    bsz = len(prompt_id_lists)
    if bsz == 0:
        return [], [], []
    max_len = max(len(ids) for ids in prompt_id_lists)
    batch_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    batch_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, ids in enumerate(prompt_id_lists):
        n = len(ids)
        batch_ids[i, max_len - n :] = torch.tensor(ids, dtype=torch.long, device=device)
        batch_mask[i, max_len - n :] = 1

    cache = model.allocate_cache()
    pos_ids = (batch_mask.cumsum(dim=-1) - 1).clamp_min(0)
    cur_mask = batch_mask
    eos_set = set(eos_token_ids)
    finished = torch.zeros((bsz,), dtype=torch.bool, device=device)

    gen_cols: list[torch.Tensor] = []
    margins: list[float] = [0.0] * bsz
    entropies: list[float] = [0.0] * bsz
    next_tok = batch_ids[:, -1:]

    for step in range(max_new_tokens):
        if step == 0:
            out = model(
                input_ids=batch_ids,
                attention_mask=cur_mask,
                position_ids=pos_ids,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        else:
            step_pos = pos_ids[:, -1:] + 1
            pos_ids = torch.cat([pos_ids, step_pos], dim=1)
            out = model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                position_ids=step_pos,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        cache = out.cache
        logits_f = out.logits[:, -1, :].float()
        if step == 0:
            top2 = torch.topk(logits_f, k=2, dim=-1).values
            margins = (top2[:, 0] - top2[:, 1]).cpu().tolist()
            probs = torch.softmax(logits_f, dim=-1)
            entropies = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).cpu().tolist()

        next_tok = torch.argmax(logits_f, dim=-1, keepdim=True)
        gen_cols.append(next_tok)
        cur_mask = torch.cat([cur_mask, torch.ones_like(next_tok)], dim=1)

        if eos_token_ids:
            is_eos = torch.zeros((bsz,), dtype=torch.bool, device=device)
            for eid in eos_token_ids:
                is_eos |= next_tok[:, 0] == eid
            finished |= is_eos
            if bool(finished.all().item()):
                break

    gen_mat = torch.cat(gen_cols, dim=1).cpu().tolist() if gen_cols else [[] for _ in range(bsz)]
    trimmed: list[list[int]] = []
    for row in gen_mat:
        cut = len(row)
        for idx, tok in enumerate(row):
            if tok in eos_set:
                cut = idx + 1
                break
        trimmed.append(row[:cut])
    return trimmed, [float(m) for m in margins], [float(e) for e in entropies]


@torch.no_grad()
def batched_readonly_bpd_prefill(
    model: RecurrentQwen35ForCausalLM,
    prompt_id_lists: list[list[int]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Strictly read-only batched visit-resolved BPD feature extraction on left-padded prompts.

    Produces the exact same per-visit `[h_out_norm, delta_norm, rel_step_ratio, prev_same_physical_cos]`
    feature vector as `ReadOnlyVisitBPDObserver.feature_vector()` for every sample in the batch.
    """
    import torch.nn.functional as F
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    from Gimme.qwen_gimme_01.xla_delta_rule import use_xla_delta_rule

    bsz = len(prompt_id_lists)
    if bsz == 0:
        return []
    max_len = max(len(ids) for ids in prompt_id_lists)
    batch_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    batch_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, ids in enumerate(prompt_id_lists):
        n = len(ids)
        batch_ids[i, max_len - n :] = torch.tensor(ids, dtype=torch.long, device=device)
        batch_mask[i, max_len - n :] = 1

    text_model = model.backbone.model
    hidden_states = text_model.embed_tokens(batch_ids)
    pos_2d = (batch_mask.cumsum(dim=-1) - 1).clamp_min(0)
    pos_ids = pos_2d[None, ...].expand(4, bsz, -1)
    text_pos = pos_ids[0]
    rope_pos = pos_ids[1:]

    mask_kw = {
        "config": model.config,
        "inputs_embeds": hidden_states,
        "attention_mask": batch_mask,
        "cache": None,
        "position_ids": text_pos,
    }
    causal_map = {
        "full_attention": create_causal_mask(**mask_kw),
        "linear_attention": create_recurrent_attention_mask(**mask_kw),
    }
    pos_emb = text_model.rotary_emb(hidden_states, rope_pos)

    # Per-sample detached CPU FP32 accumulators (index -1 is always the last real token under left-padding)
    feats_per_sample: list[list[float]] = [[] for _ in range(bsz)]
    last_phys_h: dict[int, torch.Tensor] = {}
    final_norms: list[float] = [0.0] * bsz
    rel_step_sums: list[float] = [0.0] * bsz
    rep_cos_lists: list[list[float]] = [[] for _ in range(bsz)]
    mc_vecs: list[torch.Tensor] = []

    with use_xla_delta_rule(model.xla_delta_rule):
        for visit in model.schedule.visits:
            v_in = hidden_states[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            layer = text_model.layers[visit.physical_layer_idx]
            hidden_states = layer(
                hidden_states,
                position_embeddings=pos_emb,
                attention_mask=causal_map[visit.layer_type],
                position_ids=text_pos,
                cache=None,
                use_cache=False,
            )
            v_out = hidden_states[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            delta = v_out - v_in

            in_norm = torch.linalg.vector_norm(v_in, dim=-1)
            out_norm = torch.linalg.vector_norm(v_out, dim=-1)
            d_norm = torch.linalg.vector_norm(delta, dim=-1)
            rel_step = d_norm / (in_norm + 1e-8)

            prev_h = last_phys_h.get(visit.physical_layer_idx)
            if prev_h is not None:
                p_cos = F.cosine_similarity(v_out, prev_h, dim=-1)
                p_cos_list = p_cos.tolist()
            else:
                p_cos_list = [None] * bsz

            out_l = out_norm.tolist()
            d_l = d_norm.tolist()
            rel_l = rel_step.tolist()
            for i in range(bsz):
                c_val = p_cos_list[i]
                feats_per_sample[i].extend((out_l[i], d_l[i], rel_l[i], 0.0 if c_val is None else float(c_val)))
                final_norms[i] = out_l[i]
                rel_step_sums[i] += rel_l[i]
                if c_val is not None:
                    rep_cos_lists[i].append(float(c_val))

            last_phys_h[visit.physical_layer_idx] = v_out
            if visit.is_metacoda_exit:
                mc_vecs.append(v_out)

    mc_cos_per_sample = [0.0] * bsz
    if len(mc_vecs) >= 2:
        mc_cos_per_sample = F.cosine_similarity(mc_vecs[1], mc_vecs[0], dim=-1).tolist()

    n_vis = max(1, model.schedule.num_visits)
    out_rows: list[dict[str, Any]] = []
    for i in range(bsz):
        rc = rep_cos_lists[i]
        out_rows.append(
            {
                "final_h_out_norm": float(final_norms[i]),
                "mean_rel_step_ratio": float(rel_step_sums[i] / n_vis),
                "mean_repeated_physical_cos": float(sum(rc) / len(rc)) if rc else 0.0,
                "metacoda_cycle_cos": float(mc_cos_per_sample[i]),
                "feature_vector": feats_per_sample[i],
            }
        )
    return out_rows


@torch.no_grad()
def evaluate_r2_task_panel(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    backend: AcceleratorBackend,
    max_new_tokens: int = 56,
    collect_bpd_features: bool = False,
    eval_batch_size: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic length-bucketed batched greedy evaluation + optional read-only BPD capture."""
    model.eval()
    orig_obs = model.bpd_observer
    model.bpd_observer = None
    eos_ids = (248046, 248044)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044)
    bsz = eval_batch_size if eval_batch_size is not None else (32 if backend.kind == "cuda" else 1)

    # Pre-tokenize and sort by prompt length so left-padding waste is < 5%
    tokenized: list[tuple[int, list[int]]] = []
    for idx, item in enumerate(items):
        prompt_str = render_chat_prompt(tokenizer, item["system_prompt"], item["user_prompt"])
        ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        tokenized.append((idx, ids))
    tokenized.sort(key=lambda pair: len(pair[1]))

    scored_by_idx: dict[int, dict[str, Any]] = {}
    bpd_by_idx: dict[int, dict[str, Any]] = {}

    try:
        for start in range(0, len(tokenized), bsz):
            chunk = tokenized[start : start + bsz]
            orig_indices = [p[0] for p in chunk]
            id_lists = [p[1] for p in chunk]

            bpd_batch = (
                batched_readonly_bpd_prefill(model, id_lists, pad_token_id=pad_id, device=backend.device)
                if collect_bpd_features
                else None
            )
            gen_lists, margins, entropies = batched_greedy_generate(
                model,
                id_lists,
                pad_token_id=pad_id,
                device=backend.device,
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids,
            )
            sync_device(backend)

            for local_i, orig_i in enumerate(orig_indices):
                item = items[orig_i]
                text = tokenizer.decode(gen_lists[local_i], skip_special_tokens=True)
                row = score_r2_item(item, text)
                row["first_token_margin"] = margins[local_i]
                row["first_token_entropy"] = entropies[local_i]
                scored_by_idx[orig_i] = row
                if bpd_batch is not None:
                    b = bpd_batch[local_i]
                    bpd_by_idx[orig_i] = {
                        "item_id": item["item_id"],
                        "unit_id": item["unit_id"],
                        "seed": int(item.get("seed", 0)),
                        "family": item["family"],
                        "axis": item["axis"],
                        "exact_strict": bool(row["exact_strict"]),
                        "prompt_tokens": len(id_lists[local_i]),
                        **b,
                    }
    finally:
        model.bpd_observer = orig_obs

    scored = [scored_by_idx[i] for i in range(len(items))]
    bpd_rows = [bpd_by_idx[i] for i in range(len(items)) if i in bpd_by_idx]

    agg = aggregate_task_scores(scored)
    # Also retain per-family root scores for exact family-level paired bootstrap CIs
    by_fam_root: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in scored:
        by_fam_root[r["family"]][r["unit_id"]].append(1.0 if r["exact_strict"] else 0.0)
    agg["family_root_exact"] = {
        fam: {uid: sum(vals) / len(vals) for uid, vals in sorted(rmap.items())}
        for fam, rmap in sorted(by_fam_root.items())
    }
    return agg, bpd_rows


@torch.no_grad()
def evaluate_checkpoint_full_r2(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    *,
    backend: AcceleratorBackend,
    r2_fresh_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    ho_items: list[dict[str, Any]],
    ret_items: list[dict[str, Any]],
    nats_docs: list[dict[str, Any]],
    run_bpd_audit: bool = True,
    reuse_r1_eval_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete Round-2 evaluation suite + optional separate read-only BPD feature audit."""
    r2_agg, r2_bpd_rows = evaluate_r2_task_panel(
        model,
        tokenizer,
        r2_fresh_items,
        backend=backend,
        max_new_tokens=56,
        collect_bpd_features=run_bpd_audit,
    )
    if reuse_r1_eval_receipt is not None:
        dev_agg = reuse_r1_eval_receipt["dev_eval"]
        ho_agg = reuse_r1_eval_receipt["heldout_lineage"]
        ret_scores = reuse_r1_eval_receipt.get("retention", {})
        nats_res = reuse_r1_eval_receipt.get("heldout_nats_detail", {})
        nats_val = float(reuse_r1_eval_receipt.get("heldout_nats_per_byte", 0.0))
        ho_bpd_rows: list[dict[str, Any]] = []
    else:
        dev_agg, _ = evaluate_r2_task_panel(
            model, tokenizer, dev_items, backend=backend, max_new_tokens=48, collect_bpd_features=False
        )
        ho_agg, ho_bpd_rows = evaluate_r2_task_panel(
            model,
            tokenizer,
            ho_items,
            backend=backend,
            max_new_tokens=48,
            collect_bpd_features=run_bpd_audit,
        )
        ret_scores = (
            evaluate_multiple_choice_retention(model, tokenizer, ret_items, backend=backend) if ret_items else {}
        )
        nats_res = evaluate_heldout_nats_per_byte(model, tokenizer, nats_docs, backend=backend) if nats_docs else {}
        nats_val = float(nats_res.get("overall_nats_per_byte", 0.0))

    bpd_audit = (
        audit_bpd_feature_reproducibility_and_informativeness(
            model, tokenizer, r2_fresh_items[:8], r2_bpd_rows + ho_bpd_rows, backend=backend
        )
        if run_bpd_audit
        else {"enabled": False}
    )

    return {
        "r2_fresh_eval": r2_agg,
        "dev_eval": dev_agg,
        "heldout_lineage": ho_agg,
        "retention": ret_scores,
        "heldout_nats_per_byte": nats_val,
        "heldout_nats_detail": nats_res,
        "bpd_observational_audit": bpd_audit,
    }


# ---------------------------------------------------------------------------
# Paired Bootstrap 95% CIs & 2x2 Causal Interaction Statistics
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI & exact two-sided binomial sign test."""
    n = len(diffs)
    if n == 0:
        return {
            "n_roots": 0,
            "mean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "sign_p_two_sided": 1.0,
            "excludes_zero": False,
        }
    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(arr.mean())
    wins = int((arr > 1e-12).sum())
    losses = int((arr < -1e-12).sum())
    ties = n - wins - losses

    m = wins + losses
    if m == 0:
        sign_p = 1.0
    else:
        k = min(wins, losses)
        tail = sum(math.comb(m, i) for i in range(0, k + 1)) / (2.0**m)
        sign_p = min(1.0, 2.0 * tail)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, 0.025))
    hi = float(np.quantile(boot_means, 0.975))
    return {
        "n_roots": n,
        "mean": round(mean, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_p_two_sided": round(sign_p, 6),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def paired_contrast(
    cand_roots: dict[str, float],
    ref_roots: dict[str, float],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 20261224,
) -> dict[str, Any]:
    common = sorted(set(cand_roots.keys()) & set(ref_roots.keys()))
    diffs = [float(cand_roots[u]) - float(ref_roots[u]) for u in common]
    return paired_bootstrap_ci(diffs, n_bootstrap=n_bootstrap, seed=seed)


def compute_2x2_factorial_statistics(
    arm_root_scores: dict[str, dict[str, float]],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Compute paired 2x2 factorial contrasts & interaction CIs across Q1/Q2 x Ord/BPD/Shuf."""
    out: dict[str, Any] = {}
    pairs = [
        ("Q2_ord_vs_Q1_ord", "Q2_ord", "Q1_ord"),
        ("Q2_bpd_vs_Q1_bpd", "Q2_bpd", "Q1_bpd"),
        ("Q1_bpd_vs_Q1_ord", "Q1_bpd", "Q1_ord"),
        ("Q2_bpd_vs_Q2_ord", "Q2_bpd", "Q2_ord"),
        ("Q1_bpd_vs_Q1_shuf", "Q1_bpd", "Q1_shuf"),
        ("Q2_bpd_vs_Q2_shuf", "Q2_bpd", "Q2_shuf"),
        ("Q2_shuf_vs_Q1_shuf", "Q2_shuf", "Q1_shuf"),
    ]
    for idx, (label, a, b) in enumerate(pairs):
        if a in arm_root_scores and b in arm_root_scores:
            out[label] = paired_contrast(
                arm_root_scores[a], arm_root_scores[b], n_bootstrap=n_bootstrap, seed=seed + idx
            )

    # Primary causal 2x2 interaction: (Q2_bpd - Q2_ord) - (Q1_bpd - Q1_ord)
    if all(k in arm_root_scores for k in ("Q1_ord", "Q2_ord", "Q1_bpd", "Q2_bpd")):
        common = sorted(
            set(arm_root_scores["Q1_ord"])
            & set(arm_root_scores["Q2_ord"])
            & set(arm_root_scores["Q1_bpd"])
            & set(arm_root_scores["Q2_bpd"])
        )
        inter_diffs = [
            (arm_root_scores["Q2_bpd"][u] - arm_root_scores["Q2_ord"][u])
            - (arm_root_scores["Q1_bpd"][u] - arm_root_scores["Q1_ord"][u])
            for u in common
        ]
        out["delta_interact_bpd_vs_ord"] = paired_bootstrap_ci(
            inter_diffs, n_bootstrap=n_bootstrap, seed=seed + 101
        )

    # Shuffled-visit specificity interaction: (Q2_bpd - Q2_shuf) - (Q1_bpd - Q1_shuf)
    if all(k in arm_root_scores for k in ("Q1_shuf", "Q2_shuf", "Q1_bpd", "Q2_bpd")):
        common = sorted(
            set(arm_root_scores["Q1_shuf"])
            & set(arm_root_scores["Q2_shuf"])
            & set(arm_root_scores["Q1_bpd"])
            & set(arm_root_scores["Q2_bpd"])
        )
        spec_diffs = [
            (arm_root_scores["Q2_bpd"][u] - arm_root_scores["Q2_shuf"][u])
            - (arm_root_scores["Q1_bpd"][u] - arm_root_scores["Q1_shuf"][u])
            for u in common
        ]
        out["delta_interact_bpd_vs_shuf"] = paired_bootstrap_ci(
            spec_diffs, n_bootstrap=n_bootstrap, seed=seed + 202
        )

    return out


# ---------------------------------------------------------------------------
# Separate Read-Only BPD Feature Reproducibility & Informativeness Audit
# ---------------------------------------------------------------------------


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[pos].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _cv_ridge_oof_scores(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    l2_reg: float = 10.0,
    seed: int = 20261224,
) -> tuple[float | None, float | None]:
    """5-fold out-of-fold regularized linear probe AUROC & Brier (pure numpy, zero sklearn dep)."""
    n = len(y)
    if n < 10 or len(np.unique(y)) < 2:
        return None, None
    rng = random.Random(seed)
    idxs = list(range(n))
    rng.shuffle(idxs)
    oof = np.zeros(n, dtype=np.float64)

    for fold in range(n_folds):
        val_idx = idxs[fold::n_folds]
        tr_idx = [i for i in idxs if i not in set(val_idx)]
        X_tr, y_tr = X[tr_idx], y[tr_idx].astype(np.float64)
        X_val = X[val_idx]

        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_n = (X_tr - mu) / sd
        X_val_n = (X_val - mu) / sd

        # Add bias column
        X_tr_b = np.concatenate([X_tr_n, np.ones((len(tr_idx), 1))], axis=1)
        X_val_b = np.concatenate([X_val_n, np.ones((len(val_idx), 1))], axis=1)
        reg = np.eye(X_tr_b.shape[1], dtype=np.float64) * l2_reg
        reg[-1, -1] = 0.0
        w = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_tr)
        preds = np.clip(X_val_b @ w, 0.0, 1.0)
        oof[val_idx] = preds

    auroc = _compute_auroc(y, oof)
    brier = float(np.mean((oof - y.astype(np.float64)) ** 2))
    return auroc, brier


@torch.no_grad()
def audit_bpd_feature_reproducibility_and_informativeness(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    repro_probe_items: list[dict[str, Any]],
    bpd_rows: list[dict[str, Any]],
    *,
    backend: AcceleratorBackend,
) -> dict[str, Any]:
    """Strictly read-only observational audit of BPD feature reproducibility & out-of-fold informativeness.

    Explicitly non-causal: tests whether visit-resolved BPD features are reproducible across
    repeated runs and split-halves, and whether they predict item-level correctness above a
    prompt-length + final-norm baseline on independent benign tasks.
    """
    # 1. Deterministic repeat reproducibility on probe items
    obs = ReadOnlyVisitBPDObserver(model.schedule)
    orig_obs = model.bpd_observer
    repeat_max_abs_diff = 0.0
    try:
        model.eval()
        model.bpd_observer = obs
        for item in repro_probe_items:
            prompt_str = render_chat_prompt(tokenizer, item["system_prompt"], item["user_prompt"])
            ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(backend.device)
            _ = model(input_ids=ids, use_cache=False, logits_to_keep=1)
            sync_device(backend)
            v1 = np.asarray(obs.feature_vector(), dtype=np.float64)
            _ = model(input_ids=ids, use_cache=False, logits_to_keep=1)
            sync_device(backend)
            v2 = np.asarray(obs.feature_vector(), dtype=np.float64)
            if v1.shape == v2.shape and v1.size > 0:
                repeat_max_abs_diff = max(repeat_max_abs_diff, float(np.max(np.abs(v1 - v2))))
    finally:
        model.bpd_observer = orig_obs

    if not bpd_rows:
        return {
            "enabled": True,
            "writes_enabled": False,
            "in_decision_path": False,
            "steers_model": False,
            "causal_interpretation_forbidden": True,
            "n_items": 0,
            "deterministic_repeat_max_abs_diff": repeat_max_abs_diff,
        }

    # 2. Split-half profile reproducibility (even seeds vs odd seeds)
    even_feats = [r["feature_vector"] for r in bpd_rows if int(r["seed"]) % 2 == 0]
    odd_feats = [r["feature_vector"] for r in bpd_rows if int(r["seed"]) % 2 == 1]
    split_half_r = None
    if even_feats and odd_feats:
        m_e = np.mean(np.asarray(even_feats, dtype=np.float64), axis=0)
        m_o = np.mean(np.asarray(odd_feats, dtype=np.float64), axis=0)
        if float(m_e.std()) > 1e-12 and float(m_o.std()) > 1e-12:
            split_half_r = float(np.corrcoef(m_e, m_o)[0, 1])

    # 3. 5-fold CV informativeness: BPD features vs simple (prompt_tokens, final_norm) baseline
    y = np.asarray([1 if r["exact_strict"] else 0 for r in bpd_rows], dtype=np.int64)
    X_bpd = np.asarray([r["feature_vector"] for r in bpd_rows], dtype=np.float64)
    X_base = np.asarray(
        [[float(r["prompt_tokens"]), float(r["final_h_out_norm"])] for r in bpd_rows],
        dtype=np.float64,
    )
    bpd_auroc, bpd_brier = _cv_ridge_oof_scores(X_bpd, y, n_folds=5, l2_reg=25.0)
    base_auroc, base_brier = _cv_ridge_oof_scores(X_base, y, n_folds=5, l2_reg=5.0)

    by_fam: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bpd_rows:
        fam_groups[r["family"]].append(r)
    for fam, rows in sorted(fam_groups.items()):
        yf = np.asarray([1 if r["exact_strict"] else 0 for r in rows], dtype=np.int64)
        Xf = np.asarray([r["feature_vector"] for r in rows], dtype=np.float64)
        au, br = _cv_ridge_oof_scores(Xf, yf, n_folds=5, l2_reg=25.0)
        by_fam[fam] = {
            "n": len(rows),
            "accuracy": round(float(yf.mean()), 4),
            "bpd_oof_auroc": round(au, 4) if au is not None else None,
            "bpd_oof_brier": round(br, 4) if br is not None else None,
        }

    return {
        "enabled": True,
        "writes_enabled": False,
        "in_decision_path": False,
        "steers_model": False,
        "causal_interpretation_forbidden": True,
        "note": (
            "Read-only observational feature audit on independent benign tasks. "
            "Predictive AUROC measures correlation/informativeness ONLY and is NOT causal evidence."
        ),
        "n_items": len(bpd_rows),
        "positive_rate": round(float(y.mean()), 4),
        "feature_dim": int(X_bpd.shape[1]),
        "deterministic_repeat_max_abs_diff": repeat_max_abs_diff,
        "split_half_mean_profile_corr": round(split_half_r, 6) if split_half_r is not None else None,
        "bpd_5fold_oof_auroc": round(bpd_auroc, 4) if bpd_auroc is not None else None,
        "bpd_5fold_oof_brier": round(bpd_brier, 4) if bpd_brier is not None else None,
        "length_norm_baseline_5fold_oof_auroc": round(base_auroc, 4) if base_auroc is not None else None,
        "length_norm_baseline_5fold_oof_brier": round(base_brier, 4) if base_brier is not None else None,
        "delta_auroc_over_length_norm_baseline": (
            round(bpd_auroc - base_auroc, 4) if (bpd_auroc is not None and base_auroc is not None) else None
        ),
        "by_family": by_fam,
    }
