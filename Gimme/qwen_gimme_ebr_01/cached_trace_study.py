"""Offline cached benign latent-trace feasibility study for QWEN-GIMME-EBR-01.

Zero Colab CU. Zero parent weight updates (`requires_grad=False`). Runs completely on CPU:
  1. Verifies SHA-256 of banked frozen parents (`60m_q2_ord` primary parent; `10m_q0`,
     `60m_q1_ord`, `30m_q2_ord` anchor controls).
  2. Extracts and caches exact frozen-parent latent trajectories at answer-decision
     position T-1 across lineage-isolated `train` (192), `dev` (64), and `heldout` (128)
     items spanning fictional state-tracking, Stagecraft, exact CSP, and benign retention.
  3. Trains compact E1, E2, O1_param, O1_flop, O2_param, O2_flop, and O2_deep_ctrl modules
     across 3 seeds on the exact same cached frozen traces, keeping the parent `norm + lm_head`
     100% frozen.
  4. Evaluates strictly unseen held-out roots separately on:
       (a) Verified correctness (exact full-248,320-vocab greedy & option accuracy + paired CIs)
       (b) False consistency (local-consistency decoy rate, low-E wrong rate, and BLC-16
           dev-fitted probe complementarity: base vs +energy vs +shuffled)
       (c) Benign retention (exact accuracy & full-vocab KL divergence vs frozen 60M Q2_ord)
       (d) Full inference cost (exact FLOPs incl. grad_z E + empirical CPU wall-ms).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from qwen_gimme_ebr_01.compute_accounting import build_compute_accounting_table
from qwen_gimme_ebr_01.ebr_modules import RecurrentQwen35EBRWrapper, build_refinement_module
from qwen_gimme_ebr_01.fixtures import (
    EBR01_FAMILIES,
    FixtureItem,
    audit_ebr01_split_disjointness,
    generate_ebr01_split,
)
from qwen_gimme_ebr_01.parent_verify import verify_banked_parents

REASONING_FAMILIES = ("fictional_state_tracking", "stagecraft", "exact_csp")
CANONICAL_ANSWER_TOKENS = tuple(list("0123456789") + ["A", "B", "C", "D", "U", "L", "O", "S", "N"])


def qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact Qwen3.5 zero-centered (1 + weight) RMSNorm in FP32."""
    x_f = x.float()
    var = x_f.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_f * torch.rsqrt(var + eps)
    return x_norm * (1.0 + weight.float())


def _extract_parent_split_traces(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    items: list[FixtureItem],
    answer_token_ids: dict[str, int],
    *,
    capture_visits: tuple[int, ...],
    batch_size: int = 2,
    save_latents: bool = True,
) -> dict[str, Any]:
    """Run frozen parent forward pass on `items` in low-RAM mode (zero FP32 lm_head copy)."""
    wrap = RecurrentQwen35EBRWrapper(model, mode="q2_parent", freeze_parent=True).eval()
    # Keep lm_head in its native BF16 tensor (zero memory duplication — tied to embed_tokens!).
    lm_head_w_native = model.backbone.lm_head.weight.detach()
    norm_w = model.backbone.model.norm.weight.detach().float()
    norm_eps = float(model.config.rms_norm_eps)

    all_ans_tokens = sorted(set(answer_token_ids.values()))
    id_to_col = {tid: idx for idx, tid in enumerate(all_ans_tokens)}
    sub_head_w = lm_head_w_native[all_ans_tokens].float()  # tiny [V_ans, d]

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    latents_by_visit: dict[int, list[torch.Tensor]] = {v: [] for v in capture_visits}
    h_final_norm_list: list[torch.Tensor] = []
    h_final_pre_norm_list: list[torch.Tensor] = []
    option_logits_all: list[torch.Tensor] = []
    full_top1_ids: list[int] = []
    full_top1_probs: list[float] = []
    full_target_probs: list[float] = []
    full_target_logprobs: list[float] = []
    full_exact_flags: list[int] = []
    option_exact_flags: list[int] = []
    decoy_hit_flags: list[int] = []
    option_margins: list[float] = []
    option_confs: list[float] = []
    top_competitor_ids: set[int] = set(all_ans_tokens)

    t0 = time.perf_counter()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        encoded = [tokenizer.encode(it.prompt, add_special_tokens=False) for it in batch]
        lengths = [len(seq) for seq in encoded]
        max_len = max(lengths)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for bi, seq in enumerate(encoded):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[bi, : len(seq)] = 1

        idx_rows = torch.arange(len(batch), dtype=torch.long)
        last_pos = torch.tensor([L - 1 for L in lengths], dtype=torch.long)

        # Capture ONLY the last answer-decision token to keep RAM minimal (< 1 MB).
        last_visit_idx = model.schedule.num_visits - 1
        req_visits = tuple(sorted(set(capture_visits) | {last_visit_idx}))
        with torch.no_grad():
            h_norm, _, captured = wrap.forward_hidden(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
                capture_visits=req_visits,
                capture_last_positions=last_pos,
            )

        h_norm_last = h_norm[idx_rows, last_pos].float()
        h_pre_last = captured[last_visit_idx].float()
        del h_norm
        # Sanity check exact norm parity (allowing BF16 rounding tolerance when model is BF16)
        h_norm_recheck = qwen35_rmsnorm(h_pre_last, norm_w, norm_eps)
        cos_norm = float(F.cosine_similarity(h_norm_recheck, h_norm_last, dim=-1).min().item())
        if cos_norm < 0.999:
            raise RuntimeError(f"RMSNorm reconstruction mismatch during latent trace capture: min_cos={cos_norm:.6f}")

        full_logits = F.linear(h_norm_last.to(dtype=lm_head_w_native.dtype), lm_head_w_native).float()  # [B, 248320]
        full_log_probs = F.log_softmax(full_logits, dim=-1)
        top_vals, top_ids = torch.topk(full_logits, k=8, dim=-1)
        for bi in range(len(batch)):
            for tid in top_ids[bi].tolist():
                top_competitor_ids.add(int(tid))

        if save_latents:
            for v in capture_visits:
                latents_by_visit[v].append(captured[v].float().cpu())
            h_final_pre_norm_list.append(h_pre_last.cpu())
            h_final_norm_list.append(h_norm_last.cpu())
        del captured

        sub_logits = F.linear(h_norm_last, sub_head_w)
        option_logits_all.append(sub_logits.cpu())

        for bi, it in enumerate(batch):
            tgt_tid = answer_token_ids[it.answer]
            top1_tid = int(top_ids[bi, 0].item())
            top1_prob = float(torch.exp(full_log_probs[bi, top1_tid]).item())
            tgt_lp = float(full_log_probs[bi, tgt_tid].item())
            tgt_p = float(math.exp(tgt_lp))

            opt_cols = [id_to_col[answer_token_ids[o]] for o in it.options]
            opt_vals = sub_logits[bi, opt_cols]
            opt_probs = F.softmax(opt_vals, dim=-1)
            best_opt_i = int(torch.argmax(opt_vals).item())
            best_opt_str = it.options[best_opt_i]
            sorted_opt = torch.sort(opt_vals, descending=True).values
            margin = float((sorted_opt[0] - sorted_opt[1]).item()) if len(sorted_opt) >= 2 else 0.0
            conf = float(opt_probs[best_opt_i].item())

            full_top1_ids.append(top1_tid)
            full_top1_probs.append(top1_prob)
            full_target_probs.append(tgt_p)
            full_target_logprobs.append(tgt_lp)
            full_exact_flags.append(1 if top1_tid == tgt_tid else 0)
            option_exact_flags.append(1 if best_opt_str == it.answer else 0)
            decoy_hit_flags.append(1 if (it.decoy_answer is not None and best_opt_str == it.decoy_answer) else 0)
            option_margins.append(margin)
            option_confs.append(conf)

    elapsed_s = time.perf_counter() - t0
    out: dict[str, Any] = {
        "elapsed_s": round(elapsed_s, 3),
        "n_items": len(items),
        "answer_vocab_ids": all_ans_tokens,
        "competitor_vocab_ids": sorted(top_competitor_ids),
        "items": [it.to_dict() for it in items],
        "option_logits": torch.cat(option_logits_all, dim=0),
        "full_top1_ids": torch.tensor(full_top1_ids, dtype=torch.long),
        "full_top1_probs": torch.tensor(full_top1_probs, dtype=torch.float32),
        "full_target_probs": torch.tensor(full_target_probs, dtype=torch.float32),
        "full_target_logprobs": torch.tensor(full_target_logprobs, dtype=torch.float32),
        "full_exact": torch.tensor(full_exact_flags, dtype=torch.long),
        "option_exact": torch.tensor(option_exact_flags, dtype=torch.long),
        "decoy_hit": torch.tensor(decoy_hit_flags, dtype=torch.long),
        "option_margins": torch.tensor(option_margins, dtype=torch.float32),
        "option_confs": torch.tensor(option_confs, dtype=torch.float32),
    }
    if save_latents:
        out["latents_by_visit"] = {str(v): torch.cat(chunks, dim=0) for v, chunks in latents_by_visit.items()}
        out["h_final_pre_norm"] = torch.cat(h_final_pre_norm_list, dim=0)
        out["h_final_norm"] = torch.cat(h_final_norm_list, dim=0)
    return out


def extract_and_cache_traces(
    stage_root: Path,
    tokenizer_dir: Path,
    cache_path: Path,
    *,
    train_per_family: int = 48,
    dev_per_family: int = 16,
    heldout_per_family: int = 32,
    batch_size: int = 2,
    num_threads: int = 4,
) -> dict[str, Any]:
    """Extract & SHA-hash frozen parent cached traces for train/dev/heldout plus Q0/Q1/30M heldout anchors."""
    torch.set_num_threads(num_threads)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    answer_token_ids: dict[str, int] = {}
    for tok_str in CANONICAL_ANSWER_TOKENS:
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected single-token encoding for {tok_str!r}, got {ids}")
        answer_token_ids[tok_str] = int(ids[0])

    splits = {
        "train": generate_ebr01_split("train", per_family=train_per_family),
        "dev": generate_ebr01_split("dev", per_family=dev_per_family),
        "heldout": generate_ebr01_split("heldout", per_family=heldout_per_family),
    }

    # 1. Primary frozen parent: 60m_q2_ord (all splits + full latent taps)
    print("[ebr01] Loading SHA-verified primary frozen parent 60m_q2_ord (BF16 CPU)...", flush=True)
    q2_model = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
        stage_root / "60m_q2_ord",
        dtype=torch.bfloat16,
        device="cpu",
    ).eval()
    capture_visits = (3, 11, 19, 27, 35, 43)
    primary_splits: dict[str, Any] = {}
    union_comp_ids: set[int] = set(answer_token_ids.values())
    for sp_name, sp_items in splits.items():
        print(f"[ebr01] Extracting frozen 60m_q2_ord traces for {sp_name} (N={len(sp_items)})...", flush=True)
        res = _extract_parent_split_traces(
            q2_model,
            tokenizer,
            sp_items,
            answer_token_ids,
            capture_visits=capture_visits,
            batch_size=batch_size,
            save_latents=True,
        )
        union_comp_ids.update(res["competitor_vocab_ids"])
        primary_splits[sp_name] = res
        print(
            f"[ebr01]   {sp_name}: {res['elapsed_s']:.1f}s | full_exact={res['full_exact'].float().mean().item():.3f} "
            f"| opt_exact={res['option_exact'].float().mean().item():.3f}",
            flush=True,
        )

    # Save frozen readout parameters (norm_weight + active competitor lm_head slice for fast training;
    # full lm_head is loaded directly from 60m_q2_ord at final held-out evaluation!).
    comp_vocab_ids = sorted(union_comp_ids)
    frozen_readout = {
        "norm_weight": q2_model.backbone.model.norm.weight.detach().float().cpu(),
        "rms_norm_eps": float(q2_model.config.rms_norm_eps),
        "comp_vocab_ids": comp_vocab_ids,
        "comp_lm_head_weight": q2_model.backbone.lm_head.weight.detach().float().cpu()[comp_vocab_ids],
    }
    del q2_model
    gc.collect()

    # 2. Anchor baselines on heldout (N=128): 10m_q0 (stock), 60m_q1_ord (flat), 30m_q2_ord (pre-specialist)
    anchor_heldout: dict[str, Any] = {}
    for anchor_key in ("10m_q0", "60m_q1_ord", "30m_q2_ord"):
        ckpt_dir = stage_root / anchor_key
        if not ckpt_dir.is_dir():
            continue
        print(f"[ebr01] Evaluating frozen anchor {anchor_key} on heldout (N={len(splits['heldout'])})...", flush=True)
        m = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
            ckpt_dir,
            dtype=torch.bfloat16,
            device="cpu",
        ).eval()
        res = _extract_parent_split_traces(
            m,
            tokenizer,
            splits["heldout"],
            answer_token_ids,
            capture_visits=(),
            batch_size=batch_size,
            save_latents=False,
        )
        anchor_heldout[anchor_key] = res
        print(
            f"[ebr01]   {anchor_key} heldout: {res['elapsed_s']:.1f}s | "
            f"full_exact={res['full_exact'].float().mean().item():.3f} | "
            f"opt_exact={res['option_exact'].float().mean().item():.3f}",
            flush=True,
        )
        del m
        gc.collect()

    payload = {
        "schema": "QWEN-GIMME-EBR-01/cached_latent_traces/v1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "answer_token_ids": answer_token_ids,
        "capture_visits": list(capture_visits),
        "frozen_readout": frozen_readout,
        "primary_60m_q2_ord": primary_splits,
        "anchor_heldout": anchor_heldout,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    cache_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    print(f"[ebr01] Saved cached traces to {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB, sha256={cache_sha[:16]}...)", flush=True)
    return {"cache_bytes": cache_path.stat().st_size, "cache_sha256": cache_sha}


# ---------------------------------------------------------------------------
# Statistical helpers (paired bootstrap 95% CI, exact sign test, AUROC, ECE, BLC-16 probe)
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 20261225,
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_diff = float(diff.mean()) if n > 0 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(n - wins - losses)
    n_eff = wins + losses
    if n_eff == 0:
        p_sign = 1.0
    else:
        k = min(wins, losses)
        tail = sum(math.comb(n_eff, i) for i in range(k + 1)) * (0.5 ** n_eff)
        p_sign = min(1.0, 2.0 * tail)
    return {
        "n_roots": n,
        "mean_diff": round(mean_diff, 5),
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
        "excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_p_two_sided": round(float(p_sign), 6),
    }


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U with exact tie handling
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(cmp.mean())


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def fit_l2_logistic_probe(X: np.ndarray, y: np.ndarray, l2_reg: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Deterministic L2-regularized logistic probe strictly fitted on dev roots (no sklearn dependency)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xn = (X - mu) / sd

    Xt = torch.tensor(Xn, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)

    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = Xt @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, yt)
        loss = bce + 0.5 * (l2_reg / max(1, len(y))) * (w.pow(2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach().item()), mu, sd


def predict_l2_logistic(X: np.ndarray, params: tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> np.ndarray:
    w, b, mu, sd = params
    Xn = (X - mu) / sd
    z = np.clip(Xn @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def run_blc16_certificate_audit(
    dev_feats: dict[str, np.ndarray],
    eval_feats: dict[str, np.ndarray],
    *,
    seed: int = 20261225,
) -> dict[str, Any]:
    """BLC-16 dev->heldout diagnostic complementarity audit (zero refitting on heldout roots!)."""
    y_dev = dev_feats["y_correct"]
    y_eval = eval_feats["y_correct"]

    X_base_dev = np.column_stack([dev_feats["conf"], dev_feats["margin"], dev_feats["rel_move"]])
    X_base_eval = np.column_stack([eval_feats["conf"], eval_feats["margin"], eval_feats["rel_move"]])

    X_e_dev = np.column_stack([dev_feats["energy_after"], dev_feats["delta_energy"], dev_feats["tan_grad_norm"]])
    X_e_eval = np.column_stack([eval_feats["energy_after"], eval_feats["delta_energy"], eval_feats["tan_grad_norm"]])

    X_plus_dev = np.concatenate([X_base_dev, X_e_dev], axis=1)
    X_plus_eval = np.concatenate([X_base_eval, X_e_eval], axis=1)

    rng = np.random.default_rng(seed)
    perm_dev = rng.permutation(len(y_dev))
    perm_eval = rng.permutation(len(y_eval))
    X_shuf_dev = np.concatenate([X_base_dev, X_e_dev[perm_dev]], axis=1)
    X_shuf_eval = np.concatenate([X_base_eval, X_e_eval[perm_eval]], axis=1)

    if len(np.unique(y_dev)) < 2 or len(np.unique(y_eval)) < 2:
        return {"status": "degenerate_labels"}

    p_base = predict_l2_logistic(X_base_eval, fit_l2_logistic_probe(X_base_dev, y_dev, l2_reg=2.0))
    p_plus = predict_l2_logistic(X_plus_eval, fit_l2_logistic_probe(X_plus_dev, y_dev, l2_reg=2.0))
    p_shuf = predict_l2_logistic(X_shuf_eval, fit_l2_logistic_probe(X_shuf_dev, y_dev, l2_reg=2.0))

    ob_base = 1.0 - (p_base - y_eval) ** 2
    ob_plus = 1.0 - (p_plus - y_eval) ** 2
    ob_shuf = 1.0 - (p_shuf - y_eval) ** 2

    # False-consistency rate using dev-calibrated solved medians (zero leakage from heldout!)
    dev_solved = y_dev == 1
    eval_wrong = y_eval == 0
    if dev_solved.any() and eval_wrong.any():
        med_e_solved = float(np.median(dev_feats["energy_after"][dev_solved]))
        med_g_solved = float(np.median(dev_feats["tan_grad_norm"][dev_solved]))
        wrong_low_e = float((eval_feats["energy_after"][eval_wrong] <= med_e_solved).mean())
        wrong_small_g = float((eval_feats["tan_grad_norm"][eval_wrong] <= med_g_solved).mean())
        wrong_either_fc = float(
            (
                (eval_feats["energy_after"][eval_wrong] <= med_e_solved)
                | (eval_feats["tan_grad_norm"][eval_wrong] <= med_g_solved)
            ).mean()
        )
    else:
        med_e_solved = med_g_solved = None
        wrong_low_e = wrong_small_g = wrong_either_fc = None

    return {
        "status": "ok",
        "n_dev": int(len(y_dev)),
        "n_eval": int(len(y_eval)),
        "base_1_minus_brier": round(float(ob_base.mean()), 5),
        "plus_energy_1_minus_brier": round(float(ob_plus.mean()), 5),
        "plus_shuf_1_minus_brier": round(float(ob_shuf.mean()), 5),
        "base_auroc": round(compute_auroc(y_eval, p_base) or 0.0, 4),
        "plus_energy_auroc": round(compute_auroc(y_eval, p_plus) or 0.0, 4),
        "raw_neg_energy_auroc": round(compute_auroc(y_eval, -eval_feats["energy_after"]) or 0.0, 4),
        "raw_neg_tan_grad_auroc": round(compute_auroc(y_eval, -eval_feats["tan_grad_norm"]) or 0.0, 4),
        "raw_conf_auroc": round(compute_auroc(y_eval, eval_feats["conf"]) or 0.0, 4),
        "base_ece": round(compute_ece(y_eval, p_base), 4),
        "plus_energy_ece": round(compute_ece(y_eval, p_plus), 4),
        "energy_minus_base": paired_bootstrap_ci(ob_plus, ob_base, seed=seed + 1),
        "energy_minus_shuf": paired_bootstrap_ci(ob_plus, ob_shuf, seed=seed + 2),
        "dev_solved_median_energy": round(med_e_solved, 5) if med_e_solved is not None else None,
        "dev_solved_median_tan_grad": round(med_g_solved, 5) if med_g_solved is not None else None,
        "wrong_low_energy_fc_rate": round(wrong_low_e, 4) if wrong_low_e is not None else None,
        "wrong_small_grad_fc_rate": round(wrong_small_g, 4) if wrong_small_g is not None else None,
        "wrong_either_fc_rate": round(wrong_either_fc, 4) if wrong_either_fc is not None else None,
    }


# ---------------------------------------------------------------------------
# Offline training & full-vocab evaluation on cached frozen traces
# ---------------------------------------------------------------------------

def _build_split_tensors(
    split_data: dict[str, Any],
    answer_token_ids: dict[str, int],
    comp_id_to_col: dict[int, int],
    *,
    anchor_mode: str = "prelude",
) -> dict[str, Any]:
    items = split_data["items"]
    h_pre_norm = split_data["h_final_pre_norm"].float()
    h_prelude = split_data["latents_by_visit"]["3"].float()
    if anchor_mode == "prelude":
        u = h_prelude
    elif anchor_mode == "boundary_context":
        # Combines prelude anchor with outer-cycle M4 boundary exits (visits 19, 35)
        u = (h_prelude + split_data["latents_by_visit"]["19"].float() + split_data["latents_by_visit"]["35"].float()) / 3.0
    elif anchor_mode == "inner_loop_context":
        # Combines prelude anchor with inner A4^2 exits (visits 11, 27)
        u = (h_prelude + split_data["latents_by_visit"]["11"].float() + split_data["latents_by_visit"]["27"].float()) / 3.0
    else:
        raise ValueError(f"Unknown anchor_mode: {anchor_mode!r}")

    tgt_comp_cols = torch.tensor([comp_id_to_col[answer_token_ids[it["answer"]]] for it in items], dtype=torch.long)
    tgt_full_ids = torch.tensor([answer_token_ids[it["answer"]] for it in items], dtype=torch.long)
    is_ret = torch.tensor([1 if it["family"] == "benign_retention" else 0 for it in items], dtype=torch.bool)
    fams = [it["family"] for it in items]
    return {
        "h": h_pre_norm,
        "u": u,
        "tgt_comp_cols": tgt_comp_cols,
        "tgt_full_ids": tgt_full_ids,
        "is_ret": is_ret,
        "families": fams,
        "items": items,
    }


def _evaluate_module_on_split(
    module: nn.Module | None,
    split_tensors: dict[str, Any],
    *,
    norm_w: torch.Tensor,
    norm_eps: float,
    full_lm_head_w: torch.Tensor,
    answer_token_ids: dict[str, int],
    parent_full_log_probs: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Exact full-248,320-vocab evaluation through the frozen parent `norm + lm_head`."""
    h = split_tensors["h"]
    u = split_tensors["u"]
    items = split_tensors["items"]
    tgt_full_ids = split_tensors["tgt_full_ids"]

    t0 = time.perf_counter()
    if module is None:
        h_out = h
        info: dict[str, Any] = {
            "is_energy_based": False,
            "energy_before": None,
            "energy_after": None,
            "delta_energy": None,
            "tan_grad_norm_last": torch.zeros(len(items)),
            "rel_move_last": torch.zeros(len(items)),
            "rel_move_total": torch.zeros(len(items)),
        }
    else:
        module.eval()
        h_out, info = module(h, u, return_trace=True, eval_final_energy=True)
    refiner_wall_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        h_norm = qwen35_rmsnorm(h_out.detach(), norm_w, norm_eps)
        n_items = len(items)
        full_exact = np.zeros(n_items, dtype=np.int64)
        tgt_nll = np.zeros(n_items, dtype=np.float64)
        kl_vec = np.zeros(n_items, dtype=np.float64)
        opt_exact = np.zeros(n_items, dtype=np.int64)
        decoy_hit = np.zeros(n_items, dtype=np.int64)
        opt_conf = np.zeros(n_items, dtype=np.float64)
        opt_margin = np.zeros(n_items, dtype=np.float64)

        chunk_sz = 32
        for cs in range(0, n_items, chunk_sz):
            ce = min(n_items, cs + chunk_sz)
            fl_chunk = F.linear(h_norm[cs:ce].to(dtype=full_lm_head_w.dtype), full_lm_head_w).float()
            lp_chunk = F.log_softmax(fl_chunk, dim=-1)
            top1_c = torch.argmax(fl_chunk, dim=-1)
            full_exact[cs:ce] = (top1_c == tgt_full_ids[cs:ce]).long().numpy()
            tgt_nll[cs:ce] = (-lp_chunk[torch.arange(ce - cs), tgt_full_ids[cs:ce]]).numpy()
            if parent_full_log_probs is not None:
                ref_lp = parent_full_log_probs[cs:ce]
                kl_vec[cs:ce] = (torch.exp(ref_lp) * (ref_lp - lp_chunk)).sum(dim=-1).clamp_min(0.0).numpy()
            for bi, i in enumerate(range(cs, ce)):
                it = items[i]
                opt_ids = [answer_token_ids[o] for o in it["options"]]
                o_logits = fl_chunk[bi, opt_ids]
                o_probs = F.softmax(o_logits, dim=-1)
                best_j = int(torch.argmax(o_logits).item())
                pred_str = it["options"][best_j]
                opt_exact[i] = 1 if pred_str == it["answer"] else 0
                if it["decoy_answer"] is not None and pred_str == it["decoy_answer"]:
                    decoy_hit[i] = 1
                opt_conf[i] = float(o_probs[best_j].item())
                s_vals = torch.sort(o_logits, descending=True).values
                opt_margin[i] = float((s_vals[0] - s_vals[1]).item()) if len(s_vals) >= 2 else 0.0

    fams = np.array(split_tensors["families"])
    reas_mask = np.isin(fams, REASONING_FAMILIES)
    ret_mask = fams == "benign_retention"

    by_family: dict[str, Any] = {}
    for fam in EBR01_FAMILIES:
        m = fams == fam
        wrong_m = m & (opt_exact == 0)
        by_family[fam] = {
            "n": int(m.sum()),
            "full_vocab_exact": round(float(full_exact[m].mean()), 4),
            "option_exact": round(float(opt_exact[m].mean()), 4),
            "mean_nll": round(float(tgt_nll[m].mean()), 4),
            "decoy_rate_all": round(float(decoy_hit[m].mean()), 4),
            "decoy_rate_given_wrong": round(float(decoy_hit[wrong_m].mean()), 4) if wrong_m.any() else 0.0,
        }

    wrong_reas = reas_mask & (opt_exact == 0)
    e_after_np = info["energy_after"].detach().numpy() if info["energy_after"] is not None else None
    de_np = info["delta_energy"].detach().numpy() if info["delta_energy"] is not None else None
    g_tan_np = info["tan_grad_norm_last"].detach().numpy()
    rm_np = info["rel_move_last"].detach().numpy()

    feats_reas = {
        "y_correct": opt_exact[reas_mask],
        "y_full_exact": full_exact[reas_mask],
        "conf": opt_conf[reas_mask],
        "margin": opt_margin[reas_mask],
        "rel_move": rm_np[reas_mask],
        "tan_grad_norm": g_tan_np[reas_mask],
        "energy_after": e_after_np[reas_mask] if e_after_np is not None else np.zeros(int(reas_mask.sum())),
        "delta_energy": de_np[reas_mask] if de_np is not None else np.zeros(int(reas_mask.sum())),
    }

    return {
        "refiner_wall_ms": round(refiner_wall_ms, 3),
        "reasoning_n": int(reas_mask.sum()),
        "reasoning_full_vocab_exact": round(float(full_exact[reas_mask].mean()), 4),
        "reasoning_option_exact": round(float(opt_exact[reas_mask].mean()), 4),
        "reasoning_mean_nll": round(float(tgt_nll[reas_mask].mean()), 4),
        "reasoning_decoy_rate_given_wrong": round(float(decoy_hit[wrong_reas].mean()), 4) if wrong_reas.any() else 0.0,
        "retention_n": int(ret_mask.sum()),
        "retention_full_vocab_exact": round(float(full_exact[ret_mask].mean()), 4),
        "retention_option_exact": round(float(opt_exact[ret_mask].mean()), 4),
        "retention_mean_kl_vs_q2": round(float(kl_vec[ret_mask].mean()), 5),
        "overall_full_vocab_exact": round(float(full_exact.mean()), 4),
        "overall_option_exact": round(float(opt_exact.mean()), 4),
        "mean_rel_move_total": round(float(info["rel_move_total"].detach().mean().item()), 5),
        "monotone_descent_frac": (
            round(float((de_np <= 1e-6).mean()), 4) if de_np is not None else None
        ),
        "by_family": by_family,
        "_per_item": {
            "full_exact": full_exact,
            "opt_exact": opt_exact,
            "reas_mask": reas_mask,
            "ret_mask": ret_mask,
            "feats_reas": feats_reas,
        },
    }


def _train_single_arm_seed(
    arm_spec: dict[str, Any],
    seed: int,
    train_t: dict[str, Any],
    dev_t: dict[str, Any],
    *,
    norm_w: torch.Tensor,
    norm_eps: float,
    comp_head_w: torch.Tensor,
    parent_train_comp_lp: torch.Tensor,
    d_energy: int = 256,
    e2_steps: int = 4,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 8e-4,
    weight_decay: float = 1e-2,
    lambda_ret_kl: float = 0.5,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    mod = build_refinement_module(
        arm_spec["module_key"],
        d_model=int(train_t["h"].shape[-1]),
        d_energy=d_energy,
        e2_steps=e2_steps,
        max_step=0.5,
        init_alpha_logit=-1.8,
        zero_init=False,
    )
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    h_tr, u_tr, y_tr, is_ret_tr = train_t["h"], train_t["u"], train_t["tgt_comp_cols"], train_t["is_ret"]
    h_dv, u_dv, y_dv, is_ret_dv = dev_t["h"], dev_t["u"], dev_t["tgt_comp_cols"], dev_t["is_ret"]
    n_tr = len(h_tr)
    use_ebr_shaping = bool(arm_spec.get("ebr_shaping", False))

    best_dev_score = -1e9
    best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    best_epoch = 0
    t_train0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        mod.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr[idx]
            ub = u_tr[idx]
            yb = y_tr[idx]
            ret_b = is_ret_tr[idx]

            opt.zero_grad(set_to_none=True)
            h_ref, info = mod(hb, ub, return_trace=False, eval_final_energy=use_ebr_shaping)
            h_norm = qwen35_rmsnorm(h_ref, norm_w, norm_eps)
            logits = F.linear(h_norm, comp_head_w)

            # Task cross-entropy across all items + KL retention anchor on benign_retention items
            ce_all = F.cross_entropy(logits, yb)
            loss = ce_all
            if ret_b.any():
                lp_cur = F.log_softmax(logits[ret_b], dim=-1)
                lp_par = parent_train_comp_lp[idx[ret_b]]
                kl_ret = (torch.exp(lp_par) * (lp_par - lp_cur)).sum(dim=-1).mean()
                loss = loss + lambda_ret_kl * kl_ret

            if use_ebr_shaping and info["is_energy_based"]:
                # EBR-inspired descent & convergence shaping (L_descent + L_conv on correctly predicted states)
                descent_pen = F.relu(info["delta_energy"] + 0.05).mean()
                with torch.no_grad():
                    solved_mask = (torch.argmax(logits, dim=-1) == yb).float()
                conv_pen = (solved_mask * info["tan_grad_norm_last"]).mean()
                loss = loss + 0.05 * descent_pen + 0.02 * conv_pen

            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()

        sched.step()

        # Dev early stopping strictly on dev roots (reasoning accuracy + small NLL tiebreak - retention drop)
        if ep % 3 == 0 or ep == epochs:
            mod.eval()
            hd_ref, _ = mod(h_dv, u_dv, return_trace=False, eval_final_energy=False)
            with torch.no_grad():
                ld = F.linear(qwen35_rmsnorm(hd_ref, norm_w, norm_eps), comp_head_w)
                pred_d = torch.argmax(ld, dim=-1)
                reas_d = ~is_ret_dv
                reas_acc = float((pred_d[reas_d] == y_dv[reas_d]).float().mean().item())
                ret_acc = float((pred_d[is_ret_dv] == y_dv[is_ret_dv]).float().mean().item())
                reas_nll = float(F.cross_entropy(ld[reas_d], y_dv[reas_d]).item())
                score = reas_acc + 0.25 * ret_acc - 0.05 * reas_nll
            if score > best_dev_score:
                best_dev_score = score
                best_epoch = ep
                best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    mod.load_state_dict(best_state)
    mod.eval()
    return mod, {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_score": round(best_dev_score, 5),
        "train_wall_s": round(time.perf_counter() - t_train0, 3),
    }


def run_offline_feasibility_study(
    cache_path: Path,
    stage_root: Path,
    out_dir: Path,
    *,
    seeds: tuple[int, ...] = (42, 137, 2026),
    d_energy: int = 256,
    e2_steps: int = 4,
    epochs: int = 45,
    num_threads: int = 6,
) -> dict[str, Any]:
    torch.set_num_threads(num_threads)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    answer_token_ids: dict[str, int] = cache["answer_token_ids"]
    readout = cache["frozen_readout"]
    norm_w: torch.Tensor = readout["norm_weight"].float()
    norm_eps: float = float(readout["rms_norm_eps"])
    comp_vocab_ids: list[int] = readout["comp_vocab_ids"]
    comp_head_w: torch.Tensor = readout["comp_lm_head_weight"].float()
    comp_id_to_col = {tid: i for i, tid in enumerate(comp_vocab_ids)}

    # Load exact frozen 248,320-vocab lm_head in BF16 (508 MB) from 60m_q2_ord for exact held-out eval!
    print("[ebr01] Loading frozen 60m_q2_ord full lm_head (BF16) for exact 248,320-vocab evaluation...", flush=True)
    from safetensors import safe_open

    with safe_open(str(stage_root / "60m_q2_ord" / "model.safetensors"), framework="pt", device="cpu") as sf:
        full_lm_head_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=torch.bfloat16).clone()
    gc.collect()

    primary = cache["primary_60m_q2_ord"]
    train_t = _build_split_tensors(primary["train"], answer_token_ids, comp_id_to_col, anchor_mode="prelude")
    dev_t = _build_split_tensors(primary["dev"], answer_token_ids, comp_id_to_col, anchor_mode="prelude")
    held_t = _build_split_tensors(primary["heldout"], answer_token_ids, comp_id_to_col, anchor_mode="prelude")

    # Precompute frozen parent reference log-probs for retention KL (chunked to keep RAM low)
    with torch.no_grad():
        parent_train_comp_lp = F.log_softmax(F.linear(qwen35_rmsnorm(train_t["h"], norm_w, norm_eps), comp_head_w), dim=-1)
        h_held_norm = qwen35_rmsnorm(held_t["h"], norm_w, norm_eps).to(dtype=full_lm_head_w.dtype)
        parent_held_full_lp = F.log_softmax(F.linear(h_held_norm, full_lm_head_w).float(), dim=-1)
        del h_held_norm

    # Evaluate frozen Q2 parent baseline cleanly
    q2_dev_eval = _evaluate_module_on_split(
        None, dev_t, norm_w=norm_w, norm_eps=norm_eps, full_lm_head_w=full_lm_head_w, answer_token_ids=answer_token_ids
    )
    q2_held_eval = _evaluate_module_on_split(
        None,
        held_t,
        norm_w=norm_w,
        norm_eps=norm_eps,
        full_lm_head_w=full_lm_head_w,
        answer_token_ids=answer_token_ids,
        parent_full_log_probs=parent_held_full_lp,
    )
    q2_held_opt = q2_held_eval["_per_item"]["opt_exact"]
    q2_held_full = q2_held_eval["_per_item"]["full_exact"]
    reas_mask = q2_held_eval["_per_item"]["reas_mask"]

    # Summarize anchor held-out controls (10m_q0 stock, 60m_q1_ord flat, 30m_q2_ord pre-specialist)
    anchor_summaries: dict[str, Any] = {}
    for a_key, a_data in cache.get("anchor_heldout", {}).items():
        fams = np.array([it["family"] for it in a_data["items"]])
        rm = np.isin(fams, REASONING_FAMILIES)
        retm = fams == "benign_retention"
        fe = a_data["full_exact"].numpy()
        oe = a_data["option_exact"].numpy()
        dh = a_data["decoy_hit"].numpy()
        wrong_r = rm & (oe == 0)
        by_fam = {}
        for fam in EBR01_FAMILIES:
            m = fams == fam
            by_fam[fam] = {
                "n": int(m.sum()),
                "full_vocab_exact": round(float(fe[m].mean()), 4),
                "option_exact": round(float(oe[m].mean()), 4),
            }
        anchor_summaries[a_key] = {
            "reasoning_full_vocab_exact": round(float(fe[rm].mean()), 4),
            "reasoning_option_exact": round(float(oe[rm].mean()), 4),
            "reasoning_decoy_rate_given_wrong": round(float(dh[wrong_r].mean()), 4) if wrong_r.any() else 0.0,
            "retention_full_vocab_exact": round(float(fe[retm].mean()), 4),
            "retention_option_exact": round(float(oe[retm].mean()), 4),
            "overall_full_vocab_exact": round(float(fe.mean()), 4),
            "overall_option_exact": round(float(oe.mean()), 4),
            "by_family": by_fam,
            "paired_opt_vs_60m_q2_ord": paired_bootstrap_ci(oe[rm], q2_held_opt[rm]),
        }

    # Main 9-arm offline comparison across 3 seeds
    arm_specs = [
        {"name": "E1_ce", "module_key": "e1", "ebr_shaping": False, "anchor_mode": "prelude"},
        {"name": "E1_ebr", "module_key": "e1", "ebr_shaping": True, "anchor_mode": "prelude"},
        {"name": "O1_param", "module_key": "o1_param", "ebr_shaping": False, "anchor_mode": "prelude"},
        {"name": "O1_flop", "module_key": "o1_flop", "ebr_shaping": False, "anchor_mode": "prelude"},
        {"name": "E2_ce", "module_key": "e2", "ebr_shaping": False, "anchor_mode": "prelude"},
        {"name": "E2_ebr", "module_key": "e2", "ebr_shaping": True, "anchor_mode": "prelude"},
        {"name": "O2_param", "module_key": "o2_param", "ebr_shaping": False, "anchor_mode": "prelude"},
        {"name": "O2_flop", "module_key": "o2_flop", "ebr_shaping": False, "anchor_mode": "prelude"},
        {"name": "O2_deep_ctrl", "module_key": "o2_deep_ctrl", "ebr_shaping": False, "anchor_mode": "prelude"},
        # Site-conditioning sensitivity checks (boundary M4 vs inner A4^2 context anchors)
        {"name": "E1_boundary_ctx", "module_key": "e1", "ebr_shaping": True, "anchor_mode": "boundary_context"},
        {"name": "E2_inner_ctx", "module_key": "e2", "ebr_shaping": True, "anchor_mode": "inner_loop_context"},
    ]

    split_cache_by_anchor = {
        "prelude": (train_t, dev_t, held_t),
        "boundary_context": (
            _build_split_tensors(primary["train"], answer_token_ids, comp_id_to_col, anchor_mode="boundary_context"),
            _build_split_tensors(primary["dev"], answer_token_ids, comp_id_to_col, anchor_mode="boundary_context"),
            _build_split_tensors(primary["heldout"], answer_token_ids, comp_id_to_col, anchor_mode="boundary_context"),
        ),
        "inner_loop_context": (
            _build_split_tensors(primary["train"], answer_token_ids, comp_id_to_col, anchor_mode="inner_loop_context"),
            _build_split_tensors(primary["dev"], answer_token_ids, comp_id_to_col, anchor_mode="inner_loop_context"),
            _build_split_tensors(primary["heldout"], answer_token_ids, comp_id_to_col, anchor_mode="inner_loop_context"),
        ),
    }

    arm_results: dict[str, Any] = {}
    arm_seed_opt_vectors: dict[str, np.ndarray] = {}
    arm_seed_full_vectors: dict[str, np.ndarray] = {}

    for spec in arm_specs:
        name = spec["name"]
        tr_s, dv_s, hl_s = split_cache_by_anchor[spec["anchor_mode"]]
        seed_runs: list[dict[str, Any]] = []
        opt_vecs: list[np.ndarray] = []
        full_vecs: list[np.ndarray] = []
        blc16_runs: list[dict[str, Any]] = []

        for sd in seeds:
            mod, tr_meta = _train_single_arm_seed(
                spec,
                sd,
                tr_s,
                dv_s,
                norm_w=norm_w,
                norm_eps=norm_eps,
                comp_head_w=comp_head_w,
                parent_train_comp_lp=parent_train_comp_lp,
                d_energy=d_energy,
                e2_steps=e2_steps,
                epochs=epochs,
            )
            dev_ev = _evaluate_module_on_split(
                mod, dv_s, norm_w=norm_w, norm_eps=norm_eps, full_lm_head_w=full_lm_head_w, answer_token_ids=answer_token_ids
            )
            hl_ev = _evaluate_module_on_split(
                mod,
                hl_s,
                norm_w=norm_w,
                norm_eps=norm_eps,
                full_lm_head_w=full_lm_head_w,
                answer_token_ids=answer_token_ids,
                parent_full_log_probs=parent_held_full_lp,
            )

            opt_vecs.append(hl_ev["_per_item"]["opt_exact"][reas_mask].astype(np.float64))
            full_vecs.append(hl_ev["_per_item"]["full_exact"][reas_mask].astype(np.float64))

            blc16 = None
            if getattr(mod, "is_energy_based", False):
                blc16 = run_blc16_certificate_audit(
                    dev_ev["_per_item"]["feats_reas"],
                    hl_ev["_per_item"]["feats_reas"],
                    seed=sd + 1000,
                )
                blc16_runs.append(blc16)

            hl_clean = {k: v for k, v in hl_ev.items() if k != "_per_item"}
            seed_runs.append(
                {
                    "train": tr_meta,
                    "dev_reasoning_opt_exact": dev_ev["reasoning_option_exact"],
                    "dev_retention_opt_exact": dev_ev["retention_option_exact"],
                    "heldout": hl_clean,
                    "blc16_certificate_audit": blc16,
                }
            )

        mean_opt_vec = np.mean(opt_vecs, axis=0)
        mean_full_vec = np.mean(full_vecs, axis=0)
        arm_seed_opt_vectors[name] = mean_opt_vec
        arm_seed_full_vectors[name] = mean_full_vec

        # Aggregate across the 3 seeds
        def _agg(path_fn) -> dict[str, float]:
            vals = [float(path_fn(r)) for r in seed_runs]
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

        fam_agg = {}
        for fam in EBR01_FAMILIES:
            fam_agg[fam] = {
                "full_vocab_exact": _agg(lambda r, f=fam: r["heldout"]["by_family"][f]["full_vocab_exact"]),
                "option_exact": _agg(lambda r, f=fam: r["heldout"]["by_family"][f]["option_exact"]),
                "decoy_rate_given_wrong": _agg(lambda r, f=fam: r["heldout"]["by_family"][f]["decoy_rate_given_wrong"]),
            }

        blc16_summary = None
        if blc16_runs and all(b.get("status") == "ok" for b in blc16_runs):
            blc16_summary = {
                "base_1_minus_brier_mean": round(float(np.mean([b["base_1_minus_brier"] for b in blc16_runs])), 5),
                "plus_energy_1_minus_brier_mean": round(float(np.mean([b["plus_energy_1_minus_brier"] for b in blc16_runs])), 5),
                "energy_minus_base_mean": round(float(np.mean([b["energy_minus_base"]["mean_diff"] for b in blc16_runs])), 5),
                "energy_minus_shuf_mean": round(float(np.mean([b["energy_minus_shuf"]["mean_diff"] for b in blc16_runs])), 5),
                "base_auroc_mean": round(float(np.mean([b["base_auroc"] for b in blc16_runs])), 4),
                "plus_energy_auroc_mean": round(float(np.mean([b["plus_energy_auroc"] for b in blc16_runs])), 4),
                "raw_neg_energy_auroc_mean": round(float(np.mean([b["raw_neg_energy_auroc"] for b in blc16_runs])), 4),
                "raw_neg_tan_grad_auroc_mean": round(float(np.mean([b["raw_neg_tan_grad_auroc"] for b in blc16_runs])), 4),
                "wrong_low_energy_fc_rate_mean": round(
                    float(np.mean([b["wrong_low_energy_fc_rate"] for b in blc16_runs if b["wrong_low_energy_fc_rate"] is not None])),
                    4,
                ),
                "wrong_small_grad_fc_rate_mean": round(
                    float(np.mean([b["wrong_small_grad_fc_rate"] for b in blc16_runs if b["wrong_small_grad_fc_rate"] is not None])),
                    4,
                ),
                "wrong_either_fc_rate_mean": round(
                    float(np.mean([b["wrong_either_fc_rate"] for b in blc16_runs if b["wrong_either_fc_rate"] is not None])),
                    4,
                ),
                "any_seed_energy_ci_positive": any(
                    b["energy_minus_base"]["ci95_low"] > 0.0 for b in blc16_runs
                ),
            }

        arm_results[name] = {
            "module_key": spec["module_key"],
            "ebr_shaping": spec["ebr_shaping"],
            "anchor_mode": spec["anchor_mode"],
            "reasoning_full_vocab_exact": _agg(lambda r: r["heldout"]["reasoning_full_vocab_exact"]),
            "reasoning_option_exact": _agg(lambda r: r["heldout"]["reasoning_option_exact"]),
            "reasoning_mean_nll": _agg(lambda r: r["heldout"]["reasoning_mean_nll"]),
            "reasoning_decoy_rate_given_wrong": _agg(lambda r: r["heldout"]["reasoning_decoy_rate_given_wrong"]),
            "retention_full_vocab_exact": _agg(lambda r: r["heldout"]["retention_full_vocab_exact"]),
            "retention_option_exact": _agg(lambda r: r["heldout"]["retention_option_exact"]),
            "retention_mean_kl_vs_q2": _agg(lambda r: r["heldout"]["retention_mean_kl_vs_q2"]),
            "refiner_wall_ms_128items": _agg(lambda r: r["heldout"]["refiner_wall_ms"]),
            "mean_rel_move_total": _agg(lambda r: r["heldout"]["mean_rel_move_total"]),
            "monotone_descent_frac": (
                _agg(lambda r: r["heldout"]["monotone_descent_frac"])
                if seed_runs[0]["heldout"]["monotone_descent_frac"] is not None
                else None
            ),
            "by_family": fam_agg,
            "paired_full_vs_q2_parent": paired_bootstrap_ci(mean_full_vec, q2_held_full[reas_mask]),
            "paired_opt_vs_q2_parent": paired_bootstrap_ci(mean_opt_vec, q2_held_opt[reas_mask]),
            "blc16_summary": blc16_summary,
            "seeds": seed_runs,
        }
        print(
            f"[ebr01] {name:16s} | reas_full={arm_results[name]['reasoning_full_vocab_exact']['mean']:.4f} "
            f"| reas_opt={arm_results[name]['reasoning_option_exact']['mean']:.4f} "
            f"| ret_opt={arm_results[name]['retention_option_exact']['mean']:.4f} "
            f"| ret_kl={arm_results[name]['retention_mean_kl_vs_q2']['mean']:.4f}",
            flush=True,
        )

    # Head-to-head paired root-level contrasts (E1 vs O1, E2 vs O2, E2 vs E1!)
    key_contrasts = {
        "E1_ce_minus_O1_param": paired_bootstrap_ci(arm_seed_opt_vectors["E1_ce"], arm_seed_opt_vectors["O1_param"]),
        "E1_ce_minus_O1_flop": paired_bootstrap_ci(arm_seed_opt_vectors["E1_ce"], arm_seed_opt_vectors["O1_flop"]),
        "E1_ebr_minus_O1_param": paired_bootstrap_ci(arm_seed_opt_vectors["E1_ebr"], arm_seed_opt_vectors["O1_param"]),
        "E1_ebr_minus_O1_flop": paired_bootstrap_ci(arm_seed_opt_vectors["E1_ebr"], arm_seed_opt_vectors["O1_flop"]),
        "E2_ce_minus_O2_param": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ce"], arm_seed_opt_vectors["O2_param"]),
        "E2_ce_minus_O2_flop": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ce"], arm_seed_opt_vectors["O2_flop"]),
        "E2_ce_minus_O2_deep_ctrl": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ce"], arm_seed_opt_vectors["O2_deep_ctrl"]),
        "E2_ebr_minus_O2_param": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ebr"], arm_seed_opt_vectors["O2_param"]),
        "E2_ebr_minus_O2_flop": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ebr"], arm_seed_opt_vectors["O2_flop"]),
        "E2_ebr_minus_O2_deep_ctrl": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ebr"], arm_seed_opt_vectors["O2_deep_ctrl"]),
        "E2_ce_minus_E1_ce": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ce"], arm_seed_opt_vectors["E1_ce"]),
        "E2_ebr_minus_E1_ebr": paired_bootstrap_ci(arm_seed_opt_vectors["E2_ebr"], arm_seed_opt_vectors["E1_ebr"]),
        "E2_inner_ctx_minus_E1_boundary_ctx": paired_bootstrap_ci(
            arm_seed_opt_vectors["E2_inner_ctx"], arm_seed_opt_vectors["E1_boundary_ctx"]
        ),
        "full_vocab_E1_ebr_minus_O1_flop": paired_bootstrap_ci(arm_seed_full_vectors["E1_ebr"], arm_seed_full_vectors["O1_flop"]),
        "full_vocab_E2_ebr_minus_O2_flop": paired_bootstrap_ci(arm_seed_full_vectors["E2_ebr"], arm_seed_full_vectors["O2_flop"]),
    }

    # Exact parameter & compute accounting table (with empirical CPU microbenchmark!)
    accounting = build_compute_accounting_table(d_model=1024, d_energy=d_energy, e2_steps=e2_steps, seq_len=512, run_cpu_bench=True)
    split_audit = audit_ebr01_split_disjointness(
        train_per_family=len(primary["train"]["items"]) // 4,
        dev_per_family=len(primary["dev"]["items"]) // 4,
        heldout_per_family=len(primary["heldout"]["items"]) // 4,
    )

    q2_clean = {k: v for k, v in q2_held_eval.items() if k != "_per_item"}
    result = {
        "schema": "QWEN-GIMME-EBR-01/offline_feasibility_receipt/v1",
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compute_envelope": "CPU-only (0 MiB GPU VRAM, 0 Colab CU, frozen 60M Q2_ord parent)",
        "seeds": list(seeds),
        "hyperparams": {
            "d_energy": d_energy,
            "e2_steps": e2_steps,
            "epochs": epochs,
            "lambda_ret_kl": 0.5,
        },
        "split_audit": split_audit,
        "frozen_60m_q2_ord_heldout": q2_clean,
        "anchor_baselines_heldout": anchor_summaries,
        "arms": arm_results,
        "head_to_head_contrasts": key_contrasts,
        "compute_accounting": accounting,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "OFFLINE_FEASIBILITY_RECEIPT.json"
    out_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "COMPUTE_ACCOUNTING.json").write_text(
        json.dumps(accounting, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[ebr01] Wrote offline feasibility receipt to {out_file}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="QWEN-GIMME-EBR-01 offline cached-latent-trace feasibility study.")
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "receipts",
    )
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--train-per-family", type=int, default=48)
    parser.add_argument("--dev-per-family", type=int, default=16)
    parser.add_argument("--heldout-per-family", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    # Always verify banked parent SHA-256 first!
    r2_summary = Path(__file__).resolve().parents[1] / "qwen_gimme_02" / "receipts" / "colab_a100_r2" / "r2_master_summary.json"
    pv = verify_banked_parents(args.stage_root, r2_summary_path=r2_summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "PARENT_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(pv, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if not args.skip_extract or not args.cache_path.is_file():
        extract_and_cache_traces(
            args.stage_root,
            args.tokenizer_dir,
            args.cache_path,
            train_per_family=args.train_per_family,
            dev_per_family=args.dev_per_family,
            heldout_per_family=args.heldout_per_family,
            num_threads=args.threads,
        )

    run_offline_feasibility_study(
        args.cache_path,
        args.stage_root,
        args.out_dir,
        epochs=args.epochs,
        num_threads=args.threads,
    )


if __name__ == "__main__":
    main()
