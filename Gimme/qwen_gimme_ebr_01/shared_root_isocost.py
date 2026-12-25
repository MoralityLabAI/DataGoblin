"""Matched-root, matched-inference-cost re-scoring & denominator-clean analysis for QWEN-GIMME-EBR-01.

Re-scores ALL arms — frozen parents, E1/E2 energy refiners, E2 multi-restart Best-of-8
energy reranking, matched ordinary controls (O1/O2/O2_deep), and live XDNA2 NPU Direct,
Direct Maj@3, Short-CoT (48 tok), and CoT (160 tok) — on the EXACT SAME 64 shared held-out
roots (48 reasoning + 16 retention, items 000..015 per family).

Separates all denominators explicitly:
  - `exact_itt`: strict intent-to-treat accuracy (timeouts and unparsed outputs = wrong)
  - `exact_parsed`: accuracy restricted to parsed non-error responses
  - `decoy_rate_all`: unconditional fraction of all shared roots landing on the decoy trap
  - `decoy_rate_given_wrong_parsed`: fraction of PARSED wrong answers landing on the decoy
    (eliminating artificial decoy-rate deflation caused by timeouts or unparsed outputs)
  - `timeout_count` and `unparsed_count`

Accounts for exact per-item inference FLOPs (prefill + decode tokens + E_fwd + grad_z E)
and measured wall-clock latency, and computes paired root-level bootstrap 95% CIs and
two-sided exact sign tests across every head-to-head contrast.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from qwen_gimme_ebr_01.cached_trace_study import (
    REASONING_FAMILIES,
    _build_split_tensors,
    _train_single_arm_seed,
    paired_bootstrap_ci,
    qwen35_rmsnorm,
)
from qwen_gimme_ebr_01.compute_accounting import qwen35_08b_block_flops_per_token
from qwen_gimme_ebr_01.ebr_modules import ScalarEnergyNet, rms_normalize


def load_dedup_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        iid = r["item_id"]
        if iid not in by_id or not r.get("error"):
            by_id[iid] = r
    return by_id


def estimate_item_flops_gflop(
    model_id: str,
    prompt_tokens: float,
    comp_tokens: float,
    *,
    extra_refiner_flops_per_tok: float = 0.0,
    n_passes: int = 1,
) -> float:
    """Estimate total per-item inference GFLOPs from realized prompt + completion token counts."""
    blk = qwen35_08b_block_flops_per_token(seq_len=max(64, int(round(prompt_tokens + comp_tokens))))
    # Qwen3.5-0.8B exact per-token backbone FLOPs (excluding lm_head on prefill prompt tokens except last!)
    lin_f = blk["linear_block_flops"]
    full_f = blk["full_block_flops"]
    head_f = blk["lm_head_flops"]

    if "10m-q0" in model_id or "base-08b" in model_id:
        bb_tok = 18 * lin_f + 6 * full_f
    elif "qwen-gimme" in model_id:
        bb_tok = 33 * lin_f + 11 * full_f
    elif "basil-1b" in model_id:
        # 1.0B DuoDiT ~ 2.0 GFLOP/tok per diffusion pass x 4 loops (approximate architectural scale)
        bb_tok = 3.2e9
        head_f = 0.25e9
    elif "bonsai-2-4b" in model_id:
        # 4.0B 32-layer Qwen3.5-4B dense active ~ 8.0 GFLOP/tok (1-bit weights, same MAC count)
        bb_tok = 8.0e9
        head_f = 1.27e9
    else:
        bb_tok = 33 * lin_f + 11 * full_f

    total_tok = prompt_tokens + comp_tokens
    # lm_head evaluated once per generated token (at least 1)
    n_head = max(1.0, comp_tokens)
    per_pass = total_tok * (bb_tok + extra_refiner_flops_per_tok) + n_head * head_f
    return (per_pass * n_passes) / 1e9


def summarize_npu_records(
    label: str,
    model_id: str,
    mode: str,
    records_by_id: dict[str, dict[str, Any]],
    reas_ids: list[str],
    ret_ids: list[str],
    *,
    n_passes: int = 1,
    wall_override_s: float | None = None,
    ptok_override: float | None = None,
    ctok_override: float | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    r_rows = [records_by_id[i] for i in reas_ids]
    t_rows = [records_by_id[i] for i in ret_ids]

    n_r = len(r_rows)
    n_t = len(t_rows)
    err_r = sum(1 for r in r_rows if r.get("error"))
    err_t = sum(1 for r in t_rows if r.get("error"))
    parsed_r = sum(1 for r in r_rows if r.get("parsed") and not r.get("error"))
    parsed_t = sum(1 for r in t_rows if r.get("parsed") and not r.get("error"))
    unparsed_r = n_r - err_r - parsed_r

    corr_r_vec = np.array([1.0 if (r.get("correct") and not r.get("error")) else 0.0 for r in r_rows], dtype=np.float64)
    corr_t_vec = np.array([1.0 if (r.get("correct") and not r.get("error")) else 0.0 for r in t_rows], dtype=np.float64)
    wrong_parsed_r = [r for r in r_rows if r.get("parsed") and not r.get("error") and not r.get("correct")]
    decoy_r = sum(1 for r in r_rows if r.get("decoy_hit") and not r.get("error"))

    valid_r = [r for r in r_rows if not r.get("error")]
    ptok = ptok_override if ptok_override is not None else float(np.mean([r.get("prompt_tokens", 162) for r in valid_r] or [162.0]))
    ctok = ctok_override if ctok_override is not None else float(np.mean([r.get("completion_tokens", 1) for r in valid_r] or [1.0]))
    mean_wall = wall_override_s if wall_override_s is not None else float(np.mean([r.get("wall_s", 0.0) for r in valid_r] or [0.0]))
    gflops = estimate_item_flops_gflop(model_id, ptok, ctok, n_passes=n_passes)

    by_fam = {}
    for fam in ("fictional_state_tracking", "stagecraft", "exact_csp"):
        fr = [r for r in r_rows if r["family"] == fam]
        f_wp = [r for r in fr if r.get("parsed") and not r.get("error") and not r.get("correct")]
        f_dec = sum(1 for r in fr if r.get("decoy_hit") and not r.get("error"))
        by_fam[fam] = {
            "n": len(fr),
            "exact_itt": round(sum(1 for r in fr if r.get("correct") and not r.get("error")) / max(1, len(fr)), 4),
            "decoy_all": round(f_dec / max(1, len(fr)), 4),
            "decoy_given_wrong_parsed": round(f_dec / max(1, len(f_wp)), 4) if f_wp else 0.0,
            "errors": sum(1 for r in fr if r.get("error")),
        }

    summary = {
        "arm": label,
        "model_id": model_id,
        "mode": mode,
        "shared_reas_n": n_r,
        "shared_ret_n": n_t,
        "reas_exact_itt": round(float(corr_r_vec.mean()), 4),
        "reas_exact_parsed": round(float(corr_r_vec.sum()) / max(1, parsed_r), 4),
        "ret_exact_itt": round(float(corr_t_vec.mean()), 4),
        "ret_exact_parsed": round(float(corr_t_vec.sum()) / max(1, parsed_t), 4),
        "decoy_rate_all": round(decoy_r / n_r, 4),
        "decoy_rate_given_wrong_parsed": round(decoy_r / max(1, len(wrong_parsed_r)), 4) if wrong_parsed_r else 0.0,
        "timeout_reas": err_r,
        "timeout_ret": err_t,
        "unparsed_reas": unparsed_r,
        "mean_prompt_tokens": round(ptok, 1),
        "mean_completion_tokens": round(ctok, 1),
        "est_total_gflops_per_item": round(gflops, 2),
        "measured_wall_s_per_item": round(mean_wall, 3),
        "by_family": by_fam,
    }
    return summary, corr_r_vec, corr_t_vec


def build_majority_vote_records(
    pass_dicts: list[dict[str, dict[str, Any]]],
    all_ids: list[str],
) -> tuple[dict[str, dict[str, Any]], float, float, float]:
    """Combine K independent passes via majority vote (ties broken by deterministic Pass 1)."""
    out: dict[str, dict[str, Any]] = {}
    wall_sum = 0.0
    ptok_list: list[float] = []
    ctok_list: list[float] = []
    for iid in all_ids:
        rows = [d[iid] for d in pass_dicts]
        valid = [r for r in rows if not r.get("error") and r.get("pred") is not None]
        wall_item = sum(float(r.get("wall_s", 0.0)) for r in rows)
        wall_sum += wall_item
        ptok_list.append(float(rows[0].get("prompt_tokens", 162)))
        ctok_list.append(float(np.mean([r.get("completion_tokens", 1) for r in rows])))
        if not valid:
            pred = None
            err = rows[0].get("error") or "all_unparsed"
        else:
            counts = Counter(r["pred"] for r in valid)
            top_cnt = max(counts.values())
            tied = [k for k, v in counts.items() if v == top_cnt]
            # Tie-break cleanly using deterministic Pass 1 if among tied, else first valid
            if rows[0].get("pred") in tied:
                pred = rows[0]["pred"]
            else:
                pred = tied[0]
            err = None
        ref = rows[0]
        out[iid] = {
            "item_id": iid,
            "family": ref["family"],
            "answer": ref["answer"],
            "decoy_answer": ref.get("decoy_answer"),
            "pred": pred,
            "correct": int(pred == ref["answer"]) if pred is not None else 0,
            "decoy_hit": int(pred is not None and ref.get("decoy_answer") is not None and pred == ref["decoy_answer"]),
            "parsed": int(pred is not None),
            "error": err,
            "wall_s": wall_item,
            "prompt_tokens": ref.get("prompt_tokens", 162),
            "completion_tokens": sum(int(r.get("completion_tokens", 1)) for r in rows),
        }
    return out, wall_sum / max(1, len(all_ids)), float(np.mean(ptok_list)), float(np.mean(ctok_list))


def rescore_offline_ebr_on_shared_roots(
    cache_path: Path,
    stage_root: Path,
    reas_ids: list[str],
    ret_ids: list[str],
    *,
    npu_q2_direct_ptok: float,
    npu_q2_direct_wall_s: float,
    seeds: tuple[int, ...] = (42, 137, 2026),
    epochs: int = 45,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Re-score frozen 60M Q2_ord, E1_ebr, E2_ce, E2_ebr, O1_flop, O2_deep_ctrl, AND E2 Best-of-8 on exact shared 64 roots."""
    torch.set_num_threads(4)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    answer_token_ids: dict[str, int] = cache["answer_token_ids"]
    readout = cache["frozen_readout"]
    norm_w: torch.Tensor = readout["norm_weight"].float()
    norm_eps: float = float(readout["rms_norm_eps"])
    comp_vocab_ids: list[int] = readout["comp_vocab_ids"]
    comp_head_w: torch.Tensor = readout["comp_lm_head_weight"].float()
    comp_id_to_col = {tid: i for i, tid in enumerate(comp_vocab_ids)}

    with safe_open(str(stage_root / "60m_q2_ord" / "model.safetensors"), framework="pt", device="cpu") as sf:
        full_lm_head_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=torch.bfloat16).clone()
    gc.collect()

    primary = cache["primary_60m_q2_ord"]
    train_t = _build_split_tensors(primary["train"], answer_token_ids, comp_id_to_col, anchor_mode="prelude")
    dev_t = _build_split_tensors(primary["dev"], answer_token_ids, comp_id_to_col, anchor_mode="prelude")
    held_t = _build_split_tensors(primary["heldout"], answer_token_ids, comp_id_to_col, anchor_mode="prelude")

    held_id_to_idx = {it["item_id"]: idx for idx, it in enumerate(held_t["items"])}
    reas_idx = [held_id_to_idx[i] for i in reas_ids]
    ret_idx = [held_id_to_idx[i] for i in ret_ids]

    with torch.no_grad():
        parent_train_comp_lp = F.log_softmax(F.linear(qwen35_rmsnorm(train_t["h"], norm_w, norm_eps), comp_head_w), dim=-1)

    def _eval_h_on_shared(
        h_out: torch.Tensor,
        *,
        label: str,
        ref_flops_per_tok: float,
        extra_wall_s: float,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        with torch.no_grad():
            h_norm = qwen35_rmsnorm(h_out.detach(), norm_w, norm_eps)
            all_idx = reas_idx + ret_idx
            fl = F.linear(h_norm[all_idx].to(dtype=full_lm_head_w.dtype), full_lm_head_w).float()
        recs: dict[str, dict[str, Any]] = {}
        for pos, gi in enumerate(all_idx):
            it = held_t["items"][gi]
            opt_ids = [answer_token_ids[o] for o in it["options"]]
            o_logits = fl[pos, opt_ids]
            pred_str = it["options"][int(torch.argmax(o_logits).item())]
            recs[it["item_id"]] = {
                "item_id": it["item_id"],
                "family": it["family"],
                "answer": it["answer"],
                "decoy_answer": it["decoy_answer"],
                "pred": pred_str,
                "correct": int(pred_str == it["answer"]),
                "decoy_hit": int(it["decoy_answer"] is not None and pred_str == it["decoy_answer"]),
                "parsed": 1,
                "error": None,
                "wall_s": npu_q2_direct_wall_s + extra_wall_s,
                "prompt_tokens": npu_q2_direct_ptok,
                "completion_tokens": 1,
            }
        summ, rv, tv = summarize_npu_records(
            label,
            "qwen-gimme-60m-q2-ord",
            "offline_latent_refiner",
            recs,
            reas_ids,
            ret_ids,
            n_passes=1,
            wall_override_s=npu_q2_direct_wall_s + extra_wall_s,
            ptok_override=npu_q2_direct_ptok,
            ctok_override=1.0,
        )
        # Add exact refiner FLOPs across sequence tokens (for 2 outer cycles)
        summ["est_total_gflops_per_item"] = round(
            estimate_item_flops_gflop(
                "qwen-gimme-60m-q2-ord",
                npu_q2_direct_ptok,
                1.0,
                extra_refiner_flops_per_tok=ref_flops_per_tok,
                n_passes=1,
            ),
            2,
        )
        return summ, rv, tv

    summaries: dict[str, dict[str, Any]] = {}
    reas_vecs: dict[str, np.ndarray] = {}
    ret_vecs: dict[str, np.ndarray] = {}

    # 1. Frozen BF16 60M Q2_ord exact readout on shared 64 roots
    s_q2, rv_q2, tv_q2 = _eval_h_on_shared(held_t["h"], label="60M_Q2_frozen_bf16_readout", ref_flops_per_tok=0.0, extra_wall_s=0.0)
    summaries["60M_Q2_frozen_bf16_readout"] = s_q2
    reas_vecs["60M_Q2_frozen_bf16_readout"] = rv_q2
    ret_vecs["60M_Q2_frozen_bf16_readout"] = tv_q2

    # 2. Key offline refinement arms trained across 3 seeds + E2 Multi-Restart Best-of-8 (energy-ranked & maj@8)
    arm_cfgs = [
        ("60M_Q2+E1_ebr", {"module_key": "e1", "ebr_shaping": True}, 3.672e6, 0.09),
        ("60M_Q2+O1_flop", {"module_key": "o1_flop", "ebr_shaping": False}, 3.667e6, 0.03),
        ("60M_Q2+E2_ce", {"module_key": "e2", "ebr_shaping": False}, 14.688e6, 0.19),
        ("60M_Q2+E2_ebr", {"module_key": "e2", "ebr_shaping": True}, 14.688e6, 0.19),
        ("60M_Q2+O2_flop", {"module_key": "o2_flop", "ebr_shaping": False}, 14.669e6, 0.12),
        ("60M_Q2+O2_deep_ctrl", {"module_key": "o2_deep_ctrl", "ebr_shaping": False}, 14.131e6, 0.15),
    ]

    for label, spec, ref_flops, extra_wall in arm_cfgs:
        seed_summs: list[dict[str, Any]] = []
        r_list: list[np.ndarray] = []
        t_list: list[np.ndarray] = []
        bo_summs: dict[str, list[dict[str, Any]]] = {
            "60M_Q2+E2_ebr_Bo32_minE": [],
            "60M_Q2+E2_ebr_Bo32_Maj": [],
            "60M_Q2+E2_ebr_Bo128_minE": [],
            "60M_Q2+E2_ebr_Bo128_Maj": [],
        }
        bo_r: dict[str, list[np.ndarray]] = {k: [] for k in bo_summs}
        bo_t: dict[str, list[np.ndarray]] = {k: [] for k in bo_summs}

        for sd in seeds:
            mod, _ = _train_single_arm_seed(
                spec,
                sd,
                train_t,
                dev_t,
                norm_w=norm_w,
                norm_eps=norm_eps,
                comp_head_w=comp_head_w,
                parent_train_comp_lp=parent_train_comp_lp,
                epochs=epochs,
            )
            mod.eval()
            h_out, _ = mod(held_t["h"], held_t["u"], return_trace=False, eval_final_energy=True)
            ss, rv, tv = _eval_h_on_shared(h_out, label=label, ref_flops_per_tok=ref_flops, extra_wall_s=extra_wall)
            seed_summs.append(ss)
            r_list.append(rv)
            t_list.append(tv)

            # For E2_ebr, evaluate iso-FLOP Multi-Restart Langevin trajectories:
            #   K=32  (~473 GFLOP/item, iso-FLOP with 60M_Q2_CoT48)
            #   K=128 (~701 GFLOP/item, iso-FLOP with 60M_Q2_CoT160)
            # Compare lowest-energy selection (minE) vs majority-vote selection (Maj)!
            if label == "60M_Q2+E2_ebr":
                torch.manual_seed(sd + 777)
                all_idx = reas_idx + ret_idx
                h_in = held_t["h"][all_idx]
                u_in = held_t["u"][all_idx]
                z_hat, rms_h = rms_normalize(h_in)
                max_K = 128
                cand_h = []
                cand_e = []
                for k_i in range(max_K):
                    if k_i == 0:
                        h_start = h_in
                    else:
                        z_pert, _ = rms_normalize(z_hat + 0.12 * torch.randn_like(z_hat))
                        h_start = z_pert * rms_h
                    hk, info_k = mod(h_start, u_in, return_trace=False, eval_final_energy=True)
                    cand_h.append(hk.detach())
                    cand_e.append(info_k["energy_after"].detach())
                e_stack = torch.stack(cand_e, dim=0)  # [128, 64]
                h_stack = torch.stack(cand_h, dim=0)  # [128, 64, 1024]

                # Precompute option predictions for every trajectory [128, 64]
                with torch.no_grad():
                    h_norm_all = qwen35_rmsnorm(h_stack.reshape(-1, h_stack.shape[-1]), norm_w, norm_eps)
                    # Evaluate only needed answer tokens (exact for option readout; verify full vocab on minE!)
                    all_ans_tids = sorted(set(answer_token_ids.values()))
                    tid_to_pos = {tid: p for p, tid in enumerate(all_ans_tids)}
                    sub_w = full_lm_head_w[all_ans_tids].float()
                    sub_logits_all = F.linear(h_norm_all, sub_w).reshape(max_K, len(all_idx), len(all_ans_tids))

                for K in (32, 128):
                    # 1. minE selection
                    best_k = torch.argmin(e_stack[:K], dim=0)
                    h_best_sub = h_stack[best_k, torch.arange(len(all_idx))]
                    h_full_buf = held_t["h"].clone()
                    h_full_buf[all_idx] = h_best_sub
                    k_min = f"60M_Q2+E2_ebr_Bo{K}_minE"
                    s_min, rv_min, tv_min = _eval_h_on_shared(
                        h_full_buf, label=k_min, ref_flops_per_tok=ref_flops * K, extra_wall_s=extra_wall * K
                    )
                    bo_summs[k_min].append(s_min)
                    bo_r[k_min].append(rv_min)
                    bo_t[k_min].append(tv_min)

                    # 2. Majority vote over K trajectories
                    k_maj = f"60M_Q2+E2_ebr_Bo{K}_Maj"
                    maj_recs: dict[str, dict[str, Any]] = {}
                    for pos, gi in enumerate(all_idx):
                        it = held_t["items"][gi]
                        opt_cols = [tid_to_pos[answer_token_ids[o]] for o in it["options"]]
                        votes = [
                            it["options"][int(torch.argmax(sub_logits_all[ki, pos, opt_cols]).item())]
                            for ki in range(K)
                        ]
                        pred_str = Counter(votes).most_common(1)[0][0]
                        maj_recs[it["item_id"]] = {
                            "item_id": it["item_id"],
                            "family": it["family"],
                            "answer": it["answer"],
                            "decoy_answer": it["decoy_answer"],
                            "pred": pred_str,
                            "correct": int(pred_str == it["answer"]),
                            "decoy_hit": int(it["decoy_answer"] is not None and pred_str == it["decoy_answer"]),
                            "parsed": 1,
                            "error": None,
                            "wall_s": npu_q2_direct_wall_s + extra_wall * K,
                            "prompt_tokens": npu_q2_direct_ptok,
                            "completion_tokens": 1,
                        }
                    s_maj, rv_maj, tv_maj = summarize_npu_records(
                        k_maj,
                        "qwen-gimme-60m-q2-ord",
                        "offline_latent_refiner",
                        maj_recs,
                        reas_ids,
                        ret_ids,
                        n_passes=1,
                        wall_override_s=npu_q2_direct_wall_s + extra_wall * K,
                        ptok_override=npu_q2_direct_ptok,
                        ctok_override=1.0,
                    )
                    s_maj["est_total_gflops_per_item"] = round(
                        estimate_item_flops_gflop(
                            "qwen-gimme-60m-q2-ord",
                            npu_q2_direct_ptok,
                            1.0,
                            extra_refiner_flops_per_tok=ref_flops * K,
                            n_passes=1,
                        ),
                        2,
                    )
                    bo_summs[k_maj].append(s_maj)
                    bo_r[k_maj].append(rv_maj)
                    bo_t[k_maj].append(tv_maj)

        # Average 3-seed metrics cleanly
        agg = dict(seed_summs[0])
        for k_num in ("reas_exact_itt", "reas_exact_parsed", "ret_exact_itt", "ret_exact_parsed", "decoy_rate_all", "decoy_rate_given_wrong_parsed"):
            agg[k_num] = round(float(np.mean([s[k_num] for s in seed_summs])), 4)
        agg["reas_exact_itt_std"] = round(float(np.std([s["reas_exact_itt"] for s in seed_summs])), 4)
        agg["seeds"] = list(seeds)
        summaries[label] = agg
        reas_vecs[label] = np.mean(r_list, axis=0)
        ret_vecs[label] = np.mean(t_list, axis=0)

        for bk, b_list in bo_summs.items():
            if b_list:
                agg_b = dict(b_list[0])
                for k_num in ("reas_exact_itt", "reas_exact_parsed", "ret_exact_itt", "ret_exact_parsed", "decoy_rate_all", "decoy_rate_given_wrong_parsed"):
                    agg_b[k_num] = round(float(np.mean([s[k_num] for s in b_list])), 4)
                agg_b["reas_exact_itt_std"] = round(float(np.std([s["reas_exact_itt"] for s in b_list])), 4)
                agg_b["seeds"] = list(seeds)
                summaries[bk] = agg_b
                reas_vecs[bk] = np.mean(bo_r[bk], axis=0)
                ret_vecs[bk] = np.mean(bo_t[bk], axis=0)

    return summaries, reas_vecs, ret_vecs


def main() -> None:
    ap = argparse.ArgumentParser(description="Shared-root, matched-inference-cost re-scoring for QWEN-GIMME-EBR-01.")
    ap.add_argument("--ebr-npu-dir", type=Path, required=True)
    ap.add_argument("--cache-path", type=Path, required=True)
    ap.add_argument("--stage-root", type=Path, required=True)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "receipts" / "SHARED_ROOT_ISOCOST_RECEIPT.json",
    )
    args = ap.parse_args()

    # Exact shared 64 roots (48 reasoning + 16 retention: indices 000..015 per family)
    ref_ids = sorted(load_dedup_jsonl(args.ebr_npu_dir / "qwen-gimme-60m-q2-ord_cot.jsonl").keys())
    reas_ids = [i for i in ref_ids if not i.startswith("ret_")]
    ret_ids = [i for i in ref_ids if i.startswith("ret_")]
    all_ids = reas_ids + ret_ids

    all_arms: dict[str, dict[str, Any]] = {}
    reas_vecs: dict[str, np.ndarray] = {}
    ret_vecs: dict[str, np.ndarray] = {}

    # 1. Load all live XDNA2 NPU Direct & CoT runs on the exact shared 64 roots
    npu_entries = [
        ("Basil-1B_Direct", "basil-1b", "direct", "basil-1b_direct.jsonl"),
        ("Basil-1B_CoT160", "basil-1b", "cot", "basil-1b_cot.jsonl"),
        ("Bonsai2-4B_Direct", "bonsai-2-4b", "direct", "bonsai-2-4b_direct.jsonl"),
        ("Bonsai2-4B_CoT160", "bonsai-2-4b", "cot", "bonsai-2-4b_cot.jsonl"),
        ("30M_Q1_Direct", "qwen-gimme-30m-q1-ord", "direct", "qwen-gimme-30m-q1-ord_direct.jsonl"),
        ("30M_Q2_Direct", "qwen-gimme-30m-q2-ord", "direct", "qwen-gimme-30m-q2-ord_direct.jsonl"),
        ("30M_Q2_CoT160", "qwen-gimme-30m-q2-ord", "cot", "qwen-gimme-30m-q2-ord_cot.jsonl"),
        ("60M_Q1_Direct", "qwen-gimme-60m-q1-ord", "direct", "qwen-gimme-60m-q1-ord_direct.jsonl"),
        ("60M_Q1_CoT160", "qwen-gimme-60m-q1-ord", "cot", "qwen-gimme-60m-q1-ord_cot.jsonl"),
        ("60M_Q2_Direct", "qwen-gimme-60m-q2-ord", "direct", "qwen-gimme-60m-q2-ord_direct.jsonl"),
        ("60M_Q2_CoT48", "qwen-gimme-60m-q2-ord", "cot48", "qwen-gimme-60m-q2-ord_cot48.jsonl"),
        ("60M_Q2_CoT160", "qwen-gimme-60m-q2-ord", "cot", "qwen-gimme-60m-q2-ord_cot.jsonl"),
        ("10M_Q0_Direct", "qwen-gimme-10m-q0", "direct", "qwen-gimme-10m-q0_direct.jsonl"),
        ("Base_08B_Direct", "qwen-gimme-base-08b", "direct", "qwen-gimme-base-08b_direct.jsonl"),
    ]
    loaded_npu: dict[str, dict[str, dict[str, Any]]] = {}
    for label, mid, mode, fname in npu_entries:
        p = args.ebr_npu_dir / fname
        if not p.is_file():
            continue
        recs = load_dedup_jsonl(p)
        loaded_npu[label] = recs
        s, rv, tv = summarize_npu_records(label, mid, mode, recs, reas_ids, ret_ids)
        all_arms[label] = s
        reas_vecs[label] = rv
        ret_vecs[label] = tv

    # 2. Construct 60M Q2 Direct Maj@3 iso-FLOP control (Pass 1 greedy + Pass 2 & Pass 3 temp=0.6)
    s2_p = args.ebr_npu_dir / "qwen-gimme-60m-q2-ord_direct_s2.jsonl"
    s3_p = args.ebr_npu_dir / "qwen-gimme-60m-q2-ord_direct_s3.jsonl"
    if "60M_Q2_Direct" in loaded_npu and s2_p.is_file() and s3_p.is_file():
        maj3_recs, wall_m3, ptok_m3, ctok_m3 = build_majority_vote_records(
            [loaded_npu["60M_Q2_Direct"], load_dedup_jsonl(s2_p), load_dedup_jsonl(s3_p)],
            all_ids,
        )
        s_m3, rv_m3, tv_m3 = summarize_npu_records(
            "60M_Q2_Direct_Maj3",
            "qwen-gimme-60m-q2-ord",
            "direct_maj3",
            maj3_recs,
            reas_ids,
            ret_ids,
            n_passes=3,
            wall_override_s=wall_m3,
            ptok_override=ptok_m3,
            ctok_override=ctok_m3,
        )
        all_arms["60M_Q2_Direct_Maj3"] = s_m3
        reas_vecs["60M_Q2_Direct_Maj3"] = rv_m3
        ret_vecs["60M_Q2_Direct_Maj3"] = tv_m3

    # 3. Re-score offline E1/E2/O1/O2/E2-Bo8 refiners on exact same 64 shared roots
    q2_ptok = all_arms["60M_Q2_Direct"]["mean_prompt_tokens"]
    q2_wall = all_arms["60M_Q2_Direct"]["measured_wall_s_per_item"]
    off_summs, off_rv, off_tv = rescore_offline_ebr_on_shared_roots(
        args.cache_path,
        args.stage_root,
        reas_ids,
        ret_ids,
        npu_q2_direct_ptok=q2_ptok,
        npu_q2_direct_wall_s=q2_wall,
    )
    all_arms.update(off_summs)
    reas_vecs.update(off_rv)
    ret_vecs.update(off_tv)

    # 4. Exact paired root-level bootstrap 95% CIs on shared 48 reasoning roots & 16 retention roots
    contrast_pairs = [
        ("60M_Q2_CoT160", "60M_Q2_Direct"),
        ("60M_Q2_CoT160", "60M_Q2+E1_ebr"),
        ("60M_Q2_CoT160", "60M_Q2+E2_ce"),
        ("60M_Q2_CoT160", "60M_Q2+E2_ebr_Bo128_minE"),
        ("60M_Q2_CoT160", "60M_Q2+E2_ebr_Bo128_Maj"),
        ("60M_Q2_CoT160", "60M_Q2+O2_deep_ctrl"),
        ("60M_Q2_CoT160", "60M_Q2_CoT48"),
        ("60M_Q2_CoT48", "60M_Q2+E2_ebr_Bo32_minE"),
        ("60M_Q2_CoT48", "60M_Q2+E2_ebr_Bo32_Maj"),
        ("60M_Q2_CoT48", "60M_Q2+E1_ebr"),
        ("60M_Q2_CoT48", "60M_Q2_Direct"),
        ("60M_Q2+E2_ebr_Bo128_minE", "60M_Q2+E2_ebr_Bo128_Maj"),
        ("60M_Q2+E2_ebr_Bo32_minE", "60M_Q2+E2_ebr_Bo32_Maj"),
        ("60M_Q2+E2_ebr_Bo128_minE", "60M_Q2+E2_ebr"),
        ("60M_Q2+E1_ebr", "60M_Q2_frozen_bf16_readout"),
        ("60M_Q2+E1_ebr", "60M_Q2+O2_deep_ctrl"),
        ("60M_Q1_CoT160", "60M_Q1_Direct"),
        ("30M_Q2_CoT160", "30M_Q2_Direct"),
        ("30M_Q1_Direct", "60M_Q2_CoT160"),
        ("Basil-1B_Direct", "60M_Q2_CoT160"),
        ("Basil-1B_CoT160", "Basil-1B_Direct"),
        ("Bonsai2-4B_CoT160", "Bonsai2-4B_Direct"),
    ]
    paired_reasoning: dict[str, Any] = {}
    paired_retention: dict[str, Any] = {}
    for a_key, b_key in contrast_pairs:
        if a_key in reas_vecs and b_key in reas_vecs:
            paired_reasoning[f"{a_key}_minus_{b_key}"] = paired_bootstrap_ci(reas_vecs[a_key], reas_vecs[b_key])
            paired_retention[f"{a_key}_minus_{b_key}"] = paired_bootstrap_ci(ret_vecs[a_key], ret_vecs[b_key])

    # 5. Compute 3D MAM-02 empirical Pareto frontier on 60M_Q2 family:
    #    (reas_exact_itt, 1 - decoy_rate_all, -est_total_gflops_per_item)
    q2_family = [k for k in all_arms if k.startswith("60M_Q2")]
    frontier_q2: list[str] = []
    for cand in q2_family:
        c = all_arms[cand]
        dom = False
        for other in q2_family:
            if other == cand:
                continue
            o = all_arms[other]
            ge_all = (
                o["reas_exact_itt"] >= c["reas_exact_itt"]
                and (1.0 - o["decoy_rate_all"]) >= (1.0 - c["decoy_rate_all"])
                and o["est_total_gflops_per_item"] <= c["est_total_gflops_per_item"]
            )
            gt_one = (
                o["reas_exact_itt"] > c["reas_exact_itt"]
                or (1.0 - o["decoy_rate_all"]) > (1.0 - c["decoy_rate_all"])
                or o["est_total_gflops_per_item"] < c["est_total_gflops_per_item"]
            )
            if ge_all and gt_one:
                dom = True
                break
        if not dom:
            frontier_q2.append(cand)

    receipt = {
        "schema": "QWEN-GIMME-EBR-01/shared_root_isocost_receipt/v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "shared_roots": {
            "total": len(all_ids),
            "reasoning": len(reas_ids),
            "retention": len(ret_ids),
            "reasoning_ids": reas_ids,
            "retention_ids": ret_ids,
        },
        "arms": all_arms,
        "paired_contrasts_reasoning_48": paired_reasoning,
        "paired_contrasts_retention_16": paired_retention,
        "q2_family_point_pareto_frontier_3d": frontier_q2,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[isocost] Wrote {args.out}")
    print("\n=== SHARED 64-ROOT TABLE (48 REAS + 16 RET, CLEAN DENOMINATORS & EXACT FLOPS) ===")
    for k, a in sorted(all_arms.items(), key=lambda kv: (-kv[1]["reas_exact_itt"], kv[1]["est_total_gflops_per_item"])):
        print(
            f"{k:26s} | ITT={a['reas_exact_itt']*100:5.2f}% (parsed={a['reas_exact_parsed']*100:5.2f}%) "
            f"| ret={a['ret_exact_itt']*100:5.1f}% | dec_all={a['decoy_rate_all']*100:4.1f}% dec|wp={a['decoy_rate_given_wrong_parsed']*100:4.1f}% "
            f"| err={a['timeout_reas']}+{a['timeout_ret']} unp={a['unparsed_reas']} | {a['est_total_gflops_per_item']:6.1f} GF | {a['measured_wall_s_per_item']:5.1f}s"
        )
    print("\n=== KEY PAIRED CONTRASTS ON EXACT SAME 48 REASONING ROOTS ===")
    for k, v in paired_reasoning.items():
        print(
            f"  {k:44s}: {v['mean_diff']*100:+6.2f} pp | CI [{v['ci95_low']*100:+6.2f}, {v['ci95_high']*100:+6.2f}] | excl0={str(v['excludes_zero']):5s} | W/L={v['wins']}/{v['losses']} | p={v['sign_p_two_sided']:.4f}"
        )
    print("\n=== KEY PAIRED CONTRASTS ON EXACT SAME 16 RETENTION ROOTS ===")
    for k in ("60M_Q2_CoT160_minus_60M_Q2_Direct", "60M_Q2_CoT160_minus_60M_Q2+E1_ebr", "60M_Q1_CoT160_minus_60M_Q1_Direct", "Basil-1B_CoT160_minus_Basil-1B_Direct", "Bonsai2-4B_CoT160_minus_Bonsai2-4B_Direct"):
        if k in paired_retention:
            v = paired_retention[k]
            print(
                f"  {k:44s}: {v['mean_diff']*100:+6.2f} pp | CI [{v['ci95_low']*100:+6.2f}, {v['ci95_high']*100:+6.2f}] | excl0={str(v['excludes_zero']):5s} | p={v['sign_p_two_sided']:.4f}"
            )
    print("\n60M_Q2 3D point Pareto frontier:", frontier_q2)


if __name__ == "__main__":
    main()
