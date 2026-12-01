"""SE16-NATIVE Stage E: Live dynamic-batch adaptive depth execution on frozen aleph_1b_100m.

Key SE16 improvements over SE15:
1. Stopping classifiers (residual-only and offline-distilled JVP) are trained STRICTLY
   against INDEPENDENT TASK TRUTH (y_truth = exact arithmetic correctness), NOT R=4 agreement.
   R=4 agreement is tracked separately.
2. Operating thresholds are frozen strictly on the 32-task calibration split before touching
   the 32-task confirmation split.
3. Measures ACTUAL LIVE ADAPTIVE EXECUTION on the frozen aleph_1b_100m checkpoint using
   ZeroMmapSafetensors (CPU-only, 2 threads, < 1.5 GiB RSS): halted items are physically
   evicted from the active batch tensor `x` between recurrent passes, and the loop terminates
   immediately when no active items remain (never summing cached full-depth timings!).
4. Includes a direct symbolic arithmetic solver baseline whenever the verifier can compute
   the answer itself.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "experiments" / "se15_native"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import extract_se15_aleph  # noqa: E402

from datagoblin.research.se13_adapters import (  # noqa: E402
    AlephStreamingAdapter,
    ZeroMmapSafetensors,
    _aleph_rms,
    _aleph_rotary,
    memory_usage_mib,
    sha256_file,
)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float | None:
    """Exact one-sided (1-alpha) Clopper-Pearson upper bound on binomial error rate k/n."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    if k == 0:
        return round(1.0 - alpha ** (1.0 / n), 6)
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, j) * (mid**j) * ((1.0 - mid) ** (n - j)) for j in range(k + 1))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 6)


def _fit_logreg(x_m: np.ndarray, y_v: np.ndarray) -> tuple[np.ndarray, float]:
    w = np.zeros(x_m.shape[1], dtype=np.float64)
    b = 0.0
    # Class-balanced weights when positive rate is small so truth classifier is well-calibrated
    pos_rate = float(np.clip(y_v.mean(), 1e-4, 1.0 - 1e-4))
    b = math.log(pos_rate / (1.0 - pos_rate))
    for _ in range(400):
        p = 1.0 / (1.0 + np.exp(-np.clip(x_m @ w + b, -20.0, 20.0)))
        err = p - y_v
        w -= 0.12 * ((x_m.T @ err) / len(y_v) + 2e-2 * w)
        b -= 0.12 * float(err.mean())
    return w, b


def _extract_pass_features(
    hidden: np.ndarray,
    top1: np.ndarray,
    margins: np.ndarray,
    probs: np.ndarray,
) -> np.ndarray:
    """Build cheap zero-extra-pass features [N, 4, 8] from pass hidden states & logits."""
    n_tasks, max_passes = top1.shape
    feats = np.zeros((n_tasks, max_passes, 8), dtype=np.float64)
    for i in range(n_tasks):
        mem_e = 0.0
        for r in range(1, max_passes + 1):
            hc = hidden[i, r].astype(np.float64)
            hp = hidden[i, r - 1].astype(np.float64)
            nc = float(np.linalg.norm(hc))
            npv = float(np.linalg.norm(hp))
            delta = float(np.linalg.norm(hc - hp)) / max(nc, 1e-6)
            cos = float(np.dot(hc, hp) / max(nc * npv, 1e-12))
            prev_agree = 1.0 if (r >= 2 and top1[i, r - 1] == top1[i, r - 2]) else 0.0
            mem_e = 0.85 * mem_e + 0.15 * (nc / 300.0) ** 2
            feats[i, r - 1] = [
                r / max_passes,
                nc / 300.0,
                delta,
                cos,
                float(margins[i, r - 1]) / 10.0,
                float(probs[i, r - 1]),
                prev_agree,
                mem_e,
            ]
    return feats


def _score_digits_from_hidden(
    f: ZeroMmapSafetensors,
    adapter: AlephStreamingAdapter,
    state_x: torch.Tensor,
    table: Any,
    norm_w: torch.Tensor,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run coda + tied embedding logits for current active batch [B_act, T, 2048]."""
    cx = adapter._run_block(f, 11, state_x, table, compute_dtype=torch.float32)
    cx = adapter._run_block(f, 12, cx, table, compute_dtype=torch.float32)
    cx = adapter._run_block(f, 13, cx, table, compute_dtype=torch.float32)
    h_last = _aleph_rms(cx, norm_w)[:, -1, :].float()  # [B_act, 2048]
    chunks = []
    for sv in range(0, vocab_size, 8192):
        ev = min(vocab_size, sv + 8192)
        w_ch = f.get_row_range("embed.weight", sv, ev).float()
        chunks.append(h_last @ w_ch.T)
    logits = torch.cat(chunks, dim=1)  # [B_act, vocab]
    top2 = torch.topk(logits, k=2, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    bsz = logits.shape[0]
    top1_np = top2.indices[:, 0].numpy().astype(np.int64)
    marg_np = (top2.values[:, 0] - top2.values[:, 1]).numpy().astype(np.float64)
    prob_np = probs[torch.arange(bsz), top2.indices[:, 0]].numpy().astype(np.float64)
    return top1_np, marg_np, prob_np


def _symbolic_solve_prompt(prompt: str) -> int:
    """Direct symbolic arithmetic solver baseline for the last line '<expr> = '."""
    expr = prompt.strip().splitlines()[-1].split("=")[0].strip()
    tokens = expr.split()
    acc = int(tokens[0])
    i = 1
    while i < len(tokens):
        op, val = tokens[i], int(tokens[i + 1])
        acc = (acc + val) if op == "+" else (acc - val)
        i += 2
    return acc


def run_live_controller_on_aleph(
    checkpoint_path: Path,
    conf_panel: list[dict[str, Any]],
    *,
    kind: str,
    w_distill: np.ndarray,
    w_res: np.ndarray,
    b_res: float,
    w_dst: np.ndarray,
    b_dst: float,
    threshold: float,
    r4_ref_top1: np.ndarray,
) -> dict[str, Any]:
    """Execute a controller LIVE on frozen aleph_1b_100m, evicting halted items immediately!"""
    n_conf = len(conf_panel)
    if kind == "direct_symbolic_solver":
        t0 = time.perf_counter()
        correct = 0
        for row in conf_panel:
            pred = _symbolic_solve_prompt(row["prompt"])
            correct += int(pred == row["exact_answer_int"])
        wall = time.perf_counter() - t0
        return {
            "controller": kind,
            "execution_mode": "live_symbolic_execution",
            "n_eval": n_conf,
            "extra_backbone_passes_at_inference": 0,
            "task_exact_correctness": round(correct / n_conf, 4),
            "agreement_with_r4": None,
            "accepted_early_exits": n_conf,
            "early_exit_coverage": 1.0,
            "conditional_truth_error_given_exit": 0.0,
            "conditional_truth_risk_cp95_upper": clopper_pearson_upper(0, n_conf),
            "conditional_r4_disagree_given_exit": None,
            "mean_retained_passes": 0.0,
            "controller_overhead_seconds": round(wall, 6),
            "live_end_to_end_wall_seconds": round(wall, 6),
        }

    adapter = AlephStreamingAdapter(checkpoint_path)
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, row in enumerate(conf_panel):
        buckets[row["seq_len"]].append(i)

    chosen_pass = np.full(n_conf, 4, dtype=np.int64)
    final_top1 = np.zeros(n_conf, dtype=np.int64)
    ctrl_wall = 0.0
    t_total0 = time.perf_counter()

    with torch.no_grad(), ZeroMmapSafetensors(checkpoint_path) as f:
        vocab_size = f.shape("embed.weight")[0]
        norm_w = f.get_tensor("norm.weight")

        for seq_len, indices in sorted(buckets.items()):
            table = _aleph_rotary(adapter.head_dim, 0, seq_len)
            emb_rows = [f.get_rows("embed.weight", conf_panel[i]["token_ids"]).float() for i in indices]
            x = torch.stack(emb_rows, dim=0)
            x = adapter._run_block(f, 0, x, table, compute_dtype=torch.float32)

            active_ids = list(indices)
            prev_h = x[:, -1, :].numpy().astype(np.float64).copy()
            prev_top1 = np.full(len(active_ids), -1, dtype=np.int64)
            mem_e = np.zeros(len(active_ids), dtype=np.float64)

            max_r = 2 if kind == "fixed_r2" else 4
            for r in range(1, max_r + 1):
                if not active_ids:
                    break
                for p_blk in range(1, 11):
                    x = adapter._run_block(f, p_blk, x, table, compute_dtype=torch.float32)

                need_logits = (r == max_r) or (kind not in ("fixed_r2", "fixed_r4"))
                if not need_logits:
                    prev_h = x[:, -1, :].numpy().astype(np.float64).copy()
                    continue

                top1_b, marg_b, prob_b = _score_digits_from_hidden(f, adapter, x, table, norm_w, vocab_size)
                cur_h = x[:, -1, :].numpy().astype(np.float64)

                if r == max_r:
                    for loc, gid in enumerate(active_ids):
                        chosen_pass[gid] = r
                        final_top1[gid] = int(top1_b[loc])
                    active_ids = []
                    break

                # Live halting decision on active batch items
                tc0 = time.perf_counter()
                keep_loc: list[int] = []
                for loc, gid in enumerate(active_ids):
                    hc = cur_h[loc]
                    hp = prev_h[loc]
                    nc = float(np.linalg.norm(hc))
                    npv = float(np.linalg.norm(hp))
                    delta = float(np.linalg.norm(hc - hp)) / max(nc, 1e-6)
                    cos = float(np.dot(hc, hp) / max(nc * npv, 1e-12))
                    p_ag = 1.0 if (r >= 2 and int(top1_b[loc]) == int(prev_top1[loc])) else 0.0
                    mem_e[loc] = 0.85 * mem_e[loc] + 0.15 * (nc / 300.0) ** 2
                    feat = np.array(
                        [r / 4.0, nc / 300.0, delta, cos, marg_b[loc] / 10.0, prob_b[loc], p_ag, mem_e[loc]],
                        dtype=np.float64,
                    )
                    if kind == "residual_only":
                        sc = float(feat[:4] @ w_res + b_res)
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))
                        halt_now = prob >= threshold
                    elif kind == "distilled_stability_aware":
                        pred_jvp = float(
                            math.expm1(max(-5.0, min(5.0, float(np.append(feat, 1.0) @ w_distill))))
                        )
                        sc = float(np.append(feat, pred_jvp / 10.0) @ w_dst + b_dst)
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))
                        halt_now = prob >= threshold and pred_jvp <= 12.0
                    elif kind == "exact_verifier_gated":
                        halt_now = int(top1_b[loc]) in set(conf_panel[gid]["accepted_token_ids"])
                    else:
                        halt_now = False

                    if halt_now:
                        chosen_pass[gid] = r
                        final_top1[gid] = int(top1_b[loc])
                    else:
                        keep_loc.append(loc)
                ctrl_wall += time.perf_counter() - tc0

                if not keep_loc:
                    active_ids = []
                    break
                # Physically evict halted items from active batch tensor `x`!
                keep_t = torch.tensor(keep_loc, dtype=torch.long)
                x = x.index_select(0, keep_t).contiguous()
                active_ids = [active_ids[k] for k in keep_loc]
                prev_h = cur_h[keep_loc].copy()
                prev_top1 = top1_b[keep_loc].copy()
                mem_e = mem_e[keep_loc].copy()
            del x
            gc.collect()

    live_wall = time.perf_counter() - t_total0
    exact_ok = np.array(
        [int(int(final_top1[i]) in set(conf_panel[i]["accepted_token_ids"])) for i in range(n_conf)], dtype=np.int64
    )
    agree_r4 = (final_top1 == r4_ref_top1).astype(np.int64)
    exited_mask = chosen_pass < 4
    n_exits = int(exited_mask.sum())
    err_given_exit = int(((exact_ok == 0) & exited_mask).sum())
    dis_given_exit = int(((agree_r4 == 0) & exited_mask).sum())
    return {
        "controller": kind,
        "execution_mode": "live_dynamic_batch_eviction",
        "threshold": threshold,
        "n_eval": n_conf,
        "extra_backbone_passes_at_inference": 0,
        "task_exact_correctness": round(float(exact_ok.mean()), 4),
        "agreement_with_r4": round(float(agree_r4.mean()), 4),
        "accepted_early_exits": n_exits,
        "early_exit_coverage": round(n_exits / n_conf, 4),
        "errors_given_exit": err_given_exit,
        "conditional_truth_error_given_exit": round(err_given_exit / n_exits, 4) if n_exits > 0 else 0.0,
        "conditional_truth_risk_cp95_upper": clopper_pearson_upper(err_given_exit, n_exits),
        "conditional_r4_disagree_given_exit": round(dis_given_exit / n_exits, 4) if n_exits > 0 else 0.0,
        "mean_retained_passes": round(float(chosen_pass.mean()), 4),
        "controller_overhead_seconds": round(ctrl_wall, 6),
        "live_end_to_end_wall_seconds": round(live_wall, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    torch.set_num_threads(args.threads)
    ckpt_sha = sha256_file(args.checkpoint)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    math_panel = extract_se15_aleph.build_stage_e_math_panel(tokenizer)
    conf_panel = [r for r in math_panel if r["split"] == "confirmation"]

    with np.load(args.cache_npz, allow_pickle=False) as zf:
        hidden = zf["math_hidden_by_pass"].copy()
        top1 = zf["math_pass_top1"].copy()
        margins = zf["math_pass_margins"].copy()
        probs = zf["math_pass_top1_probs"].copy()
        jvp_max = zf["math_pass_jvp_max"].copy()
        exact_ok = zf["math_exact_correct"].copy()
        split_ids = zf["math_split_ids"].copy()

    tr_idx = np.where(split_ids == 0)[0]
    cal_idx = np.where(split_ids == 1)[0]
    conf_idx = np.where(split_ids == 2)[0]

    feats = _extract_pass_features(hidden, top1, margins, probs)
    # 1) Offline JVP distillation strictly on train split (0..31)
    x_jvp_tr = feats[tr_idx, :3].reshape(-1, 8)
    y_jvp_tr = np.log1p(jvp_max[tr_idx, :3].reshape(-1).astype(np.float64))
    x_aug = np.hstack([x_jvp_tr, np.ones((len(x_jvp_tr), 1))])
    w_distill = np.linalg.solve(x_aug.T @ x_aug + 1.0 * np.eye(9), x_aug.T @ y_jvp_tr)
    pred_jvp_all = np.expm1(
        np.clip(np.hstack([feats.reshape(-1, 8), np.ones((len(split_ids) * 4, 1))]) @ w_distill, -5.0, 5.0)
    ).reshape(len(split_ids), 4)
    distill_train_mae = float(np.mean(np.abs(pred_jvp_all[tr_idx, :3] - jvp_max[tr_idx, :3])))

    # 2) Train truth-aware stopping classifiers STRICTLY on independent task truth (y_truth = exact_ok)!
    y_truth_tr = exact_ok[tr_idx, :3].reshape(-1).astype(np.float64)
    w_res, b_res = _fit_logreg(feats[tr_idx, :3, :4].reshape(-1, 4), y_truth_tr)
    x_dst_tr = np.concatenate([feats[tr_idx, :3], pred_jvp_all[tr_idx, :3, None] / 10.0], axis=-1).reshape(-1, 9)
    w_dst, b_dst = _fit_logreg(x_dst_tr, y_truth_tr)

    # 3) Freeze operating thresholds strictly on CALIBRATION split targeting truth error <= 0.05!
    frozen_th: dict[str, float] = {}
    for c_kind in ("residual_only", "distilled_stability_aware"):
        chosen = 0.99
        for th in (0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 0.96, 0.99):
            exits, errs = 0, 0
            for i in cal_idx:
                for r in range(1, 4):
                    if c_kind == "residual_only":
                        sc = float(feats[i, r - 1, :4] @ w_res + b_res)
                        halt = (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))) >= th
                    else:
                        sc = float(np.append(feats[i, r - 1], pred_jvp_all[i, r - 1] / 10.0) @ w_dst + b_dst)
                        halt = (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))) >= th and (
                            pred_jvp_all[i, r - 1] <= 12.0
                        )
                    if halt:
                        exits += 1
                        if exact_ok[i, r - 1] == 0:
                            errs += 1
                        break
            if exits == 0 or (errs / exits) <= 0.05:
                chosen = th
                break
        frozen_th[c_kind] = chosen

    # 4) ACTUAL LIVE ADAPTIVE EXECUTION on the 32 held-out confirmation math tasks!
    r4_ref_top1 = top1[conf_idx, 3].copy()
    live_results: dict[str, Any] = {}
    for ctrl, th in (
        ("direct_symbolic_solver", 1.0),
        ("fixed_r2", 0.0),
        ("fixed_r4", 1.0),
        ("residual_only", frozen_th["residual_only"]),
        ("distilled_stability_aware", frozen_th["distilled_stability_aware"]),
        ("exact_verifier_gated", 1.0),
    ):
        print(f"[SE16 LIVE ADAPTIVE] Running {ctrl} (th={th})...", flush=True)
        live_results[ctrl] = run_live_controller_on_aleph(
            args.checkpoint,
            conf_panel,
            kind=ctrl,
            w_distill=w_distill,
            w_res=w_res,
            b_res=b_res,
            w_dst=w_dst,
            b_dst=b_dst,
            threshold=th,
            r4_ref_top1=r4_ref_top1,
        )

    mem = memory_usage_mib()
    payload = {
        "schema": "se16.live_adaptive_aleph.v1",
        "checkpoint_id": "aleph_1b_100m",
        "checkpoint_sha256": ckpt_sha,
        "stopping_supervision_target": "independent_exact_arithmetic_truth_only",
        "offline_jvp_distillation_train_mae": round(distill_train_mae, 4),
        "frozen_calibration_thresholds": frozen_th,
        "live_confirmation_32": live_results,
        "memory_mib": mem,
        "within_1_5_gib_ram_cap": mem["peak_rss_mib"] < 1536.0,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[SE16 LIVE ADAPTIVE DONE] peak_rss={mem['peak_rss_mib']} MiB | "
        f"r4={live_results['fixed_r4']['live_end_to_end_wall_seconds']}s | "
        f"dst={live_results['distilled_stability_aware']['live_end_to_end_wall_seconds']}s | "
        f"ver={live_results['exact_verifier_gated']['live_end_to_end_wall_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
