"""Phase C: Controlled multi-seed Channel-Fidelity Ablation (authentic thinking vs vis2think).

Controls simultaneously for:
- Exact 1-to-1 (root, order) task distribution across families.
- Matched trace length and total supervised training-token budget.
- Identical starting weights (HF-restored Authentic Star), batch size, LR schedule,
  retention anchor set, and optimization steps across two independent seeds (101, 202).
"""

from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.corpus import grade_response, load_panel
from datagoblin.goblinbench_v3.metrics import paired_comparison, summarize_arm
from datagoblin.goblinbench_v3.mining import (
    build_clean_native_turn,
    build_opsd_teacher_prompt,
    expected_answer_line,
    strip_final_answer_line,
)
from datagoblin.goblinbench_v3.tinker_runner import (
    EFFORT,
    build_sft_datums,
    eval_panel,
    get_renderer,
    load_tinker_key,
    probe_logprob_drift,
    sample_one,
)

from . import MODEL


def _percentile(vals: list[int], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((pct / 100.0) * (len(s) - 1))))
    return float(s[idx])


def _stopping_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lens = [int(r["generated_tokens"]) for r in rows]
    clean_lens = [int(r["generated_tokens"]) for r in rows if r["clean"]]
    summ = summarize_arm(rows)
    return {
        "accuracy": summ["accuracy"],
        "correct": summ["correct"],
        "presentations": summ["presentations"],
        "both_orders_correct": summ["both_orders_correct"],
        "roots": summ["roots"],
        "truncated": summ["truncated"],
        "truncation_rate": summ["truncated"] / max(1, summ["presentations"]),
        "wrong_completed": summ["wrong_completed"],
        "mean_gen_tokens": round(summ["mean_gen_tokens"], 1),
        "p50_tokens": _percentile(lens, 50),
        "p90_tokens": _percentile(lens, 90),
        "clean_mean_tokens": round(sum(clean_lens) / len(clean_lens), 1) if clean_lens else 0.0,
        "le_1024": summ["budget_curve_counts"]["le_1024"],
        "le_2048": summ["budget_curve_counts"]["le_2048"],
        "exact_per_1k_comp_tokens": round(summ["exact_per_1k_comp_tokens"], 4),
    }


def _length_matched_vis2think_prompt(
    pub: dict[str, Any], gld: dict[str, Any], order: int, target_tokens: int
) -> tuple[str, str, list[int]]:
    """Build a leak-free visible-to-thinking prompt targeting ~target_tokens of visible derivation."""
    s_prompt, base_t_prompt, perm = build_opsd_teacher_prompt(pub, gld, order=order)
    # Approximate ~1.35 tokens per word; clamp target words to a realistic detailed range.
    target_words = max(250, min(1400, round(target_tokens / 1.35)))
    lo_w = int(target_words * 0.85)
    hi_w = int(target_words * 1.15)
    t_prompt = base_t_prompt.replace(
        "(300-650 words,",
        f"({lo_w}-{hi_w} words, showing every intermediate rational calculation explicitly,",
    )
    return s_prompt, t_prompt, perm


def harvest_matched_channel_pairs(
    rend: Any,
    sampler: Any,
    v3_pack_dir: Path,
    v3_authentic_cache: Path,
    cache_path: Path,
    *,
    per_family: int = 4,
    workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build exact 1-to-1 (root, order) length-matched authentic vs vis2think training pairs."""
    train_panel = load_panel(v3_pack_dir, "train") + load_panel(v3_pack_dir, "bf02_train_acq")
    ret_train = load_panel(v3_pack_dir, "retention_train")
    pub_by_id = {p["id"]: p for p, _ in train_panel + ret_train}
    gld_by_id = {g["id"]: g for _, g in train_panel + ret_train}

    auth_rows = [
        json.loads(line) for line in v3_authentic_cache.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    auth_ok = [r for r in auth_rows if r.get("verified")]

    # Select balanced authentic targets across 6 families (4 per family = 24 exact pairs) + 8 shared anchors.
    target_fams = ("bf02_acquisition", "voi_acquisition", "loop_budget", "mech_gate", "molt_memory", "formal_series")
    selected_auth: list[dict[str, Any]] = []
    used_keys: set[tuple[str, int]] = set()
    for fam in target_fams:
        pool = [r for r in auth_ok if r["family"] == fam and r["root"] in pub_by_id]
        # Prefer moderate-length authentic traces (700..2200 tok) so vis2think can closely match length!
        pool.sort(key=lambda r: (abs(int(r["generated_tokens"]) - 1250), r["root"], int(r["order"])))
        for r in pool[:per_family]:
            selected_auth.append(r)
            used_keys.add((r["root"], int(r["order"])))

    # Shared retention anchors (disjoint from selected_auth) held identical across BOTH arms.
    shared_anchors: list[dict[str, Any]] = []
    for fam, quota in (("formal_series", 4), ("bf02_resource", 2), ("bf02_artifact", 2)):
        pool = [
            r
            for r in auth_ok
            if r["family"] == fam and (r["root"], int(r["order"])) not in used_keys and r["root"] in pub_by_id
        ]
        pool.sort(key=lambda r: (r["root"], int(r["order"])))
        shared_anchors.extend(pool[:quota])

    # Load or generate length-matched vis2think partners for each selected_auth item.
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached_v2t: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached_v2t[(r["root"], int(r["order"]))] = r

    def _est_tokens(text: str) -> int:
        tok = getattr(rend, "tokenizer", None)
        if tok is not None and hasattr(tok, "encode"):
            return len(tok.encode(text, add_special_tokens=False))
        return max(1, len(text) // 3)

    jobs = [r for r in selected_auth if (r["root"], int(r["order"])) not in cached_v2t]

    def _gen_partner(auth_item: dict[str, Any]) -> dict[str, Any]:
        rid = auth_item["root"]
        order = int(auth_item["order"])
        pub, gld = pub_by_id[rid], gld_by_id[rid]
        auth_th = "\n".join(
            b.get("thinking", "")
            for b in auth_item["assistant_content"]
            if isinstance(b, dict) and b.get("type") == "thinking"
        ).strip()
        target_tok = _est_tokens(auth_th)
        s_prompt, t_prompt, perm = _length_matched_vis2think_prompt(pub, gld, order, target_tok)
        target_str = expected_answer_line(pub, gld, perm)
        cands: list[dict[str, Any]] = []
        for temp in (0.25, 0.55):
            res = sample_one(rend, sampler, t_prompt, cap=4096, effort=0.05, temperature=temp, seed=None)[0]
            grade = grade_response(pub, gld, perm, res["text"], clean=res["clean"])
            deriv = strip_final_answer_line(res["text"])
            clean_turn = build_clean_native_turn(deriv, target_str, min_thinking_chars=100)
            if clean_turn is not None and grade["correct"] and res["clean"]:
                tok_est = _est_tokens(deriv) + 8
                cands.append(
                    {
                        "assistant_content": clean_turn,
                        "generated_tokens": tok_est,
                        "abs_len_diff": abs(tok_est - target_tok),
                    }
                )
        best = min(cands, key=lambda c: c["abs_len_diff"]) if cands else None
        return {
            "root": rid,
            "family": pub["family"],
            "order": order,
            "role": "matched_v2t",
            "verified": best is not None,
            "target_auth_tokens": target_tok,
            "student_prompt": s_prompt,
            "assistant_content": best["assistant_content"] if best else None,
            "generated_tokens": best["generated_tokens"] if best else None,
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_gen_partner, jobs), 1):
                cached_v2t[(row["root"], int(row["order"]))] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 8 == 0 or done_n == len(jobs):
                    print(f"  [phase-c:match-v2t] {done_n}/{len(jobs)}", flush=True)

    # Keep ONLY strict 1-to-1 verified matched pairs.
    matched_auth: list[dict[str, Any]] = []
    matched_v2t: list[dict[str, Any]] = []
    auth_lens: list[int] = []
    v2t_lens: list[int] = []
    for a_item in selected_auth:
        k = (a_item["root"], int(a_item["order"]))
        v_item = cached_v2t.get(k)
        if v_item is None or not v_item.get("verified"):
            continue
        matched_auth.append(a_item)
        matched_v2t.append(v_item)
        auth_lens.append(int(v_item["target_auth_tokens"]))
        v2t_lens.append(int(v_item["generated_tokens"]))

    mean_a = sum(auth_lens) / max(1, len(auth_lens))
    mean_v = sum(v2t_lens) / max(1, len(v2t_lens))
    match_meta = {
        "matched_pairs": len(matched_auth),
        "shared_anchors": len(shared_anchors),
        "by_family": {f: sum(1 for r in matched_auth if r["family"] == f) for f in target_fams},
        "auth_mean_thinking_tokens": round(mean_a, 1),
        "v2t_mean_thinking_tokens": round(mean_v, 1),
        "length_ratio_v2t_over_auth": round(mean_v / max(1.0, mean_a), 4),
    }
    return matched_auth, matched_v2t, shared_anchors, match_meta


def run_phase_c_channel_fidelity(
    restored_tinker_state: str,
    v3_pack_dir: Path,
    v3_authentic_cache: Path,
    work_dir: Path,
    receipts_dir: Path,
    *,
    key_file: Path | None = None,
    seeds: tuple[int, ...] = (101, 202),
    epochs: int = 3,
    lr: float = 2.5e-5,
    workers: int = 8,
) -> dict[str, Any]:
    """Run controlled multi-seed authentic vs vis2think channel-fidelity ablation on Tinker."""
    import tinker

    load_tinker_key(key_file)
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    dev_panel = load_panel(v3_pack_dir, "dev")
    bf02_dev = load_panel(v3_pack_dir, "bf02_dev_acq")
    ret_eval = load_panel(v3_pack_dir, "retention_eval")
    rend = get_renderer()

    # Session 0: Base eval + matched pair harvesting (closes cleanly before training arms).
    with tinker.ServiceClient() as svc:
        base_tr = svc.create_training_client_from_state(restored_tinker_state, base_model=MODEL).result(timeout=600)
        base_sampler = base_tr.save_weights_and_get_sampling_client().result(timeout=300)
        base_drift = probe_logprob_drift(base_sampler)
        print(
            f"[Phase C] Restored Authentic Star base 33-tok drift: mean={base_drift['mean_abs_diff']:.4f}",
            flush=True,
        )
        base_dev = eval_panel(
            rend,
            base_sampler,
            dev_panel,
            arm_name="auth_star_base",
            workers=workers,
            cache_path=work_dir / "pc_base_dev.jsonl",
        )
        base_bf02 = eval_panel(
            rend,
            base_sampler,
            bf02_dev,
            arm_name="auth_star_base",
            workers=workers,
            cache_path=work_dir / "pc_base_bf02.jsonl",
        )
        base_ret = eval_panel(
            rend,
            base_sampler,
            ret_eval,
            arm_name="auth_star_base",
            workers=workers,
            cache_path=work_dir / "pc_base_ret.jsonl",
        )
        matched_auth, matched_v2t, shared_anchors, match_meta = harvest_matched_channel_pairs(
            rend,
            base_sampler,
            v3_pack_dir,
            v3_authentic_cache,
            work_dir / "pc_matched_v2t.jsonl",
            per_family=4,
            workers=workers,
        )
    print(f"[Phase C] Matched dataset meta: {json.dumps(match_meta)}", flush=True)

    auth_datums, auth_stats = build_sft_datums(rend, matched_auth + shared_anchors, effort=EFFORT)
    v2t_datums, v2t_stats = build_sft_datums(rend, matched_v2t + shared_anchors, effort=EFFORT)
    if len(auth_datums) != len(v2t_datums):
        raise AssertionError(f"Datum count mismatch: {len(auth_datums)} vs {len(v2t_datums)}")

    # Exact same number of examples, batches, steps, and per-example gradient mass (600.0/example)!
    runs: dict[str, Any] = {}
    all_auth_dev: list[dict[str, Any]] = []
    all_v2t_dev: list[dict[str, Any]] = []
    all_auth_bf02: list[dict[str, Any]] = []
    all_v2t_bf02: list[dict[str, Any]] = []
    batch_size = 8

    for seed in seeds:
        for label, datums, d_stats in (
            ("authentic", auth_datums, auth_stats),
            ("vis2think", v2t_datums, v2t_stats),
        ):
            arm_id = f"{label}_s{seed}"
            run_cache = work_dir / f"pc_run_{arm_id}.json"
            dev_cache = work_dir / f"pc_{arm_id}_dev.jsonl"
            bf02_cache = work_dir / f"pc_{arm_id}_bf02.jsonl"
            ret_cache = work_dir / f"pc_{arm_id}_ret.jsonl"

            if run_cache.exists() and dev_cache.exists() and bf02_cache.exists() and ret_cache.exists():
                runs[arm_id] = json.loads(run_cache.read_text(encoding="utf-8"))
                r_dev = [json.loads(ln) for ln in dev_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
                r_bf02 = [json.loads(ln) for ln in bf02_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
                print(f"=== [Phase C] Loaded cached {arm_id} ===", flush=True)
            else:
                print(f"=== [Phase C] Training {arm_id} (n={len(datums)}, epochs={epochs}, lr={lr}) ===", flush=True)
                # Dedicated ServiceClient per arm so only 1 TrainingClient is live on free tier.
                with tinker.ServiceClient() as svc:
                    tr = svc.create_training_client_from_state(restored_tinker_state, base_model=MODEL).result(
                        timeout=600
                    )
                    rng = random.Random(seed)
                    total_steps = max(1, epochs * math.ceil(len(datums) / batch_size))
                    step = 0
                    step_losses: list[float] = []
                    for _ in range(epochs):
                        order_idx = list(range(len(datums)))
                        rng.shuffle(order_idx)
                        ep_data = [datums[idx] for idx in order_idx]
                        for i in range(0, len(ep_data), batch_size):
                            batch = ep_data[i : i + batch_size]
                            frac = step / max(1, total_steps - 1) if total_steps > 1 else 1.0
                            cur_lr = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                            fb = tr.forward_backward(batch, loss_fn="cross_entropy")
                            opt = tr.optim_step(tinker.AdamParams(learning_rate=cur_lr, grad_clip_norm=1.0))
                            fb_res = fb.result(timeout=600)
                            opt.result(timeout=600)
                            m = dict(getattr(fb_res, "metrics", {}) or {})
                            lv = float(m.get("loss:sum", m.get("loss", 0.0)))
                            step_losses.append(round(lv / max(1.0, len(batch) * 600.0), 4))
                            step += 1

                    samp = tr.save_weights_and_get_sampling_client().result(timeout=300)
                    drift = probe_logprob_drift(samp)
                    r_dev = eval_panel(rend, samp, dev_panel, arm_name=arm_id, workers=workers, cache_path=dev_cache)
                    r_bf02 = eval_panel(rend, samp, bf02_dev, arm_name=arm_id, workers=workers, cache_path=bf02_cache)
                    r_ret = eval_panel(rend, samp, ret_eval, arm_name=arm_id, workers=workers, cache_path=ret_cache)

                runs[arm_id] = {
                    "channel_mode": label,
                    "seed": seed,
                    "steps": step,
                    "dataset_stats": d_stats,
                    "step1_nll_nats": step_losses[0] if step_losses else None,
                    "final_nll_nats": step_losses[-1] if step_losses else None,
                    "step_nlls": step_losses,
                    "logprob_drift_33tok": drift,
                    "v3_dev": _stopping_stats(r_dev),
                    "bf02_dev": _stopping_stats(r_bf02),
                    "retention": _stopping_stats(r_ret),
                }
                run_cache.write_text(json.dumps(runs[arm_id], indent=2, sort_keys=True) + "\n", encoding="utf-8")

            if label == "authentic":
                all_auth_dev.extend([{**r, "root": f"s{seed}:{r['root']}"} for r in r_dev])
                all_auth_bf02.extend([{**r, "root": f"s{seed}:{r['root']}"} for r in r_bf02])
            else:
                all_v2t_dev.extend([{**r, "root": f"s{seed}:{r['root']}"} for r in r_dev])
                all_v2t_bf02.extend([{**r, "root": f"s{seed}:{r['root']}"} for r in r_bf02])

            print(
                f"  [{arm_id}] step1_nll={runs[arm_id]['step1_nll_nats']} | "
                f"V3={runs[arm_id]['v3_dev']['correct']}/48 (tr={runs[arm_id]['v3_dev']['truncated']}, "
                f"tok={runs[arm_id]['v3_dev']['mean_gen_tokens']}) | "
                f"BF02={runs[arm_id]['bf02_dev']['correct']}/16 (tr={runs[arm_id]['bf02_dev']['truncated']}, "
                f"tok={runs[arm_id]['bf02_dev']['mean_gen_tokens']}) | "
                f"Ret={runs[arm_id]['retention']['correct']}/24",
                flush=True,
            )

    summary = {
        "experiment": "GB-V4-01 Phase C Controlled Channel-Fidelity Ablation",
        "model": MODEL,
        "seeds": list(seeds),
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "matched_dataset": match_meta,
        "baseline_auth_star": {
            "logprob_drift_33tok": base_drift,
            "v3_dev": _stopping_stats(base_dev),
            "bf02_dev": _stopping_stats(base_bf02),
            "retention": _stopping_stats(base_ret),
        },
        "runs": runs,
        "pooled_paired_vis2think_vs_authentic": {
            "v3_dev_pooled_2seeds": paired_comparison(all_v2t_dev, all_auth_dev),
            "bf02_dev_pooled_2seeds": paired_comparison(all_v2t_bf02, all_auth_bf02),
        },
    }
    (receipts_dir / "phase_c_channel_fidelity.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
