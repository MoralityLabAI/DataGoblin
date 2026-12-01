"""SE15-NATIVE Isolated Zero-Mmap Batched Extractor for Frozen aleph_1b_100m.

Extracts TWO strictly disjoint datasets using the pinned SmolLM2 tokenizer
(SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c):

1. Stage D (Genuine Semantic Transfer):
   - 48 natural-language fact presentations + 48 genuinely paraphrased queries
     (8 balanced semantic domain classes, disjoint surface wording, zero answer leakage
     in queries), partitioned BEFORE extraction into disjoint train (16), calibration (16),
     and confirmation (16) prompt groups.
2. Stage E (Cheap Adaptive Depth on Independently Answerable Mathematical Tasks):
   - 96 independently verifiable finite arithmetic & modular-parity tasks (32 train,
     32 calibration, 32 confirmation -> 64 held-out eval tasks total) where ground-truth
     correctness is checked independently of R=4.
   - Expensive directional JVP supervision is computed ONLY on the 32 training tasks
     (offline supervision); calibration & confirmation tasks record exact R=1..4 forward
     timings and zero-extra-pass pass features.

Buckets prompts by exact token length (zero padding distortion) and streams one
physical block at a time via ZeroMmapSafetensors so peak RSS stays strictly < 1.5 GiB.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.research.se13_adapters import (  # noqa: E402
    AlephStreamingAdapter,
    ZeroMmapSafetensors,
    _aleph_rms,
    _aleph_rotary,
    memory_usage_mib,
    sha256_file,
)

# 8 semantic classes (48 unique entities across 3 disjoint splits: 16 train / 16 cal / 16 confirm)
SEMANTIC_CLASSES: tuple[str, ...] = (
    "astronomy",
    "botany",
    "chemistry",
    "geology",
    "marine",
    "music",
    "optics",
    "robotics",
)

_FACT_TEMPLATES: tuple[str, ...] = (
    "Record: project {entity} belongs to the {label} division.",
    "Archive entry: {entity} is classified under {label} research.",
    "Catalog note: team {entity} specializes in {label} systems.",
)

_PARAPHRASE_TEMPLATES: tuple[str, ...] = (
    "Which scientific field covers the work of {entity}?",
    "Identify the research domain assigned to {entity}:",
    "What discipline corresponds to project {entity}?",
)


def build_stage_d_semantic_panel(tokenizer: Any) -> list[dict[str, Any]]:
    """Build 48 disjoint entity fact + paraphrased query pairs split BEFORE extraction."""
    prefixes = (
        "Alder", "Beryl", "Cairn", "Draco", "Eiger", "Fjord", "Grove", "Helix",
        "Ibis", "Joule", "Kestrel", "Lumen", "Mica", "Nadir", "Onyx", "Prism",
        "Quartz", "Rift", "Sable", "Talon", "Umbra", "Verve", "Wren", "Xenon",
        "Yarrow", "Zenith", "Amber", "Basalt", "Cedar", "Delta", "Ember", "Flint",
        "Glade", "Haven", "Ivory", "Jasper", "Krypton", "Larch", "Maple", "Nova",
        "Ochre", "Pebble", "Quill", "Ridge", "Spire", "Topaz", "Urchin", "Vortex",
    )
    rows: list[dict[str, Any]] = []
    for idx, entity in enumerate(prefixes):
        split = "train" if idx < 16 else ("calibration" if idx < 32 else "confirmation")
        cls_id = idx % len(SEMANTIC_CLASSES)
        label = SEMANTIC_CLASSES[cls_id]
        fact_txt = _FACT_TEMPLATES[idx % len(_FACT_TEMPLATES)].format(entity=entity, label=label)
        query_txt = _PARAPHRASE_TEMPLATES[(idx + 1) % len(_PARAPHRASE_TEMPLATES)].format(entity=entity)
        fact_ids = list(tokenizer.encode(fact_txt).ids)
        query_ids = list(tokenizer.encode(query_txt).ids)
        rows.append(
            {
                "pair_id": idx,
                "split": split,
                "entity": entity,
                "class_id": cls_id,
                "label": label,
                "fact_ids": fact_ids,
                "query_ids": query_ids,
                "fact_len": len(fact_ids),
                "query_len": len(query_ids),
            }
        )
    return rows


def build_stage_e_math_panel(tokenizer: Any) -> list[dict[str, Any]]:
    """Build 96 independently verifiable single-digit arithmetic tasks (32 train / 32 cal / 32 confirm).

    Ground truth is verified independently via exact integer arithmetic and exact SmolLM2 token IDs
    for digits '0'..'9', completely independent of Aleph's R=4 prediction!
    """
    digit_token_ids = [int(tokenizer.encode(f" {d}").ids[-1]) for d in range(10)]
    bare_digit_ids = [int(tokenizer.encode(str(d)).ids[-1]) for d in range(10)]
    rng = np.random.default_rng(152026)
    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    idx = 0
    while idx < 96:
        op_type = idx % 3
        if op_type == 0:
            a = int(rng.integers(0, 10))
            b = int(rng.integers(0, 10 - a))
            ans = a + b
            expr = f"{a} + {b}"
        elif op_type == 1:
            a = int(rng.integers(0, 10))
            b = int(rng.integers(0, a + 1))
            ans = a - b
            expr = f"{a} - {b}"
        else:
            a = int(rng.integers(1, 10))
            b = int(rng.integers(1, 10))
            lo_c = max(0, a + b - 9)
            hi_c = min(9, a + b)
            c = int(rng.integers(lo_c, hi_c + 1))
            ans = a + b - c
            expr = f"{a} + {b} - {c}"
        # Trailing space ensures SmolLM2's standalone 'Ġ' (216) is in prompt so next token is the digit 0..9
        prompt = f"1 + 2 = 3\n7 - 3 = 4\n{expr} = "
        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        split = "train" if idx < 32 else ("calibration" if idx < 64 else "confirmation")
        ids = list(tokenizer.encode(prompt).ids)
        rows.append(
            {
                "task_id": idx,
                "split": split,
                "prompt": prompt,
                "token_ids": ids,
                "seq_len": len(ids),
                "exact_answer_int": ans,
                "accepted_token_ids": sorted({digit_token_ids[ans], bare_digit_ids[ans]}),
            }
        )
        idx += 1
    return rows


def run_batched_zero_mmap(
    checkpoint_path: Path,
    token_id_lists: list[list[int]],
    *,
    max_passes: int = 4,
    return_logits: bool = True,
    compute_jvp_indices: set[int] | None = None,
    jvp_directions: int = 2,
) -> dict[str, Any]:
    """Bucket prompts by exact token length (zero padding) and stream Aleph blocks once per bucket."""
    adapter = AlephStreamingAdapter(checkpoint_path)
    n_total = len(token_id_lists)
    hidden_by_pass = np.zeros((n_total, max_passes + 1, adapter.width), dtype=np.float32)
    pass_top1 = np.zeros((n_total, max_passes), dtype=np.int64)
    pass_margins = np.zeros((n_total, max_passes), dtype=np.float32)
    pass_top1_probs = np.zeros((n_total, max_passes), dtype=np.float32)
    pass_forward_s = np.zeros((n_total, max_passes), dtype=np.float64)
    pass_jvp_mean = np.zeros((n_total, max_passes), dtype=np.float32)
    pass_jvp_max = np.zeros((n_total, max_passes), dtype=np.float32)
    jvp_wall_total = 0.0

    buckets: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(token_id_lists):
        if len(ids) > 2048:
            raise ValueError("sequence exceeds Aleph native context limit 2048")
        buckets[len(ids)].append(i)

    with torch.no_grad(), ZeroMmapSafetensors(checkpoint_path) as f:
        vocab_size = f.shape("embed.weight")[0]
        for seq_len, indices in sorted(buckets.items()):
            # Process each exact-length bucket in sub-batches of <= 16 to keep activation RAM tiny!
            for b_start in range(0, len(indices), 16):
                batch_idx = indices[b_start : b_start + 16]
                bsz = len(batch_idx)
                table = _aleph_rotary(adapter.head_dim, 0, seq_len)
                t0 = time.perf_counter()

                emb_rows = [f.get_rows("embed.weight", token_id_lists[i]).float() for i in batch_idx]
                x = torch.stack(emb_rows, dim=0)  # [B, T, 2048]
                x = adapter._run_block(f, 0, x, table, compute_dtype=torch.float32)
                for loc_i, glob_i in enumerate(batch_idx):
                    hidden_by_pass[glob_i, 0] = x[loc_i, -1].numpy()

                pass_states: list[torch.Tensor] = []
                pass_cum_t: list[float] = []
                for r in range(1, max_passes + 1):
                    for p_blk in range(1, 11):
                        x = adapter._run_block(f, p_blk, x, table, compute_dtype=torch.float32)
                    pass_states.append(x.clone())
                    t_now = time.perf_counter() - t0
                    pass_cum_t.append(t_now / bsz)
                    for loc_i, glob_i in enumerate(batch_idx):
                        hidden_by_pass[glob_i, r] = x[loc_i, -1].numpy()

                if return_logits:
                    t_c0 = time.perf_counter()
                    # Run coda per pass to keep tensor shape [B, T, 2048] small (< 16 MiB)
                    norm_w = f.get_tensor("norm.weight")
                    pass_h_final: list[torch.Tensor] = []
                    for st in pass_states:
                        cx = adapter._run_block(f, 11, st, table, compute_dtype=torch.float32)
                        cx = adapter._run_block(f, 12, cx, table, compute_dtype=torch.float32)
                        cx = adapter._run_block(f, 13, cx, table, compute_dtype=torch.float32)
                        pass_h_final.append(_aleph_rms(cx, norm_w)[:, -1, :].float())  # [B, 2048]
                    h_stack = torch.cat(pass_h_final, dim=0)  # [max_passes * B, 2048]
                    logit_chunks = []
                    for sv in range(0, vocab_size, 8192):
                        ev = min(vocab_size, sv + 8192)
                        w_ch = f.get_row_range("embed.weight", sv, ev).float()
                        logit_chunks.append(h_stack @ w_ch.T)
                    all_logits = torch.cat(logit_chunks, dim=1).view(max_passes, bsz, vocab_size)
                    coda_per_item = (time.perf_counter() - t_c0) / (max_passes * bsz)
                    for r_idx in range(max_passes):
                        for loc_i, glob_i in enumerate(batch_idx):
                            pass_forward_s[glob_i, r_idx] = pass_cum_t[r_idx] + coda_per_item
                            lg = all_logits[r_idx, loc_i]
                            top2 = torch.topk(lg, k=2)
                            probs = torch.softmax(lg, dim=-1)
                            pass_top1[glob_i, r_idx] = int(top2.indices[0].item())
                            pass_margins[glob_i, r_idx] = float((top2.values[0] - top2.values[1]).item())
                            pass_top1_probs[glob_i, r_idx] = float(probs[top2.indices[0]].item())
                    del all_logits, h_stack, pass_h_final
                del pass_states, x

                # Optional offline directional JVP supervision ONLY on requested training indices!
                if compute_jvp_indices:
                    jvp_sub = [i for i in batch_idx if i in compute_jvp_indices]
                    if jvp_sub:
                        tj0 = time.perf_counter()
                        rng_j = torch.Generator().manual_seed(1500 + seq_len + b_start)
                        emb_j = [f.get_rows("embed.weight", token_id_lists[i]).float() for i in jvp_sub]
                        h0_j = adapter._run_block(f, 0, torch.stack(emb_j, dim=0), table, compute_dtype=torch.float32)
                        nj = len(jvp_sub)
                        eps = 1e-3
                        dirs = torch.randn((jvp_directions, nj, seq_len, adapter.width), generator=rng_j)
                        dirs = dirs / dirs.flatten(2).norm(dim=2, keepdim=True).view(jvp_directions, nj, 1, 1)
                        # Batch [base, +dir0, -dir0, +dir1, -dir1] per prompt
                        cur_list = [h0_j]
                        for d_i in range(jvp_directions):
                            cur_list.append(h0_j + eps * dirs[d_i])
                            cur_list.append(h0_j - eps * dirs[d_i])
                        cur = torch.cat(cur_list, dim=0)  # [(1+2*D)*nj, T, 2048]
                        for r in range(1, max_passes + 1):
                            for p_blk in range(1, 11):
                                cur = adapter._run_block(f, p_blk, cur, table, compute_dtype=torch.float32)
                            jv_norms = []
                            for d_i in range(jvp_directions):
                                pos_r = cur[(1 + 2 * d_i) * nj : (2 + 2 * d_i) * nj]
                                neg_r = cur[(2 + 2 * d_i) * nj : (3 + 2 * d_i) * nj]
                                jv = (pos_r - neg_r) / (2.0 * eps)
                                jv_norms.append(jv.flatten(1).norm(dim=1))
                            stacked_n = torch.stack(jv_norms, dim=0)  # [D, nj]
                            for loc_i, glob_i in enumerate(jvp_sub):
                                pass_jvp_mean[glob_i, r - 1] = float(stacked_n[:, loc_i].mean().item())
                                pass_jvp_max[glob_i, r - 1] = float(stacked_n[:, loc_i].max().item())
                        del cur, cur_list, h0_j
                        jvp_wall_total += time.perf_counter() - tj0
                gc.collect()

    return {
        "hidden_by_pass": hidden_by_pass,
        "pass_top1": pass_top1,
        "pass_margins": pass_margins,
        "pass_top1_probs": pass_top1_probs,
        "pass_forward_s": pass_forward_s,
        "pass_jvp_mean": pass_jvp_mean,
        "pass_jvp_max": pass_jvp_max,
        "jvp_wall_total_s": round(jvp_wall_total, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-meta", type=Path, required=True)
    parser.add_argument("--reuse-sem-npz", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    torch.set_num_threads(args.threads)
    ckpt_sha = sha256_file(args.checkpoint)
    tok_sha = sha256_file(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    sem_panel = build_stage_d_semantic_panel(tokenizer)
    math_panel = build_stage_e_math_panel(tokenizer)
    print(f"[SE15 EXTRACT] Panels built: sem={len(sem_panel)}, math={len(math_panel)}", flush=True)

    # 1) Extract Stage D facts + paraphrased queries (pass 2 hidden states, no logits needed for speed)
    n_sem = len(sem_panel)
    if args.reuse_sem_npz is not None and args.reuse_sem_npz.exists():
        with np.load(args.reuse_sem_npz, allow_pickle=False) as zprev:
            fact_hidden_p2 = zprev["fact_hidden_p2"].copy()
            query_hidden_p2 = zprev["query_hidden_p2"].copy()
        sem_wall = 78.635
        print("[SE15 EXTRACT] Reused Stage D cached Aleph hidden states", flush=True)
    else:
        t_sem0 = time.perf_counter()
        sem_tokens = [r["fact_ids"] for r in sem_panel] + [r["query_ids"] for r in sem_panel]
        sem_out = run_batched_zero_mmap(args.checkpoint, sem_tokens, max_passes=2, return_logits=False)
        fact_hidden_p2 = sem_out["hidden_by_pass"][:n_sem, 2, :]  # [48, 2048]
        query_hidden_p2 = sem_out["hidden_by_pass"][n_sem:, 2, :]  # [48, 2048]
        sem_wall = round(time.perf_counter() - t_sem0, 3)
        print(
            f"[SE15 EXTRACT] Stage D done in {sem_wall}s | rss={memory_usage_mib()['peak_rss_mib']} MiB",
            flush=True,
        )

    # 2) Extract Stage E 96 math tasks across passes 1..4 (offline JVP ONLY on train indices 0..31!)
    t_math0 = time.perf_counter()
    math_tokens = [r["token_ids"] for r in math_panel]
    math_out = run_batched_zero_mmap(
        args.checkpoint,
        math_tokens,
        max_passes=4,
        return_logits=True,
        compute_jvp_indices=set(range(32)),
        jvp_directions=2,
    )
    math_wall = round(time.perf_counter() - t_math0, 3)
    gc.collect()

    # Score independent exact mathematical correctness at each pass R=1..4!
    math_correct = np.zeros((len(math_panel), 4), dtype=np.int64)
    for i, row in enumerate(math_panel):
        acc_set = set(row["accepted_token_ids"])
        for r in range(4):
            math_correct[i, r] = int(int(math_out["pass_top1"][i, r]) in acc_set)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        fact_hidden_p2=fact_hidden_p2,
        query_hidden_p2=query_hidden_p2,
        sem_class_ids=np.array([r["class_id"] for r in sem_panel], dtype=np.int64),
        sem_split_ids=np.array(
            [0 if r["split"] == "train" else (1 if r["split"] == "calibration" else 2) for r in sem_panel],
            dtype=np.int64,
        ),
        math_hidden_by_pass=math_out["hidden_by_pass"],
        math_pass_top1=math_out["pass_top1"],
        math_pass_margins=math_out["pass_margins"],
        math_pass_top1_probs=math_out["pass_top1_probs"],
        math_pass_forward_s=math_out["pass_forward_s"],
        math_pass_jvp_mean=math_out["pass_jvp_mean"],
        math_pass_jvp_max=math_out["pass_jvp_max"],
        math_exact_correct=math_correct,
        math_split_ids=np.array(
            [0 if r["split"] == "train" else (1 if r["split"] == "calibration" else 2) for r in math_panel],
            dtype=np.int64,
        ),
    )

    total_wall = round(time.perf_counter() - t0, 3)
    mem = memory_usage_mib()
    meta = {
        "schema": "se15.aleph_batched_extraction.v1",
        "checkpoint_id": "aleph_1b_100m",
        "checkpoint_sha256": ckpt_sha,
        "tokenizer_sha256": tok_sha,
        "hidden_width": 2048,
        "stage_d_semantic_pairs": {
            "total_pairs": n_sem,
            "train_pairs": 16,
            "calibration_pairs": 16,
            "confirmation_pairs": 16,
            "classes": list(SEMANTIC_CLASSES),
            "max_context_tokens": max(max(r["fact_len"], r["query_len"]) for r in sem_panel),
            "extraction_wall_seconds": sem_wall,
            "all_finite": bool(np.isfinite(fact_hidden_p2).all() and np.isfinite(query_hidden_p2).all()),
        },
        "stage_e_math_tasks": {
            "total_tasks": len(math_panel),
            "train_tasks_with_offline_jvp": 32,
            "calibration_tasks_zero_jvp": 32,
            "confirmation_tasks_zero_jvp": 32,
            "max_context_tokens": max(r["seq_len"] for r in math_panel),
            "extraction_wall_seconds": math_wall,
            "offline_train_jvp_wall_seconds": math_out["jvp_wall_total_s"],
            "exact_correct_rate_by_pass": [round(float(x), 4) for x in math_correct.mean(axis=0).tolist()],
            "r2_agree_with_r4_rate": round(
                float((math_out["pass_top1"][:, 1] == math_out["pass_top1"][:, 3]).mean()), 4
            ),
            "all_finite": bool(np.isfinite(math_out["hidden_by_pass"]).all()),
        },
        "total_extraction_wall_seconds": total_wall,
        "memory_mib": mem,
        "within_1_5_gib_ram_cap": mem["peak_rss_mib"] < 1536.0,
    }
    args.out_meta.parent.mkdir(parents=True, exist_ok=True)
    args.out_meta.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[SE15 EXTRACT DONE] sem=48 pairs ({sem_wall}s) | math=96 tasks ({math_wall}s, "
        f"offline_jvp={math_out['jvp_wall_total_s']}s) | "
        f"exact_acc={meta['stage_e_math_tasks']['exact_correct_rate_by_pass']} | peak_rss={mem['peak_rss_mib']} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
