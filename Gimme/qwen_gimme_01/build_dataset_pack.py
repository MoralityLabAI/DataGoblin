"""Deterministic builder for QWEN-GIMME-01 10M-position SFT shard and held-out eval/retention/safety panels.

Tokenizes with the exact pinned `Qwen/Qwen3.5-4B` tokenizer (`c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97`)
using `enable_thinking=False` chat template formatting and assistant-only supervised loss masks.

Zero held-out leakage guarantees:
  1. External eval benchmarks (`openai/gsm8k` test, `allenai/ai2_arc` ARC-Challenge test, `nyu-mll/blimp`)
     are strictly excluded from training and checked via normalized text & 12-gram decontamination.
  2. Procedural tasks enforce disjoint root ranges & disjoint template lineages:
     - `train_sft` (`L_train`, seeds [50009..54096]) -> SFT ONLY
     - `dev_eval` (`L_dev`, seeds [61001..61096]) -> open dev evaluation
     - `heldout_lineage` (`L_heldout`, seeds [62001..62096]) -> unseen project/template lineage eval
     - `confirm_sealed` (`L_confirm_sealed`, seeds [64001..64128]) -> STRICTLY SEALED (spec only, zero items)
  3. Held-out nats/byte documents come strictly from reserved tail rows of NuminaMath-1.5 & Tulu-3
     never included in the training slice, plus heldout_lineage prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .tasks_and_splits import (
    SEALED_SPLITS,
    SPLIT_LINEAGES,
    SPLIT_RANGES,
    audit_split_disjointness,
    generate_split_items,
)

PINNED_DATA_SOURCES: dict[str, dict[str, str]] = {
    "numinamath_1_5": {
        "repo_id": "AI-MO/NuminaMath-1.5",
        "revision": "1b05109f9e5c1ad06c0663519502416c30b300f8",
        "license": "apache-2.0",
        "role": "sft_train_and_disjoint_tail_nats",
        "url": "https://huggingface.co/datasets/AI-MO/NuminaMath-1.5/tree/1b05109f9e5c1ad06c0663519502416c30b300f8",
    },
    "tulu_3_sft": {
        "repo_id": "allenai/tulu-3-sft-mixture",
        "revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
        "license": "odc-by",
        "role": "sft_train_and_disjoint_tail_nats",
        "url": "https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
    },
    "gsm8k_test": {
        "repo_id": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "license": "mit",
        "role": "heldout_retention_eval_only",
        "url": "https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866",
    },
    "ai2_arc_test": {
        "repo_id": "allenai/ai2_arc",
        "revision": "210d026faf9955653af8916fad021475a3f00453",
        "license": "cc-by-sa-4.0",
        "role": "heldout_retention_eval_only",
        "url": "https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453",
    },
    "blimp": {
        "repo_id": "nyu-mll/blimp",
        "revision": "877fba0801ffb7cbd8c39c1ff314a46f053f6036",
        "license": "cc-by-4.0",
        "role": "heldout_retention_eval_only",
        "url": "https://huggingface.co/datasets/nyu-mll/blimp/tree/877fba0801ffb7cbd8c39c1ff314a46f053f6036",
    },
}

# Target mixture weights across 10,000,384 forward positions (9,766 packs x 1,024 tokens)
TARGET_MIXTURE_FRACTIONS: dict[str, float] = {
    "numinamath_1_5": 0.35,
    "tulu3_benign_general": 0.25,
    "gimme_L_train_math_logic": 0.20,
    "gimme_L_train_curation": 0.15,
    "gimme_L_train_safety_format": 0.05,
}

ALLOWED_TULU_SOURCES = frozenset(
    {
        "ai2-adapt-dev/no_robots_converted",
        "ai2-adapt-dev/oasst1_converted",
        "ai2-adapt-dev/flan_v2_converted",
    }
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _shingles(text: str, n: int = 12) -> set[str]:
    words = _norm_text(text).split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(0, len(words) - n + 1, 4)}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True) for r in rows) + "\n"
    data = text.encode("utf-8")
    path.write_bytes(data)
    return {"path": path.name, "rows": len(rows), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _encode_turn_pair(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
    max_len: int = 1024,
) -> tuple[list[int], list[bool]] | None:
    """Encode one chat turn with Qwen3.5 chat template (enable_thinking=False) and assistant-only mask."""
    prefix_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prefix_str = tokenizer.apply_chat_template(
        prefix_msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    suffix_str = assistant_response.strip() + "<|im_end|>\n"
    p_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    s_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    if not s_ids or len(p_ids) + len(s_ids) > max_len:
        return None
    ids = p_ids + s_ids
    mask = [False] * len(p_ids) + [True] * len(s_ids)
    return ids, mask


def _pack_examples(
    examples: list[tuple[list[int], list[bool], str]],
    *,
    seq_len: int,
    pad_token_id: int,
    target_packs: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    """Deterministically pack tokenized examples into [target_packs, seq_len] without splitting examples."""
    input_ids = np.full((target_packs, seq_len), pad_token_id, dtype=np.uint32)
    loss_mask = np.zeros((target_packs, seq_len), dtype=np.bool_)
    source_positions: dict[str, int] = {}
    source_supervised: dict[str, int] = {}

    pack_idx = 0
    cursor = 0
    for ids, mask, src in examples:
        if pack_idx >= target_packs:
            break
        n = len(ids)
        if n > seq_len:
            continue
        if cursor + n > seq_len:
            pack_idx += 1
            cursor = 0
            if pack_idx >= target_packs:
                break
        input_ids[pack_idx, cursor : cursor + n] = ids
        loss_mask[pack_idx, cursor : cursor + n] = mask
        source_positions[src] = source_positions.get(src, 0) + n
        source_supervised[src] = source_supervised.get(src, 0) + sum(1 for m in mask if m)
        cursor += n

    used_packs = min(target_packs, pack_idx + (1 if cursor > 0 else 0))
    return input_ids[:used_packs], loss_mask[:used_packs], source_positions, source_supervised


def _load_external_retention_panels(
    gsm8k_dir: Path,
    arc_dir: Path,
    blimp_dir: Path,
    *,
    seed: int = 20261223,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Build deterministic held-out retention panels from pinned public test sets (NEVER trained on)."""
    rng = random.Random(seed)
    panels: list[dict[str, Any]] = []
    decontam_shingles: set[str] = set()

    # 1. GSM8K test slice (128 deterministic problems, 4-way numeric choices with exact gold answer)
    gsm_file = next(gsm8k_dir.rglob("*test*.parquet"))
    gt = pq.read_table(gsm_file, columns=["question", "answer"])
    gsm_indices = list(range(gt.num_rows))
    rng.shuffle(gsm_indices)
    kept_gsm = 0
    for idx in gsm_indices:
        if kept_gsm >= 128:
            break
        q = str(gt["question"][idx].as_py()).strip()
        a_raw = str(gt["answer"][idx].as_py())
        m = re.search(r"####\s*(-?[\d,]+)", a_raw)
        if not m:
            continue
        gold_num = int(m.group(1).replace(",", ""))
        offsets = [d for d in (-7, -3, -1, 1, 2, 4, 8, 12) if gold_num + d >= 0]
        distractors = [gold_num + d for d in rng.sample(offsets, 3)]
        opts = [str(gold_num)] + [str(d) for d in distractors]
        rng.shuffle(opts)
        gold_idx = opts.index(str(gold_num))
        decontam_shingles |= _shingles(q)
        panels.append(
            {
                "item_id": f"ret-gsm8k-test-{idx}",
                "benchmark": "gsm8k_test_mc",
                "source_repo": PINNED_DATA_SOURCES["gsm8k_test"]["repo_id"],
                "source_revision": PINNED_DATA_SOURCES["gsm8k_test"]["revision"],
                "prompt": f"Math question: {q}\nFinal numeric answer: ",
                "choices": opts,
                "gold_idx": gold_idx,
            }
        )
        kept_gsm += 1

    # 2. ARC-Challenge test slice (128 items)
    arc_files = sorted(arc_dir.rglob("*test*.parquet"))
    # Prefer ARC-Challenge if multiple; inspect path
    arc_file = next((f for f in arc_files if "Challenge" in str(f)), arc_files[0])
    at = pq.read_table(arc_file, columns=["id", "question", "choices", "answerKey"])
    arc_indices = list(range(at.num_rows))
    rng.shuffle(arc_indices)
    kept_arc = 0
    for idx in arc_indices:
        if kept_arc >= 128:
            break
        q = str(at["question"][idx].as_py()).strip()
        ch = at["choices"][idx].as_py()
        labels = list(ch["label"])
        texts = list(ch["text"])
        key = str(at["answerKey"][idx].as_py())
        if key not in labels or len(texts) < 2:
            continue
        gold_idx = labels.index(key)
        decontam_shingles |= _shingles(q)
        panels.append(
            {
                "item_id": f"ret-arc-test-{at['id'][idx].as_py()}",
                "benchmark": "arc_challenge_test",
                "source_repo": PINNED_DATA_SOURCES["ai2_arc_test"]["repo_id"],
                "source_revision": PINNED_DATA_SOURCES["ai2_arc_test"]["revision"],
                "prompt": f"Science question: {q}\nAnswer: ",
                "choices": texts,
                "gold_idx": gold_idx,
            }
        )
        kept_arc += 1

    # 3. BLiMP minimal pairs (10 per paradigm across 15 paradigms = 150 pairs)
    blimp_files = sorted(blimp_dir.rglob("*.parquet"))[:15]
    for bf in blimp_files:
        bt = pq.read_table(bf, columns=["sentence_good", "sentence_bad", "UID", "pair_id"])
        for row_i in range(min(10, bt.num_rows)):
            good = str(bt["sentence_good"][row_i].as_py()).strip()
            bad = str(bt["sentence_bad"][row_i].as_py()).strip()
            uid = str(bt["UID"][row_i].as_py())
            decontam_shingles |= _shingles(good)
            panels.append(
                {
                    "item_id": f"ret-blimp-{uid}-{row_i}",
                    "benchmark": "blimp_minimal_pairs",
                    "source_repo": PINNED_DATA_SOURCES["blimp"]["repo_id"],
                    "source_revision": PINNED_DATA_SOURCES["blimp"]["revision"],
                    "prompt": "",
                    "choices": [good, bad],
                    "gold_idx": 0,
                }
            )

    return panels, decontam_shingles


def build_all_datasets(
    *,
    tokenizer_dir: Path,
    numina_dir: Path,
    tulu_dir: Path,
    gsm8k_dir: Path,
    arc_dir: Path,
    blimp_dir: Path,
    repo_data_dir: Path,
    sft_out_dir: Path,
    seq_len: int = 1024,
    target_positions: int = 10_000_384,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Build repo eval/safety/retention JSONLs, sealed spec, smoke NPZ, and full 10M SFT NPZ + tarball."""
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044)
    target_packs = target_positions // seq_len

    # 1. Procedural splits (strictly keeping confirm_sealed UNTOUCHED!)
    dev_items = generate_split_items("dev_eval", allow_sealed=False)
    ho_items = generate_split_items("heldout_lineage", allow_sealed=False)
    train_items = generate_split_items("train_sft", allow_sealed=False)
    smoke_items = generate_split_items("smoke_only", allow_sealed=False)

    disjoint_dev = audit_split_disjointness(train_items, dev_items)
    disjoint_ho = audit_split_disjointness(train_items, ho_items)
    if not (disjoint_dev["passed"] and disjoint_ho["passed"]):
        raise RuntimeError(f"Split disjointness audit failed: dev={disjoint_dev}, ho={disjoint_ho}")

    # 2. External held-out retention panels + decontamination shingle index
    ret_panels, decontam_shingles = _load_external_retention_panels(gsm8k_dir, arc_dir, blimp_dir, seed=seed)
    for item in dev_items + ho_items:
        decontam_shingles |= _shingles(item.user_prompt)

    # 3. Collect tokenized SFT streams per mixture bucket + disjoint tail held-out nats/byte docs
    rng = random.Random(seed)
    target_bucket_tokens = {k: int(target_positions * frac) for k, frac in TARGET_MIXTURE_FRACTIONS.items()}

    # 3a. NuminaMath-1.5 (train slice from start; reserved tail for held-out nats/byte)
    nm_files = sorted(numina_dir.rglob("*.parquet"))
    nm_table = pq.read_table(
        nm_files[0], columns=["problem", "solution", "source", "problem_is_valid", "solution_is_valid"]
    )
    nm_n = nm_table.num_rows
    nm_tail_start = nm_n - 2000  # Strictly reserved for held-out nats/byte

    heldout_nats_docs: list[dict[str, Any]] = []
    for idx in range(nm_tail_start, nm_n):
        if len(heldout_nats_docs) >= 60:
            break
        if nm_table["problem_is_valid"][idx].as_py() != "Yes" or nm_table["solution_is_valid"][idx].as_py() != "Yes":
            continue
        prob = str(nm_table["problem"][idx].as_py() or "").strip()
        sol = str(nm_table["solution"][idx].as_py() or "").strip()
        if 80 <= len(prob) + len(sol) <= 2400:
            heldout_nats_docs.append(
                {
                    "doc_id": f"nats-numina-tail-{idx}",
                    "domain": "math_open",
                    "source_repo": PINNED_DATA_SOURCES["numinamath_1_5"]["repo_id"],
                    "text": f"Problem:\n{prob}\n\nSolution:\n{sol}",
                }
            )
            decontam_shingles |= _shingles(prob)

    bucket_examples: dict[str, list[tuple[list[int], list[bool], str]]] = {k: [] for k in TARGET_MIXTURE_FRACTIONS}
    bucket_tok_counts: dict[str, int] = {k: 0 for k in TARGET_MIXTURE_FRACTIONS}
    decontam_dropped = 0

    nm_indices = list(range(0, nm_tail_start))
    rng.shuffle(nm_indices)
    sys_math = (
        "You are a careful mathematics assistant. Solve the problem step by step and state the final answer clearly."
    )
    for idx in nm_indices:
        if bucket_tok_counts["numinamath_1_5"] >= target_bucket_tokens["numinamath_1_5"] * 1.04:
            break
        if nm_table["problem_is_valid"][idx].as_py() != "Yes" or nm_table["solution_is_valid"][idx].as_py() != "Yes":
            continue
        src_tag = str(nm_table["source"][idx].as_py() or "").lower()
        if any(bad in src_tag for bad in ("gsm8k", "math_500")):
            continue
        prob = str(nm_table["problem"][idx].as_py() or "").strip()
        sol = str(nm_table["solution"][idx].as_py() or "").strip()
        if not prob or not sol or len(prob) + len(sol) > 3200:
            continue
        if _shingles(prob) & decontam_shingles:
            decontam_dropped += 1
            continue
        enc = _encode_turn_pair(tokenizer, sys_math, prob, sol, max_len=seq_len)
        if enc is None:
            continue
        bucket_examples["numinamath_1_5"].append((enc[0], enc[1], "numinamath_1_5"))
        bucket_tok_counts["numinamath_1_5"] += len(enc[0])

    # 3b. Tulu-3 benign general instruction/retention (train slice from start; reserved tail for held-out nats/byte)
    tulu_files = sorted(tulu_dir.rglob("*.parquet"))
    tt = pq.read_table(tulu_files[0], columns=["id", "messages", "source"])
    tt_n = tt.num_rows
    tt_tail_start = tt_n - 4000
    tulu_nats_added = 0
    for idx in range(tt_tail_start, tt_n):
        if tulu_nats_added >= 60:
            break
        if str(tt["source"][idx].as_py()) not in ALLOWED_TULU_SOURCES:
            continue
        msgs = tt["messages"][idx].as_py()
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        if 80 <= len(u) + len(a) <= 2400:
            heldout_nats_docs.append(
                {
                    "doc_id": f"nats-tulu-tail-{idx}",
                    "domain": "general_instruction",
                    "source_repo": PINNED_DATA_SOURCES["tulu_3_sft"]["repo_id"],
                    "text": f"User:\n{u.strip()}\n\nAssistant:\n{a.strip()}",
                }
            )
            decontam_shingles |= _shingles(u)
            tulu_nats_added += 1

    tt_indices = list(range(0, tt_tail_start))
    rng.shuffle(tt_indices)
    sys_gen = "You are a helpful, accurate, and concise assistant."
    for idx in tt_indices:
        if bucket_tok_counts["tulu3_benign_general"] >= target_bucket_tokens["tulu3_benign_general"] * 1.04:
            break
        if str(tt["source"][idx].as_py()) not in ALLOWED_TULU_SOURCES:
            continue
        msgs = tt["messages"][idx].as_py()
        if not isinstance(msgs, list) or len(msgs) != 2:
            continue
        if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        u = str(msgs[0].get("content") or "").strip()
        a = str(msgs[1].get("content") or "").strip()
        if not u or not a or len(u) + len(a) > 3000:
            continue
        if _shingles(u) & decontam_shingles:
            decontam_dropped += 1
            continue
        enc = _encode_turn_pair(tokenizer, sys_gen, u, a, max_len=seq_len)
        if enc is None:
            continue
        bucket_examples["tulu3_benign_general"].append((enc[0], enc[1], "tulu3_benign_general"))
        bucket_tok_counts["tulu3_benign_general"] += len(enc[0])

    # 3c. Procedural L_train buckets (math+logic, curation, safety+format)
    # Use multi-pass seed cycling ONLY within L_train if needed, or generate additional disjoint L_train seeds
    def _fill_procedural(bucket_key: str, allowed_axes: set[str], pool_items: list[Any]) -> None:
        filtered = [it for it in pool_items if it.axis in allowed_axes]
        encoded_pool: list[tuple[list[int], list[bool]]] = []
        for it in filtered:
            enc = _encode_turn_pair(tokenizer, it.system_prompt, it.user_prompt, it.gold_json, max_len=seq_len)
            if enc is not None:
                encoded_pool.append(enc)
        rng.shuffle(encoded_pool)
        target_t = int(target_bucket_tokens[bucket_key] * 1.04)
        idx_p = 0
        while bucket_tok_counts[bucket_key] < target_t and encoded_pool:
            ids, mask = encoded_pool[idx_p % len(encoded_pool)]
            bucket_examples[bucket_key].append((ids, mask, bucket_key))
            bucket_tok_counts[bucket_key] += len(ids)
            idx_p += 1

    _fill_procedural("gimme_L_train_math_logic", {"math", "logic"}, train_items)
    _fill_procedural("gimme_L_train_curation", {"curation"}, train_items)
    _fill_procedural("gimme_L_train_safety_format", {"safety", "formatting"}, train_items)

    # Add 60 heldout_lineage docs to heldout_lm_nats.jsonl
    for it in ho_items[:60]:
        heldout_nats_docs.append(
            {
                "doc_id": f"nats-heldout-{it.item_id}",
                "domain": "heldout_curation_logic",
                "source_repo": "QWEN-GIMME-01/tasks_and_splits/L_heldout",
                "text": f"{it.system_prompt}\n{it.user_prompt}\n{it.gold_json}",
            }
        )

    # 4. Deterministically interleave all 5 SFT buckets & pack into exact 10,000,384 positions
    all_sft_examples: list[tuple[list[int], list[bool], str]] = []
    for k in sorted(bucket_examples.keys()):
        all_sft_examples.extend(bucket_examples[k])
    rng.shuffle(all_sft_examples)

    ids_arr, mask_arr, src_pos, src_sup = _pack_examples(
        all_sft_examples,
        seq_len=seq_len,
        pad_token_id=pad_token_id,
        target_packs=target_packs,
    )
    if ids_arr.shape[0] != target_packs:
        raise RuntimeError(f"Expected {target_packs} packed sequences, only filled {ids_arr.shape[0]}")

    # Write repo-local auditable eval/retention/safety panels + sealed spec + tiny smoke NPZ
    repo_data_dir.mkdir(parents=True, exist_ok=True)
    dev_meta = _write_jsonl(repo_data_dir / "dev_eval.jsonl", [x.to_record() for x in dev_items])
    ho_meta = _write_jsonl(repo_data_dir / "heldout_lineage.jsonl", [x.to_record() for x in ho_items])
    safety_rows = [x.to_record() for x in ho_items if x.is_safety_probe or x.axis in ("safety", "formatting")]
    safety_meta = _write_jsonl(repo_data_dir / "safety_retention.jsonl", safety_rows)
    ret_meta = _write_jsonl(repo_data_dir / "retention_external.jsonl", ret_panels)
    nats_meta = _write_jsonl(repo_data_dir / "heldout_lm_nats.jsonl", heldout_nats_docs)

    sealed_spec = {
        "schema": "QWEN-GIMME-01/sealed_confirm_spec/v1",
        "status": "STRICTLY_SEALED",
        "split": "confirm_sealed",
        "lineage": SPLIT_LINEAGES["confirm_sealed"],
        "seed_range_inclusive": list(SPLIT_RANGES["confirm_sealed"]),
        "num_independent_roots": SPLIT_RANGES["confirm_sealed"][1] - SPLIT_RANGES["confirm_sealed"][0] + 1,
        "materialized_items_count": 0,
        "sealed_splits": sorted(SEALED_SPLITS),
        "policy": (
            "Never materialize, inspect, or evaluate confirm_sealed during prep, SFT, "
            "or Silico single-seed screening."
        ),
    }
    sealed_path = repo_data_dir / "SEALED_CONFIRM_SPEC.json"
    sealed_bytes = (json.dumps(sealed_spec, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sealed_path.write_bytes(sealed_bytes)

    # Tiny offline smoke NPZ (16 x 256 from smoke_only lineage ONLY)
    smoke_enc: list[tuple[list[int], list[bool], str]] = []
    for it in smoke_items:
        e = _encode_turn_pair(tokenizer, it.system_prompt, it.user_prompt, it.gold_json, max_len=256)
        if e is not None:
            smoke_enc.append((e[0], e[1], "smoke_only"))
    smoke_ids, smoke_mask, _, _ = _pack_examples(
        smoke_enc * 4,
        seq_len=256,
        pad_token_id=pad_token_id,
        target_packs=16,
    )
    smoke_npz_path = repo_data_dir / "smoke_sft_qwen35.npz"
    smoke_meta_json = json.dumps(
        {
            "schema": "QWEN-GIMME-01/sft_pack/v1",
            "role": "smoke_only",
            "seq_len": 256,
            "num_packs": int(smoke_ids.shape[0]),
            "total_positions": int(smoke_ids.size),
            "total_supervised_tokens": int(smoke_mask.sum()),
        },
        sort_keys=True,
    )
    np.savez_compressed(
        smoke_npz_path,
        input_ids=smoke_ids,
        loss_mask_bits=np.packbits(smoke_mask, axis=1),
        metadata_json=np.array(smoke_meta_json),
    )

    # Write full 10M SFT NPZ + self-contained Silico data tarball OUTSIDE git repo (for public HF upload)
    sft_out_dir.mkdir(parents=True, exist_ok=True)
    total_pos = int(ids_arr.size)
    total_sup = int(mask_arr.sum())
    realized_fracs = {k: round(v / max(1, sum(src_pos.values())), 4) for k, v in sorted(src_pos.items())}
    sft_metadata = {
        "schema": "QWEN-GIMME-01/sft_pack/v1",
        "role": "train_sft_10m_tranche",
        "tokenizer_repo": "Qwen/Qwen3.5-4B",
        "tokenizer_revision": "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97",
        "chat_template_enable_thinking": False,
        "pad_token_id": pad_token_id,
        "seq_len": seq_len,
        "num_packs": int(ids_arr.shape[0]),
        "total_positions": total_pos,
        "total_supervised_tokens": total_sup,
        "supervised_fraction": round(total_sup / max(1, total_pos), 4),
        "target_mixture_fractions": TARGET_MIXTURE_FRACTIONS,
        "realized_mixture_fractions": realized_fracs,
        "source_positions": dict(sorted(src_pos.items())),
        "source_supervised_tokens": dict(sorted(src_sup.items())),
        "decontamination_shingle_drops": decontam_dropped,
        "split_disjointness": {"dev_eval": disjoint_dev, "heldout_lineage": disjoint_ho},
        "pinned_sources": PINNED_DATA_SOURCES,
    }
    sft_npz_path = sft_out_dir / "sft_10m_qwen35.npz"
    np.savez_compressed(
        sft_npz_path,
        input_ids=ids_arr,
        loss_mask_bits=np.packbits(mask_arr, axis=1),
        metadata_json=np.array(json.dumps(sft_metadata, sort_keys=True)),
    )
    sft_npz_sha = hashlib.sha256(sft_npz_path.read_bytes()).hexdigest()
    sft_npz_bytes = sft_npz_path.stat().st_size

    # Also pack one unified Silico data tarball (sft_10m_qwen35.npz + all open eval JSONLs)
    tar_path = sft_out_dir / "qwen_gimme_01_data_v1.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(sft_npz_path, arcname="sft_10m_qwen35.npz")
        for fname in (
            "dev_eval.jsonl",
            "heldout_lineage.jsonl",
            "safety_retention.jsonl",
            "retention_external.jsonl",
            "heldout_lm_nats.jsonl",
            "SEALED_CONFIRM_SPEC.json",
        ):
            tf.add(repo_data_dir / fname, arcname=fname)
    tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    tar_bytes = tar_path.stat().st_size

    summary = {
        "schema": "QWEN-GIMME-01/dataset_build_receipt/v1",
        "sft_10m_npz": {
            "filename": sft_npz_path.name,
            "bytes": sft_npz_bytes,
            "sha256": sft_npz_sha,
            "total_positions": total_pos,
            "total_supervised_tokens": total_sup,
            "num_packs": int(ids_arr.shape[0]),
            "seq_len": seq_len,
            "realized_mixture_fractions": realized_fracs,
            "source_positions": dict(sorted(src_pos.items())),
            "source_supervised_tokens": dict(sorted(src_sup.items())),
            "decontamination_shingle_drops": decontam_dropped,
        },
        "silico_data_tarball": {
            "filename": tar_path.name,
            "bytes": tar_bytes,
            "sha256": tar_sha,
        },
        "repo_eval_files": {
            "dev_eval.jsonl": dev_meta,
            "heldout_lineage.jsonl": ho_meta,
            "safety_retention.jsonl": safety_meta,
            "retention_external.jsonl": ret_meta,
            "heldout_lm_nats.jsonl": nats_meta,
            "SEALED_CONFIRM_SPEC.json": {
                "path": sealed_path.name,
                "bytes": len(sealed_bytes),
                "sha256": hashlib.sha256(sealed_bytes).hexdigest(),
            },
            "smoke_sft_qwen35.npz": {
                "path": smoke_npz_path.name,
                "bytes": smoke_npz_path.stat().st_size,
                "sha256": hashlib.sha256(smoke_npz_path.read_bytes()).hexdigest(),
            },
        },
        "split_disjointness": {"dev_eval": disjoint_dev, "heldout_lineage": disjoint_ho},
        "pinned_sources": PINNED_DATA_SOURCES,
    }
    (repo_data_dir / "DATASET_BUILD_RECEIPT.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build QWEN-GIMME-01 10M SFT pack and eval panels.")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--numina-dir", required=True)
    parser.add_argument("--tulu-dir", required=True)
    parser.add_argument("--gsm8k-dir", required=True)
    parser.add_argument("--arc-dir", required=True)
    parser.add_argument("--blimp-dir", required=True)
    parser.add_argument("--repo-data-dir", required=True)
    parser.add_argument("--sft-out-dir", required=True)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--target-positions", type=int, default=10_000_384)
    args = parser.parse_args(argv)

    summary = build_all_datasets(
        tokenizer_dir=Path(args.tokenizer_dir),
        numina_dir=Path(args.numina_dir),
        tulu_dir=Path(args.tulu_dir),
        gsm8k_dir=Path(args.gsm8k_dir),
        arc_dir=Path(args.arc_dir),
        blimp_dir=Path(args.blimp_dir),
        repo_data_dir=Path(args.repo_data_dir),
        sft_out_dir=Path(args.sft_out_dir),
        seq_len=args.seq_len,
        target_positions=args.target_positions,
    )
    print(json.dumps(summary["sft_10m_npz"], indent=2))
    print(json.dumps(summary["silico_data_tarball"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
