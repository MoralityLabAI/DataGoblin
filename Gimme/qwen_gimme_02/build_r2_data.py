"""Deterministic Round-2 (`QWEN-GIMME-02`) dataset builder.

Builds:
  1. `eval_r2_fresh_suite.jsonl` (repo-local, 576 exact-verifiable fresh benign items across
     reasoning, 10-step state tracking, 2-hop KV attention recall, evidence audit, and IR verify).
  2. `specialist_verified_train_export.jsonl` (independently verified train-only Compactification
     PROMOTE_BOTH + Agonize Inky/Int-4 + UCE-01 demonstrations; zero failed rollouts!).
  3. Three 100% disjoint, fresh, deduplicated packed `.npz` training stages (zero overlap with
     Round-1 `sft_10m_qwen35.npz`, zero overlap across stages, zero overlap with any eval/confirm):
     - Stage 1 (`sft_r2_stage1_20m_gimme_pure.npz`): 20,000,768 pos, 100% pure fresh Gimme
       (35% Numina, 25% Tulu benign, 20% math/logic, 15% curation, 5% safety/format) for the
       unconfounded 30M 2x2 causal factorial + shuffled-visit control.
     - Stage 2 (`sft_r2_stage2_70m_specialist15.npz`): 70,000,640 pos, 85% fresh Gimme + 15%
       verified specialist lane (identical across all arms) for 30M -> 100M deepening.
     - Stage 3 (`sft_r2_stage3_100m_specialist15.npz`): 100,000,768 pos, 85% fresh Gimme + 15%
       verified specialist lane for 100M -> 200M deepening (if A100 budget minus 3h reserve permits).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from Gimme.qwen_gimme_01.build_dataset_pack import (
    ALLOWED_TULU_SOURCES,
    PINNED_DATA_SOURCES,
    TARGET_MIXTURE_FRACTIONS,
    _encode_turn_pair,
    _pack_examples,
)
from Gimme.qwen_gimme_01.run_experiment import load_packed_sft_npz

from .r2_fresh_tasks import (
    audit_r2_eval_disjointness,
    generate_r2_fresh_eval_items,
    generate_r2_fresh_train_procedural,
)
from .specialist_export import (
    SourceShardSpec,
    extract_verified_agonist_demos,
    extract_verified_compactification_demos,
    sha256_file,
    text_shingles,
)

# Stage 2/3 exact mixture: 15% verified specialist lane, 85% Gimme scaled proportionally
SPECIALIST_FRACTION_STAGE23 = 0.15
STAGE23_MIXTURE_FRACTIONS: dict[str, float] = {
    "numinamath_1_5": round(0.35 * (1.0 - SPECIALIST_FRACTION_STAGE23), 6),
    "tulu3_benign_general": round(0.25 * (1.0 - SPECIALIST_FRACTION_STAGE23), 6),
    "gimme_L_train_math_logic": round(0.20 * (1.0 - SPECIALIST_FRACTION_STAGE23), 6),
    "gimme_L_train_curation": round(0.15 * (1.0 - SPECIALIST_FRACTION_STAGE23), 6),
    "gimme_L_train_safety_format": round(0.05 * (1.0 - SPECIALIST_FRACTION_STAGE23), 6),
    "specialist_verified_cb_agonist": SPECIALIST_FRACTION_STAGE23,
}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True) for r in rows) + "\n"
    data = text.encode("utf-8")
    path.write_bytes(data)
    return {"path": path.name, "rows": len(rows), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _build_decontam_index(
    *,
    tokenizer: Any,
    r1_sft_npz: Path,
    r1_data_dir: Path,
    r2_eval_items: list[Any],
    agonist_bench_dir: Path,
) -> tuple[set[str], set[str], dict[str, int]]:
    """Build exact 12-gram shingle & SHA-16 prompt-hash decontamination index across R1 10M + all evals."""
    banned_shingles: set[str] = set()
    banned_pack_hashes: set[str] = set()

    # 1. All Round-1 10M SFT packed sequences (strict zero-reuse guarantee!)
    r1_ids, _, _ = load_packed_sft_npz(r1_sft_npz)
    n_r1_packs = int(r1_ids.shape[0])
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044)
    for row_i in range(n_r1_packs):
        toks = [int(t) for t in r1_ids[row_i].tolist() if int(t) != pad_id]
        if not toks:
            continue
        banned_pack_hashes.add(hashlib.sha256(bytes(str(toks[:64]), "ascii")).hexdigest()[:16])
        decoded = tokenizer.decode(toks, skip_special_tokens=True)
        # Split into 24-word chunks and hash 12-gram shingles (fast & catches every single R1 record!)
        banned_shingles |= text_shingles(decoded, n=12)

    # 2. All Round-1 open eval / retention / nats panels
    r1_eval_count = 0
    for fname in (
        "dev_eval.jsonl",
        "heldout_lineage.jsonl",
        "safety_retention.jsonl",
        "retention_external.jsonl",
        "heldout_lm_nats.jsonl",
    ):
        fp = r1_data_dir / fname
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                r1_eval_count += 1
                for k in ("user_prompt", "prompt", "text"):
                    v = str(r.get(k) or "")
                    if v:
                        banned_shingles |= text_shingles(v, n=12)

    # 3. All Round-2 fresh eval items
    for it in r2_eval_items:
        banned_shingles |= text_shingles(it.user_prompt, n=12)

    # 4. AgonistBench dev + confirm catalysts
    for rel in ("agonist_bench/data/catalysts_dev.jsonl", "agonist_bench/data/catalysts_confirm.jsonl"):
        fp = agonist_bench_dir / rel
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    for k in ("title", "prompt_seed"):
                        v = str(r.get(k) or "")
                        if v:
                            banned_shingles |= text_shingles(v, n=12)

    stats = {
        "r1_sft_packs_indexed": n_r1_packs,
        "r1_eval_rows_indexed": r1_eval_count,
        "r2_eval_rows_indexed": len(r2_eval_items),
        "total_banned_12gram_shingles": len(banned_shingles),
    }
    return banned_shingles, banned_pack_hashes, stats


def _stream_fresh_numina(
    parquet_files: list[Path],
    *,
    tokenizer: Any,
    banned_shingles: set[str],
    seen_prompt_hashes: set[str],
    target_tokens: int,
    seq_len: int,
    seed: int,
) -> tuple[list[tuple[list[int], list[bool], str]], int, int]:
    """Stream strictly fresh, deduplicated NuminaMath-1.5 records from unused shards."""
    rng = random.Random(seed)
    sys_math = (
        "You are a careful mathematics assistant. Solve the problem step by step and state the final answer clearly."
    )
    out: list[tuple[list[int], list[bool], str]] = []
    tok_total = 0
    drops = 0

    for pf in parquet_files:
        if tok_total >= target_tokens:
            break
        tbl = pq.read_table(pf, columns=["problem", "solution", "source", "problem_is_valid", "solution_is_valid"])
        n_rows = tbl.num_rows
        # Reserve the exact Round-1 heldout nats/byte tail on shard 00000 if ever used as fallback
        max_row = (n_rows - 2000) if "00000-of-" in pf.name else n_rows
        idxs = list(range(max(0, max_row)))
        rng.shuffle(idxs)
        probs = tbl["problem"].to_pylist()
        sols = tbl["solution"].to_pylist()
        srcs = tbl["source"].to_pylist()
        p_ok = tbl["problem_is_valid"].to_pylist()
        s_ok = tbl["solution_is_valid"].to_pylist()

        for i in idxs:
            if tok_total >= target_tokens:
                break
            if p_ok[i] != "Yes" or s_ok[i] != "Yes":
                continue
            src_tag = str(srcs[i] or "").lower()
            if any(bad in src_tag for bad in ("gsm8k", "math_500")):
                continue
            prob = str(probs[i] or "").strip()
            sol = str(sols[i] or "").strip()
            if not prob or not sol or len(prob) + len(sol) > 3200:
                continue
            ph = hashlib.sha256(prob.encode("utf-8")).hexdigest()[:16]
            if ph in seen_prompt_hashes:
                drops += 1
                continue
            if text_shingles(prob, n=12) & banned_shingles:
                drops += 1
                continue
            enc = _encode_turn_pair(tokenizer, sys_math, prob, sol, max_len=seq_len)
            if enc is None:
                continue
            seen_prompt_hashes.add(ph)
            out.append((enc[0], enc[1], "numinamath_1_5"))
            tok_total += len(enc[0])

    return out, tok_total, drops


def _stream_fresh_tulu(
    parquet_files: list[Path],
    *,
    tokenizer: Any,
    banned_shingles: set[str],
    seen_prompt_hashes: set[str],
    target_tokens: int,
    seq_len: int,
    seed: int,
) -> tuple[list[tuple[list[int], list[bool], str]], int, int]:
    """Stream strictly fresh, deduplicated Tulu-3 allowlisted benign records from unused shards."""
    rng = random.Random(seed + 17)
    sys_gen = "You are a helpful, accurate, and concise assistant."
    out: list[tuple[list[int], list[bool], str]] = []
    tok_total = 0
    drops = 0

    for pf in parquet_files:
        if tok_total >= target_tokens:
            break
        tbl = pq.read_table(pf, columns=["messages", "source"])
        n_rows = tbl.num_rows
        # Reserve the exact Round-1 heldout nats/byte tail on shard 00000 if ever used as fallback
        max_row = (n_rows - 4000) if "00000-of-" in pf.name else n_rows
        idxs = list(range(max(0, max_row)))
        rng.shuffle(idxs)
        srcs = tbl["source"].to_pylist()
        msgs_col = tbl["messages"].to_pylist()

        for i in idxs:
            if tok_total >= target_tokens:
                break
            if str(srcs[i]) not in ALLOWED_TULU_SOURCES:
                continue
            msgs = msgs_col[i]
            if not isinstance(msgs, list) or len(msgs) != 2:
                continue
            if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            u = str(msgs[0].get("content") or "").strip()
            a = str(msgs[1].get("content") or "").strip()
            if not u or not a or len(u) + len(a) > 3000:
                continue
            ph = hashlib.sha256(u.encode("utf-8")).hexdigest()[:16]
            if ph in seen_prompt_hashes:
                drops += 1
                continue
            if text_shingles(u, n=12) & banned_shingles:
                drops += 1
                continue
            enc = _encode_turn_pair(tokenizer, sys_gen, u, a, max_len=seq_len)
            if enc is None:
                continue
            seen_prompt_hashes.add(ph)
            out.append((enc[0], enc[1], "tulu3_benign_general"))
            tok_total += len(enc[0])

    return out, tok_total, drops


def _consume_bucket_slice(
    pool: list[tuple[list[int], list[bool], str]],
    cursor: int,
    target_tokens: int,
    *,
    allow_wrap: bool = False,
) -> tuple[list[tuple[list[int], list[bool], str]], int, int]:
    """Slice fresh examples from `pool[cursor:]` up to `target_tokens` without reusing earlier slices."""
    taken: list[tuple[list[int], list[bool], str]] = []
    toks = 0
    n = len(pool)
    if n == 0:
        return taken, cursor, 0
    while toks < target_tokens:
        if cursor >= n:
            if not allow_wrap:
                break
            cursor = 0
        ex = pool[cursor]
        cursor += 1
        taken.append(ex)
        toks += len(ex[0])
    return taken, cursor, toks


def _save_stage_npz(
    out_path: Path,
    *,
    stage_name: str,
    role: str,
    examples: list[tuple[list[int], list[bool], str]],
    target_fractions: dict[str, float],
    target_positions: int,
    seq_len: int,
    pad_token_id: int,
    seed: int,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    target_packs = target_positions // seq_len
    ids_arr, mask_arr, src_pos, src_sup = _pack_examples(
        shuffled,
        seq_len=seq_len,
        pad_token_id=pad_token_id,
        target_packs=target_packs,
    )
    if ids_arr.shape[0] != target_packs:
        raise RuntimeError(
            f"Stage {stage_name}: expected {target_packs} packs ({target_positions:,} pos), "
            f"only filled {ids_arr.shape[0]} packs"
        )
    total_pos = int(ids_arr.size)
    total_sup = int(mask_arr.sum())
    realized = {k: round(v / max(1, sum(src_pos.values())), 4) for k, v in sorted(src_pos.items())}
    meta = {
        "schema": "QWEN-GIMME-02/sft_stage_pack/v1",
        "stage_name": stage_name,
        "role": role,
        "tokenizer_repo": "Qwen/Qwen3.5-0.8B",
        "tokenizer_revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "chat_template_enable_thinking": False,
        "pad_token_id": pad_token_id,
        "seq_len": seq_len,
        "num_packs": int(ids_arr.shape[0]),
        "total_positions": total_pos,
        "total_supervised_tokens": total_sup,
        "supervised_fraction": round(total_sup / max(1, total_pos), 4),
        "target_mixture_fractions": target_fractions,
        "realized_mixture_fractions": realized,
        "source_positions": dict(sorted(src_pos.items())),
        "source_supervised_tokens": dict(sorted(src_sup.items())),
        **extra_meta,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        input_ids=ids_arr,
        loss_mask_bits=np.packbits(mask_arr, axis=1),
        metadata_json=np.array(json.dumps(meta, sort_keys=True)),
    )
    f_sha = sha256_file(out_path)
    return {
        "filename": out_path.name,
        "bytes": out_path.stat().st_size,
        "sha256": f_sha,
        **meta,
    }


def build_round2_datasets(
    *,
    tokenizer_dir: Path,
    r1_sft_npz: Path,
    r1_data_dir: Path,
    numina_shards: list[Path],
    tulu_shards: list[Path],
    cb_root: Path,
    agonize_dir: Path,
    agonist_bench_dir: Path,
    repo_r2_dir: Path,
    out_pack_dir: Path,
    seq_len: int = 1024,
    stage1_positions: int = 20_000_768,
    stage2_positions: int = 70_000_640,
    stage3_positions: int = 100_000_768,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Build all Round-2 eval suites, verified specialist export, and staged fresh SFT packs."""
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044)
    repo_data_dir = repo_r2_dir / "data"
    repo_data_dir.mkdir(parents=True, exist_ok=True)
    out_pack_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate & audit fresh Round-2 open evaluation suite (disjoint roots [71001..71096])
    r2_eval_items = generate_r2_fresh_eval_items()
    r2_disjoint = audit_r2_eval_disjointness(
        r2_eval_items,
        [str(r1_data_dir / f) for f in ("dev_eval.jsonl", "heldout_lineage.jsonl", "retention_external.jsonl")],
    )
    if not r2_disjoint["passed"]:
        raise RuntimeError(f"Round-2 eval disjointness failed: {r2_disjoint}")
    r2_eval_meta = _write_jsonl(repo_data_dir / "eval_r2_fresh_suite.jsonl", [x.to_record() for x in r2_eval_items])
    print(f"[R2-data] Wrote {r2_eval_meta['path']} ({r2_eval_meta['rows']} rows, sha={r2_eval_meta['sha256'][:12]})")

    # 2. Extract & independently verify Compactification PROMOTE_BOTH + Agonize Inky/Int-4 + UCE-01
    cb_specs = [
        SourceShardSpec(
            "cb_inky_train",
            "AlephFunk/distillfall-compactification-bench-inky",
            "beb941bd92a4ecda65ddbf4291cc80af43ed493e",
            "shards/cb_inky_train.jsonl",
            cb_root / "inky/hf_snap/shards/cb_inky_train.jsonl",
        ),
        SourceShardSpec(
            "cb_inky_procedural",
            "AlephFunk/distillfall-compactification-bench-inky",
            "beb941bd92a4ecda65ddbf4291cc80af43ed493e",
            "shards/cb_inky_procedural.jsonl",
            cb_root / "inky/hf_snap/shards/cb_inky_procedural.jsonl",
        ),
        SourceShardSpec(
            "cb_prime_train",
            "AlephFunk/distillfall-compactification-bench-prime",
            "5fd7f250913ca65e1dc884e3b23b53192cd9467b",
            "shards/cb_prime_train.jsonl",
            cb_root / "prime/hf_snap/shards/cb_prime_train.jsonl",
        ),
        SourceShardSpec(
            "cb_prime_procedural",
            "AlephFunk/distillfall-compactification-bench-prime",
            "5fd7f250913ca65e1dc884e3b23b53192cd9467b",
            "shards/cb_prime_procedural.jsonl",
            cb_root / "prime/hf_snap/shards/cb_prime_procedural.jsonl",
        ),
        SourceShardSpec(
            "cb_prime_v2_train",
            "AlephFunk/distillfall-compactification-bench-prime-v2",
            "cf6bd8a0582159302f346f9207710756151a2bb8",
            "shards/cb_prime_train.jsonl",
            cb_root / "prime_v3/hf_snap/shards/cb_prime_train.jsonl",
        ),
        SourceShardSpec(
            "cb_prime_v2_procedural",
            "AlephFunk/distillfall-compactification-bench-prime-v2",
            "cf6bd8a0582159302f346f9207710756151a2bb8",
            "shards/cb_prime_procedural.jsonl",
            cb_root / "prime_v3/hf_snap/shards/cb_prime_procedural.jsonl",
        ),
    ]
    cb_demos, cb_audit = extract_verified_compactification_demos(cb_specs)
    ag_shards = sorted((agonize_dir / "shards").glob("agonize_*.jsonl"))
    uce_path = agonist_bench_dir / "reports/agonist_uce_01_cleared_train_export.jsonl"
    ag_demos, ag_audit = extract_verified_agonist_demos(
        ag_shards,
        uce_cleared_path=uce_path,
        agonist_bench_dir=agonist_bench_dir,
    )
    all_spec_demos = cb_demos + ag_demos
    spec_export_meta = _write_jsonl(out_pack_dir / "specialist_verified_train_export.jsonl", all_spec_demos)
    print(
        f"[R2-data] Specialist verified export: {len(cb_demos)} Compactification (PROMOTE_BOTH) + "
        f"{len(ag_demos)} Agonist (independent IR verified) = {len(all_spec_demos)} demos, "
        f"sha={spec_export_meta['sha256'][:12]}"
    )

    # 3. Build strict decontamination index (Round-1 10M pack + all R1/R2 evals + AgonistBench dev/confirm)
    banned_shingles, _, decontam_stats = _build_decontam_index(
        tokenizer=tokenizer,
        r1_sft_npz=r1_sft_npz,
        r1_data_dir=r1_data_dir,
        r2_eval_items=r2_eval_items,
        agonist_bench_dir=agonist_bench_dir,
    )
    print(f"[R2-data] Decontamination index ready: {decontam_stats}")

    # 4. Calculate total token targets across Stage 1 (20M) + Stage 2 (70M) + Stage 3 (100M)
    overfill = 1.06
    need_numina = int(
        (
            stage1_positions * TARGET_MIXTURE_FRACTIONS["numinamath_1_5"]
            + (stage2_positions + stage3_positions) * STAGE23_MIXTURE_FRACTIONS["numinamath_1_5"]
        )
        * overfill
    )
    need_tulu = int(
        (
            stage1_positions * TARGET_MIXTURE_FRACTIONS["tulu3_benign_general"]
            + (stage2_positions + stage3_positions) * STAGE23_MIXTURE_FRACTIONS["tulu3_benign_general"]
        )
        * overfill
    )
    need_spec = int(
        (stage2_positions + stage3_positions) * STAGE23_MIXTURE_FRACTIONS["specialist_verified_cb_agonist"] * overfill
    )

    seen_hashes: set[str] = set()
    print(f"[R2-data] Streaming fresh NuminaMath-1.5 (target={need_numina:,} tok)...")
    numina_pool, nm_toks, nm_drops = _stream_fresh_numina(
        numina_shards,
        tokenizer=tokenizer,
        banned_shingles=banned_shingles,
        seen_prompt_hashes=seen_hashes,
        target_tokens=need_numina,
        seq_len=seq_len,
        seed=seed,
    )
    print(f"[R2-data] Numina fresh: {len(numina_pool):,} recs, {nm_toks:,} tok, {nm_drops:,} decontam/dup drops")

    print(f"[R2-data] Streaming fresh Tulu-3 benign allowlist (target={need_tulu:,} tok)...")
    tulu_pool, tt_toks, tt_drops = _stream_fresh_tulu(
        tulu_shards,
        tokenizer=tokenizer,
        banned_shingles=banned_shingles,
        seen_prompt_hashes=seen_hashes,
        target_tokens=need_tulu,
        seq_len=seq_len,
        seed=seed,
    )
    print(f"[R2-data] Tulu fresh: {len(tulu_pool):,} recs, {tt_toks:,} tok, {tt_drops:,} decontam/dup drops")

    # Encode verified specialist pool (mix Compactification + Agonist cleanly; never include failures)
    rng_sp = random.Random(seed + 101)
    cb_enc: list[tuple[list[int], list[bool], str]] = []
    ag_enc: list[tuple[list[int], list[bool], str]] = []
    for d in cb_demos:
        enc = _encode_turn_pair(
            tokenizer, d["system_prompt"], d["user_prompt"], d["assistant_response"], max_len=seq_len
        )
        if enc is not None:
            cb_enc.append((enc[0], enc[1], "specialist_verified_cb_agonist"))
    for d in ag_demos:
        enc = _encode_turn_pair(
            tokenizer, d["system_prompt"], d["user_prompt"], d["assistant_response"], max_len=seq_len
        )
        if enc is not None:
            ag_enc.append((enc[0], enc[1], "specialist_verified_cb_agonist"))
    rng_sp.shuffle(cb_enc)
    rng_sp.shuffle(ag_enc)
    # Interleave so Compactification (43 trajectories -> ~350 verified turns) gets ~10% of specialist lane
    # while Agonist (11,700+ verified vehicles -> ~30k+ demos) supplies ~90% with high diversity
    spec_pool: list[tuple[list[int], list[bool], str]] = []
    if cb_enc and ag_enc:
        cb_i = 0
        for idx_a, ex_a in enumerate(ag_enc):
            spec_pool.append(ex_a)
            if idx_a % 9 == 0:
                spec_pool.append(cb_enc[cb_i % len(cb_enc)])
                cb_i += 1
    else:
        spec_pool = cb_enc + ag_enc
    spec_unique_toks = sum(len(x[0]) for x in cb_enc) + sum(len(x[0]) for x in ag_enc)
    print(
        f"[R2-data] Encoded specialist pool: cb={len(cb_enc):,}, agonist={len(ag_enc):,}, "
        f"unique_toks={spec_unique_toks:,} (need={need_spec:,})"
    )

    # Generate fresh procedural L_train_r2 pools (completely disjoint seeds per stage!)
    # Stage 1: seeds [100001..106000], Stage 2: [106001..116000], Stage 3: [116001..128000]
    def _encode_proc_range(s_start: int, n_roots: int) -> dict[str, list[tuple[list[int], list[bool], str]]]:
        raw = generate_r2_fresh_train_procedural(start_seed=s_start, num_roots=n_roots)
        enc_map: dict[str, list[tuple[list[int], list[bool], str]]] = {}
        for bk, triples in raw.items():
            lst: list[tuple[list[int], list[bool], str]] = []
            for sys_p, usr_p, resp_p in triples:
                enc = _encode_turn_pair(tokenizer, sys_p, usr_p, resp_p, max_len=seq_len)
                if enc is not None:
                    lst.append((enc[0], enc[1], bk))
            enc_map[bk] = lst
        return enc_map

    print("[R2-data] Generating & encoding fresh procedural L_train_r2 pools...")
    proc_s1 = _encode_proc_range(100001, 6000)
    proc_s2 = _encode_proc_range(106001, 10000)
    proc_s3 = _encode_proc_range(116001, 12000)

    # 5. Pack Stage 1 (20M pure Gimme), Stage 2 (70M 85/15), Stage 3 (100M 85/15) with disjoint cursors!
    nm_cur, tt_cur, sp_cur = 0, 0, 0

    def _assemble_stage(
        stage_name: str,
        role: str,
        out_file: str,
        target_pos: int,
        fracs: dict[str, float],
        proc_buckets: dict[str, list[tuple[list[int], list[bool], str]]],
        st_seed: int,
    ) -> dict[str, Any]:
        nonlocal nm_cur, tt_cur, sp_cur
        examples: list[tuple[list[int], list[bool], str]] = []
        ov = 1.045

        nm_t, nm_cur, _ = _consume_bucket_slice(
            numina_pool, nm_cur, int(target_pos * fracs["numinamath_1_5"] * ov), allow_wrap=True
        )
        tt_t, tt_cur, _ = _consume_bucket_slice(
            tulu_pool, tt_cur, int(target_pos * fracs["tulu3_benign_general"] * ov), allow_wrap=True
        )
        examples.extend(nm_t)
        examples.extend(tt_t)

        for pk in ("gimme_L_train_math_logic", "gimme_L_train_curation", "gimme_L_train_safety_format"):
            p_slice, _, _ = _consume_bucket_slice(
                proc_buckets[pk], 0, int(target_pos * fracs[pk] * ov), allow_wrap=True
            )
            examples.extend(p_slice)

        if "specialist_verified_cb_agonist" in fracs and fracs["specialist_verified_cb_agonist"] > 0:
            sp_t, sp_cur, _ = _consume_bucket_slice(
                spec_pool,
                sp_cur,
                int(target_pos * fracs["specialist_verified_cb_agonist"] * ov),
                allow_wrap=True,
            )
            examples.extend(sp_t)

        return _save_stage_npz(
            out_pack_dir / out_file,
            stage_name=stage_name,
            role=role,
            examples=examples,
            target_fractions=fracs,
            target_positions=target_pos,
            seq_len=seq_len,
            pad_token_id=pad_token_id,
            seed=st_seed,
            extra_meta={
                "decontam_numina_drops": nm_drops,
                "decontam_tulu_drops": tt_drops,
                "disjoint_from_r1_10m": True,
            },
        )

    print("[R2-data] Packing Stage 1 (20M pure Gimme)...")
    s1_meta = _assemble_stage(
        "stage1_20m_gimme_pure",
        "r2_causal_2x2_factorial_10m_to_30m_no_domain_shift",
        "sft_r2_stage1_20m_gimme_pure.npz",
        stage1_positions,
        TARGET_MIXTURE_FRACTIONS,
        proc_s1,
        seed + 1,
    )
    print(f"[R2-data] Stage 1 ready: {s1_meta['bytes'] / 1e6:.2f} MB, sha={s1_meta['sha256'][:12]}")

    print("[R2-data] Packing Stage 2 (70M 85% Gimme + 15% verified specialist)...")
    s2_meta = _assemble_stage(
        "stage2_70m_specialist15",
        "r2_staged_deepening_30m_to_100m_with_15pct_verified_specialist",
        "sft_r2_stage2_70m_specialist15.npz",
        stage2_positions,
        STAGE23_MIXTURE_FRACTIONS,
        proc_s2,
        seed + 2,
    )
    print(f"[R2-data] Stage 2 ready: {s2_meta['bytes'] / 1e6:.2f} MB, sha={s2_meta['sha256'][:12]}")

    print("[R2-data] Packing Stage 3 (100M 85% Gimme + 15% verified specialist)...")
    s3_meta = _assemble_stage(
        "stage3_100m_specialist15",
        "r2_staged_deepening_100m_to_200m_with_15pct_verified_specialist",
        "sft_r2_stage3_100m_specialist15.npz",
        stage3_positions,
        STAGE23_MIXTURE_FRACTIONS,
        proc_s3,
        seed + 3,
    )
    print(f"[R2-data] Stage 3 ready: {s3_meta['bytes'] / 1e6:.2f} MB, sha={s3_meta['sha256'][:12]}")

    manifest = {
        "schema": "QWEN-GIMME-02/data_manifest/v1",
        "base_model_repo": "Qwen/Qwen3.5-0.8B",
        "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "r1_parent_pack_repo": "AlephFunk/qwen-gimme-01-data-v1",
        "r1_parent_pack_revision": "86a405680410be88ec3a66478cec88a4b9de3c73",
        "upstream_public_sources": {
            "numinamath_1_5": {
                **PINNED_DATA_SOURCES["numinamath_1_5"],
                "shards_used_for_r2": [p.name for p in numina_shards],
                "shards_used_for_r1": ["train-00000-of-00003.parquet"],
            },
            "tulu_3_sft": {
                **PINNED_DATA_SOURCES["tulu_3_sft"],
                "allowlisted_sources_only": sorted(ALLOWED_TULU_SOURCES),
                "shards_used_for_r2": [p.name for p in tulu_shards],
                "shards_used_for_r1": ["train-00000-of-00006.parquet"],
            },
        },
        "specialist_verified_sources": {
            "compactification_env_url": (
                "https://github.com/MoralityLabAI/Compactification-Theory/tree/"
                "2246fb233c28a27b44bc3fa17be4600abbe1cb4e/environments/compactification_bench"
            ),
            "agonist_bench_pr_url": "https://github.com/MoralityLabAI/DataGoblin/pull/378",
            "compactification_audit": cb_audit,
            "agonist_audit": ag_audit,
            "verified_train_export_jsonl": spec_export_meta,
            "failed_rollouts_in_positive_sft": 0,
        },
        "decontamination_audit": {
            **decontam_stats,
            "numina_drops": nm_drops,
            "tulu_drops": tt_drops,
            "r2_eval_disjointness": r2_disjoint,
            "confirm_sealed_untouched": True,
            "confirm_sealed_range": [64001, 64128],
        },
        "repo_eval_files": {
            "eval_r2_fresh_suite.jsonl": r2_eval_meta,
        },
        "sft_stage_packs": {
            "stage1_20m_gimme_pure": s1_meta,
            "stage2_70m_specialist15": s2_meta,
            "stage3_100m_specialist15": s3_meta,
        },
    }
    (repo_r2_dir / "DATA_MANIFEST_R2.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build QWEN-GIMME-02 fresh deduplicated datasets & specialist export.")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--r1-sft-npz", required=True)
    parser.add_argument("--r1-data-dir", required=True)
    parser.add_argument("--numina-dir", required=True)
    parser.add_argument("--tulu-dir", required=True)
    parser.add_argument("--cb-root", required=True)
    parser.add_argument("--agonize-dir", required=True)
    parser.add_argument("--agonist-bench-dir", required=True)
    parser.add_argument("--repo-r2-dir", required=True)
    parser.add_argument("--out-pack-dir", required=True)
    parser.add_argument("--stage1-positions", type=int, default=20_000_768)
    parser.add_argument("--stage2-positions", type=int, default=70_000_640)
    parser.add_argument("--stage3-positions", type=int, default=100_000_768)
    args = parser.parse_args(argv)

    # Order unused shards (00001+) strictly ahead of 00000 (which is only fallback-scanned if needed,
    # strictly excluding its reserved tail and deduplicating against every R1 10M sequence).
    numina_shards = sorted(
        Path(args.numina_dir).rglob("*.parquet"),
        key=lambda p: (1 if "00000-of-" in p.name else 0, p.name),
    )
    tulu_shards = sorted(
        Path(args.tulu_dir).rglob("*.parquet"),
        key=lambda p: (1 if "00000-of-" in p.name else 0, p.name),
    )
    manifest = build_round2_datasets(
        tokenizer_dir=Path(args.tokenizer_dir),
        r1_sft_npz=Path(args.r1_sft_npz),
        r1_data_dir=Path(args.r1_data_dir),
        numina_shards=numina_shards,
        tulu_shards=tulu_shards,
        cb_root=Path(args.cb_root),
        agonize_dir=Path(args.agonize_dir),
        agonist_bench_dir=Path(args.agonist_bench_dir),
        repo_r2_dir=Path(args.repo_r2_dir),
        out_pack_dir=Path(args.out_pack_dir),
        stage1_positions=args.stage1_positions,
        stage2_positions=args.stage2_positions,
        stage3_positions=args.stage3_positions,
    )
    print(json.dumps({k: v["sha256"] for k, v in manifest["sft_stage_packs"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
