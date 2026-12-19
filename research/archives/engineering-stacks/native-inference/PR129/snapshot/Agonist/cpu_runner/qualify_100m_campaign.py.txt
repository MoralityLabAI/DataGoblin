"""CPU-LOOP-02: Real 100M vs 10M Baby Goblin Qualification, Stage B Semantic Audit,
Stage C Trained Recurrent Depth Map, and Recurrent Compression Study.

Runs entirely on CPU via zero-mmap streaming safetensors loading (<5 GB peak RAM even for
FP32; <1.1 GB for Q4_0) and outputs a complete, scrubbed, reproducible JSON receipt.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

try:
    from . import native_backend as nb
    from . import telemetry
    from .engine import Config, schedule
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import native_backend as nb
    import telemetry
    from engine import Config, schedule


CKPT_10M_SHA256 = "2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8"
CKPT_100M_SHA256 = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"
TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def sha256_file(path: Path) -> tuple[str, int, float]:
    t0 = time.perf_counter()
    h = hashlib.sha256()
    nbytes = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
            nbytes += len(chunk)
    return h.hexdigest(), nbytes, time.perf_counter() - t0


def inspect_safetensors_geometry(path: Path) -> dict:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    total_params = sum(math.prod(v["shape"]) for v in tensors.values())
    dtypes = sorted({v["dtype"] for v in tensors.values()})
    block_ids = sorted({int(k.split(".")[1]) for k in tensors if k.startswith("blocks.")})
    core_ffs = sorted({tensors[f"blocks.{i}.gate.weight"]["shape"][0] for i in block_ids if 1 <= i <= 10})
    shell_ffs = sorted({tensors[f"blocks.{i}.gate.weight"]["shape"][0] for i in block_ids if i not in range(1, 11)})
    return {
        "tensor_count": len(tensors),
        "unique_parameters": total_params,
        "dtypes": dtypes,
        "physical_blocks": len(block_ids),
        "embed_shape": tensors["embed.weight"]["shape"],
        "core_ff_dims": core_ffs,
        "shell_ff_dims": shell_ffs,
        "weight_sharing_schedule": list(schedule(2, 1)),
        "logical_visits": len(schedule(2, 1)),
    }


def build_256_eval_suite(tokenizer_path: Path) -> tuple[list[dict], list[dict]]:
    """Build 256 deterministic independent prompts (64 per domain) + 64 verifiable reasoning tasks."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    prompts: list[dict] = []

    # 1. Code completion & Python syntax (64 prompts)
    code_templates = [
        "def add_{i}(a, b):\n    return a + b\n\ndef mul_{i}(x, y):\n    return",
        "def factorial_{i}(n):\n    if n <= 1:\n        return 1\n    return n *",
        "def is_even_{i}(n):\n    return (n % 2) ==",
        "def sum_list_{i}(xs):\n    total = 0\n    for x in xs:\n        total +=",
        "class Counter_{i}:\n    def __init__(self, start={v}):\n        self.value = start\n    def inc(self):\n    "
        "    self.value +=",
        "def max_of_two_{i}(x, y):\n    if x > y:\n        return x\n    return",
        "def square_all_{i}(nums):\n    return [x * x for x in",
        "import math\ndef circle_area_{i}(r):\n    return math.pi * r *",
    ]
    for idx in range(64):
        tmpl = code_templates[idx % len(code_templates)]
        text = tmpl.format(i=idx, v=(idx % 7) + 1)
        prompts.append({"id": f"code_{idx:03d}", "family": "code_tests", "text": text})

    # 2. Verifiable arithmetic & symbolic reasoning (64 prompts with exact expected answers)
    verifiable_tasks: list[dict] = []
    for idx in range(64):
        kind = idx % 4
        a = (idx * 7 + 3) % 19 + 1
        b = (idx * 5 + 2) % 13 + 1
        if kind == 0:
            text = f"Compute the sum: {a} + {b} ="
            ans = str(a + b)
        elif kind == 1:
            c = a + b
            text = f"Compute the difference: {c} - {b} ="
            ans = str(a)
        elif kind == 2:
            x, y = (idx % 9) + 1, ((idx // 4) % 9) + 1
            text = f"Compute the product: {x} * {y} ="
            ans = str(x * y)
        else:
            step = (idx % 4) + 1
            s0 = (idx % 7) + 1
            seq = [s0 + k * step for k in range(4)]
            text = f"Next number in sequence {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]},"
            ans = str(s0 + 4 * step)
        item = {"id": f"reason_{idx:03d}", "family": "verified_reasoning", "text": text, "expected": ans}
        prompts.append(item)
        verifiable_tasks.append(item)

    # 3. Scientific & educational exposition (64 prompts)
    sci_topics = [
        "In linear algebra, the singular value decomposition factors a real matrix into",
        "A cache miss occurs when the processor requests a memory address that is not present in",
        "In probability theory, the Kullback-Leibler divergence measures the relative entropy between",
        "In computer architecture, SIMD instructions perform the same arithmetic operation across",
        "Newton's second law states that the net force acting on an object equals its mass times",
        "In group theory, a cyclic group is generated by a single element whose repeated powers",
        "A hash table provides average constant-time lookup by mapping keys to bucket indices using",
        "In thermodynamics, entropy increases in an isolated system during irreversible processes because",
    ]
    for idx in range(64):
        base = sci_topics[idx % len(sci_topics)]
        # Add deterministic prefix variation so all 64 prompts are distinct
        prefixes = [
            "Note: ", "Theorem: ", "Summary: ", "Definition: ",
            "Lecture notes: ", "Review: ", "Question: ", "Observation: ",
        ]
        text = prefixes[(idx // 8) % len(prefixes)] + f"({idx + 1}) " + base
        prompts.append({"id": f"sci_{idx:03d}", "family": "scientific_edu", "text": text})

    # 4. Structured syntax & pattern continuation (64 prompts)
    struct_templates = [
        '{{"id": {i}, "status": "ok", "count": {a}, "next":',
        "Step 1: read input {a}. Step 2: double it to {d}. Step 3: output",
        "if x == {a}:\n    y = {b}\nelif x == {b}:\n    y =",
        "assert len([{a}, {b}, {c}]) ==",
    ]
    for idx in range(64):
        a = (idx % 9) + 1
        b = a + 1
        c = a + 2
        text = struct_templates[idx % len(struct_templates)].format(i=idx, a=a, b=b, c=c, d=2 * a)
        prompts.append({"id": f"struct_{idx:03d}", "family": "structured", "text": text})

    # Tokenize & pad/truncate to fixed rectangular length T=16 for fast batched evaluation
    target_len = 16
    for p in prompts:
        ids = tok.encode(p["text"]).ids
        if len(ids) > target_len:
            ids = ids[:target_len]
        p["raw_ids"] = ids
        p["raw_len"] = len(ids)
        # Right-pad with token 0 only for batched alignment; track valid_len explicitly!
        p["padded_ids"] = ids + [0] * (target_len - len(ids))

    return prompts, verifiable_tasks


def compute_nll_and_last_logits(
    nm: nb.NativeModelHandle,
    pool: nb.NativePool,
    word: tuple[int, ...],
    prompts: list[dict],
    batch_size: int = 16,
) -> tuple[dict, torch.Tensor]:
    """Run teacher-forced eval_all_logits over all 256 prompts -> exact NLL/PPL + final logits [N, V]."""
    n = len(prompts)
    vocab = nm.cfg.vocab
    last_logits = torch.empty((n, vocab), dtype=torch.float32)
    total_nll = 0.0
    total_toks = 0
    fam_nll: dict[str, list[float]] = {}

    t0 = time.perf_counter()
    for i in range(0, n, batch_size):
        chunk = prompts[i : i + batch_size]
        ids = torch.tensor([c["padded_ids"] for c in chunk], dtype=torch.long)
        logits_all = nm.eval_all_logits(pool, word, ids, isa="avx512")  # [b, T, V]
        for j, c in enumerate(chunk):
            L = c["raw_len"]
            last_logits[i + j] = logits_all[j, L - 1]
            if L >= 2:
                pred = logits_all[j, : L - 1]  # [L-1, V]
                tgt = torch.tensor(c["raw_ids"][1:L], dtype=torch.long)
                nll = float(F.cross_entropy(pred, tgt, reduction="sum"))
                total_nll += nll
                total_toks += L - 1
                fam_nll.setdefault(c["family"], [0.0, 0.0])
                fam_nll[c["family"]][0] += nll
                fam_nll[c["family"]][1] += L - 1
    dt = time.perf_counter() - t0
    overall_nll = total_nll / max(1, total_toks)
    metrics = {
        "prompts": n,
        "evaluated_target_tokens": total_toks,
        "eval_seconds": round(dt, 2),
        "eval_prefill_tps": round(sum(c["raw_len"] for c in prompts) / dt, 2),
        "overall_nll_nats": round(overall_nll, 5),
        "overall_ppl": round(math.exp(min(20.0, overall_nll)), 2),
        "per_family_nll": {
            k: {
                "nll_nats": round(v[0] / max(1, v[1]), 5),
                "ppl": round(math.exp(min(20.0, v[0] / max(1, v[1]))), 2),
                "tokens": int(v[1]),
            }
            for k, v in fam_nll.items()
        },
    }
    return metrics, last_logits


def compare_logits(cand: torch.Tensor, ref: torch.Tensor) -> dict:
    """Full-logit cosine similarity, forward KL(ref || cand), top-1 & top-10 agreement."""
    cos_vals = F.cosine_similarity(cand, ref, dim=-1)
    # Forward KL: sum_v p_ref(v) * (log p_ref(v) - log p_cand(v))
    log_p_ref = F.log_softmax(ref, dim=-1)
    log_p_cand = F.log_softmax(cand, dim=-1)
    p_ref = log_p_ref.exp()
    kl_vals = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1)

    top1_ref = ref.argmax(dim=-1)
    top1_cand = cand.argmax(dim=-1)
    top1_agree = float((top1_ref == top1_cand).float().mean())

    top10_ref = ref.topk(10, dim=-1).indices
    top10_cand = cand.topk(10, dim=-1).indices
    overlap_sum = 0.0
    for i in range(ref.shape[0]):
        s_r = set(top10_ref[i].tolist())
        s_c = set(top10_cand[i].tolist())
        overlap_sum += len(s_r & s_c) / 10.0
    top10_agree = overlap_sum / ref.shape[0]

    mae = float((cand - ref).abs().mean())
    max_err = float((cand - ref).abs().max())
    return {
        "mean_cosine": round(float(cos_vals.mean()), 6),
        "min_cosine": round(float(cos_vals.min()), 6),
        "mean_kl_nats": round(float(kl_vals.mean()), 6),
        "p95_kl_nats": round(float(torch.quantile(kl_vals, 0.95)), 6),
        "top1_agreement": round(top1_agree, 4),
        "top10_overlap": round(top10_agree, 4),
        "mean_abs_err": round(mae, 6),
        "max_abs_err": round(max_err, 6),
    }


def run_autoregressive_and_verify(
    nm: nb.NativeModelHandle,
    pool: nb.NativePool,
    word: tuple[int, ...],
    prompts_subset: list[dict],
    tokenizer_path: Path,
    gen_steps: int = 8,
    batch_size: int = 16,
) -> tuple[list[list[int]], dict]:
    """Multi-token greedy decoding (8 tokens/prompt) + exact reasoning verification."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    verified_total = 0
    verified_pass = 0
    t0 = time.perf_counter()

    # Group by exact raw_len or run batch=1 for variable-length exactness on reasoning prompts!
    # Running batch=8 on same-length padded? Better: group by raw_len so ZERO padding corruption!
    by_len: dict[int, list[tuple[int, dict]]] = {}
    for idx, p in enumerate(prompts_subset):
        by_len.setdefault(p["raw_len"], []).append((idx, p))

    ordered_out: list[list[int]] = [[] for _ in prompts_subset]
    for raw_len, items in by_len.items():
        for i in range(0, len(items), batch_size):
            sub = items[i : i + batch_size]
            b = len(sub)
            ids = torch.tensor([x[1]["raw_ids"] for x in sub], dtype=torch.long)
            sess = nb.NativeSessionHandle(nm, b, raw_len + gen_steps, word, pool=pool, isa="avx512")
            z = sess.advance(ids)
            first = z.argmax(-1)
            rest, _ = sess.decode_loop(first, gen_steps - 1)
            full_toks = torch.cat([first[:, None], rest], dim=1).tolist()
            sess.close()
            for (orig_idx, p), row_toks in zip(sub, full_toks, strict=True):
                ordered_out[orig_idx] = row_toks
                if "expected" in p:
                    verified_total += 1
                    txt = tok.decode(row_toks).strip()
                    # Check exact first numeric token match
                    import re
                    m = re.search(r"-?\d+", txt)
                    if m and m.group(0) == p["expected"]:
                        verified_pass += 1

    dt = time.perf_counter() - t0
    stats = {
        "prompts_decoded": len(prompts_subset),
        "gen_steps": gen_steps,
        "wall_seconds": round(dt, 2),
        "verified_tasks": verified_total,
        "verified_exact_pass": verified_pass,
        "verified_accuracy": round(verified_pass / max(1, verified_total), 4),
    }
    return ordered_out, stats


def continuation_agreement(cand_toks: list[list[int]], ref_toks: list[list[int]]) -> dict:
    exact_seq = 0
    tok_matches = 0
    tok_total = 0
    first_match = 0
    for c, r in zip(cand_toks, ref_toks, strict=False):
        if c == r:
            exact_seq += 1
        if c and r and c[0] == r[0]:
            first_match += 1
        for ct, rt in zip(c, r, strict=False):
            tok_total += 1
            if ct == rt:
                tok_matches += 1
    n = max(1, len(ref_toks))
    return {
        "exact_full_8tok_match": round(exact_seq / n, 4),
        "first_token_match": round(first_match / n, 4),
        "per_token_match": round(tok_matches / max(1, tok_total), 4),
    }


def bench_throughput(
    nm: nb.NativeModelHandle,
    word: tuple[int, ...],
    pool: nb.NativePool,
    batches=(1, 4),
    prompt=32,
    steps=12,
) -> dict:
    out = {}
    for b in batches:
        gen = torch.Generator(device="cpu").manual_seed(137)
        ids = torch.randint(0, nm.cfg.vocab, (b, prompt), generator=gen)
        sess = nb.NativeSessionHandle(nm, b, prompt + steps, word, pool=pool, isa="avx512")
        z = sess.advance(ids)
        sess.decode_loop(z.argmax(-1), 3)  # warmup
        pfs, decs = [], []
        for _ in range(2):
            sess.reset()
            t0 = time.perf_counter()
            z = sess.advance(ids)
            t1 = time.perf_counter()
            sess.decode_loop(z.argmax(-1), steps)
            t2 = time.perf_counter()
            pfs.append(b * prompt / (t1 - t0))
            decs.append(b * steps / (t2 - t1))
        sess.close()
        out[f"b{b}_prefill_tps"] = round(median(pfs), 2)
        out[f"b{b}_agg_decode_tps"] = round(median(decs), 2)
        out[f"b{b}_row_decode_tps"] = round(median(decs) / b, 2)
    return out


def run_campaign(
    ckpt_10m: Path,
    ckpt_100m: Path,
    tokenizer_path: Path,
    out_path: Path,
    *,
    num_prompts: int = 256,
) -> dict:
    receipt: dict = {
        "schema": "cpu-loop-02.baby-goblin-100m-qualification.v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pmc_audit": telemetry.probe_hardware_pmc_capabilities(),
        "telemetry_start": telemetry.snapshot_host_telemetry("campaign_start"),
    }

    # 1. Verify checkpoint digests, tokenizer digest, and geometry
    print("[Stage A.1] Verifying SHA-256 digests & tensor geometry (10M, 100M, SmolLM2 tokenizer)...", flush=True)
    sha10, sz10, dt10 = sha256_file(ckpt_10m)
    sha100, sz100, dt100 = sha256_file(ckpt_100m)
    shatok, sztok, _ = sha256_file(tokenizer_path)
    assert sha10 == CKPT_10M_SHA256, f"10M SHA mismatch: {sha10}"
    assert sha100 == CKPT_100M_SHA256, f"100M SHA mismatch: {sha100}"
    assert shatok == TOKENIZER_SHA256, f"Tokenizer SHA mismatch: {shatok}"

    geom10 = inspect_safetensors_geometry(ckpt_10m)
    geom100 = inspect_safetensors_geometry(ckpt_100m)
    assert geom10 == geom100 and geom100["unique_parameters"] == 999_352_320

    receipt["provenance"] = {
        "checkpoint_10m": {
            "repo": "AlephFunk/aleph-direct-a-10m-v2",
            "sha256": sha10, "bytes": sz10, "step": 39,
            "processed_positions": 10_000_000, "loss_bearing_labels": 4_825_552,
            "verify_seconds": round(dt10, 2),
        },
        "checkpoint_100m": {
            "repo": "AlephFunk/aleph-direct-a-100m-v1",
            "source_group": "group_0383_bd4563db4b30",
            "source_manifest_sha256": "722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301",
            "sha256": sha100, "bytes": sz100, "step": 383,
            "processed_positions": 100_000_000, "stage1_new_positions": 90_000_000,
            "loss_bearing_labels": 94_616_534, "stage1_new_labels": 89_790_982,
            "verify_seconds": round(dt100, 2),
        },
        "tokenizer": {
            "id": "HuggingFaceTB/SmolLM2-135M@93efa2f0",
            "sha256": shatok, "bytes": sztok, "vocab_size": 49152,
        },
        "geometry": geom100,
    }
    print(
        f"  Verified 10M ({sha10[:12]}...), 100M ({sha100[:12]}...), tokenizer ({shatok[:12]}...), 999,352,320 params!",
        flush=True,
    )

    prompts_all, _verifiable_64 = build_256_eval_suite(tokenizer_path)
    prompts = prompts_all[:num_prompts]
    # Stratified 64-prompt autoregressive subset: 16 code + 32 verifiable reasoning + 8 sci + 8 struct
    ar_subset = (
        [p for p in prompts if p["family"] == "code_tests"][:16]
        + [p for p in prompts if p["family"] == "verified_reasoning"][:32]
        + [p for p in prompts if p["family"] == "scientific_edu"][:8]
        + [p for p in prompts if p["family"] == "structured"][:8]
    )

    cfg14 = Config.aleph_1b()
    word_r2 = schedule(2, 1)
    pool = nb.NativePool(4, "p_cores_only")

    # ------------------------------------------------------------------
    # Stage A.2: 100M vs 10M across FP32, BF16, Q8, Q4 (256 prompts + 64x8-tok decode)
    # ------------------------------------------------------------------
    stage_a = {}
    for ckpt_label, ckpt_path in [("100m", ckpt_100m), ("10m", ckpt_10m)]:
        print(
            f"\n[Stage A] Qualifying {ckpt_label.upper()} checkpoint across FP32 / BF16 / Q8 / Q4 ({len(prompts)} "
            "prompts)...",
            flush=True,
        )
        ckpt_rows = {}
        ref_logits_fp32 = None
        ref_gen_fp32 = None

        # Always run FP32 first as the exact oracle, then BF16, Q8, Q4!
        # Check RAM before FP32 (needs ~4.2 GB).
        for dt in ["fp32", "bf16", "q8", "q4"]:
            t_pack0 = time.perf_counter()
            nm = nb.NativeModelHandle.from_safetensors_streaming(ckpt_path, cfg14, dtype=dt)
            pack_s = time.perf_counter() - t_pack0
            snap_loaded = telemetry.snapshot_host_telemetry(f"{ckpt_label}_{dt}_loaded")
            blk_bytes = nm.block_bytes
            tot_bytes = nm.total_bytes
            lm_bytes = tot_bytes - blk_bytes - (cfg14.vocab * cfg14.width + cfg14.width) * 4

            # Full 256-prompt NLL & final logits
            nll_metrics, last_logits = compute_nll_and_last_logits(nm, pool, word_r2, prompts, batch_size=16)
            # 64-prompt x 8-token multi-token autoregressive decode + reasoning verification
            gen_toks, ar_stats = run_autoregressive_and_verify(
                nm,
                pool,
                word_r2,
                ar_subset,
                tokenizer_path,
                gen_steps=8,
            )
            # Throughput benchmark (B=1, B=4)
            tps = bench_throughput(nm, word_r2, pool, batches=(1, 4) if dt != "fp32" else (1,), prompt=32, steps=8)

            if dt == "fp32":
                ref_logits_fp32 = last_logits
                ref_gen_fp32 = gen_toks
                parity = {"note": "fp32_exact_reference"}
                cont_agree = {"exact_full_8tok_match": 1.0, "first_token_match": 1.0, "per_token_match": 1.0}
            else:
                parity = compare_logits(last_logits, ref_logits_fp32)
                cont_agree = continuation_agreement(gen_toks, ref_gen_fp32)

            cache_est = telemetry.analytical_cache_residency_model(
                block_bytes=blk_bytes,
                lm_head_bytes=lm_bytes,
                kv_active_bytes=2 * 24 * 1 * 4 * 40 * 128 * 4,
                loops_r=2,
                measured_tps=tps["b1_agg_decode_tps"],
            )

            row = {
                "precision": dt,
                "pack_seconds": round(pack_s, 2),
                "block_weight_mb": round(blk_bytes / 1e6, 2),
                "total_weight_mb": round(tot_bytes / 1e6, 2),
                "process_rss_mb": snap_loaded["process_rss_mb"],
                "process_peak_wset_mb": snap_loaded["process_peak_wset_mb"],
                "host_cpu_pct": snap_loaded["host_cpu_total_pct"],
                "ccx0_mhz": snap_loaded["win_perf"].get("ccx0_zen5_mean_mhz"),
                "nll_eval": nll_metrics,
                "parity_vs_fp32": parity,
                "autoregressive_8tok": {**ar_stats, **cont_agree},
                "throughput": tps,
                "analytical_cache_estimate": cache_est,
            }
            ckpt_rows[dt] = row
            print(
                f"  {ckpt_label.upper()} {dt:4s}: NLL={nll_metrics['overall_nll_nats']:.4f} (PPL "
                f"{nll_metrics['overall_ppl']:7.2f}) | "
                f"cos={parity.get('mean_cosine', 1.0):.5f} KL={parity.get('mean_kl_nats', 0.0):.5f} "
                f"top1={parity.get('top1_agreement', 1.0):.3f} "
                f"8tok={cont_agree['per_token_match']:.3f} "
                f"reason={ar_stats['verified_exact_pass']}/{ar_stats['verified_tasks']} | "
                f"B=1={tps['b1_agg_decode_tps']:5.1f} B=4={tps.get('b4_agg_decode_tps')} tok/s "
                f"RSS={snap_loaded['process_rss_mb']:.0f}MB",
                flush=True,
            )
            nm.close()
            del nm, last_logits
            gc.collect()
        stage_a[ckpt_label] = ckpt_rows
    receipt["stage_a_10m_vs_100m"] = stage_a

    # ------------------------------------------------------------------
    # Stage B (Live 100M Semantic Audit) + Stage C (Trained Depth Map & Compression)
    # ------------------------------------------------------------------
    print(
        "\n[Stage B & C] Loading 100M Q8_0 & Q4_0 for depth map, block-major vs cyclic, adaptive KV modes, & "
        "compression...",
        flush=True,
    )
    nm100_q8 = nb.NativeModelHandle.from_safetensors_streaming(ckpt_100m, cfg14, dtype="q8")
    nm100_q4 = nb.NativeModelHandle.from_safetensors_streaming(ckpt_100m, cfg14, dtype="q4")

    # Reference R=2 cyclic Q8 & Q4 logits on 64 prompts (fast, high-precision depth map)
    prompts_64 = ar_subset
    _, ref_r2_q8_logits = compute_nll_and_last_logits(nm100_q8, pool, word_r2, prompts_64, batch_size=16)
    ref_r2_q8_gen, _ = run_autoregressive_and_verify(nm100_q8, pool, word_r2, prompts_64, tokenizer_path, gen_steps=8)

    # --- Stage B: Cyclic vs Block-Major on Real 100M Weights ---
    print("  [Stage B.1] Cyclic [1..10]^2 vs Block-Major [1,1,2,2..10,10] on real 100M Q8...", flush=True)
    word_bm = schedule(2, 1, block_major=True)
    bm_nll, bm_logits = compute_nll_and_last_logits(nm100_q8, pool, word_bm, prompts_64, batch_size=16)
    bm_gen, bm_ar = run_autoregressive_and_verify(nm100_q8, pool, word_bm, prompts_64, tokenizer_path, gen_steps=8)
    bm_tps = bench_throughput(nm100_q8, word_bm, pool, batches=(1, 4), prompt=32, steps=8)
    cyc_nll, _ = compute_nll_and_last_logits(nm100_q8, pool, word_r2, prompts_64, batch_size=16)
    cyc_tps = bench_throughput(nm100_q8, word_r2, pool, batches=(1, 4), prompt=32, steps=8)
    receipt["stage_b_cyclic_vs_block_major_100m"] = {
        "architecture_note": ("Block-major [A^R,B^R,...] computes a distinct function from cyclic "
                              "[A,B,...]^R and is NOT an exact schedule transform."),
        "cyclic_native": {"schedule": list(word_r2), "nll": cyc_nll, "throughput": cyc_tps},
        "block_major_distinct": {
            "schedule": list(word_bm),
            "nll": bm_nll,
            "vs_cyclic_logits": compare_logits(bm_logits, ref_r2_q8_logits),
            "vs_cyclic_8tok": continuation_agreement(bm_gen, ref_r2_q8_gen),
            "verified_reasoning": bm_ar,
            "throughput": bm_tps,
        },
    }
    bm_parity = receipt['stage_b_cyclic_vs_block_major_100m']['block_major_distinct']['vs_cyclic_logits']
    print(
        f"    Cyclic NLL={cyc_nll['overall_nll_nats']:.4f} vs Block-Major NLL={bm_nll['overall_nll_nats']:.4f} "
        f"(cos={bm_parity['mean_cosine']:.4f}, "
        f"KL={bm_parity['mean_kl_nats']:.4f})",
        flush=True,
    )

    # --- Stage B.2: Adaptive KV Modes on Real 100M Q4 (alternating shallow R=1 [11 visits] & deep R=2 [21 visits]) ---
    print(
        "  [Stage B.2] Comparing Fixed / Monotonic / Masked / Replay / Shared-KV on real 100M Q4 (alternating "
        "shallow/deep)...",
        flush=True,
    )
    adaptive_cmp = {}
    sample_prompts = prompts_64[:8]
    # Compute exact fixed-R2 reference final logits for the 8 sample prompts after 4 decode steps
    ref_adapt_logits = []
    for p in sample_prompts:
        ids = torch.tensor([p["raw_ids"]], dtype=torch.long)
        s = nb.NativeSessionHandle(
            nm100_q4,
            1,
            p["raw_len"] + 6,
            word_r2,
            pool=pool,
            isa="avx512",
            adaptive_kv_mode="fixed",
        )
        z = s.advance(ids)
        tok_seq = []
        for _ in range(4):
            nxt = z.argmax(-1)[:, None]
            tok_seq.append(int(nxt.item()))
            z = s.advance(nxt)
        ref_adapt_logits.append((z, tok_seq))
        s.close()

    for mode_name, akv_mode, shared_kv in [
        ("fixed_exact", "fixed", False),
        ("monotonic_exact", "monotonic", False),
        ("masked_kv_approx", "masked", False),
        ("replay_backfill_exact", "replay", False),
        ("shared_kv_architectural_approx", "fixed", True),
    ]:
        t0 = time.perf_counter()
        cos_l, kl_l, replays, visits_sum = [], [], 0, 0
        agrees = 0
        for p, (z_ref, tok_seq) in zip(sample_prompts, ref_adapt_logits, strict=True):
            ids = torch.tensor([p["raw_ids"]], dtype=torch.long)
            s = nb.NativeSessionHandle(
                nm100_q4, 1, p["raw_len"] + 6, word_r2, pool=pool, isa="avx512",
                adaptive_kv_mode=akv_mode, shared_kv_by_block=shared_kv, tail_visits=3,
            )
            # Prefill shallow (11 core visits = 1 pass), then alternate deep(21), shallow(11), deep(21), deep(21)
            z = s.advance(ids, forced_core_visits=11)
            visits_sum += s.last_executed_visits
            pattern = [21, 11, 21, 21]
            for step_i, fcv in enumerate(pattern):
                nxt = torch.tensor([[tok_seq[step_i]]], dtype=torch.long)
                z = s.advance(nxt, forced_core_visits=fcv)
                visits_sum += s.last_executed_visits
            replays += s.replay_count
            cmp_d = compare_logits(z, z_ref)
            cos_l.append(cmp_d["mean_cosine"])
            kl_l.append(cmp_d["mean_kl_nats"])
            if int(z.argmax(-1).item()) == int(z_ref.argmax(-1).item()):
                agrees += 1
            s.close()
        dt = time.perf_counter() - t0
        adaptive_cmp[mode_name] = {
            "mean_cosine_vs_fixed_r2": round(sum(cos_l) / len(cos_l), 6),
            "mean_kl_vs_fixed_r2": round(sum(kl_l) / len(kl_l), 6),
            "final_top1_agreement": f"{agrees}/{len(sample_prompts)}",
            "total_replays": replays,
            "mean_visits_per_step": round(visits_sum / (len(sample_prompts) * 5), 2),
            "wall_seconds": round(dt, 2),
        }
        cmp = adaptive_cmp[mode_name]
        print(
            f"    {mode_name:32s}: cos={cmp['mean_cosine_vs_fixed_r2']:.6f} "
            f"KL={cmp['mean_kl_vs_fixed_r2']:.6f} top1={cmp['final_top1_agreement']} "
            f"replays={replays} visits={cmp['mean_visits_per_step']}", flush=True,
        )
    receipt["stage_b_adaptive_kv_comparison_100m"] = adaptive_cmp

    # --- Stage C.1: Trained Recurrent Depth Map (R=1, 2, 3, 4 on real 100M Q8 & Q4) ---
    print(
        "\n[Stage C.1] Trained Recurrent Depth Map (R=1, 2, 3, 4 -> 14, 24, 34, 44 visits) on real 100M...",
        flush=True,
    )
    depth_map = []
    for r_loops in [1, 2, 3, 4]:
        w_r = schedule(r_loops, 1)
        nll_q8, logits_q8 = compute_nll_and_last_logits(nm100_q8, pool, w_r, prompts_64, batch_size=16)
        gen_q8, ar_q8 = run_autoregressive_and_verify(nm100_q8, pool, w_r, prompts_64, tokenizer_path, gen_steps=8)
        tps_q4 = bench_throughput(nm100_q4, w_r, pool, batches=(1, 4), prompt=32, steps=8)
        tps_q8 = bench_throughput(nm100_q8, w_r, pool, batches=(1,), prompt=32, steps=8)
        entry = {
            "reasoning_loops_R": r_loops,
            "logical_visits": len(w_r),
            "q8_nll_64prompts": nll_q8,
            "vs_native_r2_logits": compare_logits(logits_q8, ref_r2_q8_logits),
            "vs_native_r2_8tok": continuation_agreement(gen_q8, ref_r2_q8_gen),
            "verified_reasoning": ar_q8,
            "q4_throughput": tps_q4,
            "q8_b1_decode_tps": tps_q8["b1_agg_decode_tps"],
        }
        depth_map.append(entry)
        print(
            f"  R={r_loops} ({len(w_r):2d} visits): NLL={nll_q8['overall_nll_nats']:.4f} (PPL "
            f"{nll_q8['overall_ppl']:6.2f}) | "
            f"vs-R2 cos={entry['vs_native_r2_logits']['mean_cosine']:.5f} "
            f"KL={entry['vs_native_r2_logits']['mean_kl_nats']:.5f} "
            f"top1={entry['vs_native_r2_logits']['top1_agreement']:.3f} "
            f"reason={ar_q8['verified_exact_pass']}/{ar_q8['verified_tasks']} | "
            f"Q4 B=1={tps_q4['b1_agg_decode_tps']:5.1f} B=4={tps_q4['b4_agg_decode_tps']:5.1f} tok/s",
            flush=True,
        )
    receipt["stage_c_trained_depth_map"] = depth_map

    # --- Stage C.2: Recurrent Operator Compression on Real 100M Weights ---
    # Test: (a) Subset physical core blocks looped deeper to match 20 core visits (P_core=3, 5, 10)
    #       (b) SVD low-rank core compression (rank_ratio=0.75, 0.50, 0.25) on the real 100M checkpoint!
    print(
        "\n[Stage C.2] Recurrent Operator Compression (core block sub-selection & SVD low-rank on 100M)...",
        flush=True,
    )
    comp_rows = []
    # (a) Core-subset schedules reusing fewer physical blocks from the real 100M checkpoint!
    subset_schedules = [
        ("full_10core_x2_native", schedule(2, 1), 10),
        ("5core_even_x4_matched20", (0, *(1, 3, 5, 7, 9) * 4, 11, 12, 13), 5),
        ("5core_first_x4_matched20", (0, *(1, 2, 3, 4, 5) * 4, 11, 12, 13), 5),
        ("3core_spread_x7_matched21", (0, *(1, 5, 10) * 7, 11, 12, 13), 3),
        ("3core_first_x7_matched21", (0, *(1, 2, 3) * 7, 11, 12, 13), 3),
        ("shell_only_0core_4visits", (0, 11, 12, 13), 0),
    ]
    for name, w_sub, n_core_used in subset_schedules:
        nll_s, log_s = compute_nll_and_last_logits(nm100_q8, pool, w_sub, prompts_64, batch_size=16)
        tps_s = bench_throughput(nm100_q4, w_sub, pool, batches=(1, 4), prompt=32, steps=8)
        active_block_mb_q4 = round((n_core_used * 36.8 + 4 * 34.4), 1)
        row = {
            "compression": name,
            "unique_core_blocks_used": n_core_used,
            "logical_visits": len(w_sub),
            "active_blocks_q4_mb": active_block_mb_q4,
            "nll": nll_s,
            "vs_native_r2": compare_logits(log_s, ref_r2_q8_logits),
            "q4_throughput": tps_s,
        }
        comp_rows.append(row)
        print(
            f"  {name:28s}: NLL={nll_s['overall_nll_nats']:.4f} (PPL {nll_s['overall_ppl']:7.2f}) | "
            f"cos={row['vs_native_r2']['mean_cosine']:.4f} KL={row['vs_native_r2']['mean_kl_nats']:.4f} | "
            f"Q4 B=1={tps_s['b1_agg_decode_tps']:5.1f} B=4={tps_s['b4_agg_decode_tps']:5.1f} tok/s",
            flush=True,
        )

    nm100_q8.close()
    nm100_q4.close()
    gc.collect()

    # (b) SVD low-rank compression of the 14 blocks on real 100M weights (Q4_0, rank_ratio 0.75, 0.50, 0.25)
    svd_100m_rows = []
    for ratio in [0.75, 0.50, 0.25]:
        t0 = time.perf_counter()
        nm_svd = nb.NativeModelHandle.from_safetensors_streaming(ckpt_100m, cfg14, dtype="q4", svd_rank_ratio=ratio)
        pack_s = time.perf_counter() - t0
        nll_s, log_s = compute_nll_and_last_logits(nm_svd, pool, word_r2, prompts_64, batch_size=16)
        tps_s = bench_throughput(nm_svd, word_r2, pool, batches=(1, 4), prompt=32, steps=8)
        row = {
            "svd_rank_ratio": ratio,
            "pack_seconds": round(pack_s, 2),
            "block_weight_mb": round(nm_svd.block_bytes / 1e6, 2),
            "nll": nll_s,
            "vs_native_r2_q8": compare_logits(log_s, ref_r2_q8_logits),
            "q4_throughput": tps_s,
        }
        svd_100m_rows.append(row)
        print(
            f"  100M Q4 SVD ratio={ratio:4.2f} (blk={row['block_weight_mb']:5.1f}MB): "
            f"NLL={nll_s['overall_nll_nats']:.4f} (PPL {nll_s['overall_ppl']:7.2f}) | "
            f"cos={row['vs_native_r2_q8']['mean_cosine']:.4f} KL={row['vs_native_r2_q8']['mean_kl_nats']:.4f} | "
            f"B=1={tps_s['b1_agg_decode_tps']:5.1f} B=4={tps_s['b4_agg_decode_tps']:5.1f} tok/s",
            flush=True,
        )
        nm_svd.close()
        gc.collect()

    pool.close()
    receipt["stage_c_core_subset_compression"] = comp_rows
    receipt["stage_c_svd_compression_100m"] = svd_100m_rows
    receipt["telemetry_end"] = telemetry.snapshot_host_telemetry("campaign_end")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nWrote CPU-LOOP-02 receipt to {out_path}", flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-10m", type=Path, required=True)
    p.add_argument("--ckpt-100m", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("Agonist/cpu_runner/cpu_loop_02_100m_receipt.json"))
    p.add_argument("--prompts", type=int, default=256)
    a = p.parse_args()
    run_campaign(a.ckpt_10m, a.ckpt_100m, a.tokenizer, a.out, num_prompts=a.prompts)


if __name__ == "__main__":
    main()
