"""BPD-INFER-03: paired native cold versus shared multi-depth serving.

Measures the existing DG-CERTSTOP-05 Rust primitive, including allocation,
depth-specific tail execution, and optional greedy continuation. CPU only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch

from . import native_backend as nb
from . import telemetry
from .engine import AlephCPU, Config, schedule
from .native_shared_prefill import NativeSharedPrompt


def run_arm(model, pool, ids, depths, steps, arm, kv_dtype, isa, cap):
    capacity = ids.shape[1] + steps
    if arm not in {"cold", "shared"}:
        raise ValueError("unknown arm")
    outputs, tokens, timings = [], [], []
    start = time.perf_counter()
    shared = None
    stats = None
    try:
        if arm == "shared":
            shared = NativeSharedPrompt(
                model, pool, ids, capacity, max(depths), kv_dtype=kv_dtype,
                isa=isa, persistent_cap=cap,
            )
        for depth in depths:
            cold = None
            before = time.perf_counter()
            try:
                if shared is None:
                    cold = nb.NativeSessionHandle(
                        model, 1, capacity, schedule(depth, 1), pool=pool, isa=isa, kv_dtype=kv_dtype,
                    )
                    logits = cold.advance(ids)
                    session = cold
                else:
                    logits = shared.open(depth)
                    session = shared
                prefill = time.perf_counter() - before
                outputs.append(logits.clone())
                generated = []
                before = time.perf_counter()
                for _ in range(steps):
                    tok = logits.argmax(-1).reshape(1, 1)
                    generated.append(int(tok.item()))
                    logits = session.advance(tok)
                    outputs.append(logits.clone())
                timings.append({
                    "depth": depth,
                    "prefill_seconds": prefill,
                    "decode_seconds": time.perf_counter() - before,
                })
                tokens.append(generated)
            finally:
                if cold is not None:
                    cold.close()
        if shared is not None:
            stats = shared.stats
    finally:
        if shared is not None:
            shared.close()
    return {
        "seconds": time.perf_counter() - start,
        "depth_timings": timings,
        "stats": stats,
        "tokens": tokens,
        "logits": outputs,
    }


def compare(model, pool, ids, depths, steps, kv_dtype, isa, cap, rng, atol):
    arms = ["cold", "shared"]
    rng.shuffle(arms)
    results = {
        arm: run_arm(model, pool, ids, depths, steps, arm, kv_dtype, isa, cap)
        for arm in arms
    }
    cold, shared = results["cold"], results["shared"]
    errors = [
        float((a - b).abs().max())
        for a, b in zip(cold["logits"], shared["logits"], strict=True)
    ]
    same_greedy = all(
        a.argmax(-1).equal(b.argmax(-1))
        for a, b in zip(cold["logits"], shared["logits"], strict=True)
    ) and cold["tokens"] == shared["tokens"]
    max_error = max(errors)
    cold_visits = sum((ids.shape[1] + steps) * (10 * k + 4) for k in depths)
    expected_shared = ids.shape[1] * (1 + 10 * max(depths) + 3 * len(depths))
    expected_shared += steps * sum(10 * k + 4 for k in depths)
    observed = shared["stats"]["visits"]
    parity = bool(same_greedy and max_error <= atol and observed == expected_shared)
    result = {
        "arm_order": arms, "prompt_tokens": ids.shape[1], "decode_steps_per_depth": steps,
        "depths": list(depths), "max_logit_error": max_error,
        "greedy_match": same_greedy, "parity_gate": parity,
        "cold_block_token_visits": cold_visits, "shared_block_token_visits": observed,
        "expected_shared_block_token_visits": expected_shared,
        "cold_seconds": cold["seconds"], "shared_seconds": shared["seconds"],
        "speedup_if_parity": cold["seconds"] / shared["seconds"] if parity else None,
        "cold_depth_timings": cold["depth_timings"], "shared_depth_timings": shared["depth_timings"],
        "shared_stats": shared["stats"],
        "greedy_sha256": hashlib.sha256(json.dumps(cold["tokens"]).encode()).hexdigest(),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizer-sha256")
    parser.add_argument("--prompts", type=Path, help="JSONL with unique id and text fields")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "q8", "q4"], default="q4")
    parser.add_argument("--kv-dtype", choices=["fp32", "bf16", "q8"], default="fp32")
    parser.add_argument("--isa", choices=["auto", "scalar", "avx2", "avx512"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8])
    parser.add_argument("--contexts", nargs="+", type=int, default=[8, 32])
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--persistent-cap", type=int, default=2 << 30)
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    depths = tuple(args.depths)
    if tuple(sorted(set(depths))) != depths or not all(1 <= k <= 10 for k in depths):
        parser.error("depths must be distinct, increasing and in 1..10")
    if not args.contexts or min(args.contexts) < 1 or min(args.steps) < 0:
        parser.error("invalid context or decode steps")
    if args.repeats < 1 or args.threads < 1 or args.atol < 0 or args.out.exists():
        parser.error("invalid repetition/thread/tolerance or output already exists")
    torch.set_num_threads(1)
    torch.manual_seed(2911)
    gen = torch.Generator(device="cpu").manual_seed(7321)
    rng = random.Random(7321)
    if args.fixture:
        cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=64)
        if args.packed or args.prompts:
            parser.error("fixture mode uses synthetic weights and IDs")
        model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False), dtype=args.dtype)
        prompts = [
            (f"synthetic-{n}", torch.randint(0, cfg.vocab, (1, n), generator=gen))
            for n in args.contexts
        ]
        provenance = {"kind": "synthetic_fixture", "seed": 2911}
    else:
        if not all([args.packed, args.source_sha256, args.tokenizer, args.tokenizer_sha256, args.prompts]):
            parser.error("native mode requires packed file, source digest, tokenizer, tokenizer digest and JSONL")
        from tokenizers import Tokenizer

        cfg = Config.aleph_1b()
        actual = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
        if actual != args.tokenizer_sha256.lower():
            parser.error("tokenizer SHA-256 mismatch")
        tok = Tokenizer.from_file(str(args.tokenizer))
        prompts = []
        seen = set()
        for line in args.prompts.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item["id"] in seen:
                parser.error("duplicate prompt ID")
            seen.add(item["id"])
            ids = tok.encode(item["text"]).ids
            if not ids:
                parser.error("empty tokenized prompt")
            prompts.append((item["id"], torch.tensor([ids], dtype=torch.long)))
        if not prompts:
            parser.error("no prompts")
        model = nb.NativeModelHandle.load_packed(
            args.packed, cfg, expected_source_sha256=args.source_sha256,
            dtype=args.dtype, pack_mode="prepacked16", strict_isa=True,
        )
        provenance = {
            "kind": "native_packed", "checkpoint_sha256": args.source_sha256,
            "tokenizer_sha256": actual, "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        }
    if max(ids.shape[1] for _, ids in prompts) + max(args.steps) > cfg.context:
        model.close()
        parser.error("prompt plus continuation exceeds context")
    rows = []
    start = telemetry.snapshot_host_telemetry("bpd_infer_03_start")
    try:
        with nb.NativePool(args.threads, "os_default") as pool:
            # Warm both arms once, excluded from timing summaries.
            first_ids = prompts[0][1]
            compare(model, pool, first_ids, depths, 0, args.kv_dtype, args.isa, args.persistent_cap, rng, args.atol)
            for prompt_id, ids in prompts:
                for steps in args.steps:
                    for rep in range(args.repeats):
                        row = compare(
                            model, pool, ids, depths, steps, args.kv_dtype, args.isa,
                            args.persistent_cap, rng, args.atol,
                        )
                        rows.append({"prompt_id": prompt_id, "repeat": rep, **row})
    finally:
        model.close()
    passed = all(row["parity_gate"] for row in rows)
    summaries = []
    for steps in args.steps:
        subset = [row for row in rows if row["decode_steps_per_depth"] == steps]
        valid = [row["speedup_if_parity"] for row in subset if row["parity_gate"]]
        summaries.append({
            "steps_per_depth": steps, "pairs": len(subset), "passing_pairs": len(valid),
            "median_speedup_if_all_pass": statistics.median(valid) if len(valid) == len(subset) else None,
        })
    receipt = {
        "schema": "bpd.infer.03.native.shared.depth.v1", "provenance": provenance,
        "dtype": args.dtype, "kv_dtype": args.kv_dtype, "isa": args.isa, "threads": args.threads,
        "atol": args.atol, "cpu_caps": nb.cpu_caps(), "host_start": start,
        "host_end": telemetry.snapshot_host_telemetry("bpd_infer_03_end"),
        "all_parity_gates": passed, "summaries": summaries, "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
