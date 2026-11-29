"""Benchmark temporal verification on the actual native 1B Aleph checkpoint.

Prompt lookup is causal. A separately labeled oracle arm measures the best
possible verifier amortization with perfect, zero-cost draft predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import psutil
import torch
from tokenizers import Tokenizer

from . import native_backend as nb
from .engine import Config, schedule
from .serve import MODEL_SHA, TOKENIZER_SHA, digest, load_model
from .speculation import TemporalSession, greedy_speculate, lookup_draft, ordinary_greedy


def default_prompts():
    # Fixed before evaluation; these are engineering fixtures, not a held-out quality corpus.
    return [
        {
            "id": "list", "family": "structured",
            "text": "\n".join(f"item {i}: status=pending; reviewed=false" for i in range(1, 21)) + "\nitem 21:",
        },
        {
            "id": "json", "family": "structured",
            "text": "\n".join(json.dumps({"id": i, "status": "ok", "value": 0}) for i in range(1, 15))
            + '\n{"id": 15,',
        },
        {
            "id": "code", "family": "code",
            "text": "def add(a, b):\n    return a + b\n\n"
            "def multiply(a, b):\n    return a * b\n\n"
            "def subtract(a, b):\n    return a - b\n\n"
            "def divide(a, b):\n    return",
        },
        {
            "id": "tests", "family": "code",
            "text": "\n".join(f"assert add({i}, {i + 1}) == {2*i + 1}" for i in range(12)) + "\nassert add(",
        },
        {
            "id": "science", "family": "prose",
            "text": "When evaluating a scientific hypothesis, an experiment should isolate the variable of interest. "
            "The control condition establishes a reference distribution for observations. "
            "If repeated measurements disagree, the researcher must examine",
        },
        {
            "id": "story", "family": "prose",
            "text": "The old harbor was quiet before sunrise. A small boat waited near the stone steps, "
            "while its owner watched the tide. She had brought a notebook, a compass, and",
        },
        {
            "id": "math", "family": "mathematics",
            "text": "Let f be a continuous function on the interval [0, 1]. "
            "Suppose that f(0) is negative and f(1) is positive. By the intermediate value theorem,",
        },
        {
            "id": "research", "family": "research",
            "text": "Research question: Does recurrence depth affect sample efficiency?\n"
            "Hypothesis: Increased recurrence improves accuracy on compositional tasks.\n"
            "Control: Match total compute and training examples.\n"
            "Proposed experiment:",
        },
    ]


def read_prompts(path):
    if path is None:
        return default_prompts()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("prompt IDs must be unique and nonempty")
    if any(not isinstance(x["text"], str) or not x["text"] for x in rows):
        raise ValueError("each prompt needs nonempty text")
    return rows


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def telemetry():
    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()
    return {
        "rss_mib": psutil.Process().memory_info().rss / 2**20,
        "available_mib": vm.available / 2**20,
        "cpu_pct": psutil.cpu_percent(interval=None),
        "cpu_mhz": None if freq is None else freq.current,
    }


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["arm"], []).append(row)
    result = {}
    for arm, cells in groups.items():
        count = sum(c["stats"]["emitted_tokens"] for c in cells)
        decode = sum(c["stats"]["decode_seconds"] for c in cells)
        total = sum(c["stats"]["decode_seconds"] + c["stats"]["prefill_seconds"] for c in cells)
        proposed = sum(c["stats"].get("proposed_guesses", 0) for c in cells)
        accepted = sum(c["stats"].get("accepted_guesses", 0) for c in cells)
        result[arm] = {
            "runs": len(cells), "greedy_identical_runs": sum(c["matches_baseline"] for c in cells),
            "all_greedy_identical": all(c["matches_baseline"] for c in cells),
            "aggregate_decode_tps": count / max(decode, 1e-9),
            "aggregate_end_to_end_tps": count / max(total, 1e-9),
            "median_per_run_decode_tps": statistics.median(c["stats"]["decode_tps"] for c in cells),
            "total_draft_guesses": proposed, "accepted_draft_guesses": accepted,
            "guess_acceptance": accepted / max(1, proposed),
            "rounds": sum(c["stats"].get("rounds", 0) for c in cells),
            "multi_rounds": sum(c["stats"].get("multi_rounds", 0) for c in cells),
            "target_rows": sum(c["stats"].get("target_rows", 0) for c in cells),
        }
    baseline = result["baseline"]["aggregate_decode_tps"]
    for cell in result.values():
        cell["decode_speedup_vs_baseline"] = cell["aggregate_decode_tps"] / baseline
    return result


def perfect_draft(reference, prompt_length):
    def draft(history, limit):
        j = len(history) - prompt_length
        return reference[j:j + limit]

    return draft


def run(args):
    if digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(args.tokenizer))
    cfg = Config.aleph_1b()
    if tok.get_vocab_size(with_added_tokens=True) != cfg.vocab:
        raise ValueError("tokenizer geometry mismatch")
    torch.set_num_threads(1)
    word = schedule(2, 1)
    auto = nb.auto_cpu_config(dtype=args.dtype)
    threads = args.threads or int(auto["threads"])
    packing = str(auto["pack_mode"])
    prompts = []
    for row in read_prompts(args.prompts)[:args.limit]:
        ids = tok.encode(row["text"], add_special_tokens=False).ids
        if not ids or len(ids) + args.steps > cfg.context:
            raise ValueError(f"prompt {row['id']} exceeds model context")
        prompts.append((row["id"], row.get("family", "custom"), ids))
    arms = [("baseline", 1)]
    arms.extend(("lookup", k) for k in args.blocks)
    if args.oracle_control:
        arms.extend(("oracle", k) for k in args.blocks)
    if args.shadow:
        arms.extend(("shadow_lookup", k) for k in args.blocks)
    rng = random.Random(args.seed)
    model = load_model(args.checkpoint, args.sha256, args.packed_cache, cfg, args.dtype, packing)
    rows = []
    try:
        with nb.NativePool(threads, str(auto["affinity"])) as pool:
            # Warm target and verifier separately before collecting timings.
            warm = prompts[0][2]
            ordinary_greedy(model, pool, word, warm, min(4, args.steps))
            with TemporalSession(model, pool, len(warm) + 4, word) as session:
                session.advance(warm)
                session.suffix_logits([warm[-1]] * 4)
            for pid, family, prompt in prompts:
                reference, _ = ordinary_greedy(model, pool, word, prompt, args.steps)
                oracle = perfect_draft(reference, len(prompt))
                for repeat in range(args.repeats):
                    ordered = list(arms)
                    rng.shuffle(ordered)
                    for mode, block in ordered:
                        if psutil.virtual_memory().available < args.min_free_mib << 20:
                            raise MemoryError("host RAM floor breached")
                        before = telemetry()
                        if mode == "baseline":
                            out, stats = ordinary_greedy(model, pool, word, prompt, args.steps)
                        else:
                            with TemporalSession(model, pool, len(prompt) + args.steps, word) as session:
                                out, stats = greedy_speculate(
                                    session, prompt, args.steps, block_size=block,
                                    draft=oracle if mode == "oracle" else lookup_draft,
                                    shadow=mode == "shadow_lookup",
                                )
                        arm = mode if mode == "baseline" else f"{mode}_k{block}"
                        row = {
                            "arm": arm, "prompt_id": pid, "family": family, "prompt_len": len(prompt),
                            "prompt_hash": ids_hash(prompt), "repeat": repeat,
                            "matches_baseline": out == reference, "output_hash": ids_hash(out),
                            "reference_hash": ids_hash(reference),
                            "first_difference": next(
                                (i for i, (a, b) in enumerate(zip(out, reference, strict=True)) if a != b), None,
                            ),
                            "stats": stats, "host_before": before, "host_after": telemetry(),
                        }
                        rows.append(row)
                        print(
                            f"{pid:12s} {arm:20s} {stats['decode_tps']:7.2f} TPS "
                            f"match={row['matches_baseline']}", flush=True,
                        )
    finally:
        model.close()
    summary = summarize(rows)
    receipt = {
        "schema": "cpu-loop-04.temporal-speculation.v1",
        "created_unix": time.time(), "source_sha256": args.sha256,
        "tokenizer_sha256": args.tokenizer_sha256, "dtype": args.dtype,
        "architecture": "native_cyclic", "logical_schedule": list(word),
        "threads": threads, "packing": packing, "cpu_caps": nb.cpu_caps(),
        "prompt_source": "fixed_engineering_fixtures" if args.prompts is None else "operator_jsonl",
        "oracle_control_is_not_deployable": True,
        "fast_mode_numerical_parity_is_empirical": True,
        "summary": summary, "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, indent=2))
    # A speedup may only be promoted if it passes the same-precision output gate.
    return 0 if all(x["all_greedy_identical"] for x in summary.values()) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sha256", default=MODEL_SHA)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--tokenizer-sha256", default=TOKENIZER_SHA)
    p.add_argument("--packed-cache", type=Path, required=True)
    p.add_argument("--dtype", choices=("q4", "q8", "bf16", "fp32"), default="q4")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--prompts", type=Path)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--min-free-mib", type=int, default=2048)
    p.add_argument("--oracle-control", action="store_true")
    p.add_argument("--shadow", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 4 <= args.steps <= 512 or not 1 <= args.repeats <= 10 or not 1 <= args.limit <= 256:
        p.error("invalid benchmark budget")
    if any(not 2 <= k <= 32 for k in args.blocks) or len(set(args.blocks)) != len(args.blocks):
        p.error("invalid block sizes")
    if not 0 <= args.threads <= 256 or args.min_free_mib < 1:
        p.error("invalid resource limits")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
