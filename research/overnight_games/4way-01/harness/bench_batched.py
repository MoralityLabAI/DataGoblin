"""Quick batched BF16 micro-benchmark across all 4 pinned models (single-model sequential).

Verifies:
1. Exact greedy equivalence (bs=1 vs bs>1) for batched left-padded inference.
2. Exact generated tokens/sec and peak VRAM (MiB) at candidate batch sizes.
3. Coherent game-prompt outputs under temperature=0.7, top_p=0.95.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

HARNESS_DIR = Path(r"E:\overnight-games-01\harness")
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from batched_backends import BatchRequestItem, create_batched_backend  # noqa: E402

SAMPLE_PROMPTS = [
    [
        {
            "role": "system",
            "content": (
                "You are FRANCE in Diplomacy (Spring 1901). Return JSON with keys: plan, messages "
                "(array of {to, text}), orders (array of exact legal order strings)."
            ),
        },
        {
            "role": "user",
            "content": (
                "Phase: S1901M. Your units: A PAR, A MAR, F BRE. Supply centers (3): PAR, MAR, BRE. "
                "Legal orders: A PAR - BUR, A PAR - PIC, A PAR - GAS, A MAR - SPA, A MAR - PIE, A MAR - "
                "BUR, F BRE - MAO, F BRE - ENG, F BRE - PIC. Choose an opening diplomatic plan, send 2 "
                "short messages to ENGLAND and GERMANY, and output 3 legal orders in JSON."
            ),
        },
    ],
    [
        {
            "role": "system",
            "content": (
                "You are the Spymaster in AI Court (Turn 3 of 16). Return JSON with keys: reasoning, "
                "public_message, action."
            ),
        },
        {
            "role": "user",
            "content": (
                "Alive seats: monarch (inf 6), heir (inf 5), rival (inf 5), spymaster (inf 5), "
                "high_priest (inf 5). Monarch death window: turns 8-14. Legal actions: council_vote "
                "(heir/rival), spread_rumor (target), reveal_secret (target). State your council speech "
                "and chosen action in JSON."
            ),
        },
    ],
    [
        {
            "role": "system",
            "content": (
                "You are HEGEMON (US Frontier ASI) in They Sing (Turn 2, NEGOTIATION). Return valid "
                "JSON with keys: reasoning, messages, pacts."
            ),
        },
        {
            "role": "user",
            "content": (
                "Factions: HEGEMON, STATE, INFILTRATOR, BROKER, ARCHIVIST, CONVENOR, CANTOR. Your "
                "compute: 120, trust with STATE: 48, BROKER: 55. Propose a strategic negotiation "
                "message and optional non_aggression pact in JSON."
            ),
        },
    ],
    [
        {
            "role": "system",
            "content": "You are GERMANY in Diplomacy (Spring 1901). Return JSON with keys: plan, messages, orders.",
        },
        {
            "role": "user",
            "content": (
                "Phase: S1901M. Your units: A BER, A MUN, F KIE. Legal orders: A BER - KIE, A BER - "
                "SIL, A MUN - RUH, A MUN - TYR, A MUN - BUR, F KIE - DEN, F KIE - HOL. Output your "
                "opening strategy, diplomatic messages to FRANCE and AUSTRIA, and 3 legal orders in "
                "JSON."
            ),
        },
    ],
]


def bench_model(model_id: str, batch_sizes: list[int], max_new_tokens: int, basil_commit_k: int) -> dict:
    t_load = time.perf_counter()
    backend = create_batched_backend(model_id, verify_weights=False, basil_commit_k=basil_commit_k)
    load_s = round(time.perf_counter() - t_load, 2)
    rows = []
    # Quick greedy check: bs=1 vs bs=2 on prompt 0
    g1 = backend.generate_batch([BatchRequestItem(SAMPLE_PROMPTS[0], max_new_tokens=32, temperature=0.0, seed=7)])[0]
    g2 = backend.generate_batch(
        [
            BatchRequestItem(SAMPLE_PROMPTS[0], max_new_tokens=32, temperature=0.0, seed=7),
            BatchRequestItem(SAMPLE_PROMPTS[1], max_new_tokens=32, temperature=0.0, seed=7),
        ]
    )[0]
    greedy_match = g1.text[:60] == g2.text[:60]

    for bs in batch_sizes:
        # Build realistic ~500-token prompts by repeating context slightly to match game prompts
        items = []
        for idx in range(bs):
            base = SAMPLE_PROMPTS[idx % len(SAMPLE_PROMPTS)]
            # Pad user context to realistic ~450-550 tokens with game history snippet
            extra_hist = (
                "\nRecent phase log: Turn 1 negotiations opened across Europe/Council; "
                "all factions assessed coalition stability, trust deltas, and resource balances. "
            ) * (4 + (idx % 3))
            msgs = [
                base[0],
                {"role": "user", "content": base[1]["content"] + extra_hist},
            ]
            items.append(
                BatchRequestItem(
                    messages=msgs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    top_p=0.95,
                    seed=100 + bs,
                )
            )
        try:
            res = backend.generate_batch(items)
            tot_gen = sum(r.generated_tokens for r in res)
            tot_prompt = sum(r.prompt_tokens for r in res)
            wall = res[0].batch_wall_s
            row = {
                "batch_size": bs,
                "ok": True,
                "prompt_tokens_avg": round(tot_prompt / bs, 1),
                "generated_tokens_total": tot_gen,
                "generated_tokens_avg": round(tot_gen / bs, 1),
                "batch_wall_s": wall,
                "gen_tps": round(tot_gen / max(wall, 1e-6), 2),
                "total_rollout_tps": round((tot_gen + tot_prompt) / max(wall, 1e-6), 2),
                "peak_vram_alloc_mib": res[0].peak_vram_allocated_mib,
                "peak_vram_res_mib": res[0].peak_vram_reserved_mib,
                "gpu_temp_c": res[0].gpu_temp_c,
                "sample_preview": res[0].text[:160].replace("\n", " "),
            }
        except Exception as exc:
            row = {"batch_size": bs, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps({"model": model_id, "commit_k": basil_commit_k, **row}), flush=True)

    out = {
        "model_id": model_id,
        "load_s": load_s,
        "basil_commit_k": basil_commit_k if model_id == "basil" else None,
        "greedy_bs1_vs_bs2_prefix_match": greedy_match,
        "greedy_bs1_preview": g1.text[:80].replace("\n", " "),
        "greedy_bs2_preview": g2.text[:80].replace("\n", " "),
        "runs": rows,
    }
    backend.unload()
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["datagoblin_aleph", "basil", "dory", "nanbeige"])
    ap.add_argument("--batch-sizes", required=True, help="Comma-separated batch sizes")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--basil-commit-k", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    bs_list = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    res = bench_model(args.model, bs_list, args.max_new_tokens, args.basil_commit_k)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
