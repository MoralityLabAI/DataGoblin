"""Single-model batched BF16 inference worker for the cross-model They Sing arena.

Loads ONE pinned model in exact native torch.bfloat16 (ZERO quantization, ZERO hosted APIs),
processes every pending prompt in `--requests-json` in micro-batches of `--batch-size`,
writes responses to `--responses-json`, unloads cleanly, and exits so VRAMorama releases
the GPU lease before the next model in the round runs.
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

from batched_backends import BatchRequestItem, create_batched_backend, mb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["datagoblin_aleph", "basil", "dory", "nanbeige"])
    ap.add_argument("--requests-json", required=True)
    ap.add_argument("--responses-json", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--verify-weights", action="store_true")
    args = ap.parse_args()

    req_path = Path(args.requests_json)
    resp_path = Path(args.responses_json)
    requests = json.loads(req_path.read_text(encoding="utf-8"))
    if not requests:
        resp_path.write_text("[]", encoding="utf-8")
        print(f"[arena:{args.model}] 0 requests; skipping model load.", flush=True)
        return

    t_load = time.perf_counter()
    backend = create_batched_backend(args.model, verify_weights=args.verify_weights, basil_commit_k=1)
    load_s = round(time.perf_counter() - t_load, 2)
    print(f"[arena:{args.model}] LOADED in {load_s}s for {len(requests)} requests (bs={args.batch_size})", flush=True)

    guard = mb.ThermalAndResourceGuard(
        pause_temp_c=87.5, resume_temp_c=83.0, hard_stop_temp_c=91.0, max_cooldown_s=120.0, min_avail_ram_gib=0.9
    )

    out = []
    tot_p = 0
    tot_g = 0
    bs = max(1, int(args.batch_size))

    for i in range(0, len(requests), bs):
        chunk = requests[i : i + bs]
        guard.check(context=f"arena:{args.model}:chunk_{i}")
        items = [
            BatchRequestItem(
                messages=r["messages"],
                max_new_tokens=int(r.get("max_tokens", args.max_tokens)),
                temperature=float(r.get("temperature", args.temperature)),
                top_p=float(r.get("top_p", args.top_p)),
                seed=int(r.get("seed", 42 + i)),
            )
            for r in chunk
        ]
        results = backend.generate_batch(items)
        for r, res in zip(chunk, results, strict=True):
            tot_p += res.prompt_tokens
            tot_g += res.generated_tokens
            out.append(
                {
                    "id": r["id"],
                    "model_id": args.model,
                    "text": res.text,
                    "prompt_tokens": res.prompt_tokens,
                    "generated_tokens": res.generated_tokens,
                    "total_tokens": res.prompt_tokens + res.generated_tokens,
                    "stop_reason": res.stop_reason,
                    "batch_size": res.batch_size,
                    "batch_wall_s": res.batch_wall_s,
                    "effective_batch_tps": res.effective_batch_tps,
                    "peak_vram_res_mib": res.peak_vram_reserved_mib,
                    "gpu_temp_c": res.gpu_temp_c,
                }
            )
        print(
            f"[arena:{args.model}] done {min(i + bs, len(requests))}/{len(requests)} "
            f"gen_tok={tot_g} tot_tok={tot_p + tot_g} "
            f"vram={results[0].peak_vram_reserved_mib}MiB temp={results[0].gpu_temp_c}C",
            flush=True,
        )

    resp_path.parent.mkdir(parents=True, exist_ok=True)
    resp_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    backend.unload()
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[arena:{args.model}] COMPLETE reqs={len(out)} prompt_tok={tot_p} gen_tok={tot_g}", flush=True)


if __name__ == "__main__":
    main()
