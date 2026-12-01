"""SE14-NATIVE Stage 1B: Zero-mmap pass-specific width-2048 hidden-state extractor for frozen aleph_1b_100m.

Runs in an isolated process so backbone tensors are completely released by the OS before
downstream adapter training begins, keeping peak RSS strictly below 1.5 GiB.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.research.se13_adapters import memory_usage_mib, sha256_file  # noqa: E402
from datagoblin.research.se14_memory import extract_aleph_pass_panel  # noqa: E402


def build_prompt_panel(token_checks_path: Path | None) -> list[dict]:
    """Build a 16-prompt panel (4 pinned native checks + 12 deterministic multi-length probes)."""
    panel: list[dict] = []
    if token_checks_path is not None and token_checks_path.exists():
        checks = json.loads(token_checks_path.read_text(encoding="utf-8"))
        for idx, row in enumerate(checks):
            panel.append(
                {
                    "group": f"native_check_{idx}",
                    "token_ids": [int(t) for t in row["tokenizers_ids"]],
                    "expected_native_r2_top1": int(row["native_top1_id"]),
                }
            )
    # Add 12 deterministic SmolLM2-vocabulary prompts (lengths 5..12, strictly <= 2048 native context)
    rng = np.random.default_rng(142026)
    base_prefixes = [
        [504, 3575, 282, 4649, 314, 253],
        [1604, 3987, 46477, 24, 94, 727],
        [29968, 1380, 2859, 359, 7018, 411],
        [33, 1232, 216, 33, 446, 216],
    ]
    for idx in range(12):
        pref = base_prefixes[idx % len(base_prefixes)]
        extra_len = 2 + (idx % 5)
        extra = [int(x) for x in rng.integers(100, 40000, size=extra_len)]
        panel.append(
            {
                "group": f"panel_probe_{idx:02d}",
                "token_ids": pref + extra,
                "expected_native_r2_top1": None,
            }
        )
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--token-checks", type=Path, default=None)
    parser.add_argument("--cache-npz", type=Path, required=True)
    parser.add_argument("--meta-json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--jvp-directions", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(args.threads)
    ckpt_sha = sha256_file(args.checkpoint)
    ckpt_bytes = args.checkpoint.stat().st_size
    panel = build_prompt_panel(args.token_checks)

    data = extract_aleph_pass_panel(
        args.checkpoint,
        panel,
        max_passes=args.max_passes,
        jvp_directions=args.jvp_directions,
        eps=1e-3,
        seed=101,
    )
    gc.collect()
    wall_s = round(time.perf_counter() - t0, 3)
    mem = memory_usage_mib()

    args.cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cache_npz,
        hidden_by_pass=data["hidden_by_pass"],
        pass_top1=data["pass_top1"],
        pass_margins=data["pass_margins"],
        pass_top1_probs=data["pass_top1_probs"],
        pass_jvp_mean=data["pass_jvp_mean"],
        pass_jvp_max=data["pass_jvp_max"],
        pass_forward_s=data["pass_forward_s"],
        jvp_overhead_s=data["jvp_overhead_s"],
    )

    native_checks = [m for m in data["prompt_meta"] if m["expected_native_r2_top1"] is not None]
    r2_matches = sum(int(m["pass_top1_ids"][1] == m["expected_native_r2_top1"]) for m in native_checks)
    meta = {
        "schema": "se14.aleph_extraction.v1",
        "checkpoint_id": "aleph_1b_100m",
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_bytes": ckpt_bytes,
        "hidden_width": int(data["hidden_by_pass"].shape[-1]),
        "max_passes": args.max_passes,
        "jvp_directions": args.jvp_directions,
        "native_context_limit": 2048,
        "max_prompt_context_tokens": max(m["context_tokens"] for m in data["prompt_meta"]),
        "n_prompts": len(panel),
        "native_r2_top1_parity": f"{r2_matches}/{len(native_checks)}",
        "native_r2_parity_passed": len(native_checks) > 0 and r2_matches == len(native_checks),
        "all_hidden_finite": bool(np.isfinite(data["hidden_by_pass"]).all()),
        "extraction_wall_seconds": wall_s,
        "mean_forward_seconds_by_pass": [
            round(float(x), 4) for x in data["pass_forward_s"].mean(axis=0).tolist()
        ],
        "mean_jvp_overhead_seconds": round(float(data["jvp_overhead_s"].mean()), 4),
        "memory_mib": mem,
        "within_1_5_gib_ram_cap": mem["peak_rss_mib"] < 1536.0,
        "prompt_meta": data["prompt_meta"],
    }
    args.meta_json.parent.mkdir(parents=True, exist_ok=True)
    args.meta_json.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[EXTRACT DONE] prompts={len(panel)} r2_parity={meta['native_r2_top1_parity']} "
        f"wall={wall_s}s peak_rss={mem['peak_rss_mib']} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
