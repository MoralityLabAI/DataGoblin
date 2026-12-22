# Overnight 4-Model × 3-Game Multi-Agent Rollouts (`overnight-games-4way-01`)

Frozen native **BF16** (zero quantization, local-only sequential GPU execution under `vramorama` `3,000 MiB` leases) multi-agent game rollout campaign across four pinned recurrent/looped language models and three real game engines (**AI Diplomacy**, **AI Court**, **They Sing**).

## Published Hugging Face Datasets
- **Full Raw Rollout Corpus (`1,318,563` generated / `5,434,469` total tokens, `6,031` decisions, `79` completed episodes)**:
  - https://huggingface.co/datasets/AlephFunk/overnight-games-4way-01 (commit `b484c71108302f490150022fbd14b2267e69a317`, `49` files, `0` corrupt lines)
- **Curated SFT & DPO Preference Dataset (`578` verified SFT examples + `578` matched DPO pairs, `9.58%` yield)**:
  - https://huggingface.co/datasets/AlephFunk/overnight-games-4way-01-curated (commit `35623449a65d44e4141c0b96e6a36d9e7ee7aec5`)

## Pinned Models & Game Engines
- **DataGoblin / Aleph-A-1B**: `shard_31`, `v2_step_15112_43d51177c189` (`R=2, S=1`, `manifest.json` SHA-256 `f6c2d921617d1816f6d2f8ff459e47fa3dfc4c710f64ffecc6ba027981713b50`)
- **Basil-1B**: `Rhine-AI/basil-1b` base DuoDiT (pure-PyTorch BF16 exact `commit_k=1` stepwise block-diffusion)
- **Dory1.0-4B-BF16**: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16@ee517dd388a9b348890ae1e00dacc5eb4d0c750d` (`n_recurrent_loops=2`, `accelerate_cpu_offload`)
- **Nanbeige4.3-3B**: `Nanbeige/Nanbeige4.3-3B@2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (`num_loops=2`, `accelerate_cpu_offload`)
- **AI Diplomacy**: `MoralityLabAI/AI_Diplomacy`
- **AI Court**: `MoralityLabAI/AICourt`
- **They Sing**: `MoralityLabAI/TheySing`

## Key Notes
- **Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB`), sequential single-model `vramorama` leases.
- **CPU-Offload Batching Finding**: `dory` achieved `2.65 gen tok/s` at `bs=10` (self-play) vs `0.27 gen tok/s` at `bs=1` (sequential `vs_baseline`). Partial multi-turn trajectories in `dory` (`ai_court`: 48 decisions, `they_sing`: 51 decisions) and `nanbeige` (`ai_diplomacy`: 7 decisions, `ai_court`: 6 decisions) are preserved honestly in `decisions.jsonl` and counted separately from closed episodes.
- **No private weights, prompts, tokens, or raw large rollout dumps are committed to Git.** All full traces live on Hugging Face above.

## Bundle Contents
- [REPORT.md](./REPORT.md) — Executive totals, per-model/per-game summaries, and model × game matrix.
- [ANALYSIS.md](./ANALYSIS.md) — Curated SFT & DPO yield and engine-grounded quality scores.
- [manifest.json](./manifest.json) — Model SHA-256 receipts, game repo commits, and unified dataset checksums.
- [audit_summary.json](./audit_summary.json) — Per-file SHA-256 checksums and exact token counts.
- [curated_metrics.json](./curated_metrics.json) — SFT/DPO filtering summary and checksums.
- `server_stats/` — Verification metadata and server telemetry receipts.
- `harness/` — Reproducible batched BF16 inference server, 3-game drivers, auditor, HF packager, and SFT/DPO curator.
