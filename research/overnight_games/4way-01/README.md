# 5-Model × 3-Game Multi-Agent Rollouts (`25.6M` Total Tokens, `21.1M` AI Diplomacy) & Annotation Bench

Frozen local **BF16** (zero quantization, sequential `vramorama` leases) + live `$0.00` hosted **Tinker `Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) multi-agent game rollouts across **3 complexity tiers** (**T1** `AI Court` < **T2** `They Sing` < **T3** `AI Diplomacy`), **5 model levels**, and **DataGoblin's `game-agent-annotation.v1` dual-blind annotation bench**.

## Published Hugging Face Datasets
- **Full Raw Rollout Corpus + `they_sing_arena/` + `annotation_bench/` (`25,626,560` total / `5,203,338` gen tokens, `21,086` decisions, `290` episodes)**:
  - https://huggingface.co/datasets/AlephFunk/overnight-games-4way-01 (commit `889410bb7139b7d4860bfa888116d0a6cf5669f8`, `0` corrupt lines, `0` secret hits)
- **Curated SFT & DPO Dataset (`9,011` verified SFT examples + `9,011` matched DPO pairs, `42.73%` yield)**:
  - https://huggingface.co/datasets/AlephFunk/overnight-games-4way-01-curated (commit `01ae3211910273b24d0322ebe31d9824717d9e50`)

## Model Levels
1. **L1 `datagoblin_aleph`**: Aleph-A-1B (`shard_31`, `v2_step_15112_43d51177c189`, `R=2, S=1`, local BF16)
2. **L2 `basil`**: `Rhine-AI/basil-1b` base DuoDiT (`commit_k=1`, local BF16)
3. **L3 `nanbeige`**: `Nanbeige/Nanbeige4.3-3B` base (`num_loops=2`, local BF16 CPU-offload)
4. **L4 `dory`**: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16@ee517dd38` (`n_recurrent_loops=2`, local BF16 CPU-offload)
5. **L5 `inkling_2_mini`**: `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00` Tinker API, `effort=0`)

## Bundle Contents
- [REPORT.md](./REPORT.md) — Full 5-model × 3-game rollup (`21,075,293` total tokens in `ai_diplomacy` alone).
- [ANALYSIS.md](./ANALYSIS.md) — Curated SFT & DPO yield (`9,011` SFT + `9,011` DPO).
- [they_sing_arena/ARENA_REPORT.md](./they_sing_arena/ARENA_REPORT.md) — 4-model head-to-head rotated *They Sing* leaderboard.
- [annotation_bench/CROSS_GAME_PARALLELS_REPORT.md](./annotation_bench/CROSS_GAME_PARALLELS_REPORT.md) — Dual-blind `game-agent-annotation.v1` summary (`82.5%` agreement), complexity-decay matrix, and negotiation persona characteristics.
- `manifest.json`, `audit_summary.json`, `curated_metrics.json`, `server_stats/`, and reproducible `harness/`.

> **Provenance Notice**: `game-agent-annotation.v1` annotations under `annotation_bench/` are **automated/LLM-assisted `PROVISIONAL` discovery annotations** (`reviewer_a` = deterministic engine auditor, `reviewer_b` = blind `Inkling-2-Mini`), NOT human sign-off and NOT `VERIFIED_TRAIN`.
