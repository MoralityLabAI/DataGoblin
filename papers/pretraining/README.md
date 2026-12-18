# Pretraining Papers & Empirical Receipts (`papers/pretraining/`)

Original technical reports, verified data ledgers, and deterministic figure-generation code documenting **Aleph-A-1B** pretraining (`0 → 10B` tokens), single-chip `TPU v5e-1` Muon kernel optimization, and cross-architecture Heterogeneous DiLoCo (`NVIDIA A100 CUDA` + `Google TPU v5e-1 XLA`).

## Contents

| Artifact | Description |
| :--- | :--- |
| [ALEPH_1B_PRETRAINING.md](ALEPH_1B_PRETRAINING.md) | Living technical report (v0.1, `6.176B / 10.001B` tokens banked): architecture, corpus curation, 4-accelerator trajectory, `DG-TPU-MUON-03..05` systems engineering, and dual-replicate `DG-HET-DILOCO-01` results |
| [SHARD_GAIN_INDEX.md](SHARD_GAIN_INDEX.md) | Aleph-A-1B shard NLL-gain & source attribution index (`shard_20..82`) with `data/shard_gain_index.json` |
| [CURATION_BENCHMARK_V2.md](CURATION_BENCHMARK_V2.md) | BólèBench × IdeaTaste multi-track, two-level data curation benchmark (`data/curation_benchmark_v2.json` & SHA-256-sealed `data/prospective_forecasts_s83_s101.json`) |
| [data/shard_trajectory_s18_s53.json](data/shard_trajectory_s18_s53.json) | Machine-readable `dev_panel_gold` (`65,536` pos/lane) NLL & timing ledger across `shard_18` and `shard_20..53` |
| [data/tpu_muon_progression.json](data/tpu_muon_progression.json) | Verified single-chip `16 GiB` TPU v5e-1 throughput, `CU/shard`, HBM ceiling, and 128-tensor FP32 parity progression (`DG-TPU-MUON-03..05` + live production shards) |
| [data/het_diloco_replicates.json](data/het_diloco_replicates.json) | Complete Round-1 (`s48 → {49, 50}`) and Round-2 (`s51 → {52, 53}`) Het DiLoCo baselines, `alpha` sweeps, weight-matched Serial-SWA controls, and 128-tensor FP32 geometry |
| [generate_figures.py](generate_figures.py) | Offline deterministic script regenerating all 300-DPI figures in [`figures/`](figures/) directly from `data/*.json` |
| [figures/fig1_pretraining_nll_trajectory.png](figures/fig1_pretraining_nll_trajectory.png) | Overall and 4-lane `dev_panel_gold` NLL (`2.66B → 6.18B`), `shard_32` corpus shift, and 3-pt SWA floor |
| [figures/fig2_tpu_muon_throughput_hbm.png](figures/fig2_tpu_muon_throughput_hbm.png) | Single-chip TPU v5e-1 throughput (`pos/s`), `CU/shard`, and `85%` HBM ceiling across all qualified and negative arms |
| [figures/fig3_het_diloco_replicates.png](figures/fig3_het_diloco_replicates.png) | Dual-replicate Het DiLoCo `alpha` sweep and exact weight-matched Serial-SWA comparison |

## Regenerating Figures

```bash
python papers/pretraining/generate_figures.py
```

## Custody & Update Policy

- All numbers are sourced strictly from immutable SHA-256 / Git-pinned receipts; private checkpoints, raw corpora, credentials, and local host paths are excluded.
- This directory tracks living revisions (`v0.1` at `6.18B` → `v1.0` at `10.001B` post-cooldown). Negative and rejected optimization arms are retained permanently alongside winning configurations.
