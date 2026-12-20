# Pretraining Papers & Empirical Receipts (`papers/pretraining/`)

Original technical reports, verified data ledgers, and deterministic figure-generation code documenting **Aleph-A-1B** pretraining (`0 → 11.309B` tokens complete, `dev_panel_gold` NLL **`2.0031`**), single-chip `TPU v5e-1` Muon kernel optimization, and cross-architecture Heterogeneous DiLoCo (`NVIDIA A100 CUDA` + `Google TPU v5e-1 XLA`).

## Contents

| Artifact | Description |
| :--- | :--- |
| [ALEPH_1B_PRETRAINING.md](ALEPH_1B_PRETRAINING.md) | Complete technical report (v1.0, `11.309B` tokens / `shard_104` complete, NLL `2.003061`): architecture, corpus curation, 4-accelerator trajectory, `DG-TPU-MUON-03..05`, multi-round `DG-HET-DILOCO-01`, and WSD cosine cooldown |
| [Bet, Aleph and READOUT-05](bet_lsa/README.md) | Loop Schedule Algebra cross-reference and offline draft replay with the Aleph tokenizer. Includes a six-row counterexample and a fallback width sweep. |
| [SHARD_GAIN_INDEX.md](SHARD_GAIN_INDEX.md) | Aleph-A-1B shard NLL-gain & source attribution index (`shard_20..82` + completed `shard_83..104` prospective validation addendum) with `data/shard_gain_index.json` |
| [data/anneal_trajectory_s82_s104.json](data/anneal_trajectory_s82_s104.json) | Machine-readable `dev_panel_gold` NLL, LR, merge geometry, and manifest ledger from `shard_82` (`9.095B`) through permanent `10.001B` (`shard_91`) and terminal `11.309B` (`shard_104`) |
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
