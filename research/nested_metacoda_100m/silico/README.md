# NMC-100M Silico Launch Kit (60M Shard / ~Step 209 Screening)

Minimal-RU, straight-through Docker + Bash runner for the 7-arm Nested Meta-Coda 100M architecture tournament (`NMC-100M-PREREG-01`) on the verified **60M-token** pre-packed corpus (`Aleph-10M-replacement-v2.zip` + `stage_100m` `groups 1..209`, every group SHA-256 verified bit-exact against `stage_100m/REPLAY.json`).

## Why 60M Tokens + 7× H100 Parallel Is the Sweet Spot

- **Past the 10M–12M transient flip:** BabyGoblin Direct vs A2 flipped sign between step 47 (`12.1M`) and step 383 (`100M`), whereas by ~60M tokens (~step 209 of `stage_100m`), training loss is already down in the ~4.5–4.7 range.
- **Zero model weight downloads & zero runtime tokenization:** Trains 100.8M-param models from scratch from a single compact `uint16 + packbits` binary pack (`AlephFunk/nmc-60m-silico-data-v1`, ~130 MB host RAM per worker, < 1 GB across all 7 workers).
- **7× parallel round-robin on 1× H100 80GB (all 7 arms concurrent, 2 waves for 14 cells):** Automatically scales `workers`, `batch_size`, and `grad_accum` to GPU VRAM while keeping effective batch size fixed at `32,768` tok/step across every GPU tier (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 2s staggered launch, CPU thread capping):

| GPU Tier | VRAM | Auto Workers | Microbatch × Accum | Est. Peak Total VRAM | Est. Wall Time (14 cells × 60M) | Est. GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| **H100 (recommended)** | 80 GB | **7** | 4 × 4 | ~52–58 GB | ~45–65 min | **~0.75–1.08** |
| A100 80G | 80 GB | 7 | 4 × 4 | ~52–58 GB | ~75–100 min | ~1.25–1.67 |
| L40S | 48 GB | 4 | 4 × 4 | ~31–35 GB | ~95–125 min | ~1.58–2.08 |
| A100 40G | 40 GB | 3 | 4 × 4 | ~24–27 GB | ~100–130 min | ~1.67–2.17 |
| L4 / A10G | 24 GB | 2 | 2 × 8 | ~11–13 GB | ~190–230 min | ~3.17–3.83 |

Seed 1 (all 7 arms) finishes in half the time (~22–32 min on H100) and immediately writes an intermediate aggregated `tournament_summary.json` + `TOURNAMENT_REPORT.md` before Seed 2 completes. Override token budget anytime with `--pretrain-tokens 60000000` (default) or `--pretrain-tokens 0` (all `63.5M` packed positions / `59.5M` supervised targets through `stage_group 209`).

## Option A: Build & Run via Docker

Build from the `DataGoblin` repository root (verifies fast CPU invariants at build time):

```bash
docker build -f research/nested_metacoda_100m/silico/Dockerfile -t nmc-60m-tournament:v1 .
```

Run with pre-staged `/inputs/nmc_data` (zero runtime network):

```bash
docker run --rm --gpus all \
  -v /path/to/nmc_data:/inputs/nmc_data:ro \
  -v /path/to/artifacts:/artifacts \
  -e SILICO_EXPERIMENT_ARTIFACTS_DIR=/artifacts \
  nmc-60m-tournament:v1 --mode gpu --pretrain-tokens 60000000 --hard-limit-s 5400 --no-auto-fetch
```

Or auto-fetch the private data pack via `HF_TOKEN` at container start:

```bash
docker run --rm --gpus all \
  -v /path/to/artifacts:/artifacts \
  -e SILICO_EXPERIMENT_ARTIFACTS_DIR=/artifacts \
  -e HF_TOKEN="$HF_TOKEN" \
  nmc-60m-tournament:v1 --mode gpu --pretrain-tokens 60000000 --hard-limit-s 5400
```

## Option B: Direct Execution in Silico's CUDA PyTorch Container (Two-Stage 10M → 60M)

**Stage 1 (10M fast screen, ~8–12 min / ~0.15–0.20 H100-h — saves exact pre-SFT resumable checkpoints):**
```bash
bash research/nested_metacoda_100m/silico/run_silico.sh --mode gpu --stage 10m --hard-limit-s 1800
```

**Stage 2 (Seamless 10M → 60M continuation — zero 10M recompute, continuous 60M cosine LR, all 7 arms or `--arms` shortlist):**
```bash
bash research/nested_metacoda_100m/silico/run_silico.sh \
  --mode gpu --stage continue60m \
  --resume-pretrain-dir /path/to/stage1_artifacts/pretrain_checkpoints \
  --hard-limit-s 5400
```

*(Pass `--arms direct,flat_matched,nested_ce,nested_bpd_metacoda` to Stage 2 to continue only shortlisted arms in ~18–28 min / ~0.35 H100-h, or `--stage full60m` for single-pass 0 → 60M.)*

## CPU Verification (0 GPU-h)

```bash
python3 research/nested_metacoda_100m/silico/validate_silico_inputs.py \
  --tarball /path/to/nmc_60m_silico_data_v1.tar.gz \
  --unpack-dir /tmp/nmc_data_check

bash research/nested_metacoda_100m/silico/run_silico.sh --mode smoke
```

## Straight-Through Prompt

Copy-paste [`SILICO_PROMPT.md`](SILICO_PROMPT.md) directly into Goodfire Silico.
