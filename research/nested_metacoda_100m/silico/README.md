# NMC-100M Silico Launch Kit (10M Shard Screening)

Minimal-RU, straight-through Docker + Bash runner for the 7-arm Nested Meta-Coda 100M architecture tournament (`NMC-100M-PREREG-01`) on the verified `10,000,000`-position shard (`Aleph-10M-replacement-v2.zip`).

## Why RU Burn Is Tiny

- **Zero model weight downloads:** Trains 100.8M-param models from scratch using a single `36.7 MB` SHA-256 locked data pack (`AlephFunk/nmc-10m-silico-data-v1`).
- **7× parallel round-robin on 1× H100 80GB (all 7 arms concurrent, 2 waves for 14 cells):** Automatically scales `workers`, `batch_size`, and `grad_accum` to GPU VRAM while keeping effective batch size fixed at `32,768` tok/step across every GPU tier (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 2s staggered launch, CPU thread capping):

| GPU Tier | VRAM | Auto Workers | Microbatch × Accum | Est. Peak Total VRAM | Est. Wall Time (14 cells) | Est. GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| **H100 (recommended)** | 80 GB | **7** | 4 × 4 | ~52–58 GB | ~8–12 min | **~0.14–0.20** |
| A100 80G | 80 GB | 7 | 4 × 4 | ~52–58 GB | ~14–19 min | ~0.23–0.32 |
| L40S | 48 GB | 4 | 4 × 4 | ~31–35 GB | ~18–25 min | ~0.30–0.42 |
| A100 40G | 40 GB | 3 | 4 × 4 | ~24–27 GB | ~18–24 min | ~0.30–0.40 |
| L4 / A10G | 24 GB | 2 | 2 × 8 | ~11–13 GB | ~35–42 min | ~0.58–0.70 |

Override concurrency anytime via `--workers 4` (e.g., if running with extra VRAM margin). Hard wall-clock cap defaults to `--hard-limit-s 2700` (pass `--hard-limit-s 1800` on H100).

## Option A: Build & Run via Docker

Build from the `DataGoblin` repository root (verifies fast CPU invariants at build time):

```bash
docker build -f research/nested_metacoda_100m/silico/Dockerfile -t nmc-10m-tournament:v1 .
```

Run with pre-staged `/inputs/nmc_data` (zero runtime network):

```bash
docker run --rm --gpus all \
  -v /path/to/nmc_data:/inputs/nmc_data:ro \
  -v /path/to/artifacts:/artifacts \
  -e SILICO_EXPERIMENT_ARTIFACTS_DIR=/artifacts \
  nmc-10m-tournament:v1 --mode gpu --hard-limit-s 2700 --no-auto-fetch
```

Or auto-fetch the private `36.7 MB` data pack via `HF_TOKEN` at container start:

```bash
docker run --rm --gpus all \
  -v /path/to/artifacts:/artifacts \
  -e SILICO_EXPERIMENT_ARTIFACTS_DIR=/artifacts \
  -e HF_TOKEN="$HF_TOKEN" \
  nmc-10m-tournament:v1 --mode gpu --hard-limit-s 2700
```

## Option B: Direct Execution in Silico's CUDA PyTorch Container (Zero Docker Build)

```bash
bash research/nested_metacoda_100m/silico/run_silico.sh --mode gpu --hard-limit-s 2700
```

## CPU Verification (0 GPU-h)

```bash
python3 research/nested_metacoda_100m/silico/validate_silico_inputs.py \
  --tarball /path/to/nmc_10m_silico_data_v1.tar.gz \
  --unpack-dir /tmp/nmc_data_check

bash research/nested_metacoda_100m/silico/run_silico.sh --mode smoke
```

## Straight-Through Prompt

Copy-paste [`SILICO_PROMPT.md`](SILICO_PROMPT.md) directly into Goodfire Silico.
