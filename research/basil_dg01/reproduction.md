# Reproducing BASIL-DG-01

All scientific inputs in the published bundle are synthetic development
problems. No confirmation population is included. Use a fresh output directory
for each command so earlier receipts remain immutable.

## Runtime and pinned external inputs

The measured teacher run uses Python 3.12.16, PyTorch 2.15.0+cpu,
safetensors 0.8.0 and tokenizers 0.23.3. Selection uses tokenizers 0.22.2,
which is the existing Aleph tokenizer contract. Keep those tokenizer runtimes
in separate Python environments. The student uses the teacher's CPU PyTorch
environment and its own explicit byte vocabulary.

Set these paths to operator-supplied local copies:

```bash
export DATAGOBLIN_BASIL_CHECKPOINT=/path/to/basil-checkpoint
export DATAGOBLIN_BASIL_UPSTREAM=/path/to/basil-upstream
export DATAGOBLIN_BASIL_BC01_DIR=/path/to/LoopedTransformers/experiments/basil_coda_bc01
export DATAGOBLIN_TOKENIZER_DIR=/path/to/dg-tokenizer
export BDG01_RUN=/path/to/new-basil-dg01-run
export PYTHONPATH="$PWD/src"
```

`DATAGOBLIN_TOKENIZER_DIR/tokenizer.json` is the SmolLM2 tokenizer, whose
SHA-256 is `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.
It comes from `HuggingFaceTB/SmolLM2-135M`, revision
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`.

Basil uses `Rhine-AI/basil-1b`, revision
`4a6f256d268118832c62fa6e27aa2df9c3d3bd75`. Its checkpoint directory contains
`config.json`, `model.safetensors` and `tokenizer/tokenizer.json`. The upstream
implementation is `Rhine-AI-Lab/basil` at
`e3a743a21e294576e3daacb8799cbf51a4f2185c`. The BC01 adapter is in
`MoralityLabAI/LoopedTransformers` at
`f3fad716f50d5df43008fc4c159cc02bb05f9c4c`.

The collector checks every required source hash and the checkpoint hash.
The gym performs no automatic checkpoint download. The source audit records
the missing upstream license declarations; weights and upstream sources are
excluded from the research bundle.

## Generate the frozen suite

```bash
python -m datagoblin.training_gym.basil_dg01.tasks \
  --out "$BDG01_RUN/suite" \
  --seed 6121001 --train 1536 --dev 256 --transfer 256 \
  --teacher-train-per-family 24 --teacher-dev-per-family 8
```

The teacher request file has 192 roots. There are 24 training and eight
development roots per family. Labels reside in a separate oracle file.

## Collect the actual teacher

Run this in the CPU teacher environment. Linux or WSL supplies `timeout`
and `prlimit`; the collector rejects an uncapped process.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
timeout --kill-after=10s 1200s \
prlimit --as=8589934592 --cpu=3600 -- \
python -m datagoblin.training_gym.basil_dg01.teacher \
  --input "$BDG01_RUN/suite/teacher_requests.jsonl" \
  --out "$BDG01_RUN/teacher" \
  --checkpoint "$DATAGOBLIN_BASIL_CHECKPOINT" \
  --upstream "$DATAGOBLIN_BASIL_UPSTREAM" \
  --bc01-dir "$DATAGOBLIN_BASIL_BC01_DIR" \
  --threads 4 --max-rows 192 --loops 1 4 --steps 4 --seed 20261210
```

Keep partially completed output if the wrapper stops the run. A partial run
cannot pass the complete-slice scoring contract. The native parity receipt
describes CPU forward behavior; GPU agreement remains unmeasured.

## Reverify and select

Switch to the selection environment with tokenizers 0.22.2. This command
needs the external tokenizer files and saved teacher receipts; it loads no
model weights.

```bash
python -m datagoblin.training_gym.basil_dg01.pipeline \
  --suite "$BDG01_RUN/suite" \
  --teacher "$BDG01_RUN/teacher" \
  --tokenizer "$DATAGOBLIN_TOKENIZER_DIR/tokenizer.json" \
  --basil-tokenizer "$DATAGOBLIN_BASIL_CHECKPOINT/tokenizer/tokenizer.json" \
  --out "$BDG01_RUN/selection" --budget-tokens 2048 --seed 71
```

Each policy writes `selected.jsonl`, a full rejection audit, a token manifest
and a selection receipt. Complete examples fill common family and length
quotas. The receipt records any unused budget. No candidate is truncated to
make it fit. The first denoising prediction and the one-loop result supply
measured repair diagnostics; neither enters the final-answer loss as gold.

To replay the selection, repeat the command with `--out` pointing to a fresh
directory and compare the output SHA-256 values. Source hashes and tokenizer
version must match the archived manifest. This replays the analysis of saved
teacher outputs, independently of the cost of teacher inference.

## Train the CPU surrogate

Use the CPU PyTorch environment. Each arm and seed receives exactly 204,800
nonpadding byte positions across 100 optimizer updates. Supervised answer
positions and repeated examples are counted separately.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -m datagoblin.training_gym.basil_dg01.student \
  --arms \
    "random=$BDG01_RUN/selection/random/selected.jsonl" \
    "confidence=$BDG01_RUN/selection/confidence/selected.jsonl" \
    "loop_gain=$BDG01_RUN/selection/loop_gain/selected.jsonl" \
    "shortest=$BDG01_RUN/selection/shortest/selected.jsonl" \
    "diversity=$BDG01_RUN/selection/diversity/selected.jsonl" \
  --dev "$BDG01_RUN/selection/student_dev.jsonl" \
  --out "$BDG01_RUN/student" \
  --steps 100 --tokens-per-step 2048 --seeds 17 29 43 --threads 2
```

The student is initialized from scratch. Per-root greedy predictions and
teacher-forced target NLL are distinct readouts. Global and per-family
majority-answer controls use training labels alone. The output records every
fit, including poor results, along with initial/final weight hashes. This
experiment measures neither a pretrained DG checkpoint nor scale transfer.

## Verification and bundle

```bash
python -m pytest
ruff check .
python -m datagoblin.training_gym.basil_dg01.bundle \
  --run-root "$BDG01_RUN" --out basil_dg01_cpu_receipts.tar.gz
python -m datagoblin.training_gym.basil_dg01.bundle \
  --verify basil_dg01_cpu_receipts.tar.gz
```

The bundle contains the generated development roots, teacher records,
selection decisions, student outcomes and source snapshots. Its index binds
each file to SHA-256 and byte length. The handoff records local tests,
hosted checks and the exact remote commit separately.
