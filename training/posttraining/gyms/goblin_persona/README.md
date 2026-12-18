# DG-GP-01: Goblin Persona Training & SFT Gym

Dual-register persona training (`Steward` plain vs. `DataGoblin` wry vault craft), 7-lane SFT + Constitutional DPO corpus generation, GoblinBench v1 + v2 + Epistemic Tax certification, bounded 4-curriculum surrogate ablation, runnable two-stage LoRA trainer, and loopback AMD XDNA2 NPU evaluation for DataGoblin models (`Aleph-A-1B`, `Dory-1.0-4B`, `Qwen3-1.7B`, `Qwen3-0.8B`).

See [GOBLIN_PERSONA_TRAINING.md](../../../../papers/posttraining/GOBLIN_PERSONA_TRAINING.md) for the full source synthesis from `MoralityLabAI/Pixieology` and the 2025–2026 character/persona training literature, [docs/goblin_world_constitution.md](../../../../docs/goblin_world_constitution.md) for the behavioral constitution, [PROTOCOL.md](PROTOCOL.md) for acceptance criteria, and [RESULTS.md](RESULTS.md) for measured receipts.

## Quickstart Commands

Build the deterministic disjoint-root SFT, DPO, Persona-Vector, and GoblinBench holdout corpus:

```bash
PYTHONPATH=src python -m datagoblin goblin-persona build-sft --seed 17 --out runs/dg-gp-01-corpus
```

Run the full offline certification gym (corpus build + 6 behavioral controls + 4-curriculum surrogate) and replay-verify its receipt:

```bash
PYTHONPATH=src python -m datagoblin goblin-persona run --seed 17 --out runs/dg-gp-01
PYTHONPATH=src python -m datagoblin goblin-persona replay --receipt runs/dg-gp-01/receipt.json
```

Emit an offline two-stage LoRA SFT training plan (and `vramorama run` command template) without loading weights:

```bash
PYTHONPATH=src python -m datagoblin goblin-persona train \
  --model-path <local_hf_checkpoint_dir> \
  --corpus-dir training/posttraining/gyms/goblin_persona/datasets \
  --out-dir runs/goblin-sft-aleph-1b \
  --preset aleph-a-1b \
  --schedule two_stage
```

Execute real LoRA SFT via `vramorama` (adds `--execute` and trains Pass 1 `action` JSON verdicts followed by Pass 2 `prose` persona + grounding + reflection + override):

```bash
vramorama run --vram 6G --owner goblin-sft-aleph-1b --max-commit 92 --guard-power 60 --restart 3 -- \
  python -m datagoblin.goblin_persona train \
  --model-path <local_hf_checkpoint_dir> \
  --corpus-dir training/posttraining/gyms/goblin_persona/datasets \
  --out-dir runs/goblin-sft-aleph-1b \
  --preset aleph-a-1b --schedule two_stage --execute
```

Evaluate any local AMD XDNA2 NPU model (`Dexy's NPU Runners`, `0 MiB` GPU VRAM) against the frozen GoblinBench holdout:

```bash
PYTHONPATH=src python -m datagoblin goblin-persona eval-local \
  --eval-jsonl training/posttraining/gyms/goblin_persona/datasets/goblin_eval_holdout.jsonl \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory-1.0-4b \
  --out runs/goblin-npu-eval
```

## Checked-In Artifacts

- `datasets/`: Deterministic seed-17 Goblin SFT (`mixed`, `prose`, `action` × `train`/`val`/`holdout`), Constitutional DPO pairs, Persona-Vector contrastive pairs, GoblinBench holdout suite, and SHA-256 `manifest.json`.
- `evidence/`: Tamper-evident offline gym receipt (`receipt.json`), dose-response surrogate curves (`curves.json`), and live XDNA2 NPU pre-SFT baseline scorecard (when available).
