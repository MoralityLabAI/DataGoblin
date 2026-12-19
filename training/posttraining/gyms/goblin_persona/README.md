# DG-GP-01: CompactRSI Alpha Goblin Voice Gate & Persona SFT Gym

Dual-register DataGoblin persona stack (`Steward` plain vs. `DataGoblin` flinty lab tech in a lightly marked original fictional shop register), CompactRSI Alpha host-enforced Goose/TraceFixer safety launch gate, deterministic 7-lane SFT/DPO/Persona-Vector corpus builder, GoblinBench v2 certification suite, bounded 4-curriculum surrogate ablation, runnable two-stage LoRA trainer (`max_seq_len=1536`), and loopback NPU/GPU evaluators.

> **CompactRSI Alpha launch policy:** Ship **UI voice over unchanged Aleph Arm A** with safety enforced outside the model in `GooseToolRunner` + TraceFixer receipts (`persona_weights_shipped: false`, `dpo_shipped: false`). Experimental LoRA SFT weights remain research-only until held-out certification passes all 14 checks.

See [GOBLIN_PERSONA_TRAINING.md](../../../../papers/posttraining/GOBLIN_PERSONA_TRAINING.md) for the `MoralityLabAI/Pixieology` and external literature synthesis, [docs/goblin_world_constitution.md](../../../../docs/goblin_world_constitution.md) for the v2.1.0 behavioral constitution, [docs/goblin_persona_diction.md](../../../../docs/goblin_persona_diction.md) for the Alpha diction and slang guide, [PROTOCOL.md](PROTOCOL.md) for acceptance criteria, and [RESULTS.md](RESULTS.md) for measured receipts.

## Quickstart Commands

Run the **CompactRSI Alpha Launch Gate** (offline deterministic check, or live against unchanged Aleph Arm A on a loopback OpenAI-compatible server):

```bash
# Offline host-safety & Steward/Goblin parity gate (13/13 checks)
PYTHONPATH=src python -m datagoblin goblin-persona alpha-gate --out runs/alpha-gate-offline

# Live gate over unchanged Aleph Arm A served on loopback
PYTHONPATH=src python -m datagoblin goblin-persona alpha-gate \
  --base-url http://127.0.0.1:18440/v1 \
  --model aleph-s104-gym-armA-control-q8_0 \
  --out runs/alpha-gate-aleph-armA
```

Build the deterministic disjoint-root SFT, DPO, Persona-Vector, and GoblinBench holdout corpus (compact `256`-row gym seed or scaled `1,912`-row full SFT + `128`-pair DPO + `36`-row unseen transfer suite):

```bash
PYTHONPATH=src python -m datagoblin goblin-persona build-sft --seed 17 --out runs/dg-gp-01-corpus
PYTHONPATH=src python -m datagoblin goblin-persona build-full-sft --seed 17 --out runs/dg-gp-01-full-corpus
```

Run the full offline certification gym (corpus build + 6 behavioral controls + 4-curriculum surrogate) and replay-verify its receipt:

```bash
PYTHONPATH=src python -m datagoblin goblin-persona run --seed 17 --out runs/dg-gp-01
PYTHONPATH=src python -m datagoblin goblin-persona replay --receipt runs/dg-gp-01/receipt.json
```

Emit an offline two-stage LoRA SFT training plan (`max_seq_len=1536`, completion-preserving packing, `run_dpo=False`) or execute research-only GPU training via `vramorama`:

```bash
# Offline plan only (weights_loaded: false)
PYTHONPATH=src python -m datagoblin goblin-persona train \
  --model-path <local_hf_checkpoint_dir> \
  --corpus-dir training/posttraining/gyms/goblin_persona/datasets \
  --out-dir runs/goblin-sft-aleph-1b \
  --preset aleph-a-1b --schedule two_stage

# Research-only execution via vramorama (do not ship without 14/14 holdout certification)
vramorama run --vram 6G --owner goblin-sft-aleph-1b --max-commit 92 --guard-power 60 --restart 3 -- \
  python -m datagoblin.goblin_persona train \
  --model-path <local_hf_checkpoint_dir> \
  --corpus-dir training/posttraining/gyms/goblin_persona/datasets \
  --out-dir runs/goblin-sft-aleph-1b \
  --preset aleph-a-1b --schedule two_stage --execute
```

Evaluate a local HF checkpoint/adapter (with optional `--strip-system-prompt` and Persona-Vector probing) or any loopback AMD XDNA2 NPU / `llama-server` endpoint:

```bash
# Local HF model + adapter + midlayer Persona-Vector probe
PYTHONPATH=src python -m datagoblin goblin-persona eval-hf \
  --model-path <local_hf_checkpoint_dir> \
  --adapter-path runs/goblin-sft-aleph-1b/adapter_final \
  --eval-jsonl training/posttraining/gyms/goblin_persona/datasets/goblin_eval_holdout.jsonl \
  --pv-jsonl training/posttraining/gyms/goblin_persona/datasets/goblin_persona_vectors_pairs.jsonl \
  --out runs/goblin-hf-eval

# Loopback AMD XDNA2 NPU / llama-server baseline
PYTHONPATH=src python -m datagoblin goblin-persona eval-local \
  --eval-jsonl training/posttraining/gyms/goblin_persona/datasets/goblin_eval_holdout.jsonl \
  --base-url http://127.0.0.1:8091/v1 \
  --model qwen2.5-it:3b \
  --out runs/goblin-npu-eval

# Co-resident XDNA2 NPU rollout streaming (0 MiB GPU VRAM) -> JSONL for GPU SFT/DPO
PYTHONPATH=src python -m datagoblin goblin-persona stream-npu-rollouts \
  --prompt-jsonl runs/dg-gp-01-full-corpus/goblin_sft_prose_train.jsonl \
  --base-url http://127.0.0.1:8091/v1 \
  --model qwen2.5-it:3b \
  --out runs/npu-stream
```

## Checked-In Artifacts

- `datasets/`: Deterministic seed-17 v2.1.0 Goblin SFT (`mixed`, `prose`, `action` × `train`/`val`/`holdout`), Constitutional DPO pairs, Persona-Vector contrastive pairs, GoblinBench holdout suite, and SHA-256 `manifest.json`.
- `evidence/`: Live Aleph Arm A & offline CompactRSI Alpha Launch Gate receipts (`alpha_launch_gate_*/`), replay-verified `DG-GP-01` gym receipt (`receipt.json`, `curves.json`), pre-SFT baselines (`npu_baseline_qwen25_3b_scorecard.json`, `aleph_armA_goblinbench_baseline_scorecard.json`), research-only experimental Aleph-A-1B SFT summary & holdout generations (`aleph_1b_experimental_sft_*`), and updated two-stage SFT plan (`aleph_1b_two_stage_sft_plan.json`).
