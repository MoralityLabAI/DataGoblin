# EXECUTION_BUNDLE — `DataGoblin` (`VOLTRON-NATIVE-01`: Stages D, G, H)

## Environment & Hardware
- **OS / Python**: Windows 11 (`dg-rv2-torch` PyTorch CUDA / BF16 environment)
- **GPU**: NVIDIA GeForce RTX 5080 (16 GB VRAM); sequential residency verified with zero concurrent interruption of background training jobs
- **External Model Artifacts (Excluded from Git)**:
  - `DataGoblin` checkpoint: local `native_bf16.safetensors` (`1,998,716,992` bytes, SHA256 `ea20028927dcbf7bb9cd54ece026832da8cc58dfdb01d684ad0625141d092d5d`, recovered from `AlephFunk/aleph-10b-stage-100m-checkpoints` step `8751`)
  - `Voltron 1.2 Mini`: local cached snapshot of `Akahsizrr/voltron-1.2-mini@431f1a60399517f28948114cc4e4655f73cda537`

## Source & Test Inventory
- [goblin_adapter.py](./goblin_adapter.py) — Native `AlephBlock` / `NativeAlephModel` inference adapter with KV cache & SmolLM2 framing.
- [test_goblin_adapter.py](./test_goblin_adapter.py) — KV-cache greedy decode parity & checkpoint verification test.
- [memory_aleph.py](./memory_aleph.py) — Opt-in `MemoryAlephModel` integrating `CausalMemory`, `ThermoRouter`, `segment_ids` packed isolation, CPU-resident tables, and INT8 memory quantization.
- [test_memory_aleph.py](./test_memory_aleph.py) — Unit tests for disabled equivalence (`atol=0`), causal masking, packed isolation, gradient flow, serialization parity, and incremental decode parity.
- [stage_d_ensemble.py](./stage_d_ensemble.py) — Sequential multi-phase orchestrator (`phase1`, `phase2`, `phase3`) for Arms `A..J` + frozen logistic router.
- [stage_gh_train_distill.py](./stage_gh_train_distill.py) — Stage G comparative training arms + Step-8751 attachment check + Stage H distillation shard exporter.

## Reproduced Execution Commands

```powershell
$PY = "<PYTHON_BIN>"
$DG = "research\voltron_ensemble_native"
$BPD = "<BPD_REPO>\mechinterp\bpd\experiments\voltron_pto_native"
$GOBLIN = "<LOCAL_CACHE>\aleph-step8751-2.29b\native_bf16.safetensors"
$TOK = "<LOCAL_CACHE>\llama24"

# Unit verification
& $PY "$DG\test_memory_aleph.py"
$env:CUDA_VISIBLE_DEVICES = ""
& $PY "$DG\test_goblin_adapter.py" --weights $GOBLIN --tok $TOK

# Stage D (Phase 1 -> Phase 2 -> Phase 3)
$env:CUDA_VISIBLE_DEVICES = "0"
$common = @(
  "--goblin-weights", $GOBLIN,
  "--goblin-tok", $TOK,
  "--voltron-dir", "<LOCAL_MODELS>\voltron-1.2-mini",
  "--voltron-config", "bnb_nf4_cpu_mmap",
  "--table-device", "cpu",
  "--max-goblin-tokens", "128",
  "--max-voltron-tokens", "480",
  "--per-domain-limit", "1",
  "--limit-per-split", "10",
  "--out", "$DG\receipts\stage_d_ensemble.json"
)
& $PY -u "$DG\stage_d_ensemble.py" @common --phase phase1
& $PY -u "$DG\stage_d_ensemble.py" @common --phase phase2
& $PY -u "$DG\stage_d_ensemble.py" @common --phase phase3

# Stage G + Stage H
& $PY -u "$DG\stage_gh_train_distill.py" `
  --goblin-weights $GOBLIN `
  --stage-d-json "$DG\receipts\stage_d_ensemble.json" `
  --stage-f-json "$BPD\receipts\stage_f_pto.json" `
  --steps 240 `
  --out-g "$DG\receipts\stage_g_memory.json" `
  --out-h-dir "$DG\receipts\stage_h_distill"
```

## Raw Receipts
- [goblin_step8751_recovery_receipt.json](./receipts/goblin_step8751_recovery_receipt.json)
- [stage_d_ensemble.json](./receipts/stage_d_ensemble.json)
- [stage_g_memory.json](./receipts/stage_g_memory.json)
- [distillation_manifest.json](./receipts/stage_h_distill/distillation_manifest.json)
- [distillation_shard.jsonl](./receipts/stage_h_distill/distillation_shard.jsonl)
