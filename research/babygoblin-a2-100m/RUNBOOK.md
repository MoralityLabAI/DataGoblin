# Runbook: BabyGoblin Direct vs A2 (Stage-100M)

All inputs are verified and staged on private Hugging Face Hub (`AlephFunk/aleph-10b-stage-100m-v1` and `AlephFunk/aleph-10b-stage-100m-checkpoints/runs/babygoblin_a2_stage100m/prior_10m/`).

## 1. Local CPU Parity & Schedule-Trace Tests (0 CU)

```powershell
python research/babygoblin-a2-100m/test_schedule_parity.py
```

Verifies:
- Direct trace = `[0, 1..10, 1..10, 11, 12, 13]` (`P1(A5B5)^2Y2D1`, visit distance = 10)
- A2 trace = `[0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]` (`P1A5^2B5^2Y2D1`, visit distance = 5)
- Identical parameter `id()` object sharing across visits 1 and 2 of blocks `1..10`
- `|dloss| = 0.00e+00` vs untouched `c47d40dc:colab10m_xla.py`
- `|dloss| = 0.00e+00` for unrolled `llama24/` export in both Direct and A2 execution orders

## 2. Train A2 on Stage-100M (steps 40..383, 90M positions)

Pass `HF_TOKEN` via environment (never print or commit the token).

### Option A: Colab G4 / A100 (preferred, ~1.5-2.5 hr)
```bash
colab new -s bg-a2-100m --gpu G4   # fallback: --gpu A100
python -u train_a2_stage100m.py \
  --pinned-root <pinned_c47d40dc_root> \
  --schedule a2 \
  --local-root /content \
  --device cuda \
  --run-prefix runs/babygoblin_a2_stage100m/a2_run \
  --prior-prefix runs/babygoblin_a2_stage100m/prior_10m \
  --save-every-groups 40 \
  --publish-every-groups 80 \
  --session-wall-seconds 18000
```

### Option B: Colab TPU v5e-1 (when no other TPU session is active, ~4.85 hr / ~16-21 CU)
Same command with `--device tpu`. Automatically uses compiled `make_tpu_loss_fn_scheduled` and `HostOffloadFP32AdamW`.

### Option C: Local RTX 5080 (emergency fallback only; ~10.5 hr fwd+bwd per arm)
Always schedule via `vramorama run --vram 14000M --owner babygoblin-a2 --max-commit 92`.

## 3. Export Unrolled `llama24/` in Exact A2 Execution Order

```bash
python -u export_llama24.py \
  --ckpt-dir /content/run_a2_stage100m/group_0383_<hash> \
  --schedule a2 \
  --out-dir /content/export_a2_100m \
  --tokenizer-dir /content/hf_stage_100m_ds/dev_panel/code_tests
```

## 4. Paired Frozen GoblinBench v5 Evaluation

```bash
python -u eval_paired_gb5.py \
  --direct-model-dir <aleph-direct-a-100m-v1/llama24> \
  --a2-model-dir <export_a2_100m/llama24> \
  --probes-json <specialist_16.json> \
  --gb5-dev8-dir <gb5_packs/dev8> \
  --gb5-pub32-dir <gb5_packs/public_test_32> \
  --out paired_gb5_results.json
```

Raw 100M checkpoints (`PPL ~94`) should be evaluated separately from any fixed matched SFT recipe; even raw pretrained Aleph-A-1B at shard 104 (~3B tokens) scored `0/8` on `dev8` and `0/32` on `public_test_32`.
