# QWEN-GIMME-01 — Colab TPU v5e-1 Execution Run Plan (`Qwen3.5-0.8B`)

> **Authorization Gate:** Do NOT run any paid Colab Pro compute without Patrick's approval. This run plan is linear, non-exploratory, fail-closed, resumable (`--resume`), and hard-capped at **10.0 TPU-hours** (expected **`~2.18 TPU-h`**, `~131 min`).

## 1. Pre-Flight & Staging (`~3 min`, `0.05 TPU-h`)

1. Select Google Colab runtime: `Runtime -> Change runtime type -> TPU v5e-1` (`16 GB` HBM / `15.7 GiB` usable, `197 TFLOPS` BF16).
2. Mount Google Drive (`OUT_DIR=/content/drive/MyDrive/qwen_gimme_01_tpu_artifacts`) for durable per-arm checkpoint banking.
3. Install **only** lightweight dependencies (`pip install -q -r requirements_colab_tpu.txt`) — **never** overwrite Colab's preinstalled `torch`, `torch_xla`, or `libtpu`.
4. Run `pytest -q test_qwen_gimme_01.py` (CPU invariants + XLA nilpotent delta rule + `KahanBF16AdamW` + `SHA256SUMS.json`). Fail immediately on any mismatch.
5. Verify TPU v5e-1 MXU matmul and `>= 12 GB` free disk on `/content`.
6. Run `validate_inputs.py` against `DATA_WEIGHT_MANIFEST.json`:
   - Downloads & SHA-256 verifies all 9 pinned files of `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` (`1.77 GB`, public, zero auth) and locks directory read-only (`chmod -R a-w`).
   - Downloads & SHA-256 verifies `qwen_gimme_01_data_v1.tar.gz` (`7.49 MB`, public HF dataset `AlephFunk/qwen-gimme-01-data-v1@86a405680410be88ec3a66478cec88a4b9de3c73`) and verifies unpacked `sft_10m_qwen35.npz`.
   - On any network or checksum error: save `failure_receipt.json` and exit code `2` immediately.

## 2. Phase `G_INF`: Inference-Only Qualification Gate on `0.8B` Weights (`~3.6 min`, `0.06 TPU-h`)

- Runs `run_experiment.py --phase qualify --profile 0.8b_24l --dtype bfloat16 --device auto --xla-delta-rule --seq-len 1024`.
- Verifies `(1,1)` stock parity, `xla_chunk_gated_delta_rule` parity vs stock `solve_triangular`, 44-visit dynamic + `StaticVisitIndexedHybridCache` prefill+decode parity, BPD observer disable `0.0` parity, shared-weight `data_ptr()` identity (`752,393,024` unique params), and negative cache/multimodal guards.
- Records live TPU v5e-1 BF16 forward tok/s and peak HBM to `qualify_receipt.json`.
- **Fail-closed:** if `stock_parity_passed != true`, stop immediately before any SFT runs.

## 3. Short 3-Arm TPU Smoke Test (`~4.8 min`, `0.08 TPU-h`)

- Runs `run_experiment.py --phase smoke` across `Q0`, `Q1`, `Q2` (`4` optimizer steps / arm, `micro_bs=4, grad_accum=2`, `KahanBF16AdamW`, `xla_delta_rule=True`, 16-item mini-eval, `hard_tpu_hours=0.5`).
- Confirms single XLA compile, `~11.0 GiB / 15.7 GiB` HBM headroom, finite loss, and valid `smoke_run/SILICO_RUN_REPORT.md`.
- **Fail-closed:** if smoke fails or OOMs, save logs and exit immediately.

## 4. Matched 10M-Position SFT Tranche (`Q0 -> Q1 -> Q2`; `~1.93 TPU-h` train+eval, hard cap `10.0 TPU-h`)

- Sequential execution (`Q0 -> Q1 -> Q2`) from the unmodified read-only `Qwen/Qwen3.5-0.8B` base checkpoint, identical seed `20261223`, identical `9,766` packed `seq_len=1024` sequences (`10,000,384` forward positions, `2,803,504` equalized supervised tokens), identical `lr=2.0e-5` cosine schedule (`5%` warmup), `KahanBF16AdamW(betas=(0.9, 0.95), wd=0.01)`, `micro_bs=4, grad_accum=8` (`32,768` tok/step, `305` steps):
  - `Q0`: `P4 A4 B4 M4 C8` (`24` visits = `18L + 6F`)
  - `Q1`: `P4 A4^4 B4^2 M4^2 C8` (`44` visits = `33L + 11F`; `M4` exits `[31, 35]`)
  - `Q2`: `P4 ((A4)^2 B4 M4)^2 C8` (`44` visits = `33L + 11F`; `M4` exits `[19, 35]`)
- **Durable Drive Banking + `--resume`:** Immediately banks each completed `1.50 GB` BF16 checkpoint (`checkpoints/{arm}_step{N}/model.safetensors` + SHA-256 `checkpoint_manifest.json`) and its `arm_train_receipt_{arm}.json` + `arm_eval_receipt_{arm}.json` to Drive before starting the next arm. If Colab disconnects mid-run, re-running Cell 6 (or `run_colab_tpu.sh`) verifies SHA-256 on completed arms and resumes cleanly.
- **Evaluate each banked arm** on `dev_eval.jsonl` (864), `heldout_lineage.jsonl` (864), `retention_external.jsonl` (406: GSM8K test + ARC-Challenge test + BLiMP), and `heldout_lm_nats.jsonl` (120) using static XLA length buckets (`128/256/512/1024`) and `StaticVisitIndexedHybridCache`. `confirm_sealed [64001..64128]` remains **100% SEALED**.

## 5. Early-Stop Triggers & Post-Run Packaging

- Halts cleanly, banks completed artifacts, and records an explicit `stop_reason` on:
  1. `fail_closed_setup_or_gate_error_*` (staging, SHA-256, TPU/storage check, `G_INF`, or smoke failure)
  2. `early_stop_nonfinite_loss_step_*` / `early_stop_nonfinite_grad_norm_step_*`
  3. `early_stop_loss_divergence_step_*` (`> max(12.0, 4.0 * init_loss)`)
  4. `early_stop_throughput_below_floor_*` (`< 500 forward pos/s` at step 5)
  5. `hard_wall_clock_ceiling_reached` (`10.0 TPU-h`)
- Writes `SILICO_RUN_REPORT.md` (disaggregated axes, no composite score, explicit negative/no-go verdicts) and `SHA256SUMS.json`. Never extrapolates from a single seed to optimal Gimme architecture at 0.8B or 4B.
