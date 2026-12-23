# QWEN-GIMME-01 — Silico Execution Run Plan (`1x H100 80GB`)

> **Authorization Gate:** Do NOT run any paid H100 allocation without Patrick's explicit approval. This run plan is strictly linear, non-exploratory, fail-closed, and hard-capped at **10.0 H100-hours**.

## 1. Pre-Flight & Staging (`~5 min`, `0.08 H100-h`)

1. Run `pytest -q test_qwen_gimme_01.py` (CPU invariants + `SHA256SUMS.json` verification). Fail immediately on any mismatch.
2. Verify `nvidia-smi` reports an `>= 70,000 MiB` H100 80GB GPU and `>= 45 GB` free workspace storage (`9.34 GB` read-only base model + `25.24 GB` for 3 banked BF16 checkpoints + `0.52 GB` data/logs).
3. Run `validate_inputs.py` against `DATA_WEIGHT_MANIFEST.json`:
   - Downloads & SHA-256 verifies all 11 pinned files of `Qwen/Qwen3.5-4B@c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97` (public, zero auth required) and locks directory read-only (`chmod -R a-w`).
   - Downloads & SHA-256 verifies `qwen_gimme_01_data_v1.tar.gz` (`7.49 MB`, public HF dataset `AlephFunk/qwen-gimme-01-data-v1@86a405680410be88ec3a66478cec88a4b9de3c73`, zero auth required) and verifies unpacked `sft_10m_qwen35.npz`.
   - On any network or checksum error: save `failure_receipt.json` and exit code `2` immediately (no blind retries).

## 2. Phase `G_INF`: Inference-Only Qualification Gate on 4B Weights (`~4 min`, `0.07 H100-h`)

- Runs `run_experiment.py --phase qualify` on unmodified `Qwen/Qwen3.5-4B` in BF16 (`seq_len=1024`).
- Verifies:
  - `(1,1)` numerical equivalence of `Q0`, `Q1(1,1)`, and `Q2(1,1)` vs stock `Qwen3_5ForCausalLM` (forward logits, loss, chunked loss, cached prefill+decode).
  - 68-visit `VisitIndexedHybridCache` prefill+decode parity vs `use_cache=False` on `Q1` and `Q2`.
  - Read-only BPD observer disable parity (`max_abs_diff == 0.0`).
  - Shared-weight `data_ptr()` audit (`4,205,751,296` unique text params, tied lexical embeddings).
  - Negative cache guards (stock `DynamicCache` rejected on `Q1`, cross-arm cache rejected on `Q2`, multimodal inputs rejected).
  - Records live H100 BF16 forward tok/s and peak VRAM to `qualify_receipt.json`.
- **Fail-closed:** if `stock_parity_passed != true`, stop immediately before any SFT spend.

## 3. Short 3-Arm Smoke Test (`~6 min`, `0.10 H100-h`)

- Runs `run_experiment.py --phase smoke` across `Q0`, `Q1`, `Q2` (4 optimizer steps / arm, `micro_bs=2, grad_accum=2`, 16-item mini-eval, `hard_h100_hours=0.5`).
- Confirms full-weight FP32-master + `autocast(bfloat16)` + per-visit gradient checkpointing + chunked CE stays within H100 80GB (`expected ~68 GiB / 79.6 GiB`), loss decreases cleanly without NaN/Inf, and `write_report.py` emits a valid `smoke_run/SILICO_RUN_REPORT.md`.
- **Fail-closed:** if smoke fails or OOMs, save logs and exit immediately.

## 4. Matched 10M-Position SFT Tranche (`Q0`, `Q1`, `Q2`; `~1.7–4.9 H100-h`, hard cap `10.0 H100-h`)

- Sequential execution (`Q0` -> `Q1` -> `Q2`) from the exact unmodified `Qwen/Qwen3.5-4B` read-only base checkpoint, using identical seed `20261223`, identical `9,766` packed `seq_len=1024` sequences (`10,000,384` forward positions, `2,803,504` equalized supervised tokens), identical `lr=1.5e-5` cosine schedule (`5%` warmup), `AdamW(fused=True, betas=(0.9, 0.95), wd=0.01)`:
  - `Q0`: `P4 A8 B8 M4 C8` (`32` visits; `305` optimizer steps at `32,768` tok/step)
  - `Q1`: `P4 A8^4 B8^2 M4^2 C8` (`68` visits; `305` optimizer steps)
  - `Q2`: `P4 ((A8)^2 B8 M4)^2 C8` (`68` visits; `305` optimizer steps)
- **Bank every completed checkpoint** immediately after each arm finishes (`checkpoints/{arm}_step{N}/model.safetensors` + `checkpoint_manifest.json` with SHA-256) so partial progress is never lost if an early-stop or ceiling triggers.
- **Evaluate each banked arm** on `dev_eval.jsonl` (864 items), `heldout_lineage.jsonl` (864 items), `retention_external.jsonl` (406 items: GSM8K test + ARC-Challenge test + BLiMP), and `heldout_lm_nats.jsonl` (120 docs). `confirm_sealed [64001..64128]` remains **100% SEALED**.
- **Read-only BPD diagnostics:** captured at step 0, final step, and eval with `writes_enabled=False, steers_model=False`; `--disable-diagnostics` disables them with bitwise-zero effect on model outputs.

## 5. Early-Stop Triggers & Explicit Stop-Reason Reporting

The runner halts cleanly, banks completed artifacts, and records an explicit `stop_reason` in `run_summary.json` and `SILICO_RUN_REPORT.md` if any of the following occur:
1. `fail_closed_setup_or_gate_error_*` — staging, SHA-256, GPU/storage check, `G_INF`, or smoke failure.
2. `early_stop_nonfinite_loss_step_*` / `early_stop_nonfinite_grad_norm_step_*` — any NaN or Inf in loss or gradients.
3. `early_stop_loss_divergence_step_*` — step loss exceeds `max(12.0, 4.0 * init_loss)`.
4. `early_stop_throughput_below_floor_*` — realized forward throughput at step 5 falls below `800 pos/s` (prevents burning H100 hours if Triton/FLA kernels fail to engage and fallback runs catastrophically slowly).
5. `hard_wall_clock_ceiling_reached` — approaches `10.0 H100-h` hard cap (`timeout --signal=TERM 36000`).

## 6. Post-Run Packaging

- Automatically generates `SILICO_RUN_REPORT.md` via `write_report.py` with all axes disaggregated (no composite score), explicit negative/no-go verdicts, and `SHA256SUMS.json` over all JSON/Markdown receipts.
- Never extrapolates from this single-seed 10M screen to declare 4B Gimme's optimal architecture.
