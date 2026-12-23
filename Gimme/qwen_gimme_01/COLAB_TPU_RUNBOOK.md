# COLAB TPU v5e-1 LAUNCH RUNBOOK — QWEN-GIMME-01 (`Qwen/Qwen3.5-0.8B`)

> **STOP / GUARDRAIL:** Select `Runtime -> Change runtime type -> TPU v5e-1` (`16 GB` HBM / `15.7 GiB` usable, `197 TFLOPS` BF16). Do **NOT** run `pip install torch` or overwrite Colab's preinstalled `torch_xla` / `libtpu`. Do **NOT** read `confirm_sealed [64001..64128]`. If staging, checksums, `G_INF`, or smoke fails, **stop immediately and preserve `failure_receipt.json` + `run_colab_tpu.log`**.

---

## 1. One-Click Colab Notebook & Pinned Artifact URIs

- **Open Directly in Google Colab:**
  - `https://colab.research.google.com/github/MoralityLabAI/DataGoblin/blob/5f6c0e65850276563511dace6bc29269fa07e3fb/Gimme/qwen_gimme_01/QWEN_GIMME_01_Colab_TPUv5.ipynb`
- **Git Repository & Pinned Code/Data Commit SHA:**
  - Repo: `https://github.com/MoralityLabAI/DataGoblin.git`
  - Branch: `research/qwen-gimme-01-prep`
  - Pinned Commit SHA: `5f6c0e65850276563511dace6bc29269fa07e3fb` *(verified via `Gimme/qwen_gimme_01/SHA256SUMS.json`)*
- **Base Model Checkpoint (public, zero auth, read-only):** `Qwen/Qwen3.5-0.8B` @ `2fc06364715b967f1860aea9cf38778875588b17` (`1,769,916,415` B across 9 verified files):
  - `https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors-00001-of-00001.safetensors` (`1,746,942,600` B, SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`)
  - `https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/config.json` (`2,907` B, SHA-256 `b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204`)
  - `https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/tokenizer.json` (`12,807,982` B, SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` — byte-identical to 4B)
- **Pre-Tokenized 10M SFT & Eval Data Pack (public, zero auth, `HTTP 200` verified):**
  - `https://huggingface.co/datasets/AlephFunk/qwen-gimme-01-data-v1/resolve/86a405680410be88ec3a66478cec88a4b9de3c73/qwen_gimme_01_data_v1.tar.gz` (`7,488,540` B, SHA-256 `17c627467c1a4496d7185b80314db5657b7643ab82b0891db1fa20646c63651b`)
  - Contains `sft_10m_qwen35.npz` (`10,000,384` positions, `2,803,504` supervised tokens, SHA-256 `96c5df63285986fdc69e26210cebdc33a5634de69662c4df4aee012a68c7a323`) + open eval panels (`confirm_sealed` excluded).
- **Missing Access Check:** **None** (`0` tokens or secrets required).

---

## 2. Single Shell Launch Command (Alternative to Cell-by-Cell Notebook)

After mounting Google Drive in Cell 1 on a **Colab TPU v5e-1** runtime, run:

```bash
git clone --depth 2 --branch research/qwen-gimme-01-prep https://github.com/MoralityLabAI/DataGoblin.git /content/DataGoblin \
  && git -C /content/DataGoblin checkout 5f6c0e65850276563511dace6bc29269fa07e3fb \
  && pip install -q -r /content/DataGoblin/Gimme/qwen_gimme_01/requirements_colab_tpu.txt \
  && bash /content/DataGoblin/Gimme/qwen_gimme_01/run_colab_tpu.sh --mode full --hard-tpu-hours 10.0 --out-dir /content/drive/MyDrive/qwen_gimme_01_tpu_artifacts
```

*(Safe to re-run after a Colab disconnect: `--resume` verifies SHA-256 on any completed banked arm in Drive and skips straight to the next unfinished arm.)*

---

## 3. Colab TPU v5e-1 Resource Budget, Receipts & Early-Stop Criteria

- **Accelerator:** `1× Google Colab TPU v5e-1` (`16 GB` / `15.7 GiB` usable HBM, `197 TFLOPS` BF16).
- **Peak HBM (`KahanBF16AdamW`, `micro_bs=4, grad_accum=8, seq_len=1024`, `32,768` tok/step):**
  - Training: `7.01 GiB` static + `0.34 GiB` 44-visit checkpoints + `~3.65 GiB` recompute/chunked-CE/XLA = **`~11.0 GiB / 15.7 GiB`** (`4.7 GiB` headroom).
  - Fallback if preferred: `--optimizer adamw_fp32 --micro-batch-size 2 --grad-accum 16` (`11.21 GiB` static, `~13.5 GiB` peak).
  - Inference (`StaticVisitIndexedHybridCache`, `L_max=1024`): **`~2.1 GiB`** (`56.6 MiB` 44-visit cache).
- **Expected Runtime (`10,000,384` positions × 3 arms + full open eval):** **`2.18 TPU-h` (`~131 min`)** at `~25%` MFU (`Q0: 0.37 h`, `Q1: 0.57 h`, `Q2: 0.57 h`, eval: `0.42 h`, setup/`G_INF`/smoke/bank: `0.25 h`); conservative `10%` MFU upper bound **`4.74 TPU-h`**; hard ceiling **`10.0 TPU-h`**.
- **Storage:** **`6.80 GB`** total (`1.77 GB` read-only base in `/content` + `4.51 GB` for 3 banked `1.50 GB` BF16 checkpoints in Drive + `0.52 GB` data/logs; enforced `>= 12 GB` free gate).
- **Local Pre-Launch Receipts (`receipts/local_qualification_receipt.json`, `all_local_gates_passed=true`):**
  - 24L (`0.8b_24l`) FP32 + BF16: `(1,1)` stock diff `0.0`, `xla_chunk_gated_delta_rule` diff `3.17e-7` (FP32) / `0.0` (BF16), dynamic & static XLA 44-visit cache parity verified, BPD observer disable diff `0.0` (forward + checkpointed backward), `KahanBF16AdamW` tracks FP32 AdamW at `lr=2e-5` (`diff=2.7e-4`) where naive BF16 AdamW stalls at `0.0`.
- **Early-Stop Criteria (fail-closed, bank completed arms, record explicit `stop_reason`):**
  - Setup/SHA-256/`G_INF`/smoke failure (`fail_closed_setup_or_gate_error_*`)
  - Non-finite loss or grad norm (`early_stop_nonfinite_*`)
  - Loss divergence `> max(12.0, 4.0 * init_loss)` (`early_stop_loss_divergence_*`)
  - Step-5 throughput `< 500 forward pos/s` (`early_stop_throughput_below_floor_*`)
  - Hard ceiling `10.0 TPU-h` (`hard_wall_clock_ceiling_reached`)

---

## 4. Final Artifact Checklist (in Google Drive `OUT_DIR`)

1. `SILICO_RUN_REPORT.md` — disaggregated 3-arm comparison (`Q0`, `Q1`, `Q2`), per-family exact verified scores, held-out nats/byte, formatting stability (`>= 98%`), retention (`gsm8k`, `arc_challenge`, `blimp`), safety vetoes (`0%` revoked false-accept), read-only BPD summary, explicit `stop_reason`, and predeclared verdict (`NO_GO_*`, `NEGATIVE_*`, or `SCREENING_PROMOTE_TO_MULTI_SEED_CONFIRMATION`).
2. `qualify_receipt.json`, `run_summary.json`, `tpu_env_receipt.json`, `staging_verification_receipt.json`, `SHA256SUMS.json`.
3. `checkpoints/{Q0,Q1,Q2}_step{N}/model.safetensors` + `checkpoint_manifest.json` (each `1.50 GB` BF16, SHA-256 verified).
