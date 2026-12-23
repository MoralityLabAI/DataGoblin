# SILICO LAUNCH PROMPT — QWEN-GIMME-01 (`1× H100 80GB`)

> **STOP / APPROVAL GATE:** Do **NOT** launch any paid Silico / H100 execution without Patrick's explicit approval. Do **NOT** perform exploratory coding, edit package Python files, use heartbeat prompting, or read `confirm_sealed [64001..64128]`. If setup, checksum verification, `G_INF`, or the short smoke test fails, **stop immediately and preserve logs (`failure_receipt.json`, `run_silico.log`) rather than retrying and burning hours**.

---

## 1. Pinned Repository, Commit & Concrete Verified Artifact URIs

- **Git Repository:** `https://github.com/MoralityLabAI/DataGoblin.git`
- **Prep Branch:** `research/qwen-gimme-01-prep`
- **Pinned Package Code/Data Commit SHA:** `a6db79062efe4f3bbb9f0d1a88fd85c45e894a91` *(stamped prior to PR open; verified via `Gimme/qwen_gimme_01/SHA256SUMS.json`)*
- **Self-Contained Package Directory:** `Gimme/qwen_gimme_01/` (zero dependencies outside this directory; no "read the repo" exploration needed)
- **Container Base Image (pinned digest):** `nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924`
- **Base Model Checkpoint (public, zero auth required, read-only):** `Qwen/Qwen3.5-4B` @ `c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97` (`9,342,827,707` B across 11 verified files; shards:
  - `https://huggingface.co/Qwen/Qwen3.5-4B/resolve/c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97/model.safetensors-00001-of-00002.safetensors` (`5,329,398,688` B, SHA-256 `26a93f066e1916adb13453dae5a0c707c0fbc71299ed8779571a907b8e74c61`)
  - `https://huggingface.co/Qwen/Qwen3.5-4B/resolve/c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97/model.safetensors-00002-of-00002.safetensors` (`3,990,429,408` B, SHA-256 `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`)
  - `https://huggingface.co/Qwen/Qwen3.5-4B/resolve/c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97/config.json` (`3,161` B, SHA-256 `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670`)
  - `https://huggingface.co/Qwen/Qwen3.5-4B/resolve/c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97/tokenizer.json` (`12,807,982` B, SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`))
- **Pre-Tokenized 10M SFT & Eval Data Pack (public, zero auth required, HTTP 200 verified):**
  - `https://huggingface.co/datasets/AlephFunk/qwen-gimme-01-data-v1/resolve/86a405680410be88ec3a66478cec88a4b9de3c73/qwen_gimme_01_data_v1.tar.gz` (`7,488,540` B, SHA-256 `17c627467c1a4496d7185b80314db5657b7643ab82b0891db1fa20646c63651b`)
  - Contains `sft_10m_qwen35.npz` (`10,000,384` positions, `2,803,504` supervised tokens, SHA-256 `96c5df63285986fdc69e26210cebdc33a5634de69662c4df4aee012a68c7a323`) + `dev_eval.jsonl` + `heldout_lineage.jsonl` + `safety_retention.jsonl` + `retention_external.jsonl` + `heldout_lm_nats.jsonl` + `SEALED_CONFIRM_SPEC.json`.
- **Missing Access Check:** **None** (all weights, datasets, wheels, and base images are public; zero `HF_TOKEN` or secrets required).

---

## 2. Single Launch Command (Straight-Through, Fail-Closed)

Run **one** command after Patrick approves allocation (requires `SILICO_EXPERIMENT_ARTIFACTS_DIR` mounted to persistent storage with `>= 45 GB` free):

```bash
git clone --depth 2 --branch research/qwen-gimme-01-prep https://github.com/MoralityLabAI/DataGoblin.git /work/DataGoblin \
  && git -C /work/DataGoblin checkout a6db79062efe4f3bbb9f0d1a88fd85c45e894a91 \
  && python3 -m pip install --no-cache-dir -r /work/DataGoblin/Gimme/qwen_gimme_01/requirements.lock.txt \
  && bash /work/DataGoblin/Gimme/qwen_gimme_01/run.sh --mode full --hard-h100-hours 10.0 --out-dir "${SILICO_EXPERIMENT_ARTIFACTS_DIR}"
```

*(Alternatively, build and run `Gimme/qwen_gimme_01/Dockerfile` from repo root with `SILICO_EXPERIMENT_ARTIFACTS_DIR` mounted; the entrypoint runs the exact same `run.sh --mode full --hard-h100-hours 10.0`.)*

---

## 3. H100 80GB Resource Assumptions, Hard Ceiling & Throughput/VRAM Receipts

- **GPU Required:** `1× NVIDIA H100 80GB SXM5` (`>= 70,000 MiB` VRAM verified at startup; fails closed if smaller).
- **Storage Required:** `35.1 GB` workspace (`9.34 GB` read-only base weights + `25.24 GB` for 3 banked BF16 text checkpoints `Q0/Q1/Q2` + `0.52 GB` data/logs); `run.sh` enforces `>= 45 GB` free before downloading.
- **Hard Compute Ceiling:** **`10.0 H100-hours`** (`36,000 s`, enforced inside both `run.sh` `timeout` and `run_experiment.py` wall-clock deadline).
- **Expected Runtime:** **`3.53 H100-hours`** with pinned `flash-linear-attention==0.6.2` Triton kernels (`Q0: 0.51 h`, `Q1: 1.01 h`, `Q2: 1.01 h`, eval: `0.65 h`, staging/`G_INF`/smoke/bank: `0.35 h`); conservative pure-PyTorch fallback upper bound **`7.20 H100-hours`** (still within `10.0 h`).
- **Expected Peak VRAM (`FP32` master + `autocast(bfloat16)` + `AdamW(fused=True)` + per-visit activation checkpointing + chunked CE `256`):**
  - Training (`micro_bs=2, grad_accum=16, seq_len=1024`, `32,768` tok/step): `62.67 GiB` static + `~5.4 GiB` dynamic = **`~68.1 GiB / 79.6 GiB`** (`11.5 GiB` headroom).
  - Inference (`BF16`, `VisitIndexedHybridCache`): **`~9.5 GiB`** (`0.17 GiB` 68-visit cache).
- **Local Qualification Receipts (CPU, `0 MiB` GPU VRAM, `all_local_gates_passed=true`):**
  - Exact 32-block fixture (`FP32` & `BF16`): `(1,1)` stock diff `0.0`, BPD observer disable diff `0.0` (forward + backward), export/load diff `0.0`, `Q1/Q0` latency ratio `2.09×` (theory `68/32 = 2.125×`), `3/3` negative cache/multimodal guards passed.
  - Real pretrained `Qwen/Qwen3.5-0.8B` proxy: `CausalLM` vs `VLM` text-only diff `0.0`, `(1,1)` diff `0.0`, BF16 chunk-vs-decode `rel_max=1.17%` with `100%` argmax match.
  - Live 4B GPU throughput & peak VRAM are measured first in Step 4 (`G_INF`) and Step 5 (short smoke) before the 10M SFT tranche starts.

---

## 4. Mandatory Execution Stages, Banking & Early-Stop Criteria

`run.sh` enforces this exact sequence with zero manual intervention:
1. **CPU Invariants (`pytest`):** verifies `SHA256SUMS.json`, schedules, cache guards, and split custody. Fail -> exit `2` + `failure_receipt.json`.
2. **Staging & Read-Only Base Lock:** verifies every SHA-256 in `DATA_WEIGHT_MANIFEST.json`, `chmod -R a-w` on base weights. Fail -> exit `2`.
3. **Inference-Only Gate (`G_INF`):** verifies `(1,1)` stock equivalence, 68-visit cache parity, BPD disable parity, and records live 4B H100 tok/s + VRAM in `qualify_receipt.json`. Fail -> exit `2` (zero SFT spend).
4. **Short 3-Arm Smoke Test (`smoke_run/`):** runs `4` steps/arm across `Q0`, `Q1`, `Q2` + 16-item mini-eval (`0.5 h` cap). Fail -> exit `2`.
5. **Matched 10M SFT Tranche (`Q0 -> Q1 -> Q2`):** equalized `10,000,384` positions (`2,803,504` supervised tokens), banking **every completed checkpoint** immediately to `${SILICO_EXPERIMENT_ARTIFACTS_DIR}/checkpoints/{arm}_step{N}/` with SHA-256 manifest before starting the next arm.
6. **Early-Stop Criteria (fail-closed, save logs & completed checkpoints, record explicit `stop_reason`):**
   - Any NaN/Inf loss or grad norm (`early_stop_nonfinite_*`).
   - Loss divergence `> max(12.0, 4.0 * init_loss)` (`early_stop_loss_divergence_*`).
   - Step-5 throughput `< 800 forward pos/s` (`early_stop_throughput_below_floor_*`).
   - Hard wall-clock ceiling `10.0 H100-hours` (`hard_wall_clock_ceiling_reached`).

---

## 5. Required Final Report (One Terse Output; No Heartbeat Polling)

Return only the compact summary from `${SILICO_EXPERIMENT_ARTIFACTS_DIR}/SILICO_RUN_REPORT.md` containing:
1. **Explicit `stop_reason`**, pinned commit SHA, GPU name, wall seconds, H100-hours consumed, and SHA-256 digests of all banked checkpoints (`checkpoints/*/checkpoint_manifest.json`) and `SHA256SUMS.json`.
2. **`G_INF` receipt:** 4B `(1,1)` stock parity, 68-visit cache parity, BPD disable parity, live H100 tok/s, and peak VRAM.
3. **Matched 3-arm table (`Q0`, `Q1`, `Q2`):** realized forward positions, equalized supervised tokens, GPU wall time, peak VRAM, `dev_eval` & `heldout_lineage` exact verified responses (overall + per task family), held-out nats/byte, formatting stability (`>= 98%`), retention (`gsm8k`, `arc`, `blimp`), non-compensatory safety vetoes (`0%` revoked false-accept), and read-only BPD observer summary.
4. **Predeclared Verdict** (`NO_GO_*`, `NEGATIVE_*`, or `SCREENING_PROMOTE_TO_MULTI_SEED_CONFIRMATION`) — explicitly preserving single-seed scope without extrapolating to 4B Gimme's optimal architecture.
