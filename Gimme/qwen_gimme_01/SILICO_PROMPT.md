# SILICO / COLAB LAUNCH POINTER — QWEN-GIMME-01

> **ACTIVE EXECUTION PIVOT (2026-12-23):** The primary target for `QWEN-GIMME-01` has pivoted from `Qwen/Qwen3.5-4B` on Silico `1× H100 80GB` to **`Qwen/Qwen3.5-0.8B` (`2fc06364715b967f1860aea9cf38778875588b17`, 24 physical blocks: `Q0=24v, Q1=44v, Q2=44v`) on Google Colab TPU v5e-1 (`16 GB` HBM)**.
>
> - **Use [`COLAB_TPU_RUNBOOK.md`](COLAB_TPU_RUNBOOK.md) and [`QWEN_GIMME_01_Colab_TPUv5.ipynb`](QWEN_GIMME_01_Colab_TPUv5.ipynb) for the active experiment.**
> - Do **NOT** launch paid Silico H100 compute without Patrick's explicit approval.

---

## 1. Active Colab TPU v5e-1 Launch (`Qwen/Qwen3.5-0.8B`)

- **Notebook:** [`QWEN_GIMME_01_Colab_TPUv5.ipynb`](QWEN_GIMME_01_Colab_TPUv5.ipynb)
- **Launcher:** [`run_colab_tpu.sh`](run_colab_tpu.sh)
- **Pinned Commit SHA:** `5f6c0e65850276563511dace6bc29269fa07e3fb` (branch `research/qwen-gimme-01-prep`)
- **Expected Compute:** **`2.18 TPU v5e-1 hours` (`~131 min`)**, `~11.0 GiB / 15.7 GiB` peak HBM (`KahanBF16AdamW` + `xla_chunk_gated_delta_rule` + `StaticVisitIndexedHybridCache`), `6.80 GB` total storage (`1.77 GB` base + `4.51 GB` for 3 banked checkpoints), hard cap `10.0 TPU-h`.
- **Single Colab Command (after Drive mount on TPU v5e-1 runtime):**
```bash
git clone --depth 2 --branch research/qwen-gimme-01-prep https://github.com/MoralityLabAI/DataGoblin.git /content/DataGoblin \
  && git -C /content/DataGoblin checkout 5f6c0e65850276563511dace6bc29269fa07e3fb \
  && pip install -q -r /content/DataGoblin/Gimme/qwen_gimme_01/requirements_colab_tpu.txt \
  && bash /content/DataGoblin/Gimme/qwen_gimme_01/run_colab_tpu.sh --mode full --hard-tpu-hours 10.0 --out-dir /content/drive/MyDrive/qwen_gimme_01_tpu_artifacts
```

---

## 2. Retained Optional 4B Scale-Up Reference (`Qwen/Qwen3.5-4B` on `1× H100 80GB`)

All 32-block `4b_32l` schedules (`Q0=32v`, `Q1/Q2=68v`), `Dockerfile`, `requirements.lock.txt`, `run.sh`, `H100_ESTIMATE.json`, and `archived_4b_scaleup_reference` SHA-256 hashes in `DATA_WEIGHT_MANIFEST.json` remain tested and regression-checked in `test_qwen_gimme_01.py` should the study later scale up to `Qwen/Qwen3.5-4B@c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97` (`3.53 H100-h` expected, `~68.1 GiB / 79.6 GiB` peak VRAM, `35.1 GB` workspace).
