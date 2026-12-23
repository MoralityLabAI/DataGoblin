#!/usr/bin/env bash
set -euo pipefail

# Turnkey Silico Overnight Runner — Aleph-A-1B Full-Tied BF16 Hybrid Muon (3 Stages)
#
# Required env:
#   export HF_TOKEN="<your private Hugging Face token with read/write to AlephFunk/*>"
# Optional env:
#   WORK_DIR="${WORK_DIR:-./silico_work}"
#   HF_BANK_REPO="${HF_BANK_REPO:-AlephFunk/aleph-10b-stage-100m-checkpoints}"
#   HF_BANK_ROOT="${HF_BANK_ROOT:-exports/phase10_silico_overnight_20261223}"
#   MBS_2K="${MBS_2K:-8}"   # Reduce to 4 if < 36 GiB VRAM
#   MBS_8K="${MBS_8K:-2}"   # Reduce to 1 if < 36 GiB VRAM

: "${HF_TOKEN:?Set HF_TOKEN env var first (never hardcode or commit it)}"
WORK_DIR="${WORK_DIR:-./silico_work}"
HF_BANK_REPO="${HF_BANK_REPO:-AlephFunk/aleph-10b-stage-100m-checkpoints}"
HF_BANK_ROOT="${HF_BANK_ROOT:-exports/phase10_silico_overnight_20261223}"
MBS_2K="${MBS_2K:-8}"
MBS_8K="${MBS_8K:-2}"
NO_REMAT="${NO_REMAT:-0}"
REMAT_FLAG=""
if [ "${NO_REMAT}" = "1" ]; then
  REMAT_FLAG="--no-remat"
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [Silico Overnight] GPU check ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# ------------------------------------------------------------------------------
# STAGE 1: Resume AlephFunk/aleph-posttrain-500m-v1 (s27:3904 -> s47, ~231.2M sup)
# Exact continuation from muon500m_s03_final_step05752 (rev 37360039231d)
# ------------------------------------------------------------------------------
S1_W_URL="https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/resolve/37360039231de21d485ea7e94bdad8aa81ef2485/exports/phase9_500m_hybrid_muon_20261222/muon500m_s03/final_step05752/muon500m_s03_final_step05752_weights.safetensors"
S1_W_SHA="6cc44e75ff3e95f23e02c9984e7413be94d3e9815cb76e571859f44db54b448c"
S1_OPT_URL="https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/resolve/37360039231de21d485ea7e94bdad8aa81ef2485/exports/phase9_500m_hybrid_muon_20261222/muon500m_s03/final_step05752/muon500m_s03_final_step05752_optimizer.pt"
S1_OPT_SHA="a15191e0af873d508b51ced1d081ae7ddeb9e88c6bc8bb2837a8984363106efd"

echo "=== [STAGE 1/3] 500M remaining shards s27:3904 -> s47 (2K, hybrid_muon resume) ==="
python3 -u "${HERE}/silico_train_overnight.py" \
  --stage-name "s1_500m_rem_2k" \
  --dataset-repo "AlephFunk/aleph-posttrain-500m-v1" \
  --hf-bank-repo "${HF_BANK_REPO}" \
  --hf-bank-prefix "${HF_BANK_ROOT}/s1_500m_rem_2k" \
  --base-weights-url "${S1_W_URL}" \
  --base-weights-sha "${S1_W_SHA}" \
  --resume-opt-url "${S1_OPT_URL}" \
  --resume-opt-sha "${S1_OPT_SHA}" \
  --start-shard 27 --start-pack-off 3904 --start-step 5752 \
  --total-horizon-steps 11352 \
  --seq-len 2048 --packs-per-step 32 --micro-bs "${MBS_2K}" \
  --peak-lr 1.0e-5 --start-lr 2.0e-6 --min-lr 2.0e-6 --warmup-steps 50 \
  --weight-decay 0.01 --bank-every-steps 500 ${REMAT_FLAG} --work-dir "${WORK_DIR}"

read -r S2_W_URL S2_W_SHA < <(python3 -c "import json; d=json.load(open('${WORK_DIR}/s1_500m_rem_2k/out/latest_bank.json')); print(d['weights_url'], d['weights_sha256'])")

# ------------------------------------------------------------------------------
# STAGE 2: AlephFunk/dg-specialization-pack-8k-v3 (8K, ~76.5M sup, fresh hybrid_muon)
# Includes all R1/R2/R3/R4 bespoke evals + CompactBench + 33.4% stratified replay
# ------------------------------------------------------------------------------
echo "=== [STAGE 2/3] dg-specialization-pack-8k-v3 (8K, fresh hybrid_muon) ==="
python3 -u "${HERE}/silico_train_overnight.py" \
  --stage-name "s2_dg_spec_8k_v3" \
  --dataset-repo "AlephFunk/dg-specialization-pack-8k-v3" \
  --hf-bank-repo "${HF_BANK_REPO}" \
  --hf-bank-prefix "${HF_BANK_ROOT}/s2_dg_spec_8k_v3" \
  --base-weights-url "${S2_W_URL}" \
  --base-weights-sha "${S2_W_SHA}" \
  --seq-len 8192 --packs-per-step 16 --micro-bs "${MBS_8K}" \
  --peak-lr 1.5e-5 --start-lr 2.0e-6 --min-lr 2.0e-6 --warmup-steps 60 \
  --weight-decay 0.01 --bank-every-steps 250 ${REMAT_FLAG} --work-dir "${WORK_DIR}"

read -r S3_W_URL S3_W_SHA < <(python3 -c "import json; d=json.load(open('${WORK_DIR}/s2_dg_spec_8k_v3/out/latest_bank.json')); print(d['weights_url'], d['weights_sha256'])")

# ------------------------------------------------------------------------------
# STAGE 3: AlephFunk/aleph-r5-agonize-delta-8k-v1 (fresh 2026-12-23 r5 + agonize + uv2)
# Uses fresh hybrid_muon at lower LR to preserve Stage 2 calibration & replay floor
# ------------------------------------------------------------------------------
echo "=== [STAGE 3/3] aleph-r5-agonize-delta-8k-v1 (8K, fresh hybrid_muon) ==="
python3 -u "${HERE}/silico_train_overnight.py" \
  --stage-name "s3_r5_agonize_8k_v1" \
  --dataset-repo "AlephFunk/aleph-r5-agonize-delta-8k-v1" \
  --hf-bank-repo "${HF_BANK_REPO}" \
  --hf-bank-prefix "${HF_BANK_ROOT}/s3_r5_agonize_8k_v1" \
  --base-weights-url "${S3_W_URL}" \
  --base-weights-sha "${S3_W_SHA}" \
  --seq-len 8192 --packs-per-step 16 --micro-bs "${MBS_8K}" \
  --peak-lr 1.0e-5 --start-lr 1.5e-6 --min-lr 1.5e-6 --warmup-steps 40 \
  --weight-decay 0.01 --bank-every-steps 200 ${REMAT_FLAG} --work-dir "${WORK_DIR}"

echo "=== [Silico Overnight] ALL 3 STAGES COMPLETE & BANKED TO HF ==="
