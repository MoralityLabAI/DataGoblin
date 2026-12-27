#!/usr/bin/env bash
set -euo pipefail

# Turnkey Silico Runner — EBR-REPRO-01 (Phase A 16-Shard Checkpoint Repro + Phase B 60K Faithful Pretrain)
#
# Pins:
#   - Official repo:     wwillchen/ebr @ 5036bda850a3db12f0db381935d1a4cbbfda9c30
#   - Sudoku-Extreme:    sapientinc/sudoku-extreme @ 58942f96baeb572ca3127e2a9e9c70f330783d6b
#   - Official weights:  wxingxu/ebr @ da0172a51409281079094bb5f6d19b5bdc1c44bb
#   - Expected sudoku.pth SHA-256: 541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a
#
# Required env:
#   export HF_TOKEN="<your Hugging Face write token for AlephFunk/*; NEVER print or commit>"
# Optional env:
#   WORK_DIR="${WORK_DIR:-./ebr_repro_01_silico}"
#   HF_BANK_REPO="${HF_BANK_REPO:-AlephFunk/ebr-repro-01-sudoku-checkpoints}"
#   HF_BANK_PREFIX="${HF_BANK_PREFIX:-phase_ab_silico_seed0}"
#   TRAIN_CFG="${TRAIN_CFG:-sudoku}"          # "sudoku" (fused Triton, ~3-4h H200) or "sudoku_paper" (reference)
#   SEED="${SEED:-0}"
#   RUN_PHASE_A="${RUN_PHASE_A:-1}"           # 1 = run official 16-shard Phase A eval first
#   RUN_PHASE_B="${RUN_PHASE_B:-1}"           # 1 = run full 60K random-init Phase B pretrain + 16-shard final eval
#   BANK_EVERY_5K="${BANK_EVERY_5K:-1}"       # 1 = upload each 5K checkpoint + metrics.jsonl to HF

: "${HF_TOKEN:?Set HF_TOKEN env var first (never hardcode or commit it)}"
WORK_DIR="${WORK_DIR:-./ebr_repro_01_silico}"
HF_BANK_REPO="${HF_BANK_REPO:-AlephFunk/ebr-repro-01-sudoku-checkpoints}"
HF_BANK_PREFIX="${HF_BANK_PREFIX:-phase_ab_silico_seed0}"
TRAIN_CFG="${TRAIN_CFG:-sudoku}"
SEED="${SEED:-0}"
RUN_PHASE_A="${RUN_PHASE_A:-1}"
RUN_PHASE_B="${RUN_PHASE_B:-1}"
BANK_EVERY_5K="${BANK_EVERY_5K:-1}"

EBR_SHA="5036bda850a3db12f0db381935d1a4cbbfda9c30"
DATA_REV="58942f96baeb572ca3127e2a9e9c70f330783d6b"
WEIGHTS_REV="da0172a51409281079094bb5f6d19b5bdc1c44bb"
EXPECTED_CKPT_SHA="541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a"

mkdir -p "${WORK_DIR}"
WORK_DIR="$(cd "${WORK_DIR}" && pwd)"
EBR_DIR="${WORK_DIR}/ebr"
OUT_ROOT="${WORK_DIR}/outputs"
EVAL_ROOT="${WORK_DIR}/eval_out"
mkdir -p "${OUT_ROOT}" "${EVAL_ROOT}"

echo "=== [EBR-REPRO-01 Silico] Hardware & CUDA Check ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'bf16:', torch.cuda.is_bf16_supported(), 'dev:', torch.cuda.get_device_name(0))"

# 1. Clone pinned official repo without semantic modifications
if [ ! -d "${EBR_DIR}/.git" ]; then
  git clone https://github.com/wwillchen/ebr.git "${EBR_DIR}"
fi
git -C "${EBR_DIR}" fetch --all --tags
git -C "${EBR_DIR}" checkout --force "${EBR_SHA}"
ACTUAL_SHA="$(git -C "${EBR_DIR}" rev-parse HEAD)"
test "${ACTUAL_SHA}" = "${EBR_SHA}" || { echo "EBR SHA mismatch: ${ACTUAL_SHA}"; exit 1; }
echo "[ok] pinned wwillchen/ebr @ ${ACTUAL_SHA}"

cd "${EBR_DIR}"
pip install -q --upgrade pip wheel setuptools
pip install -q -r requirements.txt huggingface_hub

# 2. Download & SHA-256 verify official Sudoku checkpoint against scripts/download.sh
mkdir -p "${EBR_DIR}/checkpoints"
python3 - <<PYEOF
import hashlib, sys
from huggingface_hub import hf_hub_download

p = hf_hub_download(
    "wxingxu/ebr",
    "sudoku-extreme/sudoku.pth",
    revision="${WEIGHTS_REV}",
    local_dir="${EBR_DIR}/checkpoints",
)
h = hashlib.sha256()
with open(p, "rb") as f:
    for c in iter(lambda: f.read(1 << 20), b""):
        h.update(c)
got = h.hexdigest()
assert got == "${EXPECTED_CKPT_SHA}", f"SHA-256 mismatch: {got} != ${EXPECTED_CKPT_SHA}"
print(f"[ok] sudoku.pth verified SHA-256={got}")
PYEOF

# 3. Build official Sudoku-Extreme dataset (1,000 puzzles x 1,000 augs) from exact pinned revision
DATA_DIR="${EBR_DIR}/data/sudoku-extreme-1k-aug-1000"
if [ ! -f "${DATA_DIR}/train/dataset.json" ] || [ ! -f "${DATA_DIR}/test/dataset.json" ]; then
  python3 -m dataset.build_sudoku_dataset \
    --output-dir "${DATA_DIR}" \
    --subsample-size 1000 \
    --num-aug 1000
fi
echo "[ok] Sudoku-Extreme dataset ready at ${DATA_DIR}"

# Ensure HF bank dataset repo exists
python3 - <<PYEOF
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id="${HF_BANK_REPO}", repo_type="dataset", exist_ok=True, private=False)
print("[ok] HF bank repo ready:", "${HF_BANK_REPO}")
PYEOF

# Helper to upload directory/file to HF without printing token
bank_file() {
  local local_path="$1"
  local remote_path="$2"
  python3 - "${local_path}" "${remote_path}" <<PYEOF
import hashlib, os, sys
from pathlib import Path
from huggingface_hub import HfApi

lp, rp = Path(sys.argv[1]), sys.argv[2]
h = hashlib.sha256()
with lp.open("rb") as f:
    for c in iter(lambda: f.read(1 << 20), b""):
        h.update(c)
api = HfApi(token=os.environ["HF_TOKEN"])
info = api.upload_file(
    path_or_fileobj=str(lp),
    path_in_repo=rp,
    repo_id="${HF_BANK_REPO}",
    repo_type="dataset",
    commit_message=f"EBR-REPRO-01 bank {rp} (sha256={h.hexdigest()[:16]})",
)
print(f"[banked] {rp} sha256={h.hexdigest()} oid={getattr(info, 'oid', '')}")
PYEOF
}

# 4. PHASE A — Official Released Checkpoint Full 16-Shard Evaluation (N=1, N=5, N=8)
if [ "${RUN_PHASE_A}" = "1" ]; then
  echo "=== [PHASE A] Running official 16-shard evaluation of released sudoku.pth ==="
  PHASE_A_OUT="${EVAL_ROOT}/phase_a_released_16shards"
  mkdir -p "${PHASE_A_OUT}"
  bash scripts/eval.sh sudoku "${EBR_DIR}/checkpoints/sudoku-extreme/sudoku.pth" "${PHASE_A_OUT}"
  python3 - "${PHASE_A_OUT}" <<PYEOF
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
summary_files = sorted(out.glob("**/*.json"))
print("[PHASE A] JSON outputs:", [str(p) for p in summary_files])
for p in summary_files:
    if "merged" in p.name or "summary" in p.name or "results" in p.name:
        print(f"--- {p.name} ---")
        print(p.read_text()[:2000])
PYEOF
  for jf in "${PHASE_A_OUT}"/*.json; do
    [ -f "$jf" ] && bank_file "$jf" "${HF_BANK_PREFIX}/phase_a/$(basename "$jf")"
  done
fi

# 5. PHASE B — Faithful Random-Init Native EBR Training (global_batch_size=768, 60K steps, 5K checkpoints)
if [ "${RUN_PHASE_B}" = "1" ]; then
  echo "=== [PHASE B] Faithful Native EBR Pretraining (cfg=train/${TRAIN_CFG}, seed=${SEED}, global_batch_size=768, 60K steps) ==="
  export WANDB_MODE=disabled
  export OUTPUT_ROOT="${OUT_ROOT}"
  RUN_NAME="ebr_repro01_phaseb_${TRAIN_CFG}_s${SEED}"

  # Background watcher to bank every new 5K checkpoint + metrics.jsonl incrementally
  if [ "${BANK_EVERY_5K}" = "1" ]; then
    (
      declare -A UPLOADED
      while true; do
        sleep 60
        for ckpt in "${OUT_ROOT}"/*/*/*/checkpoints/step_*.pth; do
          [ -f "$ckpt" ] || continue
          if [ -z "${UPLOADED[$ckpt]+x}" ]; then
            bn="$(basename "$ckpt")"
            bank_file "$ckpt" "${HF_BANK_PREFIX}/phase_b/checkpoints/${bn}" || true
            run_dir="$(dirname "$(dirname "$ckpt")")"
            [ -f "${run_dir}/metrics.jsonl" ] && bank_file "${run_dir}/metrics.jsonl" "${HF_BANK_PREFIX}/phase_b/metrics.jsonl" || true
            [ -f "${run_dir}/all_config.yaml" ] && bank_file "${run_dir}/all_config.yaml" "${HF_BANK_PREFIX}/phase_b/all_config.yaml" || true
            UPLOADED[$ckpt]=1
          fi
        done
      done
    ) &
    WATCHER_PID=$!
    trap 'kill "${WATCHER_PID}" 2>/dev/null || true' EXIT
  fi

  # Exact official paper recipe: d=256, ~1.78M params, 2 attn blocks, global_batch_size=768, 60K steps,
  # 4 training segments, K=2 forward SXM, 7-step truncated diff, Muon hidden + AdamW remaining + EMA=0.999,
  # native stablemax + convergence_loss_weight=0.75, ZERO extra BPD/contrastive losses!
  python3 -u pretrain.py "train/${TRAIN_CFG}" \
    "seed=${SEED}" \
    "run_name=${RUN_NAME}" \
    "dataset.data_path=${DATA_DIR}" \
    "global_batch_size=768" \
    "max_steps=60000" \
    "checkpoint_interval_steps=5000"

  [ -n "${WATCHER_PID:-}" ] && kill "${WATCHER_PID}" 2>/dev/null || true

  # Locate final 60K checkpoint and bank + run official 16-shard evaluation (N=1, N=5, N=8)
  FINAL_CKPT="$(ls -1t "${OUT_ROOT}"/*/*/*/checkpoints/step_*.pth | head -n 1)"
  RUN_DIR="$(dirname "$(dirname "${FINAL_CKPT}")")"
  echo "[PHASE B] Final checkpoint: ${FINAL_CKPT}"
  bank_file "${FINAL_CKPT}" "${HF_BANK_PREFIX}/phase_b/checkpoints/$(basename "${FINAL_CKPT}")"
  [ -f "${RUN_DIR}/metrics.jsonl" ] && bank_file "${RUN_DIR}/metrics.jsonl" "${HF_BANK_PREFIX}/phase_b/metrics.jsonl"
  [ -f "${RUN_DIR}/all_config.yaml" ] && bank_file "${RUN_DIR}/all_config.yaml" "${HF_BANK_PREFIX}/phase_b/all_config.yaml"

  echo "=== [PHASE B EVAL] Running official 16-shard evaluation on final Phase B checkpoint ==="
  PHASE_B_EVAL="${EVAL_ROOT}/phase_b_final_16shards"
  mkdir -p "${PHASE_B_EVAL}"
  bash scripts/eval.sh sudoku "${FINAL_CKPT}" "${PHASE_B_EVAL}"
  for jf in "${PHASE_B_EVAL}"/*.json; do
    [ -f "$jf" ] && bank_file "$jf" "${HF_BANK_PREFIX}/phase_b_eval/$(basename "$jf")"
  done
fi

echo "=== [EBR-REPRO-01 Silico] COMPLETE ==="
