#!/usr/bin/env bash
# Straight-through Colab A100 launcher for QWEN-GIMME-02 (runs immediately after Round 1 on SAME held A100!)
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/DataGoblin}"
R1_ARTIFACTS_DIR="${R1_ARTIFACTS_DIR:-/content/drive/MyDrive/qwen_gimme_01_tpu_artifacts}"
R2_OUT_DIR="${R2_OUT_DIR:-/content/drive/MyDrive/qwen_gimme_02_artifacts}"
R2_DATA_CACHE="${R2_DATA_CACHE:-/content/qwen_gimme_02_data}"
R2_DRIVE_DATA_DIR="${R2_DRIVE_DATA_DIR:-/content/drive/MyDrive/qwen_gimme_02_data}"
R2_HF_DATASET_REPO="${R2_HF_DATASET_REPO:-AlephFunk/qwen-gimme-02-data-v1}"
R2_HF_DATASET_REV="${R2_HF_DATASET_REV:-9908ea6dc3e23d4a74f57304408ab655313d90af}"

# Timestamp when the 24h Colab A100 allocation started (override if needed; default 2026-12-24 08:45 +08:00)
ALLOCATION_START_EPOCH="${ALLOCATION_START_EPOCH:-1798073100}"
ALLOCATION_TOTAL_HOURS="${ALLOCATION_TOTAL_HOURS:-24.0}"
EVAL_RESERVE_HOURS="${EVAL_RESERVE_HOURS:-3.0}"
STAGE2_POSITIONS="${STAGE2_POSITIONS:-70000640}"
STAGE3_POSITIONS="${STAGE3_POSITIONS:-100000768}"

mkdir -p "${R2_OUT_DIR}" "${R2_DATA_CACHE}"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export R2_DATA_CACHE R2_DRIVE_DATA_DIR R2_HF_DATASET_REPO R2_HF_DATASET_REV

echo "=== [1/3] Stage & SHA-256 verify Round-2 dataset packs (Drive-first or ${R2_HF_DATASET_REPO}@${R2_HF_DATASET_REV}) ==="
python3 - <<'PY'
import hashlib, json, os, shutil
from pathlib import Path

repo = os.environ["R2_HF_DATASET_REPO"]
rev = os.environ["R2_HF_DATASET_REV"]
cache = Path(os.environ["R2_DATA_CACHE"])
drive_dir = Path(os.environ["R2_DRIVE_DATA_DIR"])
manifest = json.loads(Path("Gimme/qwen_gimme_02/DATA_MANIFEST_R2.json").read_text(encoding="utf-8"))

for key, info in manifest["sft_stage_packs"].items():
    fname = info["filename"]
    exp_sha = info["sha256"]
    local_p = cache / fname
    drive_p = drive_dir / fname
    if not local_p.exists():
        if drive_p.exists():
            shutil.copy2(drive_p, local_p)
        else:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=repo, repo_type="dataset", filename=fname, revision=rev, local_dir=str(cache))
    h = hashlib.sha256()
    with local_p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != exp_sha:
        raise RuntimeError(f"SHA-256 mismatch for {fname}: expected={exp_sha} actual={actual}")
    print(f"VERIFIED {fname}: {actual[:16]} ({local_p.stat().st_size:,} bytes)", flush=True)
PY

echo "=== [2/3] Offline unit tests for QWEN-GIMME-02 ==="
pytest -q Gimme/qwen_gimme_02/test_qwen_gimme_02.py

TOKENIZER_PATH="${TOKENIZER_PATH:-/content/qwen_gimme_01_stage/qwen35_08b_readonly}"
LOCAL_ONLY_FLAG="--local-files-only"
if [[ ! -d "${TOKENIZER_PATH}" ]]; then
  TOKENIZER_PATH="Qwen/Qwen3.5-0.8B"
  LOCAL_ONLY_FLAG=""
fi

DELTA_RULE_FLAG="--xla-delta-rule"
if python3 -c "from fla.ops.gated_delta_rule import chunk_gated_delta_rule" >/dev/null 2>&1; then
  DELTA_RULE_FLAG="--no-xla-delta-rule"
  echo "[kernel] Detected Triton fla-core -> using native fused Triton GatedDeltaNet (${DELTA_RULE_FLAG})"
else
  echo "[kernel] fla-core not installed -> falling back to pure-PyTorch Schur kernel (${DELTA_RULE_FLAG})"
fi

echo "=== [3/3] Launch QWEN-GIMME-02 2x2 Factorial + Staged Deepening (strict 3.0h eval reserve) ==="
python3 -u -m Gimme.qwen_gimme_02.run_gimme_02 \
  --r1-artifacts-dir "${R1_ARTIFACTS_DIR}" \
  --r1-data-dir "${REPO_DIR}/Gimme/qwen_gimme_01/data" \
  --r2-eval-jsonl "${REPO_DIR}/Gimme/qwen_gimme_02/data/eval_r2_fresh_suite.jsonl" \
  --stage1-npz "${R2_DATA_CACHE}/sft_r2_stage1_20m_gimme_pure.npz" \
  --stage2-npz "${R2_DATA_CACHE}/sft_r2_stage2_70m_specialist15.npz" \
  --stage3-npz "${R2_DATA_CACHE}/sft_r2_stage3_100m_specialist15.npz" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --out-dir "${R2_OUT_DIR}" \
  --device cuda \
  --dtype bfloat16 \
  ${DELTA_RULE_FLAG} \
  --micro-batch-size 16 \
  --grad-accum 2 \
  --lr 1.5e-5 \
  --lambda-bpd 0.02 \
  --stage2-positions "${STAGE2_POSITIONS}" \
  --stage3-positions "${STAGE3_POSITIONS}" \
  --allocation-start-epoch "${ALLOCATION_START_EPOCH}" \
  --allocation-total-hours "${ALLOCATION_TOTAL_HOURS}" \
  --eval-reserve-hours "${EVAL_RESERVE_HOURS}" \
  --resume \
  ${LOCAL_ONLY_FLAG} \
  2>&1 | tee -a "${R2_OUT_DIR}/qwen_gimme_02.log"
