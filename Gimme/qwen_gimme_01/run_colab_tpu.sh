#!/usr/bin/env bash
set -euo pipefail

# Straight-through, fail-closed Google Colab TPU v5e-1 launcher for QWEN-GIMME-01 (Qwen3.5-0.8B).
# Preserves Colab's preinstalled torch + torch_xla + libtpu stack untouched.
# Execution flow:
#   [1/6] Verify package SHA256SUMS.json & run fast CPU invariant tests
#   [2/6] Verify TPU v5e-1 backend (torch_xla / torch_tpu) and >= 12 GB free storage
#   [3/6] Stage & SHA-256 verify pinned Qwen/Qwen3.5-0.8B (1.75 GB, read-only) + 10M data pack (7.49 MB)
#   [4/6] Phase G_INF: inference-only qualification gate on TPU v5e-1 (fail-closed)
#   [5/6] Short 3-arm TPU smoke test (Q0, Q1, Q2; verifies single XLA compile & 16 GB HBM fit)
#   [6/6] Matched 10M-position SFT comparison (Q0 -> Q1 -> Q2; --resume enabled), banking every
#         completed 1.50 GB BF16 checkpoint to persistent OUT_DIR (e.g. Google Drive).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIMME_PARENT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${GIMME_PARENT}:${PYTHONPATH:-}"
export XLA_USE_BF16="${XLA_USE_BF16:-0}"
export PJRT_DEVICE="${PJRT_DEVICE:-TPU}"

MODE="full"                 # offline_smoke | qualify_only | smoke_only | full
HARD_TPU_HOURS="${HARD_TPU_HOURS:-10.0}"
MAX_POSITIONS="${MAX_POSITIONS:-10000384}"
SEED="${SEED:-20261223}"
ARMS="${ARMS:-Q0,Q1,Q2}"
OPTIMIZER="${OPTIMIZER:-adamw_bf16_kahan}"
MICRO_BS="${MICRO_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-2.0e-5}"
DISABLE_DIAGNOSTICS="0"
STAGE_ROOT="${QWEN_GIMME_STAGE_ROOT:-/content/qwen_gimme_01_stage}"
OUT_DIR="${QWEN_GIMME_OUT_DIR:-/content/drive/MyDrive/qwen_gimme_01_tpu_artifacts}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --hard-tpu-hours) HARD_TPU_HOURS="$2"; shift 2 ;;
    --max-positions) MAX_POSITIONS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --optimizer) OPTIMIZER="$2"; shift 2 ;;
    --micro-batch-size) MICRO_BS="$2"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --disable-diagnostics) DISABLE_DIAGNOSTICS="1"; shift ;;
    --stage-root) STAGE_ROOT="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "ERROR: unknown flag $1" >&2; exit 2 ;;
  esac
done

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

mkdir -p "$OUT_DIR" "$STAGE_ROOT"
LOG_FILE="$OUT_DIR/run_colab_tpu.log"
exec > >(tee -a "$LOG_FILE") 2>&1

save_failure_receipt() {
  local rc="$1"
  local stage="$2"
  "$PYTHON_BIN" - "$OUT_DIR/failure_receipt.json" "$rc" "$stage" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "schema": "QWEN-GIMME-01/failure_receipt/v1",
    "exit_code": int(sys.argv[2]),
    "failed_stage": sys.argv[3],
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stop_reason": f"fail_closed_setup_or_gate_error_at_{sys.argv[3]}",
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

echo "=== [1/6] Running CPU invariant tests & SHA256SUMS.json verification ==="
if ! "$PYTHON_BIN" -m pytest -q "$SCRIPT_DIR/test_qwen_gimme_01.py"; then
  save_failure_receipt 2 "step1_cpu_invariants"
  exit 2
fi

if [[ "$MODE" == "offline_smoke" ]]; then
  "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase qualify \
    --model-path TINY_24L_FIXTURE \
    --revision none \
    --profile 0.8b_24l \
    --dtype float32 \
    --device cpu \
    --seq-len 32 \
    --out-dir "$OUT_DIR"
  echo "[DONE] Offline 24L smoke passed -> $OUT_DIR/qualify_receipt.json"
  exit 0
fi

echo "=== [2/6] Verifying Colab TPU v5e backend and storage (>= 12 GB free) ==="
if ! "$PYTHON_BIN" - "$OUT_DIR/tpu_env_receipt.json" <<'PY'
import json, platform, sys
from pathlib import Path
import torch, transformers, safetensors
from qwen_gimme_01.tpu_backend import resolve_backend

be = resolve_backend("auto")
if not be.is_tpu:
    print(f"ERROR: Expected Colab TPU (torch_xla/torch_tpu), detected {be.kind} ({be.device_name}).", file=sys.stderr)
    print("Set Colab Runtime -> Change runtime type -> TPU v5e-1 and retry.", file=sys.stderr)
    raise SystemExit(2)

# Quick MXU matmul check on TPU HBM
a = torch.randn((512, 512), dtype=torch.bfloat16, device=be.device)
c = (a @ a).sum()
from qwen_gimme_01.tpu_backend import sync_device
sync_device(be)
_ = float(c.item())

rec = {
    "schema": "QWEN-GIMME-01/tpu_env_receipt/v1",
    "backend": be.kind,
    "device": str(be.device),
    "device_name": be.device_name,
    "world_size": be.world_size,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "safetensors": safetensors.__version__,
    "python": platform.python_version(),
}
Path(sys.argv[1]).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(rec, indent=2))
PY
then
  save_failure_receipt 2 "step2_tpu_check"
  exit 2
fi

FREE_GB=$(df -BG "$STAGE_ROOT" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "[storage] Free space at $STAGE_ROOT: ${FREE_GB} GB (minimum required: 12 GB)"
if [[ "${FREE_GB:-0}" -lt 12 ]]; then
  echo "ERROR: Insufficient free storage (${FREE_GB} GB < 12 GB)." >&2
  save_failure_receipt 2 "step2_insufficient_storage"
  exit 2
fi

echo "=== [3/6] Staging & SHA-256 verifying Qwen/Qwen3.5-0.8B (1.75 GB) + 10M data pack (7.49 MB) ==="
MODEL_DIR="$STAGE_ROOT/qwen35_08b_readonly"
DATA_STAGE_DIR="$STAGE_ROOT/data_pack"
if ! "$PYTHON_BIN" -u -m qwen_gimme_01.validate_inputs \
    --manifest "$SCRIPT_DIR/DATA_WEIGHT_MANIFEST.json" \
    --model-dir "$MODEL_DIR" \
    --data-dir "$DATA_STAGE_DIR" \
    --out-json "$OUT_DIR/staging_verification_receipt.json"; then
  save_failure_receipt 2 "step3_staging_verification"
  exit 2
fi
chmod -R a-w "$MODEL_DIR" || true
UNPACKED_DATA="$DATA_STAGE_DIR/unpacked"

echo "=== [4/6] Phase G_INF: Inference-only qualification gate on Qwen/Qwen3.5-0.8B (TPU v5e) ==="
if ! "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase qualify \
    --model-path "$MODEL_DIR" \
    --revision none \
    --profile 0.8b_24l \
    --dtype bfloat16 \
    --device auto \
    --xla-delta-rule \
    --seq-len 1024 \
    --local-files-only \
    --skip-export-check \
    --out-dir "$OUT_DIR"; then
  save_failure_receipt 2 "step4_g_inf_qualify"
  exit 2
fi

if [[ "$MODE" == "qualify_only" ]]; then
  echo "[DONE] qualify_only passed -> $OUT_DIR/qualify_receipt.json"
  exit 0
fi

DIAG_FLAG=()
if [[ "$DISABLE_DIAGNOSTICS" == "1" ]]; then
  DIAG_FLAG+=(--disable-diagnostics)
fi

echo "=== [5/6] Short 3-arm TPU smoke test (Q0, Q1, Q2; fail-closed) ==="
SMOKE_DIR="$OUT_DIR/smoke_run"
if ! "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase smoke \
    --model-path "$MODEL_DIR" \
    --revision none \
    --profile 0.8b_24l \
    --tokenizer-path "$MODEL_DIR" \
    --data-dir "$UNPACKED_DATA" \
    --sft-npz "$UNPACKED_DATA/sft_10m_qwen35.npz" \
    --arms "$ARMS" \
    --dtype bfloat16 \
    --device auto \
    --optimizer "$OPTIMIZER" \
    --xla-delta-rule \
    --seed "$SEED" \
    --micro-batch-size "$MICRO_BS" \
    --grad-accum 2 \
    --lr "$LR" \
    --eval-max-items 16 \
    --hard-tpu-hours 0.5 \
    --log-every 1 \
    --local-files-only \
    --no-bank-checkpoint \
    "${DIAG_FLAG[@]}" \
    --out-dir "$SMOKE_DIR"; then
  save_failure_receipt 2 "step5_tpu_smoke"
  exit 2
fi

if [[ "$MODE" == "smoke_only" ]]; then
  echo "[DONE] smoke_only passed -> $SMOKE_DIR/SILICO_RUN_REPORT.md"
  exit 0
fi

echo "=== [6/6] Matched 10M-position SFT (Q0 -> Q1 -> Q2; resume enabled; cap=${HARD_TPU_HOURS}h) ==="
"$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
  --phase sft \
  --model-path "$MODEL_DIR" \
  --revision none \
  --profile 0.8b_24l \
  --tokenizer-path "$MODEL_DIR" \
  --data-dir "$UNPACKED_DATA" \
  --sft-npz "$UNPACKED_DATA/sft_10m_qwen35.npz" \
  --arms "$ARMS" \
  --dtype bfloat16 \
  --device auto \
  --optimizer "$OPTIMIZER" \
  --xla-delta-rule \
  --seed "$SEED" \
  --max-positions "$MAX_POSITIONS" \
  --micro-batch-size "$MICRO_BS" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --hard-tpu-hours "$HARD_TPU_HOURS" \
  --min-tok-per-s-floor 500.0 \
  --log-every 10 \
  --resume \
  --local-files-only \
  "${DIAG_FLAG[@]}" \
  --out-dir "$OUT_DIR"

echo "=== Writing artifact SHA256SUMS.json ==="
"$PYTHON_BIN" - "$OUT_DIR" <<'PY'
import hashlib, json, sys
from pathlib import Path
art = Path(sys.argv[1])
sums = {}
for p in sorted(art.rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS.json" and not p.name.endswith(".safetensors"):
        sums[p.relative_to(art).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
(art / "SHA256SUMS.json").write_text(
    json.dumps({"schema": "QWEN-GIMME-01/colab_tpu_artifacts_sha256/v1", "files": sums}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

if [[ -f "$OUT_DIR/SILICO_RUN_REPORT.md" ]]; then
  cat "$OUT_DIR/SILICO_RUN_REPORT.md"
fi
