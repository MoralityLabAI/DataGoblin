#!/usr/bin/env bash
set -euo pipefail

# Straight-through, fail-closed Silico H100 80GB launch script for QWEN-GIMME-01.
# Execution flow:
#   [1/6] Verify package SHA256SUMS.json & run fast CPU invariant tests
#   [2/6] Check GPU & disk storage requirements (fail-closed if insufficient)
#   [3/6] Stage & SHA-256 verify pinned Qwen/Qwen3.5-4B weights (read-only) + 10M SFT/eval pack
#   [4/6] Phase G_INF: inference-only qualification gate on real 4B weights (fail-closed)
#   [5/6] Short 3-arm smoke test (Q0, Q1, Q2; banks smoke checkpoints; fail-closed)
#   [6/6] Matched 10M-position SFT comparison (Q0, Q1, Q2) under hard 10 H100-hour ceiling,
#         banking every completed checkpoint, writing SILICO_RUN_REPORT.md + artifact SHA256SUMS.json.
#
# Never edits base weights, never opens confirm_sealed [64001..64128], never retries blindly on failure.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIMME_PARENT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${GIMME_PARENT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODE="full"                 # offline_smoke | qualify_only | smoke_only | full
HARD_H100_HOURS="${HARD_H100_HOURS:-10.0}"
MAX_POSITIONS="${MAX_POSITIONS:-10000384}"
SEED="${SEED:-20261223}"
ARMS="${ARMS:-Q0,Q1,Q2}"
MICRO_BS="${MICRO_BS:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
LR="${LR:-1.5e-5}"
DISABLE_DIAGNOSTICS="0"
STAGE_ROOT="${QWEN_GIMME_STAGE_ROOT:-/work/qwen_gimme_01_stage}"
OUT_DIR="${SILICO_EXPERIMENT_ARTIFACTS_DIR:-/work/qwen_gimme_01_artifacts}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --hard-h100-hours) HARD_H100_HOURS="$2"; shift 2 ;;
    --max-positions) MAX_POSITIONS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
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
LOG_FILE="$OUT_DIR/run_silico.log"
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

echo "=== [1/6] Verifying package SHA256SUMS.json and running fast CPU invariant tests ==="
if ! "$PYTHON_BIN" -m pytest -q "$SCRIPT_DIR/test_qwen_gimme_01.py"; then
  save_failure_receipt 2 "step1_cpu_invariants"
  exit 2
fi

if [[ "$MODE" == "offline_smoke" ]]; then
  echo "=== [OFFLINE SMOKE] Running tiny 32-layer CPU end-to-end qualification ==="
  "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase qualify \
    --model-path TINY_32L_FIXTURE \
    --revision none \
    --dtype float32 \
    --device cpu \
    --seq-len 32 \
    --out-dir "$OUT_DIR"
  echo "[DONE] Offline smoke passed -> $OUT_DIR/qualify_receipt.json"
  exit 0
fi

echo "=== [2/6] Verifying GPU (H100 80GB assumption) and storage headroom (>= 45 GB free) ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi missing; refusing to burn metered allocation on CPU." >&2
  save_failure_receipt 2 "step2_no_gpu"
  exit 2
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

FREE_GB=$(df -BG "$STAGE_ROOT" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "[storage] Free space at $STAGE_ROOT: ${FREE_GB} GB (minimum required: 45 GB for 9.3 GB base + 3x 8.4 GB banked checkpoints + logs)"
if [[ "${FREE_GB:-0}" -lt 45 ]]; then
  echo "ERROR: Insufficient free storage (${FREE_GB} GB < 45 GB). Stopping before downloads." >&2
  save_failure_receipt 2 "step2_insufficient_storage"
  exit 2
fi

# Verify Python stack (including optional flash-linear-attention Triton kernel check)
"$PYTHON_BIN" - "$OUT_DIR/env_receipt.json" <<'PY'
import json, platform, sys
from pathlib import Path
import torch, transformers, safetensors
if not torch.cuda.is_available():
    print("ERROR: torch.cuda.is_available() is False", file=sys.stderr)
    raise SystemExit(2)
props = torch.cuda.get_device_properties(0)
vram_mib = props.total_memory // (1024 * 1024)
if vram_mib < 70000:
    print(f"ERROR: GPU VRAM {vram_mib} MiB < 70,000 MiB required for full-weight 4B SFT.", file=sys.stderr)
    raise SystemExit(2)
try:
    import fla
    fla_ver = getattr(fla, "__version__", "installed")
except Exception:
    fla_ver = "missing_pytorch_fallback"
rec = {
    "schema": "QWEN-GIMME-01/env_receipt/v1",
    "gpu_name": props.name,
    "vram_mib": vram_mib,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "safetensors": safetensors.__version__,
    "flash_linear_attention": fla_ver,
    "python": platform.python_version(),
}
Path(sys.argv[1]).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(rec))
PY

echo "=== [3/6] Staging & SHA-256 verifying pinned Qwen/Qwen3.5-4B weights and 10M data pack ==="
MODEL_DIR="$STAGE_ROOT/qwen35_4b_readonly"
DATA_STAGE_DIR="$STAGE_ROOT/data_pack"
if ! "$PYTHON_BIN" -u -m qwen_gimme_01.validate_inputs \
    --manifest "$SCRIPT_DIR/DATA_WEIGHT_MANIFEST.json" \
    --model-dir "$MODEL_DIR" \
    --data-dir "$DATA_STAGE_DIR" \
    --out-json "$OUT_DIR/staging_verification_receipt.json"; then
  echo "ERROR: Weight/data staging or SHA-256 verification failed. Stopping cleanly." >&2
  save_failure_receipt 2 "step3_staging_verification"
  exit 2
fi
# Lock original base checkpoint directory read-only so it is preserved unmodified.
chmod -R a-w "$MODEL_DIR" || true
UNPACKED_DATA="$DATA_STAGE_DIR/unpacked"

echo "=== [4/6] Phase G_INF: Inference-only qualification gate on unmodified Qwen/Qwen3.5-4B ==="
if ! "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase qualify \
    --model-path "$MODEL_DIR" \
    --revision none \
    --dtype bfloat16 \
    --device cuda \
    --seq-len 1024 \
    --local-files-only \
    --skip-export-check \
    --out-dir "$OUT_DIR"; then
  echo "ERROR: Phase G_INF failed on Qwen3.5-4B. Stopping before any SFT compute." >&2
  save_failure_receipt 2 "step4_g_inf_qualify"
  exit 2
fi

if [[ "$MODE" == "qualify_only" ]]; then
  echo "[DONE] qualify_only completed -> $OUT_DIR/qualify_receipt.json"
  exit 0
fi

DIAG_FLAG=()
if [[ "$DISABLE_DIAGNOSTICS" == "1" ]]; then
  DIAG_FLAG+=(--disable-diagnostics)
fi

echo "=== [5/6] Short 3-arm smoke test (fail-closed before committing to 10M tranche) ==="
SMOKE_DIR="$OUT_DIR/smoke_run"
if ! "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase smoke \
    --model-path "$MODEL_DIR" \
    --revision none \
    --tokenizer-path "$MODEL_DIR" \
    --data-dir "$UNPACKED_DATA" \
    --sft-npz "$UNPACKED_DATA/sft_10m_qwen35.npz" \
    --arms "$ARMS" \
    --dtype bfloat16 \
    --device cuda \
    --seed "$SEED" \
    --micro-batch-size "$MICRO_BS" \
    --grad-accum 2 \
    --lr "$LR" \
    --eval-max-items 16 \
    --hard-h100-hours 0.5 \
    --local-files-only \
    --no-bank-checkpoint \
    "${DIAG_FLAG[@]}" \
    --out-dir "$SMOKE_DIR"; then
  echo "ERROR: Short 3-arm smoke test failed. Stopping before 10M SFT tranche." >&2
  save_failure_receipt 2 "step5_short_smoke"
  exit 2
fi

if [[ "$MODE" == "smoke_only" ]]; then
  echo "[DONE] smoke_only completed -> $SMOKE_DIR/SILICO_RUN_REPORT.md"
  exit 0
fi

echo "=== [6/6] Matched 10M-position SFT comparison (Q0, Q1, Q2; hard ceiling=${HARD_H100_HOURS} H100-h) ==="
HARD_SECS=$(awk -v h="$HARD_H100_HOURS" 'BEGIN { printf "%d", h * 3600 }')
set +e
timeout --signal=TERM --kill-after=60 "$HARD_SECS" \
  "$PYTHON_BIN" -u -m qwen_gimme_01.run_experiment \
    --phase sft \
    --model-path "$MODEL_DIR" \
    --revision none \
    --tokenizer-path "$MODEL_DIR" \
    --data-dir "$UNPACKED_DATA" \
    --sft-npz "$UNPACKED_DATA/sft_10m_qwen35.npz" \
    --arms "$ARMS" \
    --dtype bfloat16 \
    --device cuda \
    --seed "$SEED" \
    --max-positions "$MAX_POSITIONS" \
    --micro-batch-size "$MICRO_BS" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --hard-h100-hours "$HARD_H100_HOURS" \
    --min-tok-per-s-floor 800.0 \
    --local-files-only \
    "${DIAG_FLAG[@]}" \
    --out-dir "$OUT_DIR"
RUN_RC=$?
set -e

echo "=== Writing artifact SHA256SUMS.json (rc=$RUN_RC) ==="
"$PYTHON_BIN" - "$OUT_DIR" "$RUN_RC" <<'PY'
import hashlib, json, sys
from pathlib import Path
art = Path(sys.argv[1])
rc = int(sys.argv[2])
sums = {}
for p in sorted(art.rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS.json" and not p.name.endswith(".safetensors"):
        sums[p.relative_to(art).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
(art / "SHA256SUMS.json").write_text(
    json.dumps({"schema": "QWEN-GIMME-01/silico_artifacts_sha256/v1", "run_rc": rc, "files": sums}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

if [[ -f "$OUT_DIR/SILICO_RUN_REPORT.md" ]]; then
  cat "$OUT_DIR/SILICO_RUN_REPORT.md"
fi
exit "$RUN_RC"
