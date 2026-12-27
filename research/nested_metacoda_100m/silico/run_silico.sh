#!/usr/bin/env bash
set -euo pipefail

# Straight-through Silico GPU entrypoint for the Nested Meta-Coda Tournament (NMC-100M-PREREG-01).
# Supports BOTH screening (100m_param = 100,288,640 params) and 1B replication (1b_aleph = 1,018,226,688 params):
#   --preset 1b_aleph (or 100m_param)   REQUIRED or via NMC_PRESET (defaults to 100m_param for backwards compat)
#   --stage 10m | continue60m | full60m
#   --arms  comma-separated list (e.g. a2,flat_matched,nested_generic_aux,nested_bpd_metacoda for 4-arm 1B replication)
#   --expected-params <int>             Optional fail-closed assertion against actual unique_parameter_count()

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOURN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="gpu"
PRESET="${NMC_PRESET:-100m_param}"
EXPECTED_PARAMS="${NMC_EXPECTED_PARAMS:-}"
LR_PRETRAIN="${NMC_LR_PRETRAIN:-}"
STAGE="${NMC_STAGE:-10m}"
HARD_LIMIT_S="${HARD_LIMIT_S:-}"
WORKERS="auto"
PRETRAIN_TOKENS="${NMC_PRETRAIN_TOKENS:-}"
PRETRAIN_START_PACK="${NMC_PRETRAIN_START_PACK:-}"
LR_TOTAL_TOKENS="${NMC_LR_TOTAL_TOKENS:-60000000}"
RESUME_PRETRAIN_DIR="${NMC_RESUME_PRETRAIN_DIR:-}"
SAVE_PRETRAIN_RESUME="1"
SEEDS="${NMC_SEEDS:-20261223,20261224}"
ARMS="${NMC_ARMS:-direct,a2,flat_matched,nested_ce,nested_generic_aux,nested_bpd_metacoda,nested_shuffled_credit}"
DATA_DIR="${NMC_DATA_DIR:-/inputs/nmc_data}"
TARBALL_PATH="${NMC_TARBALL_PATH:-}"
OUT_DIR_OVERRIDE=""
AUTO_FETCH="1"
SAVE_CHECKPOINTS="0"
EVALMATH_COMMIT="3f79deadc4aa94baecdbb49031e701ca63289d19"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"; shift 2 ;;
    --preset)
      PRESET="$2"; shift 2 ;;
    --expected-params)
      EXPECTED_PARAMS="$2"; shift 2 ;;
    --lr-pretrain)
      LR_PRETRAIN="$2"; shift 2 ;;
    --stage)
      STAGE="$2"; shift 2 ;;
    --hard-limit-s)
      HARD_LIMIT_S="$2"; shift 2 ;;
    --workers)
      WORKERS="$2"; shift 2 ;;
    --pretrain-tokens)
      PRETRAIN_TOKENS="$2"; shift 2 ;;
    --pretrain-start-pack)
      PRETRAIN_START_PACK="$2"; shift 2 ;;
    --lr-total-tokens)
      LR_TOTAL_TOKENS="$2"; shift 2 ;;
    --resume-pretrain-dir)
      RESUME_PRETRAIN_DIR="$2"; shift 2 ;;
    --no-save-pretrain-resume)
      SAVE_PRETRAIN_RESUME="0"; shift ;;
    --seeds)
      SEEDS="$2"; shift 2 ;;
    --arms)
      ARMS="$2"; shift 2 ;;
    --data-dir)
      DATA_DIR="$2"; shift 2 ;;
    --tarball)
      TARBALL_PATH="$2"; shift 2 ;;
    --out-dir)
      OUT_DIR_OVERRIDE="$2"; shift 2 ;;
    --no-auto-fetch)
      AUTO_FETCH="0"; shift ;;
    --save-checkpoints)
      SAVE_CHECKPOINTS="1"; shift ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

# Scale-aware default learning rate if not overridden
if [[ -z "$LR_PRETRAIN" ]]; then
  case "$PRESET" in
    1b_aleph)
      LR_PRETRAIN="2.5e-4" ;;
    *)
      LR_PRETRAIN="6e-4" ;;
  esac
fi

case "$STAGE" in
  10m)
    PRETRAIN_START_PACK="${PRETRAIN_START_PACK:-0}"
    PRETRAIN_TOKENS="${PRETRAIN_TOKENS:-8777728}"   # exact 4,286 Aleph-10M packs (4,284 aligned to bs=4)
    if [[ "$PRESET" == "1b_aleph" ]]; then
      HARD_LIMIT_S="${HARD_LIMIT_S:-5400}"
    else
      HARD_LIMIT_S="${HARD_LIMIT_S:-1800}"
    fi
    ;;
  continue60m)
    if [[ -z "$RESUME_PRETRAIN_DIR" ]]; then
      echo "ERROR: --stage continue60m requires --resume-pretrain-dir <stage1_pretrain_checkpoints>" >&2
      exit 2
    fi
    PRETRAIN_START_PACK="${PRETRAIN_START_PACK:--1}" # auto-read exact packs_completed from checkpoint
    PRETRAIN_TOKENS="${PRETRAIN_TOKENS:-60000000}"
    if [[ "$PRESET" == "1b_aleph" ]]; then
      HARD_LIMIT_S="${HARD_LIMIT_S:-21600}"
    else
      HARD_LIMIT_S="${HARD_LIMIT_S:-5400}"
    fi
    ;;
  full60m)
    PRETRAIN_START_PACK="${PRETRAIN_START_PACK:-0}"
    PRETRAIN_TOKENS="${PRETRAIN_TOKENS:-60000000}"
    if [[ "$PRESET" == "1b_aleph" ]]; then
      HARD_LIMIT_S="${HARD_LIMIT_S:-21600}"
    else
      HARD_LIMIT_S="${HARD_LIMIT_S:-5400}"
    fi
    ;;
  *)
    echo "ERROR: unknown --stage '$STAGE' (expected 10m | continue60m | full60m)" >&2
    exit 2 ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

if [[ -n "$OUT_DIR_OVERRIDE" ]]; then
  ARTIFACTS_DIR="$OUT_DIR_OVERRIDE"
elif [[ "$MODE" == "gpu" ]]; then
  if [[ -z "${SILICO_EXPERIMENT_ARTIFACTS_DIR:-}" ]]; then
    echo "ERROR: SILICO_EXPERIMENT_ARTIFACTS_DIR (or --out-dir) must be set in gpu mode." >&2
    exit 1
  fi
  ARTIFACTS_DIR="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
else
  ARTIFACTS_DIR="${SILICO_EXPERIMENT_ARTIFACTS_DIR:-/tmp/nmc_silico_smoke}"
fi

mkdir -p "$ARTIFACTS_DIR"
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/nmc_silico.XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

# Ensure minimal tokenizer wheel exists when running directly in a generic Silico PyTorch container.
if ! "$PYTHON_BIN" -c "import torch, numpy, tokenizers" >/dev/null 2>&1; then
  echo "[bootstrap] Installing missing lightweight dependency (tokenizers==0.23.2)..."
  "$PYTHON_BIN" -m pip install --no-cache-dir -q tokenizers==0.23.2
fi

# Resolve EvalMath (pre-baked at /opt/evalmath in Docker; shallow-fetched if running outside Docker).
EVALMATH_DIR="${EVALMATH_ROOT:-/opt/evalmath}"
if [[ ! -f "$EVALMATH_DIR/skills/evalmath-mechinterp-power/scripts/preflight.py" ]]; then
  EVALMATH_DIR="$WORK_TMP/evalmath"
  echo "[bootstrap] Fetching pinned EvalMath@${EVALMATH_COMMIT:0:7}..."
  git clone --no-checkout -q https://github.com/MoralityLabAI/EvalMath.git "$EVALMATH_DIR"
  git -C "$EVALMATH_DIR" fetch --depth 1 -q origin "$EVALMATH_COMMIT"
  git -C "$EVALMATH_DIR" checkout -q "$EVALMATH_COMMIT"
fi
export EVALMATH_ROOT="$EVALMATH_DIR"

echo "[1/5] Verifying preregistration SHA256SUMS.json, exact N_phys preset count, and fast CPU invariants..."
ACTUAL_PARAMS=$(
  "$PYTHON_BIN" - "$TOURN_ROOT" "$PRESET" "$EXPECTED_PARAMS" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
preset_name = sys.argv[2]
expected_raw = sys.argv[3].strip()

manifest = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
bad = []
for rel, expected in sorted(manifest["files"].items()):
    actual = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    if actual != expected:
        bad.append(f"{rel}: expected={expected} actual={actual}")
if bad:
    print("PREREG SHA256 MISMATCH:\n" + "\n".join(bad), file=sys.stderr)
    raise SystemExit(1)

sys.path.insert(0, str(root))
from model_nested import SharedCoreNestedLM, get_preset
p = get_preset(preset_name)
m = SharedCoreNestedLM(p, "direct")
n_phys = m.unique_parameter_count()
if expected_raw and int(expected_raw) != n_phys:
    print(f"PARAM COUNT MISMATCH for preset={preset_name}: expected={expected_raw} actual={n_phys}", file=sys.stderr)
    raise SystemExit(2)
print(n_phys)
PY
)
echo "================================================================================"
echo "  SCALE BANNER: PRESET=${PRESET} | N_PHYS=${ACTUAL_PARAMS} | STAGE=${STAGE} | TOKENS=${PRETRAIN_TOKENS}"
echo "  ARMS=${ARMS} | SEEDS=${SEEDS} | LR_PRETRAIN=${LR_PRETRAIN} | LR_HORIZON=${LR_TOTAL_TOKENS}"
echo "================================================================================"

if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  (cd "$TOURN_ROOT" && "$PYTHON_BIN" -m pytest -q silico/test_silico_kit.py test_tournament.py -k "not test_end_to_end_smoke")
else
  (cd "$TOURN_ROOT" && "$PYTHON_BIN" -c "
import test_tournament as t
t.test_exact_lsa_orders_and_visit_counts()
t.test_parameter_parity_and_step0_shared_init_identity()
t.test_equal_aux_budget_and_shuffled_credit_invariants()
t.test_counterfactual_state_tracking_and_seal_enforcement()
t.test_evalmath_templates_and_registration_consistency()
print('5/5 fast invariants passed (direct runner).')
")
fi

if [[ "$MODE" == "smoke" ]]; then
  echo "[2/5] Smoke mode: running tiny 7-arm end-to-end verification on CPU -> $ARTIFACTS_DIR"
  "$PYTHON_BIN" -u "$TOURN_ROOT/run_tournament.py" \
    --mode smoke \
    --preset tiny_smoke \
    --seeds 20261223 \
    --device cpu \
    --pretrain-steps 4 \
    --batch-size 2 \
    --grad-accum 2 \
    --seq-len 48 \
    --sft-roots 1 \
    --sft-epochs 1 \
    --eval-split nmc_smoke \
    --eval-roots 1 \
    --outer-depths 2,3 \
    --inner-depths 2 \
    --evalmath-root "$EVALMATH_ROOT" \
    --no-greedy \
    --out-dir "$ARTIFACTS_DIR"
  echo "[DONE] Smoke verification passed -> $ARTIFACTS_DIR/tournament_summary.json"
  exit 0
fi

echo "[2/5] Inspecting GPU & auto-tuning parallel workers (preset=${PRESET}, fixed eff_batch = 32,768 tok/step)..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found in gpu mode." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
GPU_INFO_JSON="$ARTIFACTS_DIR/silico_env_receipt.json"
read -r AUTO_WORKERS BATCH_SIZE GRAD_ACCUM < <(
  "$PYTHON_BIN" - "$TOURN_ROOT" "$GPU_INFO_JSON" "$WORKERS" "$SEEDS" "$ARMS" "$HARD_LIMIT_S" "$PRESET" "$ACTUAL_PARAMS" "$LR_PRETRAIN" "$STAGE" "$PRETRAIN_TOKENS" <<'PY'
import json, platform, subprocess, sys
from pathlib import Path
import torch

tourn_root = Path(sys.argv[1])
out_json = Path(sys.argv[2])
req_workers = sys.argv[3]
seeds_csv = sys.argv[4]
arms_csv = sys.argv[5]
hard_limit_s = int(sys.argv[6])
preset = sys.argv[7]
actual_params = int(sys.argv[8])
lr_pretrain = sys.argv[9]
stage = sys.argv[10]
pretrain_tokens = int(sys.argv[11])

if not torch.cuda.is_available():
    print("ERROR: torch.cuda.is_available() is False.", file=sys.stderr)
    raise SystemExit(1)

num_gpus = max(1, int(torch.cuda.device_count()))
props = torch.cuda.get_device_properties(0)
vram_mib = int(props.total_memory // (1024 * 1024))

if preset == "1b_aleph":
    # 1.018B FP32 master + AdamW + BF16 activations (grad_ckpt=True): ~24-28 GiB/worker
    if vram_mib >= 72000:
        w_per_gpu, bs, ga = 2, 2, 8
    elif vram_mib >= 38000:
        w_per_gpu, bs, ga = 1, 2, 8
    else:
        w_per_gpu, bs, ga = 1, 1, 16
else:
    # 100.3M FP32 master + AdamW + eval headroom (5x cap avoids 7-worker eval OOM on 80 GiB)
    if vram_mib >= 72000:
        w_per_gpu, bs, ga = 5, 4, 4
    elif vram_mib >= 44000:
        w_per_gpu, bs, ga = 4, 4, 4
    elif vram_mib >= 32000:
        w_per_gpu, bs, ga = 3, 4, 4
    elif vram_mib >= 20000:
        w_per_gpu, bs, ga = 2, 2, 8
    else:
        w_per_gpu, bs, ga = 1, 2, 8

n_cells = len([s for s in seeds_csv.split(",") if s.strip()]) * len([a for a in arms_csv.split(",") if a.strip()])
w_auto = max(1, min(n_cells, w_per_gpu * num_gpus))
w = w_auto if req_workers == "auto" else int(req_workers)
git_head = None
try:
    git_head = subprocess.check_output(
        ["git", "-C", str(tourn_root), "rev-parse", "HEAD"],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
except Exception:
    pass

receipt = {
    "schema": "NMC-100M-PREREG-01/silico_env_receipt/v2",
    "preset": preset,
    "unique_params_verified": actual_params,
    "lr_pretrain": lr_pretrain,
    "stage": stage,
    "pretrain_tokens": pretrain_tokens,
    "arms": [a.strip() for a in arms_csv.split(",") if a.strip()],
    "gpu_name": props.name,
    "num_gpus": num_gpus,
    "gpu_vram_mib": vram_mib,
    "cuda_version": torch.version.cuda,
    "torch_version": torch.__version__,
    "python_version": platform.python_version(),
    "git_head": git_head,
    "workers": w,
    "workers_per_gpu_tier": w_per_gpu,
    "batch_size": bs,
    "grad_accum": ga,
    "effective_batch_seqs": bs * ga,
    "effective_batch_tokens": bs * ga * 2048,
    "seeds": seeds_csv,
    "hard_limit_s": hard_limit_s,
}
out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"{w} {bs} {ga}")
PY
)
echo "[tuning] preset=$PRESET workers=$AUTO_WORKERS batch_size=$BATCH_SIZE grad_accum=$GRAD_ACCUM (eff=32,768 tok/step, lr=$LR_PRETRAIN, hard_limit=${HARD_LIMIT_S}s)"

echo "[3/5] Validating 60M data pack against INPUTS.lock.json (fail-closed)..."
VAL_ARGS=(
  --lock "$SCRIPT_DIR/INPUTS.lock.json"
  --data-dir "$DATA_DIR"
  --unpack-dir "$WORK_TMP/nmc_data"
  --json-out "$ARTIFACTS_DIR/inputs_validation.json"
)
if [[ -n "$TARBALL_PATH" ]]; then
  VAL_ARGS+=(--tarball "$TARBALL_PATH")
fi
if [[ "$AUTO_FETCH" == "1" ]]; then
  VAL_ARGS+=(--auto-fetch)
fi
"$PYTHON_BIN" "$SCRIPT_DIR/validate_silico_inputs.py" "${VAL_ARGS[@]}" >/dev/null

mapfile -t _RESOLVED_INPUTS < <(
  "$PYTHON_BIN" - "$ARTIFACTS_DIR/inputs_validation.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
rp = d["resolved_paths"]
for k in ("corpus_mode", "tokenizer_path", "packed_corpus_npz", "zip10m_path", "retention_npz", "blimp_ewok_json", "dev_panel_dir"):
    print(rp.get(k, ""))
PY
)
CORPUS_MODE="${_RESOLVED_INPUTS[0]}"
TOKENIZER_PATH="${_RESOLVED_INPUTS[1]}"
PACKED_CORPUS_NPZ="${_RESOLVED_INPUTS[2]}"
ZIP10M_PATH="${_RESOLVED_INPUTS[3]}"
RETENTION_NPZ="${_RESOLVED_INPUTS[4]}"
BLIMP_EWOK_JSON="${_RESOLVED_INPUTS[5]}"
DEV_PANEL_DIR="${_RESOLVED_INPUTS[6]}"
echo "[inputs] Verified bit-exact (mode=$CORPUS_MODE, pretrain_tokens=$PRETRAIN_TOKENS) -> ${PACKED_CORPUS_NPZ:-$ZIP10M_PATH}"

echo "[4/5] Launching ${AUTO_WORKERS}x parallel round-robin tournament (preset=${PRESET}, N_phys=${ACTUAL_PARAMS}, stage=${STAGE}, start_pack=${PRETRAIN_START_PACK}, tokens=${PRETRAIN_TOKENS}, lr=${LR_PRETRAIN}, hard timeout ${HARD_LIMIT_S}s)..."
ORCH_CMD=(
  "$PYTHON_BIN" -u "$TOURN_ROOT/run_parallel_round_robin.py"
  --workers "$AUTO_WORKERS"
  --stagger-s 2.0
  --preset "$PRESET"
  --seeds "$SEEDS"
  --arms "$ARMS"
  --batch-size "$BATCH_SIZE"
  --grad-accum "$GRAD_ACCUM"
  --seq-len 2048
  --pretrain-tokens "$PRETRAIN_TOKENS"
  --pretrain-start-pack "$PRETRAIN_START_PACK"
  --lr-total-tokens "$LR_TOTAL_TOKENS"
  --lr-pretrain "$LR_PRETRAIN"
  --lr-sft 1.5e-4
  --sft-roots 96
  --sft-epochs 2
  --eval-split nmc_dev_pilot
  --eval-roots 96
  --tokenizer-path "$TOKENIZER_PATH"
  --retention-npz "$RETENTION_NPZ"
  --dev-panel-dir "$DEV_PANEL_DIR"
  --blimp-ewok-json "$BLIMP_EWOK_JSON"
  --evalmath-root "$EVALMATH_ROOT"
  --outer-depths 1,2,3,4
  --inner-depths 1,2,3
  --out-dir "$ARTIFACTS_DIR"
)
if [[ "$CORPUS_MODE" == "packed_npz" ]]; then
  ORCH_CMD+=(--packed-corpus-npz "$PACKED_CORPUS_NPZ")
else
  ORCH_CMD+=(--zip10m-path "$ZIP10M_PATH")
fi
if [[ "$SAVE_PRETRAIN_RESUME" == "1" ]]; then
  ORCH_CMD+=(--save-pretrain-resume)
fi
if [[ -n "$RESUME_PRETRAIN_DIR" ]]; then
  ORCH_CMD+=(--resume-pretrain-dir "$RESUME_PRETRAIN_DIR")
fi
if [[ "$SAVE_CHECKPOINTS" == "1" ]]; then
  ORCH_CMD+=(--save-checkpoints)
fi

set +e
timeout --signal=TERM --kill-after=30 "$HARD_LIMIT_S" "${ORCH_CMD[@]}"
RUN_RC=$?
set -e

rm -f "$ARTIFACTS_DIR/zip10m_packed_cache.pt"

if [[ "$RUN_RC" -eq 124 ]]; then
  echo "[timeout] Hard cap (${HARD_LIMIT_S}s) reached; preserving completed seeds and aggregating..." >&2
fi

RESULTS_TAR="nmc_${PRESET}_${STAGE}_silico_results.tar.gz"
echo "[5/5] Writing artifact SHA256SUMS.json and packaging ${RESULTS_TAR}..."
"$PYTHON_BIN" - "$ARTIFACTS_DIR" "$RUN_RC" "$RESULTS_TAR" <<'PY'
import hashlib, json, sys, tarfile
from pathlib import Path

art = Path(sys.argv[1])
run_rc = int(sys.argv[2])
tar_name = sys.argv[3]
sums = {}
files_to_bundle = []
for p in sorted(art.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(art).as_posix()
    if rel in ("SHA256SUMS.json", tar_name) or rel.endswith(".pt"):
        continue
    sums[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    files_to_bundle.append((p, rel))

manifest_path = art / "SHA256SUMS.json"
manifest_path.write_text(
    json.dumps({"schema": "NMC-100M-PREREG-01/silico_artifacts_sha256/v1", "run_rc": run_rc, "files": sums}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
files_to_bundle.append((manifest_path, "SHA256SUMS.json"))

bundle_path = art / tar_name
with tarfile.open(bundle_path, "w:gz") as tf:
    for src, rel in files_to_bundle:
        tf.add(src, arcname=rel)

bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
print(f"[artifacts] packed {len(files_to_bundle)} files -> {bundle_path} ({bundle_path.stat().st_size} B, sha256={bundle_sha})")
PY

if [[ -f "$ARTIFACTS_DIR/TOURNAMENT_REPORT.md" ]]; then
  echo "================ TOURNAMENT_REPORT.md ================"
  cat "$ARTIFACTS_DIR/TOURNAMENT_REPORT.md"
  echo "======================================================"
fi

exit "$RUN_RC"
