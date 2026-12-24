# Run the full DATAANNOTATION-WEST-02 matched-compute training + sealed confirm_v3_west evaluation
# strictly through VRAMorama (ZERO paid compute; respects all earlier sibling GPU leases).
param(
    [int]$VramMiB = 14800,
    [int]$EvalVramMiB = 3500
)
$ErrorActionPreference = "Stop"
$VRAMORAMA = "C:\Users\patri\OneDrive\Documents\GitHub\vramorama\target\release\vramorama.exe"
$PY_TORCH = "C:\Users\patri\.venvs\dg-rv2-torch\Scripts\python.exe"
$PY_VF = "C:\Users\patri\.venvs\vf\Scripts\python.exe"
$SRC = "C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-master-paper\papers\pretraining\data_annotation_west_02\src"

Write-Host "[WEST-02] Step 1/2: Queueing matched-compute training for arm_w1_west_annot_v1 (1,536x8K, 96 steps, 4,184,554 sup tok)..."
& $VRAMORAMA run --vram $VramMiB --max-commit 92 --owner w02-train-w1 -- $PY_TORCH -u "$SRC\run_arm_w1_local_gpu.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[WEST-02] NOTE: Convert arm_w1_west_annot_v1_final_weights.safetensors -> Q8_0 GGUF before running Step 2."
Write-Host "Example Step 2 (confirm_v3_west eval for A, U2, W1):"
Write-Host "  $VRAMORAMA run --vram $EvalVramMiB --max-commit 92 --owner w02-eval-c3 -- $PY_VF -u `"$SRC\eval_confirm_v3_west.py`" --gguf <path.gguf> --label <arm> --out-json <out.json>"
