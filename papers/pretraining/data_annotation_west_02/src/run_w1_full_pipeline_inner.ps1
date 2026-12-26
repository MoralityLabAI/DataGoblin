# Full idempotent local RTX 5080 pipeline for `arm_w1_west_annot_v1`:
#   1. Train (exact equal-compute & equal-sup-tok vs arm_u2_balanced: 1,536x8K, 96 steps, 4,184,554 sup tok, 113/113 anchor)
#   2. Export Q8_0 GGUF (rope_theta=1e6, max_pos=8192)
#   3. Dev + Retention (MRMB dev /96 + Math/Code /70)
#   4. Sealed confirm_v3_west (576 units, 776 calls)
#   5. Historical mam01_west_gate_v1 (80 NL prose + 400x2 West swap)
$ErrorActionPreference = 'Stop'
$P6 = 'C:\Users\patri\.gemini\antigravity\scratch\aleph-tpu-prime-logic-overnight'
$P7 = 'C:\Users\patri\.gemini\antigravity\scratch\aleph-phase7-distillfall-r2-8k'
$AB = 'C:\Users\patri\.gemini\antigravity\scratch\aleph-ab-25m-8k'
$SRC = 'C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-master-paper\papers\pretraining\data_annotation_west_02\src'
$TORCH = 'C:\Users\patri\.venvs\dg-rv2-torch\Scripts\python.exe'
$LACO = 'C:\Users\patri\laco-venv\Scripts\python.exe'
$VF = 'C:\Users\patri\.venvs\vf\Scripts\python.exe'
$EVALS = Join-Path $AB 'evals_pilot64'
$GGUFS = Join-Path $AB 'gguf_pilot64'
$OUT = 'D:\w02_out_w1'
$TMPD = 'D:\w02_out_w1\tmp'
$C3_OUT = 'C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\dataannotation_west_02\evals_c3'
New-Item -ItemType Directory -Force -Path $OUT, $TMPD, $C3_OUT | Out-Null
$env:TMP = $TMPD
$env:TEMP = $TMPD

$parentR2 = Join-Path $EVALS 'dev_r2_parent_s104.json'
$Arm = 'arm_w1_west_annot_v1'
$weights = Join-Path $OUT "${Arm}\${Arm}_final_weights.safetensors"
$gguf = Join-Path $OUT "${Arm}-q8_0.gguf"

Write-Host "=== [1/5 TRAIN] $Arm (1,536 x 8K, 96 steps, bf16_kahan, atomic resume q16) ==="
& $TORCH -u "$SRC\run_arm_w1_local_gpu.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path $gguf)) {
    Write-Host "=== [2/5 EXPORT] $Arm Q8_0 GGUF (rope_theta=1e6, max_pos=8192) ==="
    & $LACO -u "$P6\export_fulltied_8k_q8.py" --weights $weights --out-gguf $gguf --rope-theta 1000000.0 --max-pos 8192
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[SKIP] $gguf already exists"
}

$devOut = Join-Path $EVALS "dev_r2_${Arm}.json"
if (-not (Test-Path $devOut)) {
    Write-Host "=== [3a/5 DEV_R2] $Arm ==="
    & $VF -u "$P7\eval_r2_envs_dev.py" --gguf $gguf --label $Arm --split dev --port 19020 --out-json $devOut --compare-parent-json $parentR2
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else { Write-Host "[SKIP] $devOut already exists" }

$retOut = Join-Path $EVALS "${Arm}_fresh_eval.json"
if (-not (Test-Path $retOut)) {
    Write-Host "=== [3b/5 RETENTION] $Arm (Math/Code /70 + Fresh Curation) ==="
    python -u "$P6\run_retention_eval_clean.py" --backend aleph --arm $Arm --gguf $gguf --out-dir $EVALS --port 19022
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else { Write-Host "[SKIP] $retOut already exists" }

$c3Out = Join-Path $C3_OUT "confirm_v3_${Arm}.json"
if (-not (Test-Path $c3Out)) {
    Write-Host "=== [4/5 SEALED CONFIRM_V3_WEST] $Arm (576 units, 776 calls) ==="
    & $VF -u "$SRC\eval_confirm_v3_west.py" --gguf $gguf --label $Arm --out-json $c3Out --port 19024
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else { Write-Host "[SKIP] $c3Out already exists" }

$mwOut = Join-Path $EVALS "mam01_west_${Arm}.json"
if (-not (Test-Path $mwOut)) {
    Write-Host "=== [5/5 MAM-01 + WEST GATE] $Arm (80 NL + 400x2 swap) ==="
    & $VF -u "$EVALS\eval_mam01_west_gate.py" --gguf $gguf --label $Arm --out-json $mwOut --port 19026
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else { Write-Host "[SKIP] $mwOut already exists" }

Write-Host "=== W1 FULL LOCAL PIPELINE COMPLETE ==="
