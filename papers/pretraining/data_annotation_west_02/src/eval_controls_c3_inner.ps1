# Evaluate frozen controls (arm_a_pilot64_8k, arm_u_unique_v1, arm_u2_balanced) on sealed confirm_v3_west
# strictly via VRAMorama (respecting existing sibling GPU leases; zero paid compute).
$ErrorActionPreference = "Stop"
$VRAMORAMA = "C:\Users\patri\OneDrive\Documents\GitHub\vramorama\target\release\vramorama.exe"
$PY_VF = "C:\Users\patri\.venvs\vf\Scripts\python.exe"
$SRC = "C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-master-paper\papers\pretraining\data_annotation_west_02\src"
$GGUF_DIR = "C:\Users\patri\.gemini\antigravity\scratch\aleph-ab-25m-8k\gguf_pilot64"
$OUT_DIR = "C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\dataannotation_west_02\evals_c3"
New-Item -ItemType Directory -Force -Path $OUT_DIR | Out-Null

$arms = @(
    @{ Label = "arm_a_pilot64_8k"; File = "arm_a_pilot64_8k-q8_0.gguf"; Port = 19010 },
    @{ Label = "arm_u_unique_v1";  File = "arm_u_unique_v1-q8_0.gguf";  Port = 19012 },
    @{ Label = "arm_u2_balanced";  File = "arm_u2_balanced-q8_0.gguf";  Port = 19014 }
)
foreach ($a in $arms) {
    $g = Join-Path $GGUF_DIR $a.File
    $o = Join-Path $OUT_DIR ("confirm_v3_" + $a.Label + ".json")
    if (Test-Path $o) { Write-Host "[SKIP] $o already exists"; continue }
    Write-Host "[RUN] confirm_v3_west -> $($a.Label) (port $($a.Port))"
    & $PY_VF -u "$SRC\eval_confirm_v3_west.py" --gguf $g --label $a.Label --out-json $o --port $a.Port
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
