$ErrorActionPreference = "Continue"
$VRAM = "C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
$PY = "E:\storyworld-4way-01\.venv\Scripts\python.exe"
$BLOCK = "E:\overnight-games-01\harness\run_model_block.py"
$AUDIT = "E:\overnight-games-01\harness\audit_rollouts.py"
$ROOT = "E:\overnight-games-01"

Write-Host "=========================================================="
Write-Host "GAP-CLOSURE RUN (Dory court/they_sing + Nanbeige dip/court): $(Get-Date -Format o)"
Write-Host "=========================================================="

# 1. Dory: complete 1 full vs_baseline episode in ai_court (6 turns) and they_sing (4 turns)
Write-Host "`n=== [1/2] dory gap-closure START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model dory --root $ROOT --port 8787 --mode vs_baseline --stats-suffix "_gapclose" `
  --max-batch-size 4 --batch-wait-ms 300 --verify-weights `
  --max-tokens 160 --temperature 0.7 --top-p 0.95 `
  --dip-target 0 --court-target 10000 --ts-target 10000 `
  --dip-concurrency 1 --court-concurrency 1 --ts-concurrency 1 `
  --court-max-turns 6 --ts-max-turns 4 --max-episodes 1 `
  --seed-offset 150000 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 3600
Write-Host "=== [1/2] dory gap-closure EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

# 2. Nanbeige: complete 1 full vs_baseline episode in ai_diplomacy (4 phases) and ai_court (4 turns)
Write-Host "`n=== [2/2] nanbeige gap-closure START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model nanbeige --root $ROOT --port 8787 --mode vs_baseline --stats-suffix "_gapclose" `
  --max-batch-size 3 --batch-wait-ms 300 --verify-weights `
  --max-tokens 160 --temperature 0.7 --top-p 0.95 `
  --dip-target 5000 --court-target 5000 --ts-target 0 `
  --dip-concurrency 1 --court-concurrency 1 --ts-concurrency 1 `
  --dip-max-phases 4 --court-max-turns 4 --max-episodes 1 `
  --seed-offset 160000 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 4800
Write-Host "=== [2/2] nanbeige gap-closure EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

Write-Host "=========================================================="
Write-Host "GAP-CLOSURE COMPLETE: $(Get-Date -Format o)"
Write-Host "=========================================================="
