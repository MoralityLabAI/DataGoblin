$ErrorActionPreference = "Continue"
$VRAM = "C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
$PY = "E:\storyworld-4way-01\.venv\Scripts\python.exe"
$BLOCK = "E:\overnight-games-01\harness\run_model_block.py"
$AUDIT = "E:\overnight-games-01\harness\audit_rollouts.py"
$ROOT = "E:\overnight-games-01"

Write-Host "=========================================================="
Write-Host "ROUND 2 DATASET EXPANSION START: $(Get-Date -Format o)"
Write-Host "Target: +300,000 generated tokens (Basil 120k @ 288 tok + Aleph 180k @ 256 tok)"
Write-Host "=========================================================="

# 1. Basil-1B high-yield expansion (max_tokens=288 avoids JSON truncation before closing brace!)
Write-Host "`n=== [1/2] basil R2 START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model basil --root $ROOT --port 8787 --mode mixed --stats-suffix "_r2" `
  --max-batch-size 2 --batch-wait-ms 200 --basil-commit-k 1 --verify-weights `
  --max-tokens 288 --temperature 0.7 --top-p 0.95 `
  --dip-target 40000 --court-target 40000 --ts-target 40000 `
  --dip-concurrency 1 --court-concurrency 1 --ts-concurrency 1 `
  --dip-max-phases 10 --court-max-turns 8 --ts-max-turns 5 `
  --seed-offset 200000 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 10800
Write-Host "=== [1/2] basil R2 EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

# 2. DataGoblin / Aleph-A-1B fast expansion (low-RAM meta-device init, bs=6)
Write-Host "`n=== [2/2] datagoblin_aleph R2 START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model datagoblin_aleph --root $ROOT --port 8787 --mode mixed --stats-suffix "_r2" `
  --max-batch-size 6 --batch-wait-ms 200 `
  --max-tokens 256 --temperature 0.7 --top-p 0.95 `
  --dip-target 60000 --court-target 60000 --ts-target 60000 `
  --dip-concurrency 2 --court-concurrency 2 --ts-concurrency 2 `
  --dip-max-phases 12 --court-max-turns 10 --ts-max-turns 6 `
  --seed-offset 250000 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 7200
Write-Host "=== [2/2] datagoblin_aleph R2 EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

Write-Host "=========================================================="
Write-Host "ROUND 2 DATASET EXPANSION COMPLETE: $(Get-Date -Format o)"
Write-Host "=========================================================="
