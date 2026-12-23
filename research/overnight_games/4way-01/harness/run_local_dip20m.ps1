$ErrorActionPreference = "Continue"
$VRAM = "C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
$PY = "E:\storyworld-4way-01\.venv\Scripts\python.exe"
$BLOCK = "E:\overnight-games-01\harness\run_model_block.py"
$ROOT = "E:\overnight-games-01"

Write-Host "=== LOCAL AI DIPLOMACY EXPANSION START: $(Get-Date -Format o) ==="
# 1. DataGoblin / Aleph-A-1B: +300k gen (~1.25M tot) AI Diplomacy
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model datagoblin_aleph --root $ROOT --port 8787 --mode mixed --stats-suffix "_dip20m" `
  --max-batch-size 6 --batch-wait-ms 200 `
  --max-tokens 256 --temperature 0.7 --top-p 0.95 `
  --dip-target 300000 --court-target 0 --ts-target 0 `
  --dip-concurrency 2 --dip-max-phases 12 `
  --seed-offset 500000 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 9000
Write-Host "=== ALEPH DIP20M EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="

# 2. Basil-1B: +120k gen (~500k tot) AI Diplomacy
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model basil --root $ROOT --port 8787 --mode mixed --stats-suffix "_dip20m" `
  --max-batch-size 2 --batch-wait-ms 200 --basil-commit-k 1 `
  --max-tokens 288 --temperature 0.7 --top-p 0.95 `
  --dip-target 120000 --court-target 0 --ts-target 0 `
  --dip-concurrency 1 --dip-max-phases 10 `
  --seed-offset 550000 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 10800
Write-Host "=== BASIL DIP20M EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
Write-Host "=== LOCAL AI DIPLOMACY EXPANSION COMPLETE: $(Get-Date -Format o) ==="
