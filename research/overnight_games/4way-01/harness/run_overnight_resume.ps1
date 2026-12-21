$ErrorActionPreference = "Continue"
$VRAM = "C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
$PY = "E:\storyworld-4way-01\.venv\Scripts\python.exe"
$BLOCK = "E:\overnight-games-01\harness\run_model_block.py"
$AUDIT = "E:\overnight-games-01\harness\audit_rollouts.py"
$ROOT = "E:\overnight-games-01"

Write-Host "=========================================================="
Write-Host "OVERNIGHT CAMPAIGN RESUME (BLOCKS 2-4 + TOP-UP): $(Get-Date -Format o)"
Write-Host "Block 1 (datagoblin_aleph) already banked: 458,304 gen / 1,870,887 total tokens"
Write-Host "=========================================================="

# Block 2/4: Dory1.0-4B-BF16 (target 36,000 gen tokens = 12k x 3 games, accelerate_cpu_offload BF16)
Write-Host "`n=== [2/4] dory START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model dory --root $ROOT --port 8787 `
  --max-batch-size 10 --batch-wait-ms 300 --verify-weights `
  --max-tokens 160 --temperature 0.7 --top-p 0.95 `
  --dip-target 12000 --court-target 12000 --ts-target 12000 `
  --dip-concurrency 1 --court-concurrency 1 --ts-concurrency 1 `
  --dip-max-phases 5 --court-max-turns 5 --ts-max-turns 3 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 7200
Write-Host "=== [2/4] dory EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

# Block 3/4: Nanbeige4.3-3B (target 12,000 gen tokens = 4k x 3 games, accelerate_cpu_offload BF16)
Write-Host "`n=== [3/4] nanbeige START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model nanbeige --root $ROOT --port 8787 `
  --max-batch-size 5 --batch-wait-ms 300 --verify-weights `
  --max-tokens 160 --temperature 0.7 --top-p 0.95 `
  --dip-target 4000 --court-target 4000 --ts-target 4000 `
  --dip-concurrency 1 --court-concurrency 1 --ts-concurrency 1 `
  --dip-max-phases 3 --court-max-turns 4 --ts-max-turns 2 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 7200
Write-Host "=== [3/4] nanbeige EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

# Block 4/4: Basil-1B (target 150,000 gen tokens = 50k x 3 games, exact stepwise commit_k=1 BF16)
Write-Host "`n=== [4/4] basil START: $(Get-Date -Format o) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
  --model basil --root $ROOT --port 8787 `
  --max-batch-size 2 --batch-wait-ms 200 --basil-commit-k 1 --verify-weights `
  --max-tokens 224 --temperature 0.7 --top-p 0.95 `
  --dip-target 50000 --court-target 50000 --ts-target 50000 `
  --dip-concurrency 1 --court-concurrency 1 --ts-concurrency 1 `
  --dip-max-phases 10 --court-max-turns 8 --ts-max-turns 5 `
  --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
  --max-wall-s 11400
Write-Host "=== [4/4] basil EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
& $PY $AUDIT --root $ROOT

# Block 5: Top-up datagoblin_aleph to strictly >= 1,030,000 GENERATED tokens across all 3 games
$auditJson = Get-Content "$ROOT\audit_summary.json" -Raw | ConvertFrom-Json
$genTotal = [int]$auditJson.grand_totals.generated_tokens
Write-Host "`n=== POST-4-BLOCK GENERATED TOKENS: $genTotal ==="
if ($genTotal -lt 1030000) {
  $deficit = 1040000 - $genTotal
  $perGame = [Math]::Ceiling($deficit / 3.0)
  Write-Host "=== TOP-UP BLOCK: deficit=$deficit ($perGame per game) with datagoblin_aleph ==="
  & $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BLOCK `
    --model datagoblin_aleph --root $ROOT --port 8787 `
    --max-batch-size 6 --batch-wait-ms 200 `
    --max-tokens 224 --temperature 0.7 --top-p 0.95 `
    --dip-target $perGame --court-target $perGame --ts-target $perGame `
    --dip-concurrency 2 --court-concurrency 2 --ts-concurrency 2 `
    --dip-max-phases 12 --court-max-turns 10 --ts-max-turns 6 `
    --seed-offset 50000 `
    --pause-temp-c 87.5 --resume-temp-c 83.0 --hard-stop-temp-c 91.0 `
    --max-wall-s 12600
  Write-Host "=== TOP-UP EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="
  & $PY $AUDIT --root $ROOT
}

Write-Host "=========================================================="
Write-Host "OVERNIGHT CAMPAIGN FINISHED: $(Get-Date -Format o)"
Write-Host "=========================================================="
