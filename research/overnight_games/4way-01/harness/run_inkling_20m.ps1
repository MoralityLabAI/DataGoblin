$ErrorActionPreference = "Continue"
$PY = "E:\storyworld-4way-01\.venv\Scripts\python.exe"
$NODE = "C:\Users\patri\AppData\Roaming\nvm\v18.17.1\node.exe"
$ROOT = "E:\overnight-games-01"

Write-Host "=== [1/3] Inkling-2-Mini AI Diplomacy 18.5M tokens START: $(Get-Date -Format o) ==="
& $PY "$ROOT\harness\driver_diplomacy_tinker.py" `
  --out-dir "$ROOT\rollouts\inkling_2_mini\ai_diplomacy" `
  --api-mode effort0 `
  --target-total-tokens 18500000 `
  --concurrent-games 6 `
  --max-workers 24 `
  --max-phases 16 `
  --max-tokens 260 `
  --temperature 0.7 `
  --top-p 0.95 `
  --mode mixed `
  --seed-base 400000
Write-Host "=== [1/3] Inkling-2-Mini AI Diplomacy EXIT=$LASTEXITCODE at $(Get-Date -Format o) ==="

# Start local proxy for AI Court + They Sing cross-game comparison slices (~5-8 min each)
Write-Host "=== [2/3] Starting Tinker proxy for AI Court & They Sing slices ==="
$proxy = Start-Process -FilePath $PY -ArgumentList "$ROOT\harness\driver_tinker_proxy.py --port 8791 --max-concurrent 16" -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 3

Write-Host "=== [2/3] Inkling-2-Mini AI Court slice (120k gen ~ 500k tot) ==="
& $NODE "$ROOT\harness\driver_court.mjs" `
  --model-id inkling_2_mini `
  --server-url "http://127.0.0.1:8791/v1/chat/completions" `
  --out-dir "$ROOT\rollouts\inkling_2_mini\ai_court" `
  --mode mixed --concurrency 3 --max-turns 10 --max-tokens 256 `
  --temperature 0.7 --top-p 0.95 --seed-base 450000 --target-gen-tokens 120000

Write-Host "=== [3/3] Inkling-2-Mini They Sing slice (120k gen ~ 500k tot) ==="
& $NODE "$ROOT\harness\driver_theysing.mjs" `
  --model-id inkling_2_mini `
  --server-url "http://127.0.0.1:8791/v1/chat/completions" `
  --out-dir "$ROOT\rollouts\inkling_2_mini\they_sing" `
  --mode mixed --concurrency 3 --max-turns 6 --max-tokens 256 `
  --temperature 0.7 --top-p 0.95 --seed-base 460000 --target-gen-tokens 120000

try { Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:8791/shutdown" -TimeoutSec 5 | Out-Null } catch {}
Start-Sleep -Seconds 1
if (-not $proxy.HasExited) { Stop-Process -Id $proxy.Id -Force -ErrorAction SilentlyContinue }
Write-Host "=== INKLING-2-MINI ALL 3 GAMES COMPLETE: $(Get-Date -Format o) ==="
