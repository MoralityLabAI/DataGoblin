$ErrorActionPreference = "Stop"
$PY = "E:\storyworld-4way-01\.venv\Scripts\python.exe"
$BENCH = "E:\overnight-games-01\harness\bench_batched.py"
$VRAM = "C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
$OUT = "E:\overnight-games-01\benchmarks"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

Write-Host "=== 1/4: datagoblin_aleph ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BENCH --model datagoblin_aleph --batch-sizes 1,8,16,24 --max-new-tokens 128 --out "$OUT\aleph.json"
if ($LASTEXITCODE -ne 0) { Write-Host "ALEPH_BENCH_EXIT=$LASTEXITCODE" }

Write-Host "=== 2/4: basil (commit_k=1 stepwise) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BENCH --model basil --batch-sizes 1,4,6 --max-new-tokens 128 --basil-commit-k 1 --out "$OUT\basil_k1.json"
if ($LASTEXITCODE -ne 0) { Write-Host "BASIL_K1_BENCH_EXIT=$LASTEXITCODE" }

Write-Host "=== 3/4: nanbeige (accelerate_cpu_offload BF16) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BENCH --model nanbeige --batch-sizes 1,16,24 --max-new-tokens 64 --out "$OUT\nanbeige.json"
if ($LASTEXITCODE -ne 0) { Write-Host "NANBEIGE_BENCH_EXIT=$LASTEXITCODE" }

Write-Host "=== 4/4: dory (accelerate_cpu_offload BF16) ==="
& $VRAM run --vram 3000M --owner overnight-games-01 -- $PY $BENCH --model dory --batch-sizes 1,16,24 --max-new-tokens 64 --out "$OUT\dory.json"
if ($LASTEXITCODE -ne 0) { Write-Host "DORY_BENCH_EXIT=$LASTEXITCODE" }

Write-Host "=== BENCHMARK_DONE ==="
