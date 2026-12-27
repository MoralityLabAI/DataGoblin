#!/usr/bin/env pwsh
<#
.SYNOPSIS
Fail-closed VRAMorama command template for the bounded Nanbeige4.3-3B post-training pilot.

HARD GUARD:
  This script REFUSES to launch GPU execution unless the human operator explicitly sets:
    $env:NESTED_REGIME_01_AUTHORIZE_GPU = "1"
  and supplies $env:NANBEIGE43_MODEL_DIR and $env:VRAMORAMA_EXE (or `vramorama` on PATH).
  NESTED-REGIME-01 keeps nanbeige43_gpu_launched = false and gpu_vram_mib = 0.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($env:NESTED_REGIME_01_AUTHORIZE_GPU -ne "1") {
    Write-Error "FAIL-CLOSED BLOCK: GPU pilot is NOT authorized. Set NESTED_REGIME_01_AUTHORIZE_GPU=1 only after human review of NESTED-REGIME-01 report and dry_run_verify.py receipt."
    exit 2
}

if (-not $env:NANBEIGE43_MODEL_DIR) {
    Write-Error "Set NANBEIGE43_MODEL_DIR to the local Nanbeige4.3-3B @ 1839e48b checkout directory."
    exit 2
}

$Vramorama = if ($env:VRAMORAMA_EXE) { $env:VRAMORAMA_EXE } else { "vramorama" }
$PythonExe = if ($env:DG_TORCH_PYTHON) { $env:DG_TORCH_PYTHON } else { "python" }
$PilotDir  = Split-Path -Parent $MyInvocation.MyCommand.Path

# Step 1: Always inspect VRAMorama ledger first (never ad-hoc nvidia-smi busy-wait)
& $Vramorama ps
& $Vramorama power
& $Vramorama leases

# Step 2: Mandatory CPU dry-run verification before any GPU reservation
$env:CUDA_VISIBLE_DEVICES = ""
& $PythonExe (Join-Path $PilotDir "dry_run_verify.py") --local-model-dir $env:NANBEIGE43_MODEL_DIR
if ($LASTEXITCODE -ne 0) {
    Write-Error "CPU dry-run verification failed; aborting before GPU admission."
    exit $LASTEXITCODE
}
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

# Step 3: Bounded attached VRAMorama GPU lease (40% pretrain replay + Centipede verified-transition LoRA)
# Note: Actual GPU trainer entrypoint is intentionally gated behind human sign-off.
Write-Host "Prepared VRAMorama launch template (inspect before executing):"
Write-Host "$Vramorama run --vram 14G --max-commit 92 --guard-power 60 --restart 3 --owner nested-regime-01-nb43 -- $PythonExe -u <approved_nb43_trainer.py> --config $(Join-Path $PilotDir 'pilot_config.json') --model-dir `$env:NANBEIGE43_MODEL_DIR --replay-weight 0.4 --steps 600 --lr 1e-4"
