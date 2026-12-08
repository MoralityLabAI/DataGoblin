# CIM-21: RTX 5080 synthetic transfer qualification

2026-12-08. Prepared from CIM-20 at bb7beda3106ff522968b90b3f56ae77c81e2b8e5. Draft PR #307. This is a local execution protocol, not an executed CUDA experiment.

## Preflight and scope

Read repository AGENTS.md and any applicable nested guidance. Use a clean worktree of the pinned handoff commit; do not change an active training checkout. Verify CIM21_SHA256SUMS from the repo root. The prior CIM20_SHA256SUMS is historical, tied to its original commit: this handoff changes only import ordering and the equivalent allocator conditional in device_transfer.py. Source and test identities verified remotely. Six targeted CPU tests passed again locally (1.58 s). Original CIM-20 hosted run 47962336004: 842 tests passed, 21 skipped; Ruff I001/SIM102 failed, both addressed here. New hosted status must be checked separately. Local full checkout and Ruff unavailable.

Check the existing local compute queue / VRAM admission process first. Request an exclusive approved GPU window for the synthetic fixture; do not interrupt DataGoblin or another user's jobs, kill another process, bypass the scheduler, or increase quotas. Inspect nvidia-smi and installed PyTorch, confirm the explicit intended RTX 5080 and its device ordinal, driver and CUDA build, sufficient free memory for the approved cap plus context overhead, and that the process is fresh. No network downloads, model weights, actual inference, training, checkpoint access or external paid compute. Do not silently fall back to CPU. If CUDA or the authorized resource slot is unavailable, record BLOCKED and stop.

The example limits below are proposed ceilings, not blanket permission. Operator must approve device and resource window. A 128 MiB PyTorch caching-allocator cap is distinct from total VRAM (CUDA context, driver and other allocations are outside it). Use the local scheduler or cgroup for a hard process RSS/VRAM budget if required; the harness supplies RLIMIT_CPU, wall alarm, outer timeout and a submitted-copy cap, not a total system-memory cap. Reserve additional device context overhead according to local policy. CPU host payloads and pinned scratch are small synthetic buffers. Run each stage in its own fresh process with no concurrent device jobs. No automatic retries, increased caps, altered fixture, or hidden source edits.

## Ordered execution

From repo root, with an already installed compatible CUDA-enabled PyTorch and pytest:
```bash
set -euo pipefail
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM21_SHA256SUMS"
python -m pytest -q tests/test_cim20_device_transfer.py
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

Use a private output directory outside the repo, fresh names, and the authorized physical device selection. The example assumes cuda:0 maps to RTX 5080; if the approved ordinal differs use it consistently in both executor and verifier.

```bash
OUT=$(mktemp -d /tmp/cim21-XXXXXX)
DEVICE=cuda:0
run_stage() {
  local regime=$1 io=$2 cpu=$3 wall=$4
  timeout --kill-after=5s "$((wall+5))s" python "$D/device_transfer.py" \
    --device "$DEVICE" --allow-cuda --cuda-allocator-mib 128 \
    --max-io-mib "$io" --cpu-seconds "$cpu" --wall-seconds "$wall" \
    --regime "$regime" --out "$OUT/$regime.json"
  python "$D/verify_cuda_receipt.py" "$OUT/$regime.json" --regime "$regime" \
    --device "$DEVICE" --allocator-mib 128 --max-io-mib "$io" --gpu-name "RTX 5080" \
    | tee "$OUT/$regime.gate.json"
}
run_stage micro 256 60 120
run_stage single 512 120 180
run_stage mixed 1536 180 300
sha256sum "$OUT/"*.json
```

Run one stage at a time. The shell's errexit/pipefail gate stops before later stages on nonzero exit, missing or invalid receipt, wrong GPU, allocator overflow, or digest mismatch. The micro stage must pass before single; single must pass before mixed. If the local scheduler allows only a smaller window, run just the stages that fit and report remaining as UNRUN. Record exit codes, elapsed time, allocator peaks, driver/PyTorch versions, and the authorized resource envelope. If possible collect external process GPU memory telemetry and wall time, identifying sampling limitations; do not mistake sampled or allocator peaks for a hard physical cap. A failed run may have an empty receipt and the in-memory fault journal is not persisted; keep available stderr/logs privately and stop. A real CUDA error requires terminating that process. Do not retry in place.

## Frozen gates

| Stage | Submitted logical bytes | Maximum I/O allowance | Expected deterministic CPU ledger |
|---|---:|---:|---|
| micro |114081792|256 MiB|four sizes, five measured repetitions, successful internal payload checks|
| single |458791364|512 MiB|eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db|
| mixed |1360716400|1536 MiB|c97400a443307795df9a2ef6c0d146c7f509b9273b19843d70c7b21d4c26fad6|

The verifier checks the expected device, named GPU, allocator peaks, copy allowance, workload and arm roster, per-boundary byte/capacity bound, completed/attempted/fence counters and independently recomputes the full deterministic row digest excluding timing fields. Micro only checks successful receipt metadata and timing shape; internal executor checks perform the actual payload validation. The verifier is a receipt consistency gate for trusted local execution, not hardware attestation. It was tested against all three original CPU receipts and eight corrupted/over-cap variants, all rejected. No CUDA receipt verified here.

## Handoff after execution

For each verification mode, report per-cell and aggregate demand, readback, combined copied bytes, submission and fence count, peak reserved/allocated device bytes, host-observed copy submission and fence timings, median matched zero-debt/LRU wall ratios, and regressions. Full verification includes resident hit readback; loads-only trusts immutable resident storage. Compare only matched CUDA arms, and optionally same-host CPU controls. The current harness is deliberately synchronous, one fence per chunk; host timing is not CUDA event timing, physical PCIe bandwidth or energy. Do not invent physical power data. The byte guarantee is for successful-boundary completed demand bytes. No native quantized inference or real KV allocation qualification.

If gates pass, verdict CUDA_SYNTHETIC_TRANSFER_PARITY_PASS; otherwise CUDA_BLOCKED, PARTIAL or CUDA_PARITY_FAIL with exact stage and reason. Keep raw receipts, stderr, machine identifiers and any private details outside Git. Write a sanitized CIM21_LOCAL_RESULTS.md with exact pinned input commit, receipt SHA-256 values, gates/test status, resource limits and measured results (including negative/partial). Read AGENTS.md, run targeted tests, full pytest and Ruff if environment supports them, and commit/push the report and any explicitly required source fixes to an appropriate research branch without modifying frozen prior manifests. Verify remote commit and report; update draft PR #307 only if appropriate and authorized. Provide commit-pinned URI and test status. No further GPU experiments, batch-fence optimization, persistent controller integration or checkpoint access until this gate is reviewed.
