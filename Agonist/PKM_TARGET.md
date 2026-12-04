# PKM-51/52: integration and portable native qualification

The PKM-01–50 campaign remains a synthetic research program. At audited commit 95aefc6f307e26563381e8da5e2e30957ce94b2c all eight GitHub checks completed successfully. The standard test job reported 703 passed, 20 skipped, and full Ruff success; CPU contracts 11 passed; offline-student 22 passed. Torch is optional in those jobs; the local Torch-enabled PKM suite passed all 65 tests. Prior archive manifest: 47/47 verified; post-lint audit archive: 16/16 verified. The six deterministic confirmation groups reproduced on their prior repaired source, with timing-dependent gradient trajectories separately retained.

PKM-52 adds a NumPy-only qualification runner for the existing AVX2 C kernels. It checks OS capability before compiling/loading, requires x64 and 64-bit size_t, accepts a local GNU-compatible compiler, checks Windows MinGW target identity and explicit DLL exports, validates input arrays and index bounds, and writes fresh run-directory receipts. Windows uses IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE=40), documented at https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-isprocessorfeaturepresent. Unsupported OS/CPU/compiler fails closed. Keep the loaded DLL in the fresh run directory until the process exits.

## Executed receipt

Linux x86_64, GCC 14.2.0. All 73 targeted PKM tests passed locally (65 previous, eight new). All 63 qualification cases passed (three seeds, seven widths 1/7/8/9/64/67/256, top 1/4/16). Maximum absolute NumPy reference error 2.384185791015625e-7. Fused versus separate path maximum error zero. Every zero-gate fixture preserved its input. Seven malformed-buffer tests reject negative or out-of-range IDs, zero scales, wrong shapes/dtypes, NaN and noncontiguous arrays. This measures small resident fixtures, and the timing includes validation, allocation and both native paths. It is not an end-to-end LM or cold-cache speedup claim.

## Local commands

Use an isolated worktree on the actual target. Do not alter the active pretraining job, existing weights or inference servers.

```sh
python -m pytest -q tests/test_pkm_target.py
python -m Agonist.pkm_target --out runs/pkm52-linux
```

On Windows x64 with an installed, trusted MinGW-w64 GCC on PATH:

```powershell
python -m pytest -q tests/test_pkm_target.py
python -m Agonist.pkm_target --compiler gcc --out runs/pkm52-windows
```

Use fresh directories. Record skips explicitly; a skipped native test does not establish hardware parity. The CLI must produce a successful receipt on the actual target. The Windows path is implemented but unexecuted. The current host cannot physically qualify Windows or AMD NPU. NPU operator support and transfer overhead require separate runtime/device receipts; do not count CPU fallback as NPU execution.

For Baby Goblin, retain the PKM-20 checkpoint intake gate. A separately authorized, pinned checkpoint copy and resource envelope are required; verify loader and tokenizer parity and frozen backbone equality before any adapter fit. Compare no adapter, low-rank, dense, MoE and PKM at independently matched parameter and compute budgets, with old-task retention, language validation and free-running verified tasks. Real-checkpoint training, data admission and architecture promotion remain unauthorized or unqualified in this campaign. No weights or generated runs enter Git.
