# DG-MUON-01 Pilot Report (2026-12-07)

**Verdict: `HOLD`** (incomplete qualification — Colab TPU `v5e-1` allocation blocked by an already-active unrelated `v5e-1` assignment on the account; zero retries attempted; `0.00 CU` billed to `dg-muon-01`).

## Source & Scope Pins

- **Repository:** `MoralityLabAI/DataGoblin`
- **Branch:** `research/aleph-2b-muon-tpu-plan-20261207`
- **Pinned baseline commit:** `c2e1c1ea23712a3d19bf5e829a0a863ad1324fd0`
- **Draft PR:** [#310](https://github.com/MoralityLabAI/DataGoblin/pull/310)
- **Probe entrypoint:** `training/aleph_next/muon01/probe.py`
- **Runbook:** `training/aleph_next/muon01/README.md`

## Phase A — Zero-CU Preflight

Minimal portability/lint fixes applied to `training/aleph_next/muon01/probe.py` (no algorithmic or TPU runtime behavior change on Linux):
- Guarded Unix-only `import resource` so `--self-test` runs cleanly on Windows hosts (`ru_maxrss` behavior on Linux TPU VMs unchanged).
- Fixed two Ruff findings (`SIM300` Yoda condition on `session_elapsed_seconds >= 0`, `I001` local import ordering).

Verification results:
- `python training/aleph_next/muon01/probe.py --self-test`: **PASS** (`torch 2.15.0+cpu`)
- `ruff check .`: **PASS** (0 errors)
- CLI guard checks (`missing_watchdog`, `excessive_budget`, `full2b_forbidden`): **PASS** (all exit code `2`)
- `python -m pytest -q`: **PASS for all Aleph / continuation10b tests** (1 unrelated pre-existing Windows CRLF newline failure in `tests/unit/test_rlt_gym_pretrained_exit_ingest.py::test_cross_split_leakage_rejected`, where `write_text` writes `\r\n` vs SHA-256 over `\n`).

## Phase B — Single TPU v5e-1 Allocation Attempt

- **Independent external watchdog:** Armed on host at `2026-12-07T13:37:19Z` before allocation; disarmed cleanly at `2026-12-07T13:40:19Z` after verifying no `dg-muon-01` session existed.
- **Colab CLI:** `colab v0.8.0` (authenticated Pro+ account).
- **Pre-allocation audit (`2026-12-07T13:36:48Z`):**
  - Balance: `226.07 CU`
  - Live usage rate: **`3.43 CU/hr`** (note: higher than historical `3.26 CU/hr`; at `3.43 CU/hr`, 1 CU = `1,049 s`, leaving `929 s` max wall after the `120 s` disconnect reserve)
  - Active assignments: `1` (pre-existing unrelated `V5E1` TPU session, left completely untouched)
- **Allocation attempt (`2026-12-07T13:37:19Z`):**
  - Command: `colab new --tpu V5E1 -s dg-muon-01` (180 s timeout)
  - Outcome: Timed out after `180.0 s` without provisioning a second TPU `v5e-1` runtime (account already held an active `v5e-1` assignment).
  - Retries: **0** (strictly prohibited by DG-MUON-01 hard spend envelope).
- **Post-attempt audit (`2026-12-07T13:40:28Z`):**
  - Balance: `225.80 CU` (`0.27 CU` account delta over `3m 46s` attributable to the pre-existing `3.43 CU/hr` TPU assignment; `0.00 CU` billed to `dg-muon-01`)
  - Active assignments: `1` (only the pre-existing unrelated `V5E1` session; `dg-muon-01` absent)

### Benchmark Matrix Status

| Step | Scope | Status |
|---|---|---|
| 1 | Width-2048 matrix benchmarks (`AdamW` vs TPU-assisted hybrid `Muon`) | UNRUN (allocation blocked) |
| 2 | Matched full-size Aleph 1B synthetic training groups (`AdamW` vs `Muon`) | UNRUN (allocation blocked) |
| 3 | Optional width-3072 individual matrix benchmarks | UNRUN (allocation blocked) |

No model checkpoints were downloaded, no production data was consumed, no active training was modified, and no full 2B model was allocated.

## Phase C — Decision

**Verdict: `HOLD`**

Qualification is incomplete because a second Colab TPU `v5e-1` runtime could not be provisioned while an existing `v5e-1` assignment was active. Per DG-MUON-01 rules, this negative/blocked result is preserved with zero automatic retries.

## Phase D — Midstream Migration

**Status: SKIPPED / HOLD.** Midstream migration preparation and execution remain gated on a completed TPU `v5e-1` qualification run demonstrating `SPEED_CANDIDATE` (>=10% measured end-to-end throughput improvement with adequate HBM headroom).

## Reproduction (When `Active assignments: 0`)

Verify `colab usage` shows `Active assignments: 0` and record the live rate `R` (currently `3.43 CU/hr`), arm an independent host-side `colab stop -s dg-muon-01` watchdog at `<= min(900, floor(3600/R) - 120)` seconds, then run from a fresh TPU `v5e-1` session with receipt output outside the Git checkout:

```bash
# 1. Width-2048 matrix benchmarks
timeout --signal=TERM --kill-after=5s "${WALL}s" python3 training/aleph_next/muon01/probe.py \
  --execute --outer-watchdog-confirmed --mode matrix --width 2048 \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED" \
  --wall-seconds "$WALL" --out "$RECEIPT_DIR/1b_matrix.jsonl"

# 2. Matched full1b synthetic groups (only if remaining budget covers both arms)
timeout --signal=TERM --kill-after=5s "${WALL_ADAMW}s" python3 training/aleph_next/muon01/probe.py \
  --execute --outer-watchdog-confirmed --mode full1b --arm adamw --groups 1 --width 2048 \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED_A" \
  --wall-seconds "$WALL_ADAMW" --out "$RECEIPT_DIR/1b_adamw.jsonl"

timeout --signal=TERM --kill-after=5s "${WALL_MUON}s" python3 training/aleph_next/muon01/probe.py \
  --execute --outer-watchdog-confirmed --mode full1b --arm muon --groups 1 --width 2048 \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED_M" \
  --wall-seconds "$WALL_MUON" --out "$RECEIPT_DIR/1b_muon.jsonl"
```
