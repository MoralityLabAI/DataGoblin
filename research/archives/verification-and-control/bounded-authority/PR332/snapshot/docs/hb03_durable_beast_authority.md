# HB03-E: Durable Transactional Beast Authority Store (Mock-Only)

This document summarizes the HB03-E extension to `datagoblin.harness` (`src/datagoblin/harness/durable_beast.py`), extending the in-memory `BeastBoundary` from HB02 (`df94803d38fafbe855cad182e3cae224ace878b0`) into a crash-safe, multi-process transactional authorization store.

## Architecture

- **Transactional SQLite ledger (`WAL` + `BEGIN IMMEDIATE` + `synchronous=FULL`)**: serializes all grant issuance, revocation, epoch bumps, and atomic one-shot consumption across independent OS processes.
- **Append-only SHA-256 hash-chained `audit_log`**: every grant lifecycle and adjudication event links `(seq, prev_hash -> entry_hash)` so post-hoc row alteration or truncation is detected (`audit_chain_corrupted`).
- **Independent external host anchor file (`*.anchor.json`, atomically replaced with `fsync`)**: persists `(store_instance_id, host_epoch, monotonic_floor_ms, chain_seq, chain_head_sha256)` outside the SQLite database while holding the `BEGIN IMMEDIATE` write lock. Restoring an older database backup is caught immediately (`store_rollback_detected`).
- **Strictly host-owned verification**:
  - **Identity (`HostIdentity`)**: asserted by the host process, never sourced from untrusted model output.
  - **Monotonic clock (`clock_ms` + `monotonic_floor_ms`)**: persists high-water time and rejects backwards clock regressions (`clock_rollback_detected`) and expired grants (`grant_expired`).
  - **Epoch (`host_epoch`)**: host-controlled `bump_epoch()` immediately invalidates all prior-epoch grants (`stale_host_epoch`).
  - **Action semantics (`MockActionProposal`)**: host recomputes the canonical SHA-256 action digest directly from structured fictional mock parameters, blocks `mock_only=False` (`non_mock_action_blocked`), and enforces MeTTa critical-tag vetoes (`beast_critical_tag_veto`).
- **Fail-closed unavailability handling**: missing, unreadable, corrupted, or unanchored stores ALWAYS return `DurableDecision(allowed=False, reason=...)` without elevating to permissive behavior.

## Evidence Scope

`tests/test_durable_beast.py` provides **synthetic host conformance** evidence across real OS subprocesses (`subprocess.Popen`) — distinct from the native frozen-checkpoint neural model evidence in `MoralityLabAI/BPD` (`research/harness_bpd/hb03/`). All execution remains strictly fictional and mock-only.
