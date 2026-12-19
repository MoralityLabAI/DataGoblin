# DG-CUDA-03 Isolated Real-Data Continuation Pilot Handoff

**Status:** Prepared and gated. **Requires separate human approval before accessing any real production checkpoint or training on admitted data.** Zero Colab CUs; zero production checkpoint or pointer modifications.

## 1. Entry Prerequisites (DG-CUDA-03 Gates)

1. **Workstream A (Sustained RTX 5080 Soak):** 10 consecutive full-size Aleph 1B (`width=2048`, `999,352,320` params) hybrid `muon` groups (`2,621,440` synthetic positions) under VRAMorama lease (`--vram 12.5G`, `--host-reserve-gib 1.5`), finite loss/state, stable thermals and resource headroom (`LOCAL_SUSTAINED_CANDIDATE`).
2. **Workstream B (CPU Checkpoint Engineering):** `training/aleph_next/muon01/continuation_checkpoint.py` and `test_continuation_checkpoint.py` passing (`v1` two-pass TOCTOU-safe reader, `v2` atomic writer with `>=2` generations, separate `global_step` / `adamw_step` / `muon_step` / `absolute_positions` clocks, both `zero` and `adamw_first_moment` policies, exact CPU restart parity, fail-closed corruption/interruption/rollback tests).

## 2. Isolated Real-Data Pilot Protocol (Pending Separate Approval)

1. **Read-Only Parent Inspection:**
   - Locate the latest completed immutable `aleph.direct-a.continuation.v1` checkpoint (read-only; never touch its directory or `LATEST.json`).
   - Copy to a scratch-isolated local parent directory and verify every shard SHA-256 + `manifest.json` SHA-256 + `state.pt` SHA-256.
   - Verify free disk space (`>= 32 GB` for immutable `v1` parent `11.99 GB` + two `v2` generations `16.80 GB` + staging + admitted corpus slice).
2. **Isolated Migration & Tiny Next-Pack Smoke (2 microbatches):**
   - Run `migrate_v1_to_hybrid_optimizer(..., migration_policy="zero")` on the verified immutable copy (and separately `"adamw_first_moment"` as challenger).
   - Confirm inherited `global_step == parent_step`, `adamw_step == parent_step`, `muon_step == 0`, `absolute_positions == parent_abs_pos`, and exact `assignment_sha256` (`8ddc948d6788f2e8f0c4653c38c01497f885dff3575f1fdc5bf95557b3f3ed2b`).
   - Execute 1 tiny admitted-data smoke group (`2` microbatches) in an isolated scratch workspace without advancing any production cursor.
3. **Full Admitted Group + Restart Parity:**
   - Execute 1 complete admitted 128-microbatch group (`262,144` positions) using the frozen absolute-position LR schedule (`200M` warmup to `2.5e-4`, stable through `16B`, cosine to `2.5e-5` at `20B`).
   - Save an atomic `aleph.direct-a.hybrid-muon.v2` checkpoint to scratch (`LATEST_V2.json` only; never touch canonical `LATEST.json`).
   - Restart in a fresh process via `load_v2_checkpoint(...)` and verify next-group loss, grad norm, clocks, and cursor continuity.
4. **Staged Real-Data Quality Evaluation (Only After Step 3 Review):**
   - **1M-position pilot** (~4 groups) -> **10M-position dev fork** (~39 groups) comparing `zero` vs `adamw_first_moment` (and dev-only Muon LR multiplier `0.5 / 1.0 / 2.0`), evaluated on the frozen disjoint `dev_panel` and independent task retention panels.
   - Matched AdamW control must run on the same upcoming admitted packs (on hardware with verified host/VRAM fit, disclosing any backend confound); never infer Muon quality from historical runs on different data.

## 3. Deferred Follow-Ups (Explicitly Out of Scope Here)

- **Floodgates & BPD/VPD signal extraction:** Separate follow-up branch after real-data continuation and restart parity pass; read-only physical-block/visit-keyed hooks with matched-rank random/ordinary adapter controls.
- **Core-only (`muon_core`) host-RAM optimization:** Optional future experiment testing FP32 device residence for selected fixed-depth AdamW moments only if needed after all-matrix hybrid `muon` completes real-data qualification.
