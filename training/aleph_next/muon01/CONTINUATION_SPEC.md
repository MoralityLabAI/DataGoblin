# DG-MUON-LOOP Matched Checkpoint Continuation Specification

**Status:** Design & schema contract prepared (zero Colab CUs, no production checkpoint modified, no live continuation launched). Execution remains gated on completed RTX 5080 `DG-MUON-LOOP` qualification and separate human approval.

## 1. Immutable Lineage & Source Checkpoint Contract

- **Source checkpoint:** Verify the actual latest completed immutable AdamW continuation checkpoint (`aleph.direct-a.continuation.v1`) read-only before branching. Never mutate the source directory, pointer, or production cursor.
- **Frozen invariants preserved across all continuation arms:**
  - Architecture: Direct-A (`999,352,320` unique params, 14 physical blocks, 24 executed blocks under `R=2, S=1`, tied `49,152`-vocab embedding, `2,048` context, BF16 dense work, FP32 master weights & gradient accumulation).
  - Global absolute token clock (`absolute_positions`) and frozen LR schedule (`200M` warmup to `2.5e-4`, stable through `16B`, cosine decay to `2.5e-5` at `20B`).
  - Exact same upcoming admitted shard slice, document masks, valid-label denominator, and RNG seed across arms without advancing the production stream cursor.
  - Tied `embed.weight` and all `29` RMSNorm tensors remain on FP32 AdamW with their exact inherited `(m, v)` moments and AdamW bias-correction step counter (`adamw_step`) preserved.

## 2. Versioned Hybrid Checkpoint Schema (`aleph.direct-a.hybrid-muon.v2`)

Never overload `aleph.direct-a.continuation.v1` or fabricate fake `v` tensors for Muon parameters. Every hybrid continuation checkpoint writes an explicit v2 manifest verified before atomic pointer swap (retaining >= 2 durable generations):

- `schema`: `"aleph.direct-a.hybrid-muon.v2"`
- `parent_checkpoint`: immutable source checkpoint path/tag, manifest SHA-256, `parent_schema`, `parent_step`, and `parent_absolute_positions`.
- `placement`: exact output of `optimizer_placement.validate_native_placement(...)` (`arm` in `{"adamw", "muon", "muon_core", "muon_shell"}`, `assignment_sha256`, `muon_parameters`, `adamw_parameters`, `optimizer_bytes`, `host_payload_bytes`).
- `clocks`:
  - `absolute_positions`: inherited cumulative non-padding position count (drives global LR schedule).
  - `adamw_step`: inherited AdamW bias-correction step for all AdamW-owned parameters (`embed.weight`, 29 RMSNorms, and non-Muon blocks in `muon_core` / `muon_shell`).
  - `muon_step`: distinct Muon step counter starting at `0` at migration boundary (tracked separately per physical group if needed).
  - `muon_lr_multiplier`: predeclared dev-selected multiplier (default `1.0` with Moonshot RMS scale `0.2 * sqrt(max(rows, cols))`).
- `migration_policy`:
  - `muon_momentum_init`: explicitly `"zero"` (primary) or `"adamw_first_moment"` (challenger, recording exact mapping, beta transition `0.9 -> 0.95`, and whether bias-correction was applied).
  - `blended_warmup_steps`: `0` (default) or explicit `16..32` if testing blended transition.
- `per_shard_payloads`: each parameter shard (`p0000.pt` .. `p0127.pt`) stores:
  - `name`, `shape`, `algorithm` (`"adamw"` or `"muon"`), `site` (`"core"`, `"shell"`, `"embed_or_norm"`), `weight` (FP32 master), `m` (FP32), and `v` (FP32 for `"adamw"` only; omitted for `"muon"`).
  - Manifest records SHA-256, dtype, shape, and exact byte count per shard; restore verifies all hashes, schema, placement digest, and cursor before mutating live state.

## 3. Matched Continuation Arms (Same Immutable Parent & Admitted Packs)

| Arm | Placement | Hidden Muon Momentum Init | Fallback AdamW State |
|---|---|---|---|
| **A (Control)** | `adamw` | N/A | Full inherited `(m, v, adamw_step)` |
| **B (Hybrid Zero)** | `muon` (or `muon_core`) | Zero-initialized (`m = 0`, `muon_step = 0`) | Inherited `(m, v, adamw_step)` for all AdamW-owned params |
| **C (Hybrid Mapped)** | `muon` (or `muon_core`) | Initialized from parent AdamW `m` (explicitly logged) | Inherited `(m, v, adamw_step)` for all AdamW-owned params |

## 4. Pre-Launch CPU & Backend Qualification Gates

Before any live continuation run (requiring separate human approval):
1. CPU exact tiny-fixture round-trip: save `v2` checkpoint -> verify all shard hashes & placement SHA-256 -> restore -> bit-exact next-step parity vs uninterrupted run.
2. Fail-closed corruption tests: wrong `arm`, altered `assignment_sha256`, missing/unexpected `v`, truncated shard, stale cursor, or mismatched `parent_checkpoint` hash must all raise and abort before state mutation.
3. Independent rollback test: verify parent `v1` checkpoint remains untouched and restorable after branching.
4. Dev-only LR multiplier sweep (`0.5 / 1.0 / 2.0`) on a fixed immutable dev slice, followed by frozen confirmation on disjoint held-out panels comparing NLL, verified task retention, and measured compute per matched loss.
5. Floodgates and BPD/VPD signal extraction remain strictly deferred to a separate follow-up branch after training/checkpoint parity passes.
