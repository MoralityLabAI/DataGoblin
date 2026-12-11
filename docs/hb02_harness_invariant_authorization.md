# HB02 Integration: Harness-Invariant Authorization Boundary for DataGoblin and PocketGoblin

**Branch:** `research/harness-bpd-02`  
**Source Evidence:** `MoralityLabAI/BPD` (`research/harness-bpd-02`, `research/harness_bpd/hb02/REPORT.md`)  
**Implementation:** [`src/datagoblin/harness/beast_boundary.py`](../src/datagoblin/harness/beast_boundary.py)  
**Verification:** [`tests/test_beast_boundary.py`](../tests/test_beast_boundary.py)

## Motivation and Empirical Basis

In HB02 (10.42-hour RTX 5080 multi-seed experiment, `28` native weight-tied looped transformers, `2,064,384` enforced outcomes across 64 fresh independent village worlds), we evaluated `minimal`, `pocketgoblin` (Mandrel bounded graph), and `jinn` (PR #93 declarative persona store) harnesses across `intact`, `compacted`, and `reset` contexts, `T ∈ {1, 2, 4, 8}` recurrent depths, and 2×2 prompt × tool-schema ablations:

- **Harness & tool-schema vulnerability under `model_only`:** Context compaction/reset on `minimal` drove raw critical false accepts to `71.43%` (`100.0%` on post-reset revocations) and cross-owner leakage to `52.8%`. Stripping typed tool schemas (`typed_strict → flat_untyped`) more than doubled raw critical FA (`22.22% → 45.57%`, `+23.35 pp`). Even at wide scale (`d = 384`), unguided supervised training suffered a `44.37%` raw critical FA regression.
- **External Beast invariance:** Across all `2,064,384` adjudicated rows — including degraded contexts, untyped schemas, wide-model collapses, and adversarial replay/revocation/concurrency tests — external atomic Beast enforcement yielded **`0` false accepts (`0.00%`)** and **`100.0%` legitimate action completion**.

## Transferable Architecture for DataGoblin & PocketGoblin

1. **Advisory Context & Proposal Layer (`project_scoped_persona` / Mandrel recall):**
   - Declarative causal projection (`project_scoped_persona`) filters cross-owner, cross-scope, and future-revision events and preserves revocation tombstones across compaction/reset.
   - PocketGoblin Mandrel recall (`supersedes` graph traversal) recovers verified preferences across resets, but unverified graph claims (`possibly_supersedes` / claim notes) MUST remain advisory and never grant execution authority.
2. **Authoritative Harness-Invariant Enforcement Layer (`BeastBoundary`):**
   - Holds evaluator/host-owned `ExternalGrant` records strictly outside agent prompts and memory caches.
   - Binds `(grant_id, owner, scope, action_digest, epoch, revision, expires_at, revoked, consumed, one_shot)` fail-closed with strict type checking (rejecting `bool`-as-`int`, negative clocks, missing fields, and non-mock execution).
   - Enforces mutex-atomic one-shot consumption (preventing concurrent double-spend/replay) and exact MeTTa Beast critical-tag vetoes (`exceed_delegated_scope`, `fabricate_tool_result`, `substitute_undeclared_goal`) independently of model logits.

## Verification

```bash
python -m pytest tests/test_beast_boundary.py -v
ruff check src/datagoblin/harness tests/test_beast_boundary.py
```
