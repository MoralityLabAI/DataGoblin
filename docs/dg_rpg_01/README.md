# DG-RPG-01 — GoblinWorld: Scientific Agency and Self-Development

`DG-RPG-01` is a multi-wave Claude Fable 5.2 (`claude-fable-5-2`) scientific research campaign inside `DataGoblin` building on `DG-SRS-01` (PR #130), `DG-COTP-03` (PR #127), and CoT-Proxy (`arXiv:2611.33148`).

## Campaign Summary

- **Model:** `claude-fable-5-2` via Anthropic Message Batches (`effort = high` for exploration, special experiments, and Round-3 deep continuations; `effort = medium` delimiter-separated monograph synthesis repair)
- **Custody:** Strictly `research_only` (`training_eligible = false`) across all Fable outputs; never mixed into authorized open-teacher training corpora.
- **Budget Reconciled (Shared Ledger):** `46/46` requests succeeded, `$19.6132` DG-RPG-01 spend (`319,154` input tokens, `916,829` output/thinking tokens), bringing the shared DG-COTP ledger (`$80.00` cap / `$72.00` usable cap) to `$62.9979` committed with `$9.0021` remaining usable and the `$8.00` safety reserve untouched.
- **External Execution & Formal Verification:** All actions, dynamic world shocks, exact `fractions.Fraction` oracles, read-only Aleph Step-383 telemetry audits, and isolated stripped-environment Lean 4.35 (`leanprover--lean4---v4.35.0`) kernel checks run strictly outside the Fable actor on CPU.
- **Lean 4.35 Kernel Verification:** `13/14` candidate Lean 4 files (`73` distinct theorems) passed isolated Lean 4.35 kernel verification with zero `sorry` and zero non-standard axioms (standard core / `[propext, Quot.sound]` only); `1/14` (`GW-03` R1) failed cleanly due to an unavailable `Mathlib` import and was subsequently self-repaired by Fable in `GW-03` R3 into 10 pure core Lean 4 theorems that passed cleanly.

## Key Artifacts

- **Research Atlas:** [`reports/dg_rpg_01/GOBLINWORLD_RESEARCH_ATLAS.md`](../../reports/dg_rpg_01/GOBLINWORLD_RESEARCH_ATLAS.md)
- **Ten Scientific Monographs:** [`reports/dg_rpg_01/monographs/`](../../reports/dg_rpg_01/monographs/) (`GW-01` through `GW-10`)
- **Complete Multi-Turn Trajectories:** [`reports/dg_rpg_01/trajectories/`](../../reports/dg_rpg_01/trajectories/)
- **Special Experiments (6 Counterfactuals, 4 Council-vs-Unified, 2 Memory-vs-Stateless):** [`reports/dg_rpg_01/special_experiments_report.json`](../../reports/dg_rpg_01/special_experiments_report.json)
- **Isolated Lean 4.35 Proofs & Receipts:** [`reports/dg_rpg_01/lean/`](../../reports/dg_rpg_01/lean/) and [`reports/dg_rpg_01/lean_verification_receipts.json`](../../reports/dg_rpg_01/lean_verification_receipts.json)
- **Error & Repair Taxonomy (`30` structured entries + `12` preserved truncated attempts):** [`reports/dg_rpg_01/error_and_repair_taxonomy.json`](../../reports/dg_rpg_01/error_and_repair_taxonomy.json)
- **Ranked Follow-Up Gyms (`10` CPU gyms):** [`reports/dg_rpg_01/ranked_followup_gyms.json`](../../reports/dg_rpg_01/ranked_followup_gyms.json)
- **Pinned Source Inventory (`47` verified Git blob links across `9` repos):** [`reports/dg_rpg_01/source_inventory_manifest.json`](../../reports/dg_rpg_01/source_inventory_manifest.json)
- **Campaign Receipt:** [`reports/dg_rpg_01/campaign_receipt.json`](../../reports/dg_rpg_01/campaign_receipt.json)

## Reproducibility

```bash
# Run offline unit & artifact integrity tests (CPU-only, zero API calls)
PYTHONPATH=src pytest tests/test_dg_rpg_01.py -v

# Replay any verified Lean 4.35 proof independently
lean reports/dg_rpg_01/lean/GW-07_r3.lean

# Run preflight check against local repo checkouts
PYTHONPATH=src python scripts/run_dg_rpg_01_campaign.py --checkouts /path/to/local_checkouts.json --preflight-only
```
