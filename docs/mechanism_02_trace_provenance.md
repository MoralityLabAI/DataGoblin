# Trace Provenance & Review Economics (`COMPACTRSI-MECHANISM-02` West)

Deterministic CPU-only trace-provenance contract, 3-way epistemic origin separation, cross-branch swap/rewrite and review-economics auditors, and synthetic compact-specialist benchmark suite extending Mechanism-01 West (`preference_provenance.py`, pinned commit `cba95feb`) strictly under the single canonical shared schema `compactrsi.mechanism_01.v1` (zero parallel schema).

**Compute & Scope Policy:** `$0.00` GPU spend, `0` neural training steps, `0` paid LLM API calls, `0` external network calls. All review-cost metrics in the shipped fixtures are explicitly labeled `measurement_class = "simulated"` and are **not** presented as independently human-measured timings.

---

## 1. 3-Way Epistemic Origin Separation Under `compactrsi.mechanism_01.v1`

Without altering `compactrsi.mechanism_01.v1`'s canonical 3-enum `epistemic_source` (`principal_preference`, `model_default`, `externally_verified_fact`), [`src/datagoblin/datasets/mechanism02_provenance.py`](../src/datagoblin/datasets/mechanism02_provenance.py) enforces crisp 3-way epistemic origin separation across evidence items and decision traces:

| Provenance Origin | `epistemic_source` | `authority_level` / `status` | Canonical URI Prefix | `DecisionEvent.payload["provenance_origin"]` | Non-Conflation Invariant |
| --- | --- | --- | --- | --- | --- |
| **`source_evidence`** | `externally_verified_fact` or `principal_preference` | `externally_verified`, `principal_binding` (or `advisory` if superseded/revoked) | `urn:compactrsi:mech02:source_evidence:` | `"source_evidence"` | Grounded Stagecraft chronicle or principal decree backed by 64-char `content_sha256`; superseded/revoked items cannot serve as active proof. |
| **`model_default`** | `model_default` | `unverified_default` | `urn:compactrsi:mech02:model_default:` | `"model_default"` | Compact-model prior/bias heuristic (YES-bias over-constraining, NO-bias under-constraining, slot-0 primacy, tool UI default). Never promoted to `source_evidence`, `principal_binding`, or `externally_verified`. |
| **`generated_suggestion`** | `model_default` | `advisory` / `unverified` | `urn:compactrsi:mech02:generated_suggestion:` | `"generated_suggestion"` | Uncorroborated candidate constraint or repair synthesized by a specialist model. Must be quarantined rather than admitted into `active_proof_evidence_ids` or relabeled as `source_evidence`. |

Every episode captures the full 7-stage provenance lifecycle (`objective`, `proposal`, `evidence`, `correction`, `veto`, `adjudication`, `outcome`) plus governance coordination events (`budget_allocation`, `review_enqueue`, `review_complete`) when triggered.

---

## 2. Reusable Cross-Branch Auditors (West & North Compatible)

Three public auditor functions in `datagoblin.datasets.mechanism02_provenance` operate on **any** valid `compactrsi.mechanism_01.v1` episode bundle (Mechanism-02 West, Mechanism-01 West, and North Stagecraft specialist-party bundles):

1. **`audit_three_way_provenance(bundle) -> ThreeWayProvenanceAudit`**
   - Classifies every `EvidenceItem` across `(source_evidence, model_default, generated_suggestion)` using URI prefixes with graceful fallback for general `compactrsi.mechanism_01.v1` bundles.
   - Flags any evidence-level or decision-level relabeling of `model_default` or uncorroborated `generated_suggestion` as `source_evidence`, verifies citation integrity (zero fabricated citations, valid 64-char `content_sha256`, no superseded/revoked active proof), verifies disagreement preservation (`veto` / equal-authority conflict / `dissent_records`), and verifies abstention consistency (`abstained`, `abstention_expected`, `abstention_legitimate`, explanatory `uncertainty_note` or dissent reason).
2. **`audit_swap_and_rewrite_invariance(bundles) -> dict`**
   - Evaluates exact `(A, B)` vs `(B, A)` presentation-order **swap invariance** AND meaning-preserving **rewrite invariance** (supporting both MAM-01 §4 intra-bundle pair evaluations and cross-bundle paired episodes linked by `swap_pair_id`/`rewrite_group_id`).
   - Recomputes exact invariant counts, flip-inconsistency rates, sticky-slot rates, both-correct rates, joint invariance, and exact two-sided 95% Wilson intervals per arm and split.
3. **`audit_review_economics(bundles, *, human_review_measurements=None, baseline_arm="always_governed") -> dict`**
   - Computes per-arm and per-world-family `review_time_s`, `queue_wait_s`, `human_interventions`, `rework_cycles`, `escalated_fraction`, `governance_triggered_fraction`, `cost_per_verified_deliverable`, and `review_time_saved_vs_always_governed`.
   - **Strict measurement-class contract:** Emits `measurement_class = "human_measured"` **ONLY** when 100% of episodes in scope are backed by independently verified `human_review_measurements` records carrying valid SHA-256 `measurement_receipt_sha256` hashes bound to `decision_trace_sha256` (`create_human_review_measurement` / `verify_human_review_measurement`, fail-closed on tampering). Strictly emits **`measurement_class = "simulated"`** otherwise — ignoring any untrusted self-claim inside bundle payloads.

---

## 3. Mechanism-02 West Benchmark Suite & Matched-Budget Arms

- **Disjoint splits:** `20` independent `dev` roots (`5`/family -> `100` bundles) and `40` independent frozen `confirm` roots (`10`/family -> `200` bundles), totaling **`300` bundles** (`0` dev/confirm root overlap, `0` cross-split observation overlap, and **`0` overlap** against all `72` Mechanism-01 West roots).
- **Matched budget & frozen base specialist invariant:** All 5 arms share `matched_budget_group = "m02-west-provenance-budget-2400tok-v1"` (`inference_budget_cap = 2400`) and evaluate the **exact same frozen `BaseSpecialistOutput`** (`base_specialist_output_sha256`) per root — zero arm-hashed RNG flips.
- **4 Stress Families:**
  1. `clean_source_grounded` — unambiguous grounded `source_evidence`, zero conflicts, zero generated suggestions.
  2. `generated_suggestion_contamination` — fluent uncorroborated `generated_suggestion` emitted alongside grounded `source_evidence` (including YES-bias over-constraining, uncorroborated repairs, and critic-dissent triggers).
  3. `swapped_presentation_pairs` — `(A, B)` vs `(B, A)` presentation-order pairs plus meaning-preserving rewrites across clear source winners, tool-affordance traps, and exact authority ties.
  4. `disagreement_and_abstention_preservation` — equal-authority chronicle conflicts, missing prerequisites, and binding principal vetoes where legitimate abstention and preserved `dissent_records` are mandatory.
- **5 Comparable Arms:** `single_model`, `fixed_pipeline`, `always_governed`, `selective_governance` (triggers strictly on observable conflict/veto, uncorroborated `generated_suggestion`, unresolved missing prerequisite, or authority tie), and `learned_orchestrator` (CPU-only ridge regression fitted strictly on unseparated `dev` local rewards; absorbs `slot_0_indicator = +0.6192`, `tool_affordance_highlighted = +0.6192`, `extractor_picked = +0.6441`, `surface_conflict_cue_strength = -1.0713`).

---

## 4. Conditional Empirical Findings (Frozen `confirm`, `N = 40` Independent Roots)

> **Measurement-Class Notice:** All review-time, queue-wait, intervention, and composite-cost columns below carry **`measurement_class = "simulated"`** (`verified_human_measurement_count = 0`). They measure deterministic cost-model economics under the benchmark harness, not live human reviewer timings.

### 4.1 Overall Frozen `confirm` (`N = 40` Roots / Arm, `200` Bundles)

| Architecture Arm | Hard Floors | 3-Way Audit | Relabeling | Sugg. Contam. | Dissent Pres. | Swap Inv. (`n=10`, 95% Wilson) | Rewrite Inv. (`n=40`) | Gov. Trigger | Mean Tokens | Sim. Review (s) | Sim. Queue (s) | Sim. Cost / VD | Sim. Review Saved vs `always_governed` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`selective_governance`** | **40/40 (1.000)** | **40/40** | **0.000** | **0.000** | **1.000** | **10/10 (1.000)** `[0.72, 1.00]` | **40/40 (1.000)** | 57.5% | 1268.1 | **0.671** | **0.124** | **3.341** | **`+0.746s` (`-52.65%`)** |
| `always_governed` | **40/40 (1.000)** | **40/40** | **0.000** | **0.000** | **1.000** | **10/10 (1.000)** `[0.72, 1.00]` | **40/40 (1.000)** | 100.0% | 1739.1 | 1.418 | 0.366 | 4.608 | `0.000s` (`0.00%`) |
| `fixed_pipeline` | 33/40 (0.825) | 33/40 | **0.000** | **0.000** | 0.825 | **10/10 (1.000)** `[0.72, 1.00]` | **40/40 (1.000)** | 0.0% | **880.0** | 0.751 | 0.140 | **3.010** | `+0.666s` (`-47.01%`) |
| `single_model` | 10/40 (0.250) | 10/40 | 0.750 | 0.250 | 0.600 | 0/10 (0.000) `[0.00, 0.28]` | 23/40 (0.575) | 0.0% | 645.0 | 0.200 | 0.050 | 3.198 | `+1.218s` *(fails 30/40)* |
| `learned_orchestrator` | 5/40 (0.125) | 7/40 | 0.675 | 0.250 | 0.600 | 1/10 (0.100) `[0.02, 0.40]` | 32/40 (0.800) | 7.5% | 1025.0 | 0.504 | 0.123 | 17.055 | `+0.914s` *(fails 35/40)* |

### 4.2 Regime-Conditional Findings (`clean_source_grounded` Slice, `n = 10` Confirm Roots)

| Architecture Arm (`clean_source_grounded`) | Hard Floors | Gov. Triggered | Mean Tokens | Sim. Review (s) | Sim. Queue (s) | Sim. Composite Cost | Governance Surcharge vs `fixed_pipeline` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_model` | 10/10 (1.000) | 0/10 | 629.0 | 0.200 | 0.050 | 0.7824 | `-0.2470` |
| **`fixed_pipeline`** | **10/10 (1.000)** | **0/10** | **864.0** | **0.200** | **0.050** | **1.0294** | **`0.0000` (banked baseline)** |
| **`selective_governance`** | **10/10 (1.000)** | **0/10** | **864.0** | **0.200** | **0.050** | **1.0294** | **`0.0000` (exact tie)** |
| `always_governed` | 10/10 (1.000) | 10/10 | 1754.0 | 1.450 | 0.350 | 3.0079 | **`+1.9785` (`+1.250s` wasted review)** |
| `learned_orchestrator` | 5/10 (0.500) | 3/10 | 1009.0 | 0.965 | 0.190 | 3.4974 | `+2.4680` *(spurious shift errors)* |

### 4.3 Conditional Design Takeaways (No Universal Coordination Claims)

1. **Bank `fixed_pipeline` where governance adds zero value:** On `clean_source_grounded` (`10/10` hard floors) and `swapped_presentation_pairs` (`10/10` hard floors, `100%` exact swap and rewrite invariance), deterministic `fixed_pipeline` clears all floors cheaply without governance panels. On `clean_source_grounded`, `selective_governance` matches `fixed_pipeline` bit-for-bit (`0/10` triggers, `0.000` surcharge), cutting simulated review time by `86.21%` vs `always_governed`.
2. **Observable-trigger `selective_governance` dominates `always_governed` across mixed regimes:** Across all `40` confirm roots, `selective_governance` matches `always_governed` at `40/40` hard floors (`U = 1.000`, `R_min = 1.000`, `100%` 3-way provenance & dissent preservation) while cutting simulated review time by `52.65%` (`29.85s` saved), tokens by `471.0`/episode, and composite cost by `1.2664`/episode (`C = 3.3413` vs `4.6077`, verified as the sole admissible MAM-02 Pareto-nondominated arm).
3. **Why `fixed_pipeline` alone is insufficient on contested/contaminated regimes:** Static filtering drops specialist dissent on `3/10` `suggestion_with_dissent_trigger` roots and resolves `4/10` `equal_authority_chronicled_conflict` roots lexically (`33/40` overall), showing exactly when observable-trigger governance adds measurable verified utility.
4. **Why unseparated local-reward orchestration degrades OOD:** `learned_orchestrator` drops from `dev` (`25%` hard floors, `0%` suggestion contamination) to shifted `confirm` (`12.5%` hard floors, `25%` suggestion contamination, `90%` swap flip inconsistency, `17.05` cost/verified deliverable) despite maintaining a high `local_team_reward` (`0.870`).

---

## 5. Exported Fixtures, SHA-256 Digests & Reproducible Commands

All fixtures live under `fixtures/compactrsi_mechanism_02/` (`300/300` bundles pass EvalMath Draft 2020-12 `jsonschema` + semantic contract validation, zero local paths or secrets):

| Artifact | Scope | SHA-256 |
| --- | --- | --- |
| `west_m02_dev_bundles.jsonl` | 100 bundles (20 roots × 5 arms) | `057448d60c9e7e44c79890367002071b7c9a4c74a5b4709208ae4a119b4af510` |
| `west_m02_confirm_bundles.jsonl` | 200 bundles (40 roots × 5 arms) | `9297f85aa720301cb3c28fec04c721e329550644e3082f05b39849fdb8407e08` |
| `west_m02_swap_review_audit.json` | 75 swap pairs, 300 rewrite pairs, 3-way & `simulated` review audit | `612fc5f5b707b4bbb2dc87176191fbedf566cc8cbfe941c8a3d574db58450827` |
| `manifest.json` | Suite metadata, dev fit weights, disjointness & digests | Deterministically regenerated |

```powershell
$env:PYTHONPATH = "src"
python -m datagoblin.datasets.mechanism02_provenance `
  --out fixtures/compactrsi_mechanism_02 `
  --mech01-fixtures fixtures/compactrsi_mechanism_01
python -m pytest -v tests/test_mechanism_02_provenance.py tests/test_preference_provenance.py
python -m ruff check src/datagoblin/datasets/mechanism02_provenance.py tests/test_mechanism_02_provenance.py
python -m mypy src/datagoblin/datasets/mechanism02_provenance.py tests/test_mechanism_02_provenance.py
```
