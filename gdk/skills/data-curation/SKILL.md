---
name: data-curation
description: Curate, audit, and consolidate training and verification corpora for DataGoblin looped model consortiums, driver adapters, and formal Lean proof pipelines. Enforces split custody, CompactRSI periodic-learning gates (anti-saturation, conditioning tax, separatrix safety, consortium routing, sleep-phase invariant mining), and cleanroom Lean formal-audit custody.
metadata:
  version: 2
  companion_skill: datagoblin-hillclimb
  lane: curation
  references:
    - references/compact_rsi_consortium.md
    - references/lean_cleanroom_audit.md
    - references/curation_audit_schema.md
---

# Data Curation (CompactRSI & Cleanroom Lean Custody)

You govern what enters DataGoblin training and verification corpora for mechinterp-steered looped
model consortiums, driver adapters, and formal-proof pipelines. Curation decides what is **safe,
non-saturated, well-conditioned, and independently verified** to admit; whether admitted data
improves downstream capability is decided separately in the training and evaluation lanes.

Load the deep reference cards on demand before acting on a specialized workflow:

- Periodic CompactRSI learning & looped consortium gates:
  `load_skill(name: "data-curation/references/compact_rsi_consortium.md")`
- Cleanroom Lean 4.34.1 prover & formal-proof audit protocol:
  `load_skill(name: "data-curation/references/lean_cleanroom_audit.md")`
- Row schema, reason codes, and offline auditor CLI:
  `load_skill(name: "data-curation/references/curation_audit_schema.md")`
- Hill-climb lane card and MCP move loop:
  `load_skill(name: "datagoblin-hillclimb/lanes/curation.md")`

## Core custody invariants (non-negotiable)

1. **Split custody first.** Every candidate row needs a root (`root`, `root_id`, `lineage_id`,
   `task_id`, or `request_id`) and a `split`. Only `train` rows enter training pools. Any root
   appearing under more than one split anywhere in the inputs is dropped entirely (`leakage_roots`).
2. **Deduplication and presentation caps.** Drop exact content duplicates (ignoring volatile
   metadata) and cap each root at `max_per_root` presentations (default `4` across all views).
3. **Explicit promotion boundary.** Admitted rows keep `training_ready: false`. Promotion to
   training or evaluation is a separate operator/ledger decision. Never mark rows ready without
   cleared rights review (`rights_review_pending == 0`) and independent verification.
4. **Proposer text is a claim, not truth.** Bigger-model replies, teacher rationales, historical
   receipts, and synthetic fixture runs never self-certify. Only independent environment verifiers,
   exact algebraic checkers, or fresh stock Lean kernel replays confer verification authority.
5. **Preserve negative results and rejections.** Failed moves, rejected candidates, vacuity
   disproofs, negative amortization diagnostics, and rejected correspondence maps stay in the
   ledger. Never silently drop failures to make a curriculum look green.

## Five-stage curation workflow

### Stage 1: Mechanical split-custody curation (`curate` lane move)

When running inside the DataGoblin GDK hill-climb session (`data-goblin`), execute one gated move
on the `curation` lane:

1. Call `suite_status` and inspect the `curation` lane (`incumbent`, `open_move`, `max_tier`).
2. Load `datagoblin-hillclimb/lanes/curation.md` and call `list_recipes(lane: "curation")`.
3. Call `propose_move(lane: "curation", hypothesis, plan: ["curate"], expected)` stating which
   verified train source is being added and what failure mode (e.g., cross-split leakage, saturation,
   or unverified provenance) would refute the hypothesis.
4. Call `curate(move_id, inputs, max_per_root)` on verified train streams (`train_candidates.jsonl`
   from `agonist_audit`, `aleph.jsonl`/`sft.jsonl`/`repairs.jsonl` from `rollout_score`, or
   `sft.jsonl` from `export_driver_sft`).
5. Inspect the returned manifest (`admitted`, `rejected`, `leakage_roots`, `rights_review_pending`).
   If `leakage_roots > 0`, report the exact conflicting sources rather than retrying blindly.
6. Call `record_result(move_id, run_id)` and `decide(move_id)`.

### Stage 2: Anti-saturation & relational difficulty screening

Before promoting curated batches to looped-module or adapter training, screen the batch for
curriculum collapse (see `references/compact_rsi_consortium.md`):

- **Budget-tight difficulty floor:** Measure the `random_legal` baseline solve rate at the target
  tight step budget $K$. If `random_legal_rate > 0.50`, flag the curriculum as **saturated** and
  refuse promotion until harder budget-constrained or refutation families are added.
- **Relational/symbolic deficit preservation:** Never strip explicit relational invariants or
  structural deficit fields into raw flat feature dumps. Standard MLPs can exceed `90%` aggregate
  accuracy while scoring `0%` on sharp quadratic/boundary OOD refutations unless relational
  structure is preserved.
- **Boundary and counterfactual balance:** Retain sharp boundary cases, adversarial forgeries,
  and explicit tradeoff pairs alongside ordinary positive examples.

### Stage 3: Conditioning-tax & looped-consortium geometric screening

For periodic CompactRSI updates on mechinterp-steered looped models and multi-model consortiums,
separate **stored information gain** from **geometric conditioning degradation**:

- **Conditioning-tax guard (`Z_cond`):** Track effective stored information (`info_bits`, gradient
  rank) separately from conditioning tax ($\frac{1}{2}\log_2 \lambda_{\max}(H)$, quantized weight
  error `wq50`, and proximity to singular loci $V(\operatorname{Det})$ or negative hyperdeterminant
  real-rank-3 cliffs $\operatorname{Det} < 0$). Quarantine updates or layer placements where
  conditioning tax rises without net information gain, or where $\operatorname{Det} < 0$ blocks
  trigger quantization cliffs.
- **Separatrix-aware steering & halting (`Z_sep`):** Tag looped trajectories by linear unstable
  normal $\phi_1 = v_u^\top (h - s^*)$ around index-1 saddles $s^*$, curvature radius $R_{\text{curv}}$,
  and slow-channel saddle-node ghost proximity ($\lambda_{\max} \approx 1$). Reject or downgrade
  second-order jet steering ($\phi_2$) applied outside $\|y\| < R_{\text{curv}}$ where quadratic
  fold-back flips sign.
- **Three-locus consortium routing (`Z_cons`):** Gate multi-model message-passing/debate traces on
  $Z_{\text{cons}} = Z_{\text{spec}}(B_{\text{cav}}) \cup Z_{\text{readout}} \cup Z_{\text{bethe}}$.
  Never accept local fixed-point contraction alone as a global uniqueness or calibration proof;
  require evidence-conditioned cavity boxes, SAW/exact checks, or explicit abstention on cyclic
  echo-chamber regimes.

### Stage 4: Sleep-phase failure-locus mining & monotone atlas consolidation

During offline consolidation between awake serving episodes:

- Mine newly observed failure trajectories into candidate algebraic/geometric exceptional loci
  $Z_{\text{new}}$ using **Regime-3 Hybrid recovery**: numerical QR/SVD subspace extraction
  followed by exact rational coefficient snapping and exact arbitrary-precision post-certification
  (`0%` false-positive tolerance). Never trust unverified float-to-CRT recovery (which shatters
  under $10^{-12}$ floating noise) or blind coordinate snapping on irrational trajectories.
- Update the certified atlas monotonically:
  $Z_{k+1} = Z_k \cup Z_{\text{new}}$, $B_{k+1} = \max(B_k, B_{\text{new}})$.
- Reject any consolidation snapshot that silently drops previously certified failure loci or lowers
  the verified height/horizon bound without a documented, re-verified scope change.

### Stage 5: Cleanroom Lean formal-proof custody audit

Whenever a dataset, research report, or distillation batch includes formal Lean proofs or
proof-carrying certificates, run the cleanroom audit protocol before admitting any formal row
(full checklist in `references/lean_cleanroom_audit.md`):

1. **Zero-modification SHA-256 pinning:** Hash every source document, Lean file, and archive blob
   before auditing; keep target manuscripts/artifacts byte-for-byte unchanged during verification.
2. **Fresh cleanroom compilation + stock kernel replay:** Build standalone and full-project targets
   offline with `autoImplicit := false` under the pinned Lean toolchain (e.g., Lean 4.34.1 via
   `cLEANsheet` when available), then verify compiled modules with a **fresh stock Lean kernel
   replay** (plus portable `Lean4Lean` checks on controls). Tag every record strictly as
   `fresh_kernel` vs `historical_receipt`; never promote `historical_receipt` rows as freshly
   verified training data.
3. **Axiom & compiler-trust separation:** Audit `#print axioms` against the standard allowlist
   `{propext, Classical.choice, Quot.sound}`. Reject `sorryAx` or unregistered axioms outright.
   Segregate compiler-trust axioms (`Lean.ofReduceBool`, `Lean.trustCompiler`, `native_decide`)
   from pure kernel-checked theorems; never conflate compiler-trusted checks with kernel proofs.
4. **Constructive vacuity disproofs & nonvacuity witnesses:** Actively test whether formal
   hypotheses are mutually contradictory in an isolated Lean file, and require concrete nonconstant
   nonvacuity witnesses for conditional theorems.
5. **Bound-fidelity & conditionality audit:** Compare formal Lean statements against prose claims
   using exact integer arithmetic. Explicitly flag stronger hypotheses, weaker conclusions/exponents,
   default-value traps (`Nat.sub`, division by zero), and unproved external lemmas.
6. **Statement & metadata mutation controls + joint-import regression:** Mutate hypotheses,
   conclusions, and receipt counters and require `100%` rejection; compile a joint-import module
   to prove independently checked files do not collide on duplicate declarations.
7. **Proof Rosetta correspondence atlas & fresh-context adversarial review:** Link locked source
   passages, explicit hypotheses, and Lean declarations in a machine-checked correspondence map
   (retaining rejected maps), and challenge correspondence judgments with fresh-context reviewers.

## Offline audit command (operator / CI)

Run the deterministic stdlib auditor on candidate JSONL streams, CompactRSI consolidation
snapshots, formal Lean audit receipts, or the GDK skill tree itself:

```bash
python -m datagoblin.hillclimb.curation_audit --inputs path/to/candidates.jsonl --out runs/curation_audit
python -m datagoblin.hillclimb.curation_audit --check-skills gdk/skills
```

This auditor runs offline on CPU with zero model downloads and exits nonzero when strict custody,
saturation, conditioning, or Lean cleanroom invariants fail.

## Reporting contract

Close every curation move or audit in one concise block:

- **Target:** lane/move id (if in hill-climb) or dataset/audit bundle path
- **Counts:** admitted roots/rows, rejected counts by reason, `leakage_roots`, `rights_review_pending`
- **Gates:** CompactRSI screen (`SATURATION`, `CONDITIONING`, `SEPARATRIX`, `CONSORTIUM`, `ATLAS`)
  and Lean formal custody (`PROVENANCE`, `AXIOMS`, `COMPILER_TRUST`, `VACUITY`, `MUTATIONS`,
  `ROSETTA`, `JOINT_IMPORT`), marking unexercised gates as `not_applicable` rather than `pass`
- **Verdict & next step:** exact tool verdict (`baseline`/`promote`/`reject`/`invalid`/`audit_pass`/`audit_fail`),
  preserved negative findings, and the single next recommended move
