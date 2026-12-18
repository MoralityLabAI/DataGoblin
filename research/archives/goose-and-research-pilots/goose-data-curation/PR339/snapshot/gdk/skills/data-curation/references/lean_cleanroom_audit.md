# Cleanroom Lean Prover & Formal-Proof Audit Protocol

This reference codifies the reusable, CPU-only Lean 4 cleanroom verification and manuscript/claim
correspondence audit discipline for DataGoblin curation. Use it whenever candidate training data,
proof-carrying controller certificates, or research manuscripts claim formal verification in Lean.

Its central principle is **provenance honesty**: historical receipts, partial lemmas, compiler-trusted
evaluations, and conditional theorems are all valuable ledger artifacts, but none may be promoted
as unconditional fresh-kernel proofs.

## 1. Ten-stage cleanroom audit pipeline

Execute these stages in order and preserve every intermediate receipt, failure, and rejection:

### Stage 1: Zero-modification source pinning
- Compute SHA-256 digests for every audited source file (manuscripts, specs, Lean modules,
  manifest files, and archive blobs) **before** running any verifier or script.
- Keep target manuscripts and source artifacts byte-for-byte unchanged during the entire audit.
  Any proposed repair or cleanroom counterexample goes into a separate audit directory.
- Verify archive-to-Git blob parity (every file in a packaged bundle matches its pinned Git tree).

### Stage 2: Cleanroom standalone & full-project builds (`autoImplicit := false`)
- Build every standalone module and full project offline from pinned sources under an explicit
  pinned Lean toolchain (e.g., Lean `4.34.1`) and pinned Mathlib/dependency cache.
- Enforce `set_option autoImplicit false` (or project-wide `autoImplicit := false`). Unbound
  implicit variables frequently hide broken theorem statements that accidentally compile under
  default settings.
- When using cleanroom wrappers such as `cLEANsheet`, record tool limits honestly (for example,
  file-size caps such as 16 MB on generated certificates, or missing export-replay support on a
  given Lean release) and never silently skip targets that exceed those limits.

### Stage 3: Fresh stock kernel replay & external checker controls
- Run a **fresh stock Lean kernel replay** against the compiled environment independently of any
  historical log or cached build summary.
- When `cLEANsheet` export replay is unavailable for the pinned Lean version, run the pinned stock
  Lean kernel checker separately and log that fallback explicitly.
- Where portable, run an independent external kernel checker (e.g., `Lean4Lean` on an isolated
  toolchain) against positive proof exports **and** deliberately corrupted proof exports to confirm
  the checker accepts valid exports and rejects tampered ones.
- Tag every declaration record with explicit provenance:
  - `fresh_kernel`: replayed in the current cleanroom run by the stock Lean kernel (or external
    kernel checker).
  - `historical_receipt`: inherited from a prior run not replayed in this cleanroom session.
  - **Curation gate:** Only `fresh_kernel` rows are admissible for formal-proof training promotion.

### Stage 4: Axiom allowlist & compiler-trust separation
- Run `#print axioms <decl>` (or programmatic environment axiom inspection) on every audited
  declaration.
- **Pure-kernel standard allowlist:** `{propext, Classical.choice, Quot.sound}` (or subsets
  thereof).
- **Hard reject:** Any declaration depending on `sorryAx`, `admit`, or unregistered custom axioms.
- **Mandatory compiler-trust separation:** Declarations depending on `Lean.ofReduceBool`,
  `Lean.trustCompiler`, or `native_decide` require **additional compiler trust** beyond the Lean
  kernel. Record them in a separate `compiler_trust_required` bucket — never mix their counts into
  pure kernel-checked totals. Whenever feasible, also verify a smallest representative finite
  certificate **without** compiler axioms.

### Stage 5: Joint-import regression
- Independently compiling files can silently conflict on duplicate declaration names, incompatible
  instances, or clashing namespaces when combined.
- Compile a single cleanroom joint-import umbrella module importing every audited module together.
  Record `joint_import_ok: true` only when the combined environment builds cleanly with zero
  collisions.

### Stage 6: Constructive vacuity disproofs & concrete nonvacuity witnesses
- A Lean theorem that compiles cleanly can still be **vacuously true** if its hypotheses are
  mutually contradictory (for example, a gap/vanishing premise that conflicts with a nonzero
  monomial or field-coefficient assumption).
- **Vacuity attack:** For every main theorem, attempt in a separate isolated Lean file to prove
  that the stated hypotheses imply `False` (or collapse the target domain to empty/trivial). If
  such a conflict is proved, record `vacuity_conflict_detected: true` and block formal promotion
  of that statement until repaired.
- **Nonvacuity defense:** For every conditional theorem admitted to the corpus, require a
  machine-checked **concrete nonvacuity witness** — an explicit nonconstant/nontrivial instance
  satisfying every hypothesis simultaneously (`nonvacuity_witness_checked: true`).

### Stage 7: Statement strength, bound-fidelity & conditionality audit
- Compare every locked prose claim against its linked Lean declaration:
  - **Stronger hypotheses:** Did Lean add an extra hypothesis absent from the prose claim?
  - **Weaker conclusions / exponents:** Recompute decimal or asymptotic bounds with exact integers
    or rationals. Never accept a Lean theorem proving a weaker constant or exponent (e.g., proving
    `80` while prose claims `80.73`) as certifying the stronger prose bound.
  - **Default-value semantics:** Audit `Nat.sub` truncation at zero, division-by-zero returning `0`,
    and integer-scaling vs rational bridges. Explicitly record what sits *outside* the formal proof
    (e.g., JS/Python executable verifier correspondence or external literature lemmas).
  - **Explicit conditionality:** If a theorem depends on an external unproved hypothesis or cited
    lemma, mark `conditional: true` and list each external obligation explicitly. Never label a
    conditional theorem unconditional.

### Stage 8: Statement & metadata mutation controls
- Run systematic negative controls against both the Lean kernel and the audit ledger:
  - **Statement mutations:** Drop a load-bearing hypothesis, weaken a precondition, or strengthen
    a conclusion (e.g., removing a height/coupling premise or sharpening a threshold) and verify
    that Lean **rejects 100%** of mutated statements.
  - **Metadata & receipt mutations:** Tamper with SHA-256 hashes, boolean/zero fields (guarding
    against loose `false == 0` comparators), proof counters, or incomplete file manifests, and
    verify that the receipt validator **rejects 100%** of mutations.
- Require `mutation_controls_passed == mutation_controls_total` (`>= 1`) before certifying a formal
  audit batch.

### Stage 9: Proof Rosetta declaration-level correspondence atlas
- Maintain a machine-checked correspondence map linking every numbered claim or proof step to its
  formal evidence:
  - `claim_id` & SHA-256-pinned source passage / line span
  - Locked mathematical statement & explicit hypothesis list
  - Linked Lean declaration name(s) & compiled dependency closure
  - Provenance tag (`fresh_kernel` vs `historical_receipt`), axiom tier (`pure_kernel` vs
    `compiler_trust_required`), and scope qualification (`full`, `partial`, `conditional`, `unlinked`)
- Validate all compiled declaration dependencies and local atlas links offline (zero external
  network requests).
- **Preserve rejected maps:** If a first correspondence map misses a dependency or overclaims
  support, keep the rejected map receipt in the ledger alongside the repaired map.

### Stage 10: Independent fresh-context adversarial review
- Spawn independent fresh-context review passes (without priming them to agree with the author's
  correspondence table) to audit source-linked claims against the pinned text and Lean types.
- Record disputed findings, partial-support qualifications, and explicit counterexamples showing
  why hypotheses (such as degree preservation, squarefreeness, or nonzero multiplicities) cannot be
  dropped.

## 2. Formal curation admission matrix

| Evidence class | `curate` custody | `curation_audit` verdict | Permitted use |
|---|---|---|---|
| `fresh_kernel`, pure standard axioms, nonvacuity checked, `100%` mutations rejected, bound-faithful | `train`, zero leakage | `admit_formal_candidate` | Eligible for operator promotion review (`training_ready: false` until approved) |
| `fresh_kernel` with `Lean.ofReduceBool` / `Lean.trustCompiler` | `train`, zero leakage | `quarantine_compiler_trust` | Keep in ledger; segregate from pure-kernel formal proofs |
| `historical_receipt` (not freshly replayed) | `train`, zero leakage | `quarantine_historical_only` | Audit history only; block formal-proof training promotion until replayed |
| `sorryAx`, unregistered axiom, vacuity conflict, weaker-bound mismatch, or failed mutation control | any | `reject_formal_defect` | Keep as negative/counterexample record only; never promote as valid proof |

## 3. Operational hygiene

- All cleanroom verification runs CPU-only; do not consume GPU leases for Lean compilation or
  kernel replay.
- If a cleanroom build times out (e.g., a large polynomial expansion or heavy `decide` proof),
  preserve the timeout receipt honestly, report unresolved jobs separately from passed jobs, and
  do not extrapolate completion.
- Keep private manuscripts, unpublished source repositories, local filesystem paths, and
  credentials completely scrubbed from shared DataGoblin ledgers and public bundles.
